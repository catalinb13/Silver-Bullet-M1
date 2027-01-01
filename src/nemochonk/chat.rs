//! `rustingstrata generate|chat|serve` for NemoChonk Nano: the engine's sampler, the thinking budget and the
//! template's reasoning effort; the projections and resident experts on the GPU when it is open, the K/V and the
//! recurrent state kept across requests while the new prompt extends them.
//! Tool calls (`[TOOL_CALLS]name[ARGS]{..}`) go out as OpenAI `tool_calls`, `tool_choice` is enforced; images are refused.
use super::forward::NemoModel;
use crate::ngram::{NgramConfig, NgramDrafter};
use crate::{chat::{Json, Msg}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufRead, Write};

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";
const CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

pub use crate::deepseek::chat::gpu_defaults;

/// The levels the template knows; it raises on any other (`effort` maps the API's levels onto these).
pub const EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The template's `reasoning_effort` (low, high or max; default high) for a request's thinking switch and effort: the
/// API's level names in any case, and numbers from 0 to 1 in thirds. The template has no level without reasoning:
/// "none" and thinking off give low. A value it cannot place gives the default.
pub fn effort(think: Option<bool>, requested: Option<&str>) -> &'static str {
    if think == Some(false) { return "low"; }
    let Some(r) = requested else { return "high" };
    match r.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "max",
        x => match x.parse::<f32>() {
            Ok(f) if (0.0..1.0 / 3.0).contains(&f) => "low",
            Ok(f) if (2.0 / 3.0..=1.0).contains(&f) => "max",
            _ => "high",
        },
    }
}

/// Jinja's `tojson` as llama.cpp and jinja2 print it for this template: `", "` and `": "`, non-ASCII kept, numbers
/// as written (`Json::dump` prints floats as `%g`, which would change call arguments the model wrote).
fn dump(j: &Json) -> String {
    match j {
        Json::Num(n) => n.to_string(),
        Json::Arr(a) => format!("[{}]", a.iter().map(dump).collect::<Vec<_>>().join(", ")),
        Json::Obj(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), dump(v))).collect::<Vec<_>>().join(", ")),
        j => j.dump(),
    }
}

/// The GGUF's chat template as llama.cpp renders it (its Ministral 3 handler: a message's `reasoning_content` becomes a
/// thinking block before its text), BOS included; it has no generation prompt: the reply follows `[/INST]` or
/// `[/TOOL_RESULTS]` directly. An assistant message last is a start of the reply the model continues (llama.cpp's
/// continuation: its thinking block, empty or not, then its text, no `</s>`; with reasoning and no text the thinking
/// block stays open, so the model goes on reasoning). Content given as parts is joined without a separator, as the
/// template loops over them. An effort the template does not know, a system message after the first and images are
/// refused, as the template raises on them.
// ponytail: the template's role-alternation check is not enforced.
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> Result<String> {
    ensure!(EFFORTS.contains(&effort), "reasoning_effort should be one of low, high, max, got {effort:?}");
    let text = msg_text;
    let think = |m: &Msg| m.reasoning.as_deref().filter(|r| !r.is_empty()).map_or(String::new(), |r| format!("{THINK}{r}{THINK_END}"));
    ensure!(msgs.iter().all(|m| m.images.is_empty()), "images are not supported for nemochonk");
    let mut s = String::from("<s>");
    let sys = msgs.first().filter(|m| m.role == "system");
    if let Some(m) = sys { s += &format!("[SYSTEM_PROMPT]{}{}[/SYSTEM_PROMPT]", think(m), text(m)); }
    if !tools.is_empty() { s += &format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", dump(&Json::Arr(tools.to_vec()))); }
    s += &settings(effort);
    let rest = &msgs[sys.is_some() as usize..];
    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "user" => s += &format!("[INST]{}[/INST]", text(m)),
            "assistant" if i + 1 == rest.len() && m.calls.is_empty() => {
                let r = m.reasoning.as_deref().unwrap_or("");
                s += &if continues_thinking(msgs) { format!("{THINK}{r}") } else { format!("{THINK}{r}{THINK_END}{}", text(m)) };
            }
            "assistant" => {
                ensure!(!text(m).is_empty() || m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) || !m.calls.is_empty(),
                    "an assistant message needs content, reasoning or tool calls");
                s += &think(m);
                s += &text(m);
                for c in &m.calls { s += &format!("{CALLS}{}{ARGS}{}", c.name, dump(&c.args)); }
                s += EOS_TEXT;
            }
            "tool" => s += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", text(m)),
            role => bail!("expected user, assistant, tool or initial system messages, got {role:?}"),
        }
    }
    Ok(s)
}

/// Prompt token count for `/v1/messages/count_tokens` using the same rendering and tool paging as
/// `serve_with_stats`, so an Anthropic-shaped client can size a context for NemoChonk's OpenAI endpoint.
pub fn count_tokens(tok: &Tokenizer, q: &crate::serve::ChatRequest, think_default: bool) -> Result<usize> {
    let eff = effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref());
    let read_lines = std::env::var("STRATA_NEMO_READ_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let page = read_page_size(&q.tools, read_lines);
    let paged = page.map(|lines| paged_tools(&q.tools, lines));
    let definitions = paged.as_deref().unwrap_or(&q.tools);
    let text = render(&q.messages, definitions, eff)?;
    let ids = tok.encode(&text)?;
    ensure!(!ids.is_empty(), "cannot encode prompt");
    Ok(ids.len())
}

/// The calls of a reply, one `name[ARGS]{json}` body each (the text after each `[TOOL_CALLS]` token): (name,
/// arguments) each. Drops malformed bodies (no `[ARGS]`, names a tool outside `tools`, or arguments not a JSON object)
/// while keeping valid sibling calls in a parallel batch, and logs any skipped body; returns None only when no valid
/// call remains. Only the first call is considered when `parallel` is false.
pub fn parse_calls(bodies: &[String], tools: &[Json], parallel: bool) -> Option<Vec<(String, String)>> {
    let known = |n: &str| tools.is_empty() || tools.iter().any(|t| t.get("function").get("name").as_str() == Some(n));
    let snip = |s: &str| -> String { s.chars().take(120).collect() };
    let calls: Vec<_> = bodies.iter().take(if parallel { usize::MAX } else { 1 }).filter_map(|b| {
        let Some((name, args)) = b.split_once(ARGS) else {
            crate::say!("nemochonk tool_calls: skipped malformed call without [ARGS]: {:?}", snip(b));
            return None;
        };
        let (name, args) = (name.trim(), args.trim());
        if !known(name) {
            crate::say!("nemochonk tool_calls: skipped unknown tool {name:?}");
            return None;
        }
        if !serde_json::from_str::<serde_json::Value>(args).is_ok_and(|v| v.is_object()) {
            crate::say!("nemochonk tool_calls: skipped {name:?} with invalid JSON object args: {:?}", snip(args));
            return None;
        }
        Some((name.to_string(), args.to_string()))
    }).collect();
    (!calls.is_empty()).then_some(calls)
}

/// Vibe's line-based reader accepts offset/limit. Only supply a default
/// for this shape, leaving explicit ranges and historical calls untouched.
fn read_page_size(tools: &[Json], lines: usize) -> Option<usize> {
    let f = tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some("read_file"))?;
    let params = f.get("parameters");
    let props = params.get("properties");
    let limit = props.get("limit");
    if lines == 0 || !matches!(props.get("file_path"), Json::Obj(_)) || !matches!(props.get("offset"), Json::Obj(_))
        || limit.get("type").as_str() != Some("integer")
        || matches!(params.get("required"), Json::Arr(a) if a.iter().any(|v| v.as_str() == Some("limit")))
        || matches!(limit.get("minimum"), Json::Num(n) if n.as_f64().is_none_or(|x| x > lines as f64))
        || matches!(limit.get("exclusiveMinimum"), Json::Num(n) if n.as_f64().is_none_or(|x| x >= lines as f64))
        || matches!(limit.get("maximum"), Json::Num(n) if n.as_f64().is_none_or(|x| x < lines as f64))
        || matches!(limit.get("exclusiveMaximum"), Json::Num(n) if n.as_f64().is_none_or(|x| x <= lines as f64))
        || ["enum", "const", "multipleOf", "anyOf", "oneOf", "allOf", "$ref"]
            .iter().any(|k| !matches!(limit.get(k), Json::Null))
    { return None; }
    Some(lines)
}

fn paged_tools(tools: &[Json], lines: usize) -> Vec<Json> {
    fn field<'a>(obj: &'a mut Json, name: &str) -> Option<&'a mut Json> {
        let Json::Obj(fields) = obj else { return None };
        fields.iter_mut().find(|(k, _)| k == name).map(|(_, v)| v)
    }
    let mut result = tools.to_vec();
    for tool in &mut result {
        let Some(f) = field(tool, "function") else { continue };
        if f.get("name").as_str() != Some("read_file") { continue; }
        if let Some(Json::Str(desc)) = field(f, "description") {
            desc.push_str(&format!(" Read targeted line ranges. Omitted limit returns up to {lines} lines. Use offset to continue as needed."));
        }
        // Keep the advertised default consistent with the returned call.
        if let Some(default) = field(f, "parameters").and_then(|p| field(p, "properties"))
            .and_then(|p| field(p, "limit")).and_then(|l| field(l, "default"))
        {
            *default = Json::Num(lines.into());
        }
    }
    result
}

fn page_reads(calls: &mut [(String, String)], lines: usize) {
    for (name, args) in calls {
        if name != "read_file" { continue; }
        if let Ok(Json::Obj(mut fields)) = serde_json::from_str::<Json>(args)
            && fields.iter().any(|(k, v)| k == "file_path" && v.as_str().is_some())
            && !fields.iter().any(|(k, _)| k == "limit")
        {
            fields.push(("limit".into(), Json::Num(lines.into())));
            *args = dump(&Json::Obj(fields));
        }
    }
}

/// A message's text as the template sees it: its text parts joined without a separator, else its content.
fn msg_text(m: &Msg) -> String { m.texts.as_ref().map_or_else(|| m.content.clone(), |t| t.concat()) }

/// The prompt ends inside a thinking block: the last message is the assistant's, with reasoning and no text or calls
/// (llama.cpp's reasoning continuation).
pub fn continues_thinking(msgs: &[Msg]) -> bool {
    msgs.last().is_some_and(|m| m.role == "assistant" && m.calls.is_empty() && m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) && msg_text(m).is_empty())
}

fn settings(effort: &str) -> String { format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]") }

/// What a reply token belongs to: the reasoning (`[THINK]` as the reply's first token to `[/THINK]`), the answer, or
/// the tool calls (from the first `[TOOL_CALLS]` token on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part { Think, Text, Call }

/// Splits reply tokens into parts and text pieces, as llama.cpp's Ministral 3 parser: `[THINK]` as the first token
/// opens the reasoning, `[/THINK]` closes it, each `[TOOL_CALLS]` token starts a call (an empty piece of the call part;
/// the call's text follows). Other markers are text. The text of each part is decoded as a whole, so a piece never
/// ends inside a character. The whitespace right after `[/THINK]` is dropped.
struct Parts { marks: [Option<u32>; 3], part: Part, buf: Vec<u32>, shown: usize, first: bool, lead: bool }

impl Parts {
    fn new(tok: &Tokenizer) -> Self {
        Parts { marks: [THINK, THINK_END, CALLS].map(|t| tok.token_id(t)), part: Part::Text, buf: vec![], shown: 0, first: true, lead: false }
    }

    /// Takes token `t`; false when `piece` asked to stop.
    fn push(&mut self, tok: &Tokenizer, t: u32, piece: &mut impl FnMut(Part, &str) -> bool) -> bool {
        let first = std::mem::take(&mut self.first);
        let to = match self.marks.iter().position(|&m| m == Some(t)) {
            Some(0) if first => Some(Part::Think),
            Some(1) if self.part == Part::Think => Some(Part::Text),
            Some(2) => Some(Part::Call),
            _ => None,
        };
        if let Some(p) = to {
            (self.part, self.shown, self.lead) = (p, 0, p == Part::Text);
            self.buf.clear();
            return p != Part::Call || piece(p, "");
        }
        self.buf.push(t);
        let s = tok.decode(&self.buf).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > self.shown && s.is_char_boundary(self.shown) {
            let mut p = &s[self.shown..];
            if self.lead { p = p.trim_start(); self.lead = p.is_empty(); }
            if !p.is_empty() && !piece(self.part, p) { return false; }
            self.shown = s.len();
        }
        true
    }
}

/// What `decode` forces on top of sampling: the thinking budget (`[/THINK]` after `budget` reasoning tokens, 0: no
/// limit), a tool call for `tool_choice` "required" or a named function (`[TOOL_CALLS]`, for a named one also its name
/// and `[ARGS]`, right after the think block or at once without one, EOS held off until then), JSON-object grammar
/// enforcement on **all** tool-call arguments (including `auto` and parallel calls, function schema for a named forced
/// call), and no tool call for "none" (`[TOOL_CALLS]` banned).
#[derive(Default)]
pub struct Steer {
    budget: usize,
    think_n: usize,
    call: Option<Vec<u32>>,
    args: Option<crate::grammar::Constraint>,
    json_obj_g: Option<std::sync::Arc<crate::grammar::Grammar>>,
    calls_id: Option<u32>,
    parallel: bool,
    in_call_args: bool,
    ban: Option<u32>,
    queue: std::collections::VecDeque<u32>,
    /// [THINK], [/THINK], [ARGS]
    ids: [Option<u32>; 3],
    eos: Vec<u32>,
    /// The prompt ends inside a thinking block (an assistant message last with reasoning and no text): the reply
    /// starts in the reasoning.
    pub think_open: bool,
}

impl Steer {
    pub fn new(tok: &Tokenizer, budget: usize) -> Self {
        Steer { budget, ids: [THINK, THINK_END, ARGS].map(|t| tok.token_id(t)), eos: tok.eos_ids(), ..Default::default() }
    }

    /// `new` with the request's `thinking_budget` (else `budget`) and `tool_choice`.
    pub fn for_request(tok: &Tokenizer, q: &crate::serve::ChatRequest, budget: usize) -> Result<Self> {
        let mut s = Steer::new(tok, q.thinking_budget.unwrap_or(budget));
        let calls = tok.token_id(CALLS);
        s.calls_id = calls;
        s.parallel = q.parallel_tool_calls;
        if !q.tool_calls || q.tools.is_empty() {
            s.ban = calls;
            return Ok(s);
        }
        // Constrain all tool-call JSON arguments (even under tool_choice="auto") so sampling typos
        // like missing quotes cannot break JSON parsing and leak raw [TOOL_CALLS] into content.
        let json_g = crate::grammar::response_format(&serde_json::from_str(r#"{"type": "json_object"}"#)?)?
            .context("tool arguments json_object grammar")?;
        s.json_obj_g = Some(std::sync::Arc::new(json_g));
        if !q.tool_required { return Ok(s); }
        let mut call: Vec<u32> = calls.into_iter().collect();
        let mut schema = None;
        if let Some(name) = &q.tool_name {
            let f = q.tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name.as_str()))
                .with_context(|| format!("tool_choice names {name:?}, which is not among the tools"))?;
            call.extend(tok.encode(name)?);
            call.extend(s.ids[2]);
            schema = Some(dump(f.get("parameters"))).filter(|p| p.contains("\"properties\""));
        }
        let g = match schema {
            Some(p) => {
                let rf = format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {p}}}}}"#);
                std::sync::Arc::new(crate::grammar::response_format(&serde_json::from_str(&rf)?)?.context("tool arguments grammar")?)
            }
            None => s.json_obj_g.as_ref().unwrap().clone(),
        };
        let mut c = crate::grammar::Constraint::of(&[], Some(g), tok)?;
        if let Some(ref mut lim) = c && s.parallel && let Some(cid) = s.calls_id {
            lim.eos.push(cid);
        }
        s.args = c;
        s.call = Some(call);
        Ok(s)
    }

    /// Whether `steer` needs exact single-token stepping at this point (forced tool call, queued forced
    /// tokens, grammar-constrained tool-call region, or thinking budget reached within `margin` tokens).
    fn needs_plain(&self, part: Part, margin: usize) -> bool {
        self.call.is_some()
            || !self.queue.is_empty()
            || (self.json_obj_g.is_some() && part == Part::Call)
            || (self.budget > 0 && part == Part::Think && self.think_n.saturating_add(margin) >= self.budget)
    }

    /// The token to force at step `i` of the reply, now in `part`; bans what may not come next in `logits`.
    fn next(&mut self, i: usize, part: Part, logits: &mut [f32]) -> Option<u32> {
        if let Some(b) = self.ban { logits[b as usize] = f32::NEG_INFINITY; }
        // A forced call starts the reply unless a think block comes first: the first token is [THINK] or the call's
        // [TOOL_CALLS], whichever the sampler picks (`took` queues the rest of the call).
        if i == 0 && !self.think_open && let Some(c) = &self.call && let Some(&first) = c.first() {
            for (t, l) in logits.iter_mut().enumerate() { if t as u32 != first && Some(t as u32) != self.ids[0] { *l = f32::NEG_INFINITY; } }
        }
        if self.call.is_some() { for &e in &self.eos { logits[e as usize] = f32::NEG_INFINITY; } }
        if self.budget > 0 && part == Part::Think && self.think_n >= self.budget && self.queue.is_empty() { self.queue.extend(self.ids[1]); }
        self.queue.pop_front()
    }

    /// Token `t` moved the reply from part `was` to `now`.
    fn took(&mut self, t: u32, was: Part, now: Part, smp: &mut Sampler, tok: &Tokenizer) {
        if was == Part::Think && now == Part::Think { self.think_n += 1; }
        if was == Part::Think && now == Part::Text && let Some(c) = self.call.take() { self.queue.extend(c); }
        // the forced call's [TOOL_CALLS] opened the reply or ended the reasoning: its name and [ARGS] follow
        if was != Part::Call && now == Part::Call && let Some(c) = self.call.take() { self.queue.extend(c.into_iter().skip(1)); }
        // the model calls by itself
        if now == Part::Call { self.call = None; }
        // Starting a new call (first or parallel follow-up): clear any prior argument grammar so the tool name is free.
        if now == Part::Call && Some(t) == self.calls_id {
            self.in_call_args = false;
            smp.limit = None;
        }
        if now == Part::Call && Some(t) == self.ids[2] && !self.in_call_args {
            self.in_call_args = true;
            if let Some(a) = self.args.take() {
                smp.limit = Some(a);
            } else if let Some(g) = self.json_obj_g.as_ref() {
                let mut c = crate::grammar::Constraint::of(&[], Some(g.clone()), tok).ok().flatten();
                if let Some(ref mut lim) = c && self.parallel && let Some(cid) = self.calls_id {
                    lim.eos.push(cid);
                }
                smp.limit = c;
            }
        }
    }
}

/// A grammar (`response_format`) holds for the answer: the first token may open a think block, and then the grammar
/// holds from its end on; any other first token is the grammar's. Decided on the token the sampler takes, not the argmax.
/// `think_open`: the reply starts inside a think block, and the grammar holds from its end on.
fn think_or_grammar(smp: &mut Sampler, tok: &Tokenizer, think_open: bool) {
    if let (Some(c), Some(open), Some(close)) = (smp.limit.as_mut(), tok.token_id(THINK), tok.token_id(THINK_END)) {
        if think_open { c.after_think(close) } else { c.may_think(open, close) }
    }
}

/// How many drafts `spec_decode` proposed and how many of them the target model accepted, for the reply's `timings`.
type Drafted = (usize, usize);

/// One token's transition during decode with an optional MTP draft carry: accept the pending draft,
/// roll back and feed `next` instead, or draft a new pair and return the logits after `next`.
fn mtp_feed(m: &mut NemoModel, next: u32, draft: bool, carry: &mut Option<(u32, Vec<f32>)>) -> Vec<f32> {
    let trace = std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some();
    if !m.has_mtp() { return m.step(next); }
    if let Some((d, after)) = carry.take() {
        if d == next {
            m.accept();
            if trace { eprintln!("mtp: accept draft {d}"); }
            return after;
        }
        if trace { eprintln!("mtp: reject draft {d} sampled {next}"); }
        // The rejected draft's hidden row is useless, but the anchor's hidden row is already in the head.
        // Drop the draft row and re-draft for `next` from that anchor row: `verify(next, d)` then feeds the
        // correction together with its new draft instead of a separate single-token forward.
        m.reject_draft();
        if draft && m.mtp_ready() {
            let t_draft = std::time::Instant::now();
            let d = m.draft(next);
            let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
            if let Some(d) = d {
                let t_verify = std::time::Instant::now();
                match m.verify(next, d) {
                    Ok((now, after)) => {
                        if trace { eprintln!("mtp: re-verify first={next} draft={d} draft={draft_ms:.1}ms verify={:.1}ms", t_verify.elapsed().as_secs_f64() * 1e3); }
                        *carry = Some((d, after));
                        return now;
                    }
                    Err(e) => { if trace { eprintln!("mtp: verify failed: {e:#}"); } }
                }
            } else if trace {
                eprintln!("mtp: no draft for {next} (ready={}) draft={draft_ms:.1}ms", m.mtp_ready());
            }
        }
        return m.step(next);
    }
    if draft && m.mtp_ready() {
        let t_draft = std::time::Instant::now();
        let d = m.draft(next);
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        if let Some(d) = d {
            let t_verify = std::time::Instant::now();
            match m.verify(next, d) {
                Ok((now, after)) => {
                    if trace { eprintln!("mtp: verify first={next} draft={d} draft={draft_ms:.1}ms verify={:.1}ms", t_verify.elapsed().as_secs_f64() * 1e3); }
                    *carry = Some((d, after));
                    return now;
                }
                Err(e) => { if trace { eprintln!("mtp: verify failed: {e:#}"); } }
            }
        } else if trace {
            eprintln!("mtp: no draft for {next} (ready={}) draft={draft_ms:.1}ms", m.mtp_ready());
        }
    } else if trace && draft {
        eprintln!("mtp: no draft for {next} (ready={})", m.mtp_ready());
    }
    m.step(next)
}

/// Samples up to `n` tokens after `logits`, stepping each through the model, with what `steer` forces; `piece` gets
/// each new piece of text with its part (see `Parts`) and returns false to stop. Returns the tokens and whether the
/// model ended the reply itself (EOS).
fn decode(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let base = smp.temp;
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    let mut carry: Option<(u32, Vec<f32>)> = None;
    for i in 0..n {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() { smp.temp = smp.phase_temp(parts.part == Part::Think, base); }
        let next = match steer.next(i, parts.part, &mut logits) {
            Some(t) => { smp.note(t as usize); t }
            None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
        };
        if eos.contains(&next) {
            if carry.is_some() { let _ = m.rollback(None); }
            return (out, true);
        }
        out.push(next);
        crate::term::decoded(1);
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) {
            if carry.is_some() { let _ = m.rollback(None); }
            return (out, false);
        }
        steer.took(next, was, parts.part, smp, tok);
        if i + 1 < n { logits = mtp_feed(m, next, true, &mut carry); }
    }
    if carry.is_some() { let _ = m.rollback(None); }
    (out, false)
}

/// Verify `vtoks = [anchor, draft...]` for a context suffix/ngram proposal and return `(p0, matched, correction)`.
/// Greedy verification compares target argmax tokens; sampled verification treats the deterministic proposal as
/// `q(d)=1` and uses exact rejection sampling (`accept_topk` / `accept` / `accept_filtered`).
fn verify_ngram_draft(
    m: &mut NemoModel,
    snap: &super::forward::VerifySnap,
    smp: &mut Sampler,
    vtoks: &[u32],
) -> Result<(usize, usize, u32)> {
    let nt = vtoks.len();
    let k_eff = nt - 1;
    if smp.temp <= 0.0 {
        let use_argmax = matches!(nt, 2 | 4);
        let (p0, fused) = if use_argmax {
            m.verify_block_argmax(vtoks, snap, &[])?
        } else {
            (m.verify_block(vtoks, snap, &[])?, false)
        };
        let top = if fused {
            m.read_verify_argmax(snap, nt)?.context("nemochonk verify: fused argmax returned None")?
        } else {
            m.read_verify_logits_topk(snap, nt, 1)?.context("nemochonk verify: topk_rows returned None")?
        };
        let mut matched = 0usize;
        let mut c = top[0].0;
        for j in 0..k_eff {
            let want = top[j].0;
            if want == vtoks[j + 1] {
                matched += 1;
                c = top[j + 1].0;
            } else {
                c = want;
                break;
            }
        }
        return Ok((p0, matched, c));
    }
    const TOPK: usize = 32;
    let p0 = m.verify_block(vtoks, snap, &[])?;
    let mut topk = None;
    if smp.can_use_topk(TOPK) {
        if let Some(t) = m.read_verify_logits_topk(snap, nt, TOPK)? {
            if t.len() == nt * TOPK && (0..nt).all(|r| smp.topk_ready(&t[r * TOPK..(r + 1) * TOPK])) {
                topk = Some(t);
            }
        }
    }
    let mut matched = 0usize;
    let mut c = 0u32;
    if let Some(tk) = topk.as_deref() {
        for j in 0..k_eff {
            let row = &tk[j * TOPK..(j + 1) * TOPK];
            match smp.accept_topk(row, vtoks[j + 1] as usize)? {
                Some(None) => matched += 1,
                Some(Some(x)) => { c = x as u32; break; }
                None => bail!("nemochonk: exact suffix top-k acceptance fell back"),
            }
        }
        if matched == k_eff {
            c = smp.pick_topk(&tk[k_eff * TOPK..(k_eff + 1) * TOPK])?
                .context("nemochonk: exact suffix top-k bonus fell back")? as u32;
        }
    } else {
        let full = m.read_verify_logits(snap, nt)?;
        let nv = m.cfg.n_vocab;
        for j in 0..k_eff {
            let row = &full[j * nv..(j + 1) * nv];
            match smp.accept(row, vtoks[j + 1] as usize)? {
                None => matched += 1,
                Some(x) => { c = x as u32; break; }
            }
        }
        if matched == k_eff {
            c = smp.pick(&full[k_eff * nv..(k_eff + 1) * nv])? as u32;
        }
    }
    Ok((p0, matched, c))
}

/// Standalone context suffix/ngram speculative decode for NemoChonk without a model drafter. Proposals come from the
/// already generated context (`NgramDrafter`, e.g. `--spec-type suffix`), verified in one target batch; exact for
/// greedy and sampled decoding. `snap` must have at least `cfg.draft_max + 1` rows.
#[allow(clippy::too_many_arguments)]
/// Verify a grammar-forced literal draft chain (`vtoks = [anchor, forced...]`) with exact
/// per-row grammar masking and sampling. Returns `(p0, matched_forced, correction_token)`.
fn verify_guided_forced(
    m: &mut NemoModel,
    snap: &super::forward::VerifySnap,
    smp: &mut Sampler,
    vtoks: &[u32],
    taps: Option<&[usize]>,
) -> Result<(usize, usize, u32)> {
    let p0 = match taps {
        Some(t) => m.verify_block(vtoks, snap, t)?,
        None => m.verify_block(vtoks, snap, &[])?,
    };
    let nv = m.cfg.n_vocab;
    let full = m.read_verify_logits(snap, vtoks.len())?;
    let k = vtoks.len() - 1;
    let mut matched = 0usize;
    let mut corr = 0u32;
    for j in 0..k {
        let row = &full[j * nv..(j + 1) * nv];
        let picked = smp.pick(row).unwrap_or_else(|_| crate::ops::argmax(row)) as u32;
        if picked == vtoks[j + 1] {
            matched += 1;
        } else {
            corr = picked;
            break;
        }
    }
    if matched == k {
        let row = &full[k * nv..(k + 1) * nv];
        corr = smp.pick(row).unwrap_or_else(|_| crate::ops::argmax(row)) as u32;
    }
    Ok((p0, matched, corr))
}

fn suffix_decode(
    m: &mut NemoModel,
    snap: &super::forward::VerifySnap,
    ng: &mut NgramDrafter,
    high_water: &mut usize,
    tok: &Tokenizer,
    smp: &mut Sampler,
    steer: &mut Steer,
    mut logits: Vec<f32>,
    n: usize,
    mut piece: impl FnMut(Part, &str) -> bool,
) -> Result<(Vec<u32>, bool, Drafted)> {
    let eos = tok.eos_ids();
    let (mut parts, mut out) = (Parts::new(tok), Vec::new());
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    let cap_max = ng.cfg.draft_max.min(snap.cap.saturating_sub(1));
    let can_spec = smp.presence == 0.0 && smp.frequency == 0.0
        && (smp.repeat - 1.0).abs() < 1e-6 && smp.dry_mult == 0.0 && smp.limit.is_none();
    let can_forced = smp.presence == 0.0 && smp.frequency == 0.0
        && (smp.repeat - 1.0).abs() < 1e-6 && smp.dry_mult == 0.0
        && std::env::var("STRATA_NEMO_GUIDED_FORCED").as_deref() != Ok("0");
    let trace = std::env::var_os("STRATA_NEMO_NGRAM_TRACE").is_some();
    // Coupled Gumbel-max sampling with Splash's `kDraftNoise = 0.5` draft-side damping
    // (`STRATA_NEMO_COUPLED=1` / `0` to disable). Preserves the exact target distribution.
    let coupled_on = std::env::var("STRATA_NEMO_COUPLED").as_deref() == Ok("1");
    let coupled_key = (coupled_on && smp.temp > 0.0 && smp.top_k == 0 && smp.top_p >= 1.0 && can_spec)
        .then(|| super::coupled::CoupledKey::from_seed(smp.rng));
    let steer_ban = steer.ban;
    let pick_step = |smp: &mut Sampler, logits: &[f32], pos: usize| -> u32 {
        if let Some(ck) = coupled_key {
            if let Some(t) = super::coupled::pick_full_ban(ck, pos as u32, smp.temp, smp.min_p, logits, steer_ban) {
                smp.note(t as usize);
                return t;
            }
        }
        smp.pick(logits).unwrap_or_else(|_| crate::ops::argmax(logits)) as u32
    };
    let mut next = match steer.next(0, parts.part, &mut logits) {
        Some(t) => { smp.note(t as usize); t }
        None => pick_step(smp, &logits, m.toks.len()),
    };
    let (mut rounds, mut tot_draft, mut tot_acc) = (0usize, 0usize, 0usize);
    let (mut t_draft, mut t_verify) = (0.0f64, 0.0f64);
    let mut i = 0usize;
    let mut eof = false;
    let mut stopped = false;
    while i < n {
        if eos.contains(&next) { eof = true; break; }
        out.push(next);
        crate::term::decoded(1);
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) { break; }
        steer.took(next, was, parts.part, smp, tok);
        i += 1;
        if i >= n { break; }

        let room = m.ctx_limit().saturating_sub(m.toks.len() + 1);
        let cap = cap_max.min(n - i).min(room);
        let steer_plain = steer.needs_plain(parts.part, cap.max(1));
        if smp.limit.is_some() && can_forced && !steer_plain && steer.ban.is_none() && cap >= 4 {
            let max_f = cap.min(7);
            let forced = smp.limit.as_ref().unwrap().forced_draft(tok, max_f);
            if forced.len() >= 4 && steer.ids[2].is_none_or(|a| !forced.contains(&a)) {
                let mut vtoks = Vec::with_capacity(1 + forced.len());
                vtoks.push(next);
                vtoks.extend_from_slice(&forced);
                *high_water = (*high_water).max(m.toks.len() + vtoks.len());
                let tv = std::time::Instant::now();
                let (p0, matched, corr) = verify_guided_forced(m, snap, smp, &vtoks, None)?;
                t_verify += tv.elapsed().as_secs_f64();
                m.rollback_verify(snap, p0, matched + 1);
                rounds += 1;
                tot_draft += forced.len();
                tot_acc += matched;
                let mut accepted = Vec::with_capacity(matched + 1);
                accepted.push(next);
                accepted.extend_from_slice(&forced[..matched]);
                ng.accept(&accepted);
                for &dt in &forced[..matched] {
                    if eos.contains(&dt) { eof = true; break; }
                    out.push(dt);
                    crate::term::decoded(1);
                    let was = parts.part;
                    if !parts.push(tok, dt, &mut piece) { stopped = true; break; }
                    steer.took(dt, was, parts.part, smp, tok);
                    i += 1;
                }
                if eof || stopped || i >= n { break; }
                next = corr;
                continue;
            }
        }
        if !can_spec || steer_plain || smp.limit.is_some() || steer.ban.is_some() || cap == 0 {
            logits = m.step(next);
            ng.accept_plain(next);
            next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => pick_step(smp, &logits, m.toks.len()),
            };
            continue;
        }
        let td = std::time::Instant::now();
        let (draft, order) = ng.draft_with_order(next, cap);
        t_draft += td.elapsed().as_secs_f64();
        if draft.is_empty() {
            logits = m.step(next);
            ng.accept_plain(next);
            next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => pick_step(smp, &logits, m.toks.len()),
            };
            continue;
        }
        let mut vtoks = Vec::with_capacity(1 + draft.len());
        vtoks.push(next);
        vtoks.extend_from_slice(&draft);
        *high_water = (*high_water).max(m.toks.len() + vtoks.len());
        let tv = std::time::Instant::now();
        let (p0, matched, corr) = verify_ngram_draft(m, snap, smp, &vtoks)?;
        t_verify += tv.elapsed().as_secs_f64();
        m.rollback_verify(snap, p0, matched + 1);
        if trace {
            eprintln!("suffix round {}: pos={} order={order} draft_len={} matched={matched} corr={corr} draft={:?}",
                rounds + 1, p0, draft.len(), draft);
        }
        rounds += 1;
        tot_draft += draft.len();
        tot_acc += matched;
        let mut accepted = Vec::with_capacity(matched + 1);
        accepted.push(next);
        accepted.extend_from_slice(&draft[..matched]);
        ng.accept(&accepted);
        for &dt in &draft[..matched] {
            if eos.contains(&dt) { eof = true; break; }
            out.push(dt);
            crate::term::decoded(1);
            let was = parts.part;
            if !parts.push(tok, dt, &mut piece) { stopped = true; break; }
            steer.took(dt, was, parts.part, smp, tok);
            i += 1;
        }
        if eof || stopped || i >= n { break; }
        next = corr;
    }
    if trace {
        let total = t_draft + t_verify;
        eprintln!("suffix: {rounds} rounds, drafts {tot_acc}/{tot_draft} accepted, draft={:.1}ms verify={:.1}ms total={:.1}ms",
            t_draft * 1e3, t_verify * 1e3, total * 1e3);
    }
    Ok((out, eof, (tot_draft, tot_acc)))
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

fn copy_min() -> Option<usize> {
    std::env::var("STRATA_DFLASH_COPY_MIN").ok()?.parse().ok()
        .filter(|n| (2..=64).contains(n))
}

fn lookup_max_draft() -> usize {
    if std::env::var("STRATA_DFLASH_LOOKUP").as_deref() == Ok("1") {
        std::env::var("STRATA_DFLASH_LOOKUP_MAX").ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(15)
            .clamp(1, super::memory::MAX_VERIFY_NT.saturating_sub(1))
    } else {
        0
    }
}

fn snap_width(blk: usize) -> usize {
    let base = if copy_min().is_some() { blk.max(4) } else { blk };
    base.max(lookup_max_draft().saturating_add(1)).min(super::memory::MAX_VERIFY_NT)
}

/// Verify rows needed by context suffix/ngram drafts (anchor row + proposed tokens).
fn spec_snap_width(cfg: &NgramConfig) -> usize {
    if cfg.is_enabled() { (cfg.draft_max + 1).min(super::memory::MAX_VERIFY_NT) } else { 0 }
}

fn make_ngram(cfg: NgramConfig, tok: &Tokenizer, n_vocab: usize) -> Result<Option<NgramDrafter>> {
    if !cfg.is_enabled() { return Ok(None); }
    let mut cfg = cfg;
    cfg.n_vocab = n_vocab;
    Ok(Some(NgramDrafter::new(cfg, Some(tok))?))
}

fn snap_width_for(blk: usize, ngram_nt: usize) -> usize { snap_width(blk).max(ngram_nt) }

// Match the committed suffix plus the pending anchor. Prefer recent ties.
// Overlapping continuations repeat the known period ending at the anchor.
fn copy_draft(history: &[u32], anchor: u32, min: usize) -> Option<[u32; 3]> {
    let n = history.len();
    let mut best = min - 1;
    let mut result = None;
    for j in (best..n).rev() {
        if history[j] != anchor { continue; }
        let mut len = 1;
        while len <= j && len < 64 && history[j - len] == history[n - len] {
            len += 1;
        }
        if len > best {
            best = len;
            result = Some(std::array::from_fn(|i| {
                history.get(j + 1 + i % (n - j)).copied().unwrap_or(anchor)
            }));
            if len == 64 { break; }
        }
    }
    result
}

#[test]
fn copy_draft_suffix() {
    assert_eq!(copy_draft(&[], 2, 2), None);
    assert_eq!(copy_draft(&[1,2,1], 2, 3), None);
    assert_eq!(copy_draft(&[1,2,1], 2, 2), Some([1,2,1]));
    assert_eq!(copy_draft(&[7,7,7], 7, 3), Some([7;3]));
    let h = [9,1,2,3,4,5,1,2,6,7,8,9,1];
    assert_eq!(copy_draft(&h, 2, 3), Some([3,4,5]));
    assert_eq!(copy_draft(&h[1..], 2, 2), Some([6,7,8]));
}

/// Speculative decode loop using NemoChonk's GPU DFlash2 drafter (`df`).
/// Preserves exact lossless output: greedy argmax at `temp <= 0`, Leviathan residual rejection sampling at `temp > 0`.
const HEAD_SHORT_CAP: usize = 16384;
const HEAD_SHORT_PIN: usize = 4096;

fn short_add(ids: &mut Vec<u32>, seen: &mut std::collections::HashSet<u32>, id: u32, pin: usize) {
    if !seen.insert(id) { return; }
    if ids.len() >= HEAD_SHORT_CAP {
        let start = pin.min(ids.len().saturating_sub(2048));
        for old in ids.drain(start..start + 2048) { seen.remove(&old); }
    }
    ids.push(id);
}

#[derive(Default)]
struct PlainProbe { reference: f64, steps: usize, seconds: f64 }

impl PlainProbe {
    fn candidate(context: usize, rate: f64, rounds: usize, accepted: usize) -> bool {
        // The local plain baseline applies only within the dense window.
        if context < super::dev::CTX { rate < 0.95 * 42.5 }
        else { accepted * 100 < rounds * 46 }
    }
    fn active(&self) -> bool { self.reference > 0.0 && self.steps < 8 }
    fn rate(&self) -> f64 { self.steps as f64 / self.seconds.max(1e-9) }
    fn record(&mut self, elapsed: f64) -> Option<bool> {
        self.steps += 1;
        self.seconds += elapsed;
        (self.steps == 8).then(|| self.reference < 0.95 * self.rate())
    }
}

#[allow(clippy::too_many_arguments)]
fn spec_decode(
    m: &mut NemoModel,
    df: &mut super::dflash::NemoDFlash,
    snap: &super::forward::VerifySnap,
    high_water: &mut usize,
    tok: &Tokenizer,
    smp: &mut Sampler,
    steer: &mut Steer,
    ngram: &mut Option<NgramDrafter>,
    mut logits: Vec<f32>,
    n: usize,
    mut piece: impl FnMut(Part, &str) -> bool,
) -> Result<(Vec<u32>, bool, Drafted)> {
    use crate::deepseek::mat::dev;
    let eos = tok.eos_ids();
    let ngram_cap = ngram.as_ref().map_or(0, |ng| ng.cfg.draft_max.min(snap.cap.saturating_sub(1)));
    let (mut parts, mut out) = (Parts::new(tok), Vec::new());
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    let blk: usize = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(4).clamp(2, df.block_size);
    let prof = std::env::var_os("STRATA_DFLASH_PROF").is_some();
    let controller_on = std::env::var("STRATA_DFLASH_CONTROLLER").is_ok_and(|v| {
        matches!(v.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    });
    let mut depth_ctrl = controller_on.then(super::controller::DepthModel::from_env);
    let plain_rate = std::env::var("STRATA_DFLASH_PLAIN_TPS").ok()
        .and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0);
    let auto = plain_rate.is_none() && blk <= 8 && std::env::var("STRATA_DFLASH_ADAPT").as_deref() == Ok("1");
    let mut probe = PlainProbe::default();
    let mut fallback = false;
    let mut plain_steps = 0usize;
    if prof {
        crate::say!("dflash2: initial context {} tokens, draft KV limit {}", m.toks.len(), df.kv_cap);
    }
    let decode_start = std::time::Instant::now();
    let mut trace_file = match std::env::var("STRATA_DFLASH_TRACE_JSONL").ok() {
        Some(p) => match std::fs::OpenOptions::new().create(true).append(true).open(&p) {
            Ok(f) => Some((f, p)),
            Err(e) => { crate::say!("dflash trace: cannot open {p}: {e}"); None }
        },
        None => None,
    };
    let (mut rounds, mut tot_draft, mut tot_acc) = (0usize, 0usize, 0usize);
    let mut t_rounds = 0.0f64;
    let (mut t_draft, mut t_verify, mut t_rb, mut t_commit) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut v_submit, mut v_read, mut v_sample, mut v_bonus) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    let can_spec = smp.presence == 0.0 && smp.frequency == 0.0
        && (smp.repeat - 1.0).abs() < 1e-6 && smp.dry_mult == 0.0 && smp.limit.is_none();
    // Coupled Gumbel-max sampling with Splash's `kDraftNoise = 0.5` draft-side damping
    // (`STRATA_NEMO_COUPLED=1` / `0` to disable). Preserves the exact target distribution.
    let coupled_on = std::env::var("STRATA_NEMO_COUPLED").as_deref() == Ok("1");
    let coupled_key = (coupled_on && smp.temp > 0.0 && smp.top_k == 0 && smp.top_p >= 1.0 && can_spec)
        .then(|| super::coupled::CoupledKey::from_seed(smp.rng));
    if prof && smp.temp > 0.0 {
        crate::say!("dflash2: coupled={}", usize::from(coupled_key.is_some()));
    }
    let steer_ban = steer.ban;
    let pick_step = |smp: &mut Sampler, logits: &[f32], pos: usize| -> u32 {
        if let Some(ck) = coupled_key {
            if let Some(t) = super::coupled::pick_full_ban(ck, pos as u32, smp.temp, smp.min_p, logits, steer_ban) {
                smp.note(t as usize);
                return t;
            }
        }
        smp.pick(logits).unwrap_or_else(|_| crate::ops::argmax(logits)) as u32
    };
    let mut next = match steer.next(0, parts.part, &mut logits) {
        Some(t) => { smp.note(t as usize); t }
        None => pick_step(smp, &logits, m.toks.len()),
    };
    let greedy_short = smp.temp <= 0.0
        && std::env::var("STRATA_DFLASH_GREEDY_SHORT").as_deref() == Ok("1");
    let use_head_short = smp.temp > 0.0 || greedy_short;
    let mut head_short: Vec<u32> = Vec::with_capacity(HEAD_SHORT_CAP);
    let mut head_seen: std::collections::HashSet<u32> = std::collections::HashSet::with_capacity(HEAD_SHORT_CAP);
    if use_head_short {
        let n0 = logits.len();
        let seed = std::env::var("STRATA_DFLASH_SHORT_SEED").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8192).clamp(1, HEAD_SHORT_CAP).min(n0);
        let mut order: Vec<u32> = (0..n0 as u32).collect();
        if seed < n0 {
            order.select_nth_unstable_by(seed - 1, |&a, &b| {
                logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b))
            });
            order.truncate(seed);
        }
        order.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
        for id in order { short_add(&mut head_short, &mut head_seen, id, 0); }
        for &t in &m.toks { short_add(&mut head_short, &mut head_seen, t, HEAD_SHORT_PIN); }
    }
    let mut i = 0usize;
    let d_arc = dev::get().context("dflash: GPU device missing")?;
    let pure_greedy = smp.temp <= 0.0 && smp.presence == 0.0 && smp.frequency == 0.0
        && (smp.repeat - 1.0).abs() < 1e-6 && smp.dry_mult == 0.0 && smp.limit.is_none();
    let copy_threshold = copy_min().filter(|_| (pure_greedy || coupled_key.is_some()) && blk <= 4);
    let (mut copies, mut hits) = (0usize, 0usize);
    let (mut suffix_rounds, mut suffix_proposed, mut suffix_hits) = (0usize, 0usize, 0usize);
    let lookup_max = lookup_max_draft().min(snap.cap.saturating_sub(1));
    let lookup_step_ms = std::env::var("STRATA_DFLASH_LOOKUP_STEP_MS").ok()
        .and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(8.0);
    let lookup_min_match = std::env::var("STRATA_DFLASH_LOOKUP_MIN_MATCH").ok()
        .and_then(|v| v.parse::<usize>().ok()).unwrap_or(5).max(super::lookup::LookupIndex::MIN_MATCH);
    let lookup_swap = std::env::var("STRATA_DFLASH_LOOKUP_SWAP").as_deref() == Ok("1");
    let mut lookup = (lookup_max > 0).then(|| {
        let mut idx = super::lookup::LookupIndex::new();
        idx.append(&m.toks);
        (idx, super::lookup::LookupAcceptance::new())
    });
    let (mut lookup_rounds, mut lookup_skips, mut lookup_proposed, mut lookup_hits) = (0usize, 0usize, 0usize, 0usize);

    let single = |m: &mut NemoModel, df: &mut super::dflash::NemoDFlash, token| -> Result<Vec<f32>> {
        ensure!(df.pos == m.toks.len(), "draft out of sync before plain step");
        let logits = m.step_with_taps(token, snap, &df.target_layers)?;
        df.commit_ctx_dev(&d_arc.lock().unwrap(), snap.taps_addr(), 1)?;
        Ok(logits)
    };
    let mut eof = false;
    let mut stopped = false;
    let mut stop_by_piece = false;
    while i < n {
        if eos.contains(&next) { eof = true; break; }
        out.push(next);
        crate::term::decoded(1);
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) { stop_by_piece = true; break; }
        steer.took(next, was, parts.part, smp, tok);
        i += 1;
        if i >= n { break; }

        let room = df.kv_cap.saturating_sub(m.toks.len() + 1);
        let k_eff = (blk - 1).min(n - i).min(room);
        // A short probe measures the actual single-token cost at this
        // context length, including draft maintenance. Never probe twice.
        if !fallback && rounds >= 16 && rounds % 8 == 0 && k_eff == blk - 1 {
            let elapsed = t_rounds;
            let rate = (rounds + tot_acc) as f64 / elapsed.max(1e-9);
            if let Some(plain) = plain_rate {
                fallback = rate < 0.95 * plain;
            } else if auto && rounds >= 32 && n - i >= 32 && probe.steps == 0
                && PlainProbe::candidate(m.toks.len(), rate, rounds, tot_acc) {
                probe.reference = rate;
            }
            if prof && fallback { crate::say!("dflash2: switching to plain after {rounds} rounds"); }
        }
        // Respect active steering constraints (forced tool calls, queued tokens, thinking budget cutoff, grammar).
        let can_forced = smp.presence == 0.0 && smp.frequency == 0.0
            && (smp.repeat - 1.0).abs() < 1e-6 && smp.dry_mult == 0.0
            && std::env::var("STRATA_NEMO_GUIDED_FORCED").as_deref() != Ok("0");
        let steer_plain = steer.needs_plain(parts.part, blk.max(ngram_cap.saturating_add(1)));
        if smp.limit.is_some() && can_forced && !steer_plain && steer.ban.is_none() {
            let max_f = 7usize.min(snap.cap.saturating_sub(1)).min(room).min(n - i);
            let forced = if max_f >= 4 { smp.limit.as_ref().unwrap().forced_draft(tok, max_f) } else { Vec::new() };
            if forced.len() >= 4 && steer.ids[2].is_none_or(|a| !forced.contains(&a)) {
                let mut vtoks = Vec::with_capacity(1 + forced.len());
                vtoks.push(next);
                vtoks.extend_from_slice(&forced);
                *high_water = (*high_water).max(m.toks.len() + vtoks.len());
                let tv = std::time::Instant::now();
                let (p0, matched, corr) = verify_guided_forced(m, snap, smp, &vtoks, Some(&df.target_layers))?;
                let r_v = tv.elapsed().as_secs_f64();
                t_verify += r_v;
                let accepted = matched + 1;
                m.rollback_verify(snap, p0, accepted);
                {
                    let d = d_arc.lock().unwrap();
                    df.commit_ctx_dev(&d, snap.taps_addr(), accepted)?;
                }
                if let Some(ng) = ngram.as_mut() {
                    let mut acc = Vec::with_capacity(accepted);
                    acc.push(next);
                    acc.extend_from_slice(&forced[..matched]);
                    ng.accept(&acc);
                }
                rounds += 1;
                tot_draft += forced.len();
                tot_acc += matched;
                for &dt in &forced[..matched] {
                    if eos.contains(&dt) { eof = true; break; }
                    out.push(dt);
                    crate::term::decoded(1);
                    let was = parts.part;
                    if !parts.push(tok, dt, &mut piece) { stopped = true; break; }
                    steer.took(dt, was, parts.part, smp, tok);
                    i += 1;
                }
                if eof || stopped || i >= n { break; }
                next = corr;
                continue;
            }
        }
        if k_eff == 0 || !can_spec || fallback || probe.active() || steer_plain || smp.limit.is_some() {
            let start = std::time::Instant::now();
            logits = single(m, df, next)?;
            if let Some((file, _)) = trace_file.as_mut() {
                let row = serde_json::json!({"event": "plain", "ctx": m.toks.len().saturating_sub(1),
                    "ms": start.elapsed().as_secs_f64() * 1e3});
                if writeln!(file, "{row}").is_err() { trace_file = None; }
            }
            if let Some(ng) = ngram.as_mut() { ng.accept_plain(next); }
            if probe.active() && let Some(faster) = probe.record(start.elapsed().as_secs_f64()) {
                fallback = faster;
                if prof { crate::say!("dflash2: probe at {} tokens, plain {:.2} vs speculative {:.2} tok/s, fallback={fallback}",
                    m.toks.len(), probe.rate(), probe.reference); }
            }
            plain_steps += 1;
            next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => pick_step(smp, &logits, m.toks.len()),
            };
            continue;
        }

        let t0 = std::time::Instant::now();
        let suffix = match ngram.as_mut() {
            Some(ng) if ngram_cap > 0 && room >= 1 && n - i >= 1 => {
                let cap = ngram_cap.min(room).min(n - i);
                ng.draft_with_order(next, cap)
            }
            _ => (Vec::new(), 0),
        };
        df.plan_vocab(&m.toks, next);
        let suffix_used = !suffix.0.is_empty();
        let suffix_order = suffix.1;
        let suffix_probe_on = std::env::var_os("STRATA_DFLASH_SUFFIX_PROBE").is_some();
        // Probe the draft model's own top tokens at the first few suffix positions: strong agreement
        // means the generation is repeating a span the target is likely to copy too.
        let mut probe_info: Option<(u32, Vec<u32>, Vec<f32>, usize, f32)> = None;
        let want_probe = suffix_used
            && (suffix_probe_on || depth_ctrl.as_ref().is_some_and(|c| c.needs_suffix_probe(suffix_order)));
        if want_probe {
            let probe_k = suffix.0.len().min(3).max(1);
            let d = d_arc.lock().unwrap();
            let (ptoks, _) = df.draft_block(&d, next, probe_k, |t, dst| m.embed_tok(t, dst), m.out_w(), smp)?;
            drop(d);
            let mut probs = Vec::with_capacity(probe_k);
            let mut prefix_eq = 0usize;
            let mut still_eq = true;
            for i in 0..probe_k {
                let mut pprob = 0.0f32;
                if let Some(slot) = df.last_slots.get(i) {
                    let mx = slot.cands.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = slot.cands.iter().map(|c| (c.1 - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for (c, e) in slot.cands.iter().zip(exps.iter()) {
                        if c.0 == suffix.0[i] { pprob += e / sum.max(1e-12); }
                    }
                }
                probs.push(pprob);
                if still_eq && ptoks.get(i) == Some(&suffix.0[i]) { prefix_eq += 1; } else { still_eq = false; }
            }
            let mean_prob = probs.iter().sum::<f32>() / probe_k as f32;
            probe_info = Some((suffix.0[0], ptoks, probs, prefix_eq, mean_prob));
        }
        let copied = if suffix_used {
            None
        } else {
            copy_threshold.filter(|_| room >= 3 && n - i >= 3)
                .and_then(|min| copy_draft(&m.toks, next, min))
        };
        // Splash prompt lookup (`LookupProposals.hpp`): check the compressed reversed-suffix trie
        // for the latest longest match (3..=64 tokens). When `kSure = 0.9` covers at least `k_eff`
        // tokens, skip running DFlash2 completely and verify the deep lookup chain directly.
        let mut lookup_used = false;
        let mut lookup_skipped = false;
        let mut lookup_len = 0usize;
        let mut lookup_agrs: Vec<super::lookup::LookupAgreement> = Vec::new();
        let lookup_cand: Option<(Vec<u32>, usize)> = if !suffix_used && copied.is_none() && room >= 1 && n - i >= 1 {
            if let Some((idx, _)) = lookup.as_mut() {
                idx.sync_to(&m.toks);
                let lcap = lookup_max.min(room).min(n - i);
                let (mut prop, lmatch) = idx.draft_after(next, lcap);
                if let Some(eos_pos) = prop.iter().position(|t| eos.contains(t)) {
                    prop.truncate(eos_pos);
                }
                if lmatch.length >= lookup_min_match && !prop.is_empty() {
                    Some((prop, lmatch.length))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let lookup_skip_len = match (&lookup_cand, &lookup) {
            (Some((prop, mlen)), Some((_, acc))) => {
                let chances = acc.chances(!pure_greedy, *mlen, prop.len());
                if !super::lookup::LookupAcceptance::needs_draft(&chances, k_eff + 1) {
                    let mut best_k = 0usize;
                    for (idx, &c) in chances.iter().enumerate() {
                        if c >= super::lookup::LookupAcceptance::K_SURE { best_k = idx + 1; } else { break; }
                    }
                    best_k
                } else {
                    0
                }
            }
            _ => 0,
        };
        let (mut draft, _qdists) = if suffix_used {
            (suffix.0, None)
        } else if let Some(ids) = copied {
            (ids.to_vec(), None)
        } else if lookup_skip_len > 0 {
            let (prop, mlen) = lookup_cand.as_ref().unwrap();
            lookup_used = true;
            lookup_skipped = true;
            lookup_len = *mlen;
            lookup_agrs = vec![super::lookup::LookupAgreement::Unknown; lookup_skip_len];
            (prop[..lookup_skip_len].to_vec(), None)
        } else {
            if std::env::var_os("STRATA_DFLASH_SHORT_SORT").is_some() { head_short.sort_unstable(); }
            df.set_head_shortlist(&head_short);
            let draft_k = depth_ctrl.as_ref().map_or(k_eff, |c| c.request_draft_k(k_eff));
            let coupled_arg = coupled_key.map(|ck| (ck, m.toks.len() as u32));
            let d = d_arc.lock().unwrap();
            df.draft_block_coupled(&d, next, draft_k, |t, dst| m.embed_tok(t, dst), m.out_w(), smp, coupled_arg)?
        };
        let r_draft = t0.elapsed().as_secs_f64();
        t_draft += r_draft;
        // When DFlash2 ran beside a lookup match (opt-in `STRATA_DFLASH_LOOKUP_SWAP=1`), classify
        // token agreement against `df.last_slots` and switch to the lookup chain if it beats DFlash2.
        if lookup_swap && !lookup_used && let (Some((prop, mlen)), Some((_, acc))) = (&lookup_cand, &lookup) {
            let draft_ms = (r_draft * 1e3) as f32;
            let v_base = depth_ctrl.as_ref().map_or(28.0f32, |c| c.verify_cost_ms(2, m.toks.len()));
            let v_step = lookup_step_ms;
            let agrs: Vec<_> = prop.iter().enumerate().map(|(d, &t)| {
                if let Some(slot) = df.last_slots.get(d) {
                    super::lookup::agreement_for_slot(t, slot.chosen, &slot.cands)
                } else {
                    super::lookup::LookupAgreement::Unknown
                }
            }).collect();
            let mut best_k = 0usize;
            let mut best_rate = 0.0f32;
            let mut exp = 1.0f32;
            let mut cum = 1.0f32;
            for (d, &agr) in agrs.iter().enumerate() {
                let r = acc.rate(!pure_greedy, *mlen, d, agr);
                cum *= r;
                exp += cum;
                let k = d + 1;
                let cost = draft_ms + v_base + v_step * (k as f32 - 1.0);
                let rate = exp / cost.max(0.5);
                if rate > best_rate {
                    best_rate = rate;
                    best_k = k;
                }
            }
            // Compare against DFlash2's own estimated chain acceptance instead of a fixed constant.
            if best_k > draft.len() && agrs.first() == Some(&super::lookup::LookupAgreement::Top) {
                let mut df_exp = 1.0f32;
                let mut df_cum = 1.0f32;
                for (idx, slot) in df.last_slots.iter().enumerate().take(draft.len()) {
                    let p = if slot.cands.is_empty() {
                        0.65
                    } else {
                        let mx = slot.cands.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
                        let mut num = 0.0f32;
                        let mut den = 0.0f32;
                        for &(id, sc, _) in &slot.cands {
                            let e = (sc - mx).exp();
                            den += e;
                            if id == draft[idx] { num += e; }
                        }
                        if den > 0.0 { num / den } else { 0.65 }
                    };
                    df_cum *= p;
                    df_exp += df_cum;
                }
                let df_rate = df_exp / (draft_ms + v_base + v_step * (draft.len() as f32 - 1.0).max(0.0)).max(0.5);
                if best_rate > df_rate * 1.05 {
                    draft = prop[..best_k].to_vec();
                    lookup_used = true;
                    lookup_len = *mlen;
                    lookup_agrs = agrs[..best_k].to_vec();
                }
            }
        }

        // Dinkelbach renewal-reward depth control: keep the draft block width (env
        // STRATA_DFLASH_BLOCK) as the maximum, then price the candidate chain from its
        // per-slot proposal probabilities against the fitted verify cost curve and truncate
        // to the width maximizing E[committed] - R * E[round time].
        let mut chain_probs = Vec::new();
        let mut ctrl_info: Option<(usize, usize)> = None;
        if let Some(ctrl) = depth_ctrl.as_ref() {
            if suffix_used && !draft.is_empty() {
                let req = draft.len();
                let draft_ms = (r_draft * 1e3) as f32;
                let k = if let Some((_s0, ref tops, ref _probs, prefix_eq, mean_prob)) = probe_info {
                    let probe_k = tops.len();
                    let q_raw = if prefix_eq >= probe_k {
                        0.99
                    } else if prefix_eq >= 2 && mean_prob > 0.65 {
                        0.95
                    } else if mean_prob < 0.10 {
                        0.35
                    } else {
                        (0.45 + 0.40 * mean_prob).clamp(0.40, 0.85)
                    };
                    let q = if ctrl.suffix_cautious() { q_raw.min(0.80) } else { q_raw };
                    ctrl.choose_suffix_depth_q(q, req, draft_ms, m.toks.len(), 0.1)
                } else {
                    ctrl.choose_suffix_depth(suffix_order, req, draft_ms, m.toks.len(), 0.1)
                }.clamp(1, req);
                if k < req {
                    draft.truncate(k);
                }
                ctrl_info = Some((req, k));
            } else if !suffix_used && !lookup_used && copied.is_none() && !draft.is_empty() && !df.last_slots.is_empty() {
                let req = draft.len();
                let mut probs = Vec::with_capacity(req);
                for (i, slot) in df.last_slots.iter().enumerate().take(req) {
                    let cands = &slot.cands;
                    if cands.is_empty() { probs.push(0.5f32); continue; }
                    let mx = cands.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = cands.iter().map(|c| (c.1 - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    let chosen = draft[i];
                    let mut p = 0.0f32;
                    for (c, e) in cands.iter().zip(exps.iter()) {
                        if c.0 == chosen { p += e / sum.max(1e-12); }
                    }
                    probs.push(if p > 0.0 { p } else { 1.0 / (cands.len() + 1) as f32 });
                }
                let draft_ms = (r_draft * 1e3) as f32;
                let k = ctrl.choose_depth_mode(!pure_greedy, &probs, draft_ms, m.toks.len(), 0.1).clamp(1, req);
                if k < req {
                    draft.truncate(k);
                    df.last_slots.truncate(k);
                }
                probs.truncate(k);
                chain_probs = probs;
                ctrl_info = Some((req, k));
            }
        }

        // If tool_choice="none" banned a token that the drafter proposed, or if the drafter jumped into
        // tool-call arguments ([ARGS]) before grammar masking is attached, drop into exact single-token step.
        if steer.ban.is_some_and(|ban| draft.contains(&ban))
            || (steer.json_obj_g.is_some() && steer.ids[2].is_some_and(|a| draft.contains(&a)))
        {
            logits = single(m, df, next)?;
            if let Some(ng) = ngram.as_mut() { ng.accept(&[next]); }
            plain_steps += 1;
            next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => pick_step(smp, &logits, m.toks.len()),
            };
            continue;
        }

        let k_eff = draft.len();
        let mut vtoks = Vec::with_capacity(k_eff + 1);
        vtoks.push(next);
        vtoks.extend_from_slice(&draft);
        let tree_width = std::env::var("STRATA_DFLASH_TREE").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).clamp(0, 3);
        let tree_on = tree_width >= 2 && pure_greedy
            && !suffix_used && !lookup_used && copied.is_none() && smp.temp <= 0.0
            && !draft.is_empty() && df.last_slots.len() >= 1
            && df.last_slots[0].cands.iter().filter(|c| c.0 != draft[0]).count() >= 1;
        let t1 = std::time::Instant::now();
        *high_water = (*high_water).max(m.toks.len() + vtoks.len());
        let use_argmax = pure_greedy && matches!(vtoks.len(), 2 | 3 | 4);
        let (p0, fused_argmax) = if use_argmax {
            m.verify_block_argmax(&vtoks, snap, &df.target_layers)?
        } else {
            (m.verify_block(&vtoks, snap, &df.target_layers)?, false)
        };
        let r_submit = t1.elapsed().as_secs_f64();
        v_submit += r_submit;
        let mut trace_top1: Option<Vec<u32>> = None;
        let mut verify_rows_eff = vtoks.len();
        let mut tree_used = false;
        let mut committed_root = 0;
        let (n_match, corr) = if pure_greedy {
            let top1 = m.read_verify_greedy(snap, vtoks.len(), fused_argmax, steer.ban)?;
            let pick_row = |j: usize| top1[j].0;
            if trace_file.is_some() {
                trace_top1 = Some((0..vtoks.len()).map(pick_row).collect());
            }
            let mut matched = 0usize;
            let mut c = pick_row(0);
            for j in 0..k_eff {
                let want = pick_row(j);
                if want == draft[j] {
                    matched += 1;
                    c = pick_row(j + 1);
                } else {
                    c = want;
                    break;
                }
            }
            // Greedy verification selects exactly one root edge. Reuse its
            // anchor state and taps, evaluating only a reachable alternate.
            if tree_on && matched == 0 && k_eff > 1 {
                let mut alts: Vec<_> = df.last_slots[0].cands.iter()
                    .filter(|x| x.0 != draft[0]).collect();
                alts.sort_by(|a, b| b.1.total_cmp(&a.1));
                if alts.iter().take(tree_width - 1).any(|x| x.0 == c) {
                    tree_used = true;
                    draft[0] = c;
                    m.rollback_verify(snap, p0, 1);
                    df.commit_ctx_dev(&d_arc.lock().unwrap(), snap.taps_addr(), 1)?;
                    committed_root = 1;
                    let (_, fused) = m.verify_block_argmax(&draft, snap, &df.target_layers)?;
                    let branch = m.read_verify_greedy(snap, k_eff, fused, steer.ban)?;
                    verify_rows_eff += k_eff;
                    matched = 1;
                    while matched < k_eff && draft[matched] == branch[matched - 1].0 {
                        matched += 1;
                    }
                    c = branch[matched - 1].0;
                    if let Some(trace) = &mut trace_top1 {
                        trace.truncate(1);
                        trace.extend(branch.iter().map(|x| x.0));
                    }
                }
            }
            if std::env::var_os("STRATA_DFLASH_RANKS").is_some() {
                eprintln!("df_target matched={matched} correction={c}");
            }
            (matched, c)
        } else {
            let nv = m.cfg.n_vocab;
            let sample_prof = std::env::var_os("STRATA_DFLASH_SAMPLE_PROF").is_some();
            let sample_dump = std::env::var_os("STRATA_DFLASH_SAMPLE_DUMP").is_some();
            let full_read = sample_prof || sample_dump;
            const TOPK: usize = 32;
            const FILTER_CAP: usize = 128;
            let no_topk = std::env::var_os("STRATA_DFLASH_NO_TOPK").is_some();
            let t_read0 = std::time::Instant::now();
            let can_filter = !full_read && !no_topk && smp.temp > 0.0 && smp.top_k == 0 && smp.top_p >= 1.0 && smp.min_p > 0.0
                && smp.repeat == 1.0 && smp.presence == 0.0 && smp.frequency == 0.0 && smp.dry_mult == 0.0
                && smp.limit.is_none();
            let mut filtered = None;
            if can_filter {
                if let Some(mut rows) = m.read_verify_minp_auto(snap, vtoks.len(), smp.min_p, FILTER_CAP)? {
                    if let Some(ban) = steer.ban {
                        for r in &mut rows { r.retain(|&(id, _)| id != ban); }
                    }
                    if rows.len() == vtoks.len() && rows.iter().all(|r| !r.is_empty()) {
                        filtered = Some(rows);
                    }
                }
            }
            let topk = if filtered.is_none() && !full_read && !no_topk && steer.ban.is_none() && smp.can_use_topk(TOPK) {
                match m.read_verify_logits_topk(snap, vtoks.len(), TOPK)? {
                    Some(t) if t.len() == vtoks.len() * TOPK
                        && (0..vtoks.len()).all(|r| smp.topk_ready(&t[r * TOPK..(r + 1) * TOPK])) => Some(t),
                    _ => None,
                }
            } else { None };
            let mut full = if filtered.is_none() && topk.is_none() { Some(m.read_verify_logits(snap, vtoks.len())?) } else { None };
            if let (Some(ban), Some(f)) = (steer.ban, full.as_mut()) {
                for r in 0..vtoks.len() { f[r * nv + ban as usize] = f32::NEG_INFINITY; }
            }
            if std::env::var_os("STRATA_DFLASH_TOPK_DEBUG").is_some() && rounds < 8 && (filtered.is_some() || topk.is_some()) {
                eprintln!("topk debug round={rounds} filtered={} topk={} filtered_len={:?}", filtered.is_some(), topk.is_some(),
                    filtered.as_ref().map(|r| r.iter().map(Vec::len).collect::<Vec<_>>()));
                let full_dbg = m.read_verify_logits(snap, vtoks.len())?;
                for r in 0..vtoks.len() {
                    let a = if let Some(rows) = filtered.as_deref() {
                        smp.cands_from_filtered(&rows[r])
                    } else {
                        smp.cands_from_topk(&topk.as_ref().unwrap()[r * TOPK..(r + 1) * TOPK])
                    };
                    let b = smp.cands(&full_dbg[r * nv..(r + 1) * nv]);
                    if a.as_deref() != Some(&b[..]) {
                        eprintln!("topk MISMATCH r={r} a={:?} b={:?}", a, b);
                    }
                }
            }
            let t_read = t_read0.elapsed();
            v_read += t_read.as_secs_f64();
            let t_samp0 = std::time::Instant::now();
            let mut matched = 0usize;
            let mut c = 0u32;
            if let Some(rows) = filtered.as_deref() {
                let mut ids: Vec<u32> = rows.iter().flat_map(|row| row.iter().map(|&(id, _)| id)).collect();
                ids.sort_unstable();
                for id in ids { short_add(&mut head_short, &mut head_seen, id, HEAD_SHORT_PIN); }
                for j in 0..k_eff {
                    let row = &rows[j];
                    let d_tok = draft[j];
                    let res = if let Some(ck) = coupled_key {
                        let pick = super::coupled::pick_candidates_ban(ck, (p0 + j) as u32, smp.temp, row, steer.ban)
                            .unwrap_or(d_tok);
                        if pick == d_tok { None } else { Some(pick as usize) }
                    } else if let Some(q_row) = _qdists.as_ref().and_then(|q| q.get(j)) {
                        smp.accept_filtered_dist(row, d_tok as usize, q_row)?
                    } else if suffix_used || lookup_used {
                        smp.accept_filtered(row, d_tok as usize)?
                    } else {
                        let pick = smp.pick_filtered(row)? as u32;
                        if pick == d_tok { None } else { Some(pick as usize) }
                    };
                    match res {
                        None => { matched += 1; }
                        Some(alt) => { c = alt as u32; break; }
                    }
                }
                if matched == k_eff {
                    let tb = std::time::Instant::now();
                    c = if let Some(ck) = coupled_key {
                        super::coupled::pick_candidates_ban(ck, (p0 + k_eff) as u32, smp.temp, &rows[k_eff], steer.ban)
                            .unwrap_or_else(|| smp.pick_filtered(&rows[k_eff]).unwrap_or(0) as u32)
                    } else {
                        smp.pick_filtered(&rows[k_eff])? as u32
                    };
                    v_bonus += tb.elapsed().as_secs_f64();
                }
            } else if let Some(topk) = topk.as_deref() {
                let mut ids: Vec<u32> = topk.iter().map(|&(id, _)| id).collect();
                ids.sort_unstable();
                for id in ids { short_add(&mut head_short, &mut head_seen, id, HEAD_SHORT_PIN); }
                for j in 0..k_eff {
                    let row = &topk[j * TOPK..(j + 1) * TOPK];
                    let d_tok = draft[j];
                    let res = if let Some(q_row) = _qdists.as_ref().and_then(|q| q.get(j)) {
                        match smp.accept_topk_dist(row, d_tok as usize, q_row)? {
                            Some(r) => r,
                            None => anyhow::bail!("nemochonk: exact top-k acceptance fell back"),
                        }
                    } else if suffix_used || lookup_used {
                        match smp.accept_topk(row, d_tok as usize)? {
                            Some(r) => r,
                            None => anyhow::bail!("nemochonk: exact suffix top-k acceptance fell back"),
                        }
                    } else {
                        let pick = smp.pick_topk(row)?.context("nemochonk: exact top-k pick fell back")? as u32;
                        if pick == d_tok { None } else { Some(pick as usize) }
                    };
                    match res {
                        None => { matched += 1; }
                        Some(alt) => { c = alt as u32; break; }
                    }
                }
                if matched == k_eff {
                    let tb = std::time::Instant::now();
                    c = smp.pick_topk(&topk[k_eff * TOPK..(k_eff + 1) * TOPK])?
                        .context("nemochonk: exact top-k bonus fell back")? as u32;
                    v_bonus += tb.elapsed().as_secs_f64();
                }
            } else {
                let full = full.as_deref().context("nemochonk: missing verify logits")?;
                if smp.min_p > 0.0 && smp.min_p < 1.0 {
                    let cut_off = smp.min_p.ln();
                    for row in full.chunks_exact(nv) {
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let cut = mx + cut_off;
                        let mut ids = Vec::new();
                        for (id, &v) in row.iter().enumerate() {
                            if v >= cut { ids.push(id as u32); if ids.len() >= 256 { break; } }
                        }
                        ids.sort_unstable();
                        for id in ids { short_add(&mut head_short, &mut head_seen, id, HEAD_SHORT_PIN); }
                    }
                }
                for j in 0..k_eff {
                    let row = &full[j * nv..(j + 1) * nv];
                    let d_tok = draft[j];
                    let t_accept0 = std::time::Instant::now();
                    if sample_prof || sample_dump {
                        let p = smp.dist(row)?;
                        if sample_dump {
                            let pstr: String = p.iter().map(|x| format!("{}:{:.9e}", x.0, x.1)).collect::<Vec<_>>().join(",");
                            let qstr: String = _qdists.as_ref().and_then(|q| q.get(j))
                                .map(|q| q.iter().map(|x| format!("{}:{:.9e}", x.0, x.1)).collect::<Vec<_>>().join(","))
                                .unwrap_or_default();
                            crate::say!("dflash dump round={rounds} j={j} anchor={next} draft={d_tok} p={pstr} q={qstr}");
                        }
                        if sample_prof {
                            if let Some(q_row) = _qdists.as_ref().and_then(|q| q.get(j)) {
                                let mut exp_accept = 0.0f32;
                                for &(id, pv) in &p {
                                    let qv = q_row.iter().find(|x| x.0 == id).map_or(0.0, |x| x.1);
                                    exp_accept += pv.min(qv);
                                }
                                let p_tok = p.iter().find(|x| x.0 == d_tok as usize).map_or(0.0, |x| x.1);
                                let q_tok = q_row.iter().find(|x| x.0 == d_tok as usize).map_or(0.0, |x| x.1);
                                crate::say!("dflash sample j={j}: p_support={} q_support={} p_tok={p_tok:.3} q_tok={q_tok:.3} expected_accept={exp_accept:.3}",
                                    p.len(), q_row.len());
                            }
                        }
                    }
                    let res = if let Some(ck) = coupled_key {
                        let pick = super::coupled::pick_full_ban(ck, (p0 + j) as u32, smp.temp, smp.min_p, row, steer.ban)
                            .unwrap_or(d_tok);
                        if pick == d_tok { None } else { Some(pick as usize) }
                    } else if let Some(q_row) = _qdists.as_ref().and_then(|q| q.get(j)) {
                        smp.accept_dist(row, d_tok as usize, q_row)?
                    } else if suffix_used || lookup_used {
                        smp.accept(row, d_tok as usize)?
                    } else {
                        let pick = smp.pick(row)? as u32;
                        if pick == d_tok { None } else { Some(pick as usize) }
                    };
                    if sample_prof {
                        crate::say!("dflash sample j={j}: readback={:.2}ms accept={:.2}ms", t_read.as_secs_f64()*1e3, t_accept0.elapsed().as_secs_f64()*1e3);
                    }
                    match res {
                        None => { matched += 1; }
                        Some(alt) => { c = alt as u32; break; }
                    }
                }
                if matched == k_eff {
                    let tb = std::time::Instant::now();
                    c = if let Some(ck) = coupled_key {
                        super::coupled::pick_full_ban(ck, (p0 + k_eff) as u32, smp.temp, smp.min_p, &full[k_eff * nv..(k_eff + 1) * nv], steer.ban)
                            .unwrap_or_else(|| smp.pick(&full[k_eff * nv..(k_eff + 1) * nv]).unwrap_or(0) as u32)
                    } else {
                        smp.pick(&full[k_eff * nv..(k_eff + 1) * nv])? as u32
                    };
                    v_bonus += tb.elapsed().as_secs_f64();
                }
            }
            v_sample += t_samp0.elapsed().as_secs_f64();
            (matched, c)
        };
        let r_verify = t1.elapsed().as_secs_f64();
        t_verify += r_verify;

        if use_head_short {
            short_add(&mut head_short, &mut head_seen, next, HEAD_SHORT_PIN);
            short_add(&mut head_short, &mut head_seen, corr, HEAD_SHORT_PIN);
            for &dt in &draft { short_add(&mut head_short, &mut head_seen, dt, HEAD_SHORT_PIN); }
        }
        let accepted = n_match + 1;
        let t2 = std::time::Instant::now();
        m.rollback_verify(snap, p0 + committed_root, accepted - committed_root);
        let r_rollback = t2.elapsed().as_secs_f64();
        t_rb += r_rollback;

        let t3 = std::time::Instant::now();
        {
            let d = d_arc.lock().unwrap();
            df.commit_ctx_dev(&d, snap.taps_addr(), accepted - committed_root)?;
        }
        let r_commit = t3.elapsed().as_secs_f64();
        t_commit += r_commit;

        {
            let mut accepted_tokens = Vec::with_capacity(n_match + 1);
            accepted_tokens.push(next);
            accepted_tokens.extend_from_slice(&draft[..n_match]);
            if let Some(ng) = ngram.as_mut() { ng.accept(&accepted_tokens); }
        }
        let round_s = t0.elapsed().as_secs_f64();
        t_rounds += round_s;
        let round_ms = round_s * 1e3;
        let observed_drafts = draft.len();
        if lookup_used {
            lookup_rounds += 1;
            if lookup_skipped { lookup_skips += 1; }
            lookup_proposed += k_eff;
            lookup_hits += n_match;
            if let Some((_, acc)) = lookup.as_mut() {
                acc.observe(!pure_greedy, lookup_len, &lookup_agrs, n_match);
            }
        }
        if let Some(ctrl) = depth_ctrl.as_mut() {
            if suffix_used {
                let suffix_req = ctrl_info.map(|x| x.0).unwrap_or(observed_drafts);
                ctrl.observe_suffix(suffix_order, n_match, observed_drafts, suffix_req);
            } else if !tree_used && !lookup_used && !chain_probs.is_empty() {
                ctrl.observe_chain_mode(!pure_greedy, &chain_probs, n_match);
            }
            let (drafted_for_ctrl, requested_for_ctrl) = if suffix_used || lookup_used || copied.is_some() {
                (0, 0)
            } else {
                // Track the verified width separately from the wider requested block.
                (observed_drafts, ctrl_info.map(|x| x.0).unwrap_or(observed_drafts))
            };
            ctrl.observe(verify_rows_eff, n_match, p0 as f32, (r_verify * 1e3) as f32,
                round_ms as f32,
                drafted_for_ctrl, requested_for_ctrl);
        }
        rounds += 1;
        tot_draft += k_eff;
        tot_acc += n_match;
        if copied.is_some() {
            copies += 1;
            hits += n_match;
        }
        if suffix_used {
            suffix_rounds += 1;
            suffix_proposed += k_eff;
            suffix_hits += n_match;
        }
        if let Some((file, _)) = trace_file.as_mut() {
            let slots: Vec<serde_json::Value> = if suffix_used || copied.is_some() {
                Vec::new()
            } else {
                df.last_slots.iter().map(|s| serde_json::json!({
                    "cands": s.cands.iter().map(|&(id, sc, raw)| serde_json::json!([id, sc, raw])).collect::<Vec<_>>(),
                    "chosen": s.chosen,
                })).collect()
            };
            let row = serde_json::json!({
                "event": "round",
                "round": rounds,
                "p0": p0,
                "mode": if pure_greedy { "greedy" } else { "sampled" },
                "source": if suffix_used { "suffix" } else if lookup_used { if lookup_skipped { "lookup_skip" } else { "lookup" } } else if copied.is_some() { "copy" } else { "dflash" },
                "anchor": next,
                "order": suffix_order,
                "draft": draft,
                "slots": slots,
                "rows": verify_rows_eff,
                "matched": n_match,
                "accepted": accepted,
                "corr": corr,
                "target_top1": trace_top1,
                "use_argmax": use_argmax,
                "fused_argmax": fused_argmax,
                "draft_ms": r_draft * 1e3,
                "submit_ms": r_submit * 1e3,
                "verify_ms": r_verify * 1e3,
                "rollback_ms": r_rollback * 1e3,
                "commit_ms": r_commit * 1e3,
                "round_ms": round_ms,
                "selection_ms": (t1.duration_since(t0).as_secs_f64() - r_draft) * 1e3,
                "ctrl_req": ctrl_info.map(|x| x.0),
                "ctrl_k": ctrl_info.map(|x| x.1),
                "tree": tree_used,
                "probe": probe_info.as_ref().map(|(s0, tops, probs, prefix_eq, mean_prob)| serde_json::json!({
                    "suffix0": s0, "tops": tops, "probs": probs, "prefix_eq": prefix_eq, "mean_prob": mean_prob})),
            });
            if writeln!(file, "{row}").is_err() { trace_file = None; }
            else { let _ = file.flush(); }
        }
        if std::env::var_os("STRATA_DFLASH_TRACE").is_some() && rounds <= 8 {
            crate::say!("  round {rounds}: anchor={next:?} draft={draft:?} matched={n_match}/{k_eff} corr={corr:?}");
        }

        for &dt in &draft[..n_match] {
            if eos.contains(&dt) { eof = true; break; }
            out.push(dt);
            crate::term::decoded(1);
            let was = parts.part;
            if !parts.push(tok, dt, &mut piece) { stopped = true; break; }
            steer.took(dt, was, parts.part, smp, tok);
            i += 1;
        }
        if eof || stopped { break; }
        next = corr;
    }
    let wall = decode_start.elapsed().as_secs_f64();
    if prof && rounds > 0 {
        let blk = if copies > 0 { 4 } else { blk };
        if copy_threshold.is_some() {
            crate::say!("dflash2: {copies} copy rounds, accepted {hits}/{} copy drafts", copies * 3);
        }
        if suffix_rounds > 0 {
            crate::say!("dflash2: {suffix_rounds} suffix rounds, accepted {suffix_hits}/{suffix_proposed} suffix drafts");
        }
        if lookup_rounds > 0 {
            crate::say!("dflash2: {lookup_rounds} lookup rounds ({lookup_skips} draft-skip), accepted {lookup_hits}/{lookup_proposed} lookup drafts");
        }
        let tot_ms = t_rounds * 1e3;
        crate::say!(
            "dflash2: {} rounds, avg_acc={:.2} tok/rd (accepted {tot_acc}/{tot_draft} drafts, {:.1}%), blk={blk}, draft={:.1}ms ({:.2}ms/rd), verify={:.1}ms ({:.2}ms/rd), rollback={:.1}ms, commit={:.1}ms, total={:.1}ms ({:.2} tok/s)",
            rounds,
            (tot_acc + rounds) as f64 / rounds as f64,
            100.0 * tot_acc as f64 / tot_draft.max(1) as f64,
            t_draft * 1e3, t_draft * 1e3 / rounds as f64,
            t_verify * 1e3, t_verify * 1e3 / rounds as f64,
            t_rb * 1e3, t_commit * 1e3, tot_ms,
            (tot_acc + rounds) as f64 / (tot_ms * 1e-3).max(1e-9),
        );
        if std::env::var_os("STRATA_DFLASH_VERIFY_PROF").is_some() {
            crate::say!("dflash2 host prof: submit={:.1}ms read={:.1}ms sample={:.1}ms bonus={:.1}ms (rounds={rounds})",
                v_submit * 1e3, v_read * 1e3, v_sample * 1e3, v_bonus * 1e3);
        }
    }
    if prof {
        crate::say!("dflash2: {plain_steps} plain steps, decode wall {:.2} tok/s (excluding initial token)",
            out.len().saturating_sub(1) as f64 / wall.max(1e-9));
    }
    ensure!(df.pos == m.toks.len(), "draft and target positions diverged after decode");
    let _ = stop_by_piece;
    Ok((out, eof, (tot_draft, tot_acc)))
}

/// Supported prompt limit used by `generate`, `chat` and `serve`: the configured context
/// capped at the accounted host K/V row limit (`memory::host_kv_rows`, 262,144 rows). The
/// trained context (`cfg.n_ctx == 1,048,576` when `--ctx` is omitted) is not reachable by the
/// host K/V cache, so callers must validate against this bound to avoid an attention panic.
pub(crate) fn supported_context(cfg: &super::NemoConfig) -> usize { super::memory::host_kv_rows(cfg) }

/// `rustingstrata generate`: raw prompt (no template, BOS in front), sampled with `smp`, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize, mut smp: Sampler, draft: Option<&Gguf>, mtp: Option<&Gguf>, ngram_cfg: NgramConfig) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let ngram_nt = spec_snap_width(&ngram_cfg);
    let use_ngram = ngram_nt > 0;
    let mut m = NemoModel::new_with_draft_mtp_spec(g, draft.is_some(), draft.is_none() && !use_ngram && mtp.is_some(), ngram_nt)?;
    if draft.is_none() && !use_ngram && let Some(mg) = mtp { m.attach_mtp(mg)?; }
    let mut ngram = make_ngram(ngram_cfg, &tok, m.cfg.n_vocab)?;
    let max_ctx = supported_context(&m.cfg);
    let ids = tok.encode_special(prompt, true)?;
    ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let out = if let Some(dg) = draft {
        let kv_cap = max_ctx;
        let mut df = super::dflash::NemoDFlash::load(dg, &m.cfg, kv_cap)?;
        // Teacher-forced draft diagnostic. Only the reference suffix is scored.
        // Drafting overwrites temporary KV rows, so inject each real row before
        // advancing. No reference successor is supplied to the proposal code.
        if let Ok(start) = std::env::var("STRATA_DFLASH_REPLAY_START") {
            let start: usize = start.parse()?;
            let width = std::env::var("STRATA_DFLASH_REPLAY_WIDTH").ok()
                .map(|w| w.parse::<usize>()).transpose()?.unwrap_or(4);
            ensure!((2..=df.block_size).contains(&width) && smp.temp <= 0.0 && start > 0
                && start <= ids.len().saturating_sub(width) && ids.len() <= kv_cap, "invalid greedy draft replay bounds");
            let (_, taps) = m.prefill_with_taps_all(&ids, &df.target_layers)?;
            let stride = m.cfg.n_embd * df.target_layers.len();
            let device = crate::deepseek::mat::dev::get().context("missing device")?;
            let d = device.lock().unwrap();
            let buf = d.small_f32(&taps).context("draft replay tap upload")?;
            for rms in [0.0f32, 1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5] {
                df.configure_mask(g, rms)?;
                df.reset();
                let mut hits = vec![0usize; width - 1];
                let mut histogram = vec![0usize; width];
                let mut prefix = 0;
                let mut rounds = 0;
                for pos in start..=ids.len() - width {
                    let off = df.pos;
                    df.commit_ctx_dev(&d, buf.addr() + (4 * stride * off) as u64, pos - off)?;
                    let (draft, _) = df.draft_block(&d, ids[pos], width - 1, |t, dst| m.embed_tok(t, dst), m.out_w(), &mut smp)?;
                    let want = &ids[pos + 1..pos + width];
                    for j in 0..want.len() { hits[j] += usize::from(draft[j] == want[j]); }
                    let n = draft.iter().zip(want).take_while(|(a,b)| a == b).count();
                    histogram[n] += 1;
                    prefix += n;
                    rounds += 1;
                }
                eprintln!("draft_replay mask_rms={rms} width={width} rounds={rounds} prefix_hist={histogram:?} hits={hits:?} mean={:.3}",
                    1.0 + prefix as f64 / rounds as f64);
            }
            return Ok(());
        }
        df.configure_mask_env(g)?;
        // Teacher-forced verifier benchmark only. No draft, sampling or generated output.
        // Rotate widths over the same passage. Advancing one real token keeps prefix
        // state comparable even when a wider branch would have been rejected.
        if std::env::var_os("STRATA_NEMO_VERIFY_REPLAY").is_some() {
            let widths: Vec<usize> = std::env::var("STRATA_NEMO_VERIFY_REPLAY_WIDTHS").ok()
                .and_then(|s| {
                    let v: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&w| (2..=16).contains(&w)).collect();
                    (!v.is_empty()).then_some(v)
                })
                .unwrap_or_else(|| vec![2, 4, 8, 16]);
            let ab_modes: Option<Vec<String>> = std::env::var("STRATA_NEMO_VERIFY_REPLAY_AB").ok()
                .map(|s| s.split(',').map(|x| x.trim().to_ascii_lowercase()).filter(|x| !x.is_empty()).collect::<Vec<_>>())
                .filter(|v| !v.is_empty());
            ensure!(df.block_size >= 16 && ids.len() >= 32 && ids.len() <= kv_cap,
                "verify replay requires block size >=16 and 32..={kv_cap} prompt tokens");
            let snap = m.init_verify_snap(16, df.target_layers.len())?;
            let taps = df.target_layers.clone();
            m.prefill_with_taps(&ids[..4], &taps, |d, addr, nt| df.commit_ctx_dev(d, addr, nt))?;
            let device = crate::deepseek::mat::dev::get().context("missing device")?;
            device.lock().unwrap().parts[0].be.sync()?;
            struct ResetReplay;
            impl Drop for ResetReplay {
                fn drop(&mut self) {
                    crate::deepseek::mat::dev::REPLAY_CONV.set(None);
                    crate::deepseek::mat::dev::REPLAY_FUSE.set(None);
                }
            }
            let _reset = ResetReplay;
            for (iter, pos) in (4..=ids.len() - 16).enumerate() {
                let width = widths[iter % widths.len()];
                let ab_tag = if let Some(modes) = &ab_modes {
                    // off, on, on, off: adjacent pairs cancel any linear drift with context length.
                    let on = matches!(iter % 4, 1 | 2);
                    if modes.iter().any(|m| m == "conv4") {
                        crate::deepseek::mat::dev::REPLAY_CONV.set(Some(on));
                    }
                    if modes.iter().any(|m| m == "combine") {
                        crate::deepseek::mat::dev::REPLAY_FUSE.set(Some(on));
                    }
                    for (flag, name) in [
                        ("STRATA_VK_NO_HEAD_ARGMAX", "head"),
                        ("STRATA_NEMO_NO_VERIFY_SCRATCH", "scratch"),
                        ("STRATA_VK_NO_RELU_FUSE", "relu"),
                        ("STRATA_VK_NO_ADD_FUSE", "add"),
                        ("STRATA_NEMO_NO_CONV_FUSE", "conv"),
                        ("STRATA_NEMO_NO_GDN_FUSE", "gdn"),
                        ("STRATA_VK_NO_Q8_PAIR", "q8pair"),
                    ] {
                        if modes.iter().any(|m| m == "all" || m == name) {
                            // Replay runs single-threaded; gating reads these per dispatch.
                            unsafe {
                                if on { std::env::remove_var(flag); } else { std::env::set_var(flag, "1"); }
                            }
                        }
                    }
                    if modes.iter().any(|m| m == "q6f16") {
                        unsafe {
                            if on { std::env::set_var("STRATA_VK_Q6_F16_ONLY", "1"); }
                            else { std::env::remove_var("STRATA_VK_Q6_F16_ONLY"); }
                        }
                    }
                    if modes.iter().any(|m| m == "sched2") {
                        unsafe {
                            if on { std::env::set_var("STRATA_NEMO_SCHED2", "1"); }
                            else { std::env::remove_var("STRATA_NEMO_SCHED2"); }
                        }
                    }
                    if on { "on" } else { "off" }
                } else { "" };
                let start = std::time::Instant::now();
                let (p0, fused_argmax) = if width == 4 {
                    m.verify_block_argmax(&ids[pos..pos + width], &snap, &taps)?
                } else {
                    (m.verify_block(&ids[pos..pos + width], &snap, &taps)?, false)
                };
                if fused_argmax {
                    let _ = m.read_verify_argmax(&snap, width)?.context("missing argmax")?;
                } else {
                    let _ = m.read_verify_logits_topk(&snap, width, 1)?.context("missing topk")?;
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                m.rollback_verify(&snap, p0, 1);
                device.lock().unwrap().parts[0].be.sync()?;
                if !ab_tag.is_empty() {
                    eprintln!("nemo_verify ab={ab_tag} pos={pos} width={width} ms={ms:.4}");
                } else if pos >= 8 {
                    eprintln!("nemo_verify pos={pos} width={width} ms={ms:.4}");
                }
            }
            return Ok(());
        }
        let blk: usize = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(4).clamp(2, df.block_size);
        let snap = m.init_verify_snap(snap_width_for(blk, ngram_nt), df.target_layers.len())?;
        let taps = df.target_layers.clone();
        let logits = m.prefill_with_taps(&ids, &taps, |d, addr, nt| df.commit_prompt(d, addr, nt, ids.len()))?;
        if let Some(ng) = ngram.as_mut() { ng.begin(&m.toks); }
        let (out, _, _) = spec_decode(&mut m, &mut df, &snap, &mut 0, &tok, &mut smp, &mut Steer::default(), &mut ngram, logits, n.min(max_ctx - ids.len()), |_, s| show(s))?;
        out
    } else {
        let t0 = std::time::Instant::now();
        let logits = m.prefill(&ids);
        let tp = t0.elapsed().as_secs_f64() * 1e3;
        let suffix_snap = if use_ngram { Some(m.init_verify_snap(ngram_nt, 1)?) } else { None };
        let t1 = std::time::Instant::now();
        let (out, sfx_drafts) = if let (Some(ng), Some(sn)) = (ngram.as_mut(), suffix_snap.as_ref()) {
            ng.begin(&m.toks);
            let (out, _, d) = suffix_decode(&mut m, sn, ng, &mut 0, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s))?;
            (out, Some(d))
        } else {
            let (out, _) = decode(&mut m, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s));
            (out, None)
        };
        if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
            eprintln!("gen timing prefill={tp:.1}ms decode={:.1}ms tokens={} mtp={} ngram={}", t1.elapsed().as_secs_f64() * 1e3, out.len(), m.has_mtp(), use_ngram);
        }
        if let Some(d) = sfx_drafts && std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
            eprintln!("suffix drafts: {:?}", d);
        }
        out
    };
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() { eprintln!("mtp drafts: {:?}", m.drafts()); }
    println!();
    Ok(())
}

/// `rustingstrata chat`: the first turn renders the template, later turns add the end of the reply and the next user
/// turn to the cache. Reasoning prints dimmed in brackets; `budget` caps it.
pub fn chat(g: &Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize, mtp: Option<&Gguf>, ngram_cfg: NgramConfig) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let ngram_nt = spec_snap_width(&ngram_cfg);
    let use_ngram = ngram_nt > 0;
    let mut m = NemoModel::new_with_draft_mtp_spec(g, false, !use_ngram && mtp.is_some(), ngram_nt)?;
    if !use_ngram && let Some(mg) = mtp { m.attach_mtp(mg)?; }
    let mut ngram = make_ngram(ngram_cfg, &tok, m.cfg.n_vocab)?;
    let suffix_snap = if use_ngram { Some(m.init_verify_snap(ngram_nt, 1)?) } else { None };
    let max_ctx = supported_context(&m.cfg);
    let mut rng = smp.rng;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache holds everything up to the reply (thinking included),
        // so only the end token and the next user turn go in.
        let text = if m.toks.is_empty() {
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain([Msg::new("user", line)]).collect();
            render(&msgs, &[], effort)?
        } else {
            format!("{EOS_TEXT}[INST]{line}[/INST]")
        };
        let ids = tok.encode(&text)?;
        if m.toks.len() + ids.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let logits = m.prefill(&ids);
        let left = max_ctx - m.toks.len();
        // A fresh sampler a turn (the penalties count this reply only), the random state going on from the last one.
        let (mut turn, mut last) = (Sampler { rng, ..smp.clone() }, Part::Text);
        let mut steer = Steer::new(&tok, budget);
        let piece = |last: &mut Part, p: Part, s: &str| -> bool {
            if p != *last {
                let on = crate::term::out();
                print!("{}", match (*last, p) {
                    (_, Part::Think) => if on { "\x1b[2m[" } else { "[" },
                    (Part::Think, _) => if on { "]\x1b[0m\n" } else { "]\n" },
                    _ => "\n",
                });
                *last = p;
            }
            show(s)
        };
        if let (Some(ng), Some(sn)) = (ngram.as_mut(), suffix_snap.as_ref()) {
            ng.begin(&m.toks);
            suffix_decode(&mut m, sn, ng, &mut 0, &tok, &mut turn, &mut steer, logits, n.min(left), |p, s| piece(&mut last, p, s))?;
        } else {
            decode(&mut m, &tok, &mut turn, &mut steer, logits, n.min(left), |p, s| piece(&mut last, p, s));
        }
        rng = turn.rng;
        if last == Part::Think { print!("{}", if crate::term::out() { "]\x1b[0m" } else { "]" }); }
        println!();
    }
    Ok(())
}

/// The request's sampling fields over the server's sampler `smp`, and its grammar. As the main engine's server: the
/// random state starts from the request's `seed`, else the server's `seed`, else the clock, so requests without one
/// differ; DRY gets the model's breaker tokens (`name` keys their cache).
fn request_sampler(smp: &Sampler, q: &crate::serve::ChatRequest, tok: &Tokenizer, name: &str, seed: Option<u64>) -> Result<Sampler> {
    let mut smp = smp.clone();
    if let Some(t) = q.temperature { smp.temp = t; }
    if let Some(t) = q.think_temperature { smp.think_temp = Some(t); }
    if let Some(t) = q.answer_temperature { smp.answer_temp = Some(t); }
    if let Some(k) = q.top_k { smp.top_k = k; }
    if let Some(p) = q.top_p { smp.top_p = p; }
    if let Some(p) = q.min_p { smp.min_p = p; }
    if let Some(p) = q.presence_penalty { smp.presence = p; }
    if let Some(f) = q.frequency_penalty { smp.frequency = f; }
    if let Some(r) = q.repeat_penalty { smp.repeat = r; }
    if let Some(n) = q.penalty_last_n { smp.last_n = n; }
    if let Some(d) = q.dry_multiplier { smp.dry_mult = d; }
    if let Some(d) = q.dry_base { smp.dry_base = d; }
    if let Some(d) = q.dry_allowed_length { smp.dry_allowed = d; }
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::ops::dry_breakers(tok, name); }
    smp.rng = crate::ops::seed(q.seed.or(seed));
    smp.limit = crate::grammar::Constraint::new(q, tok)?;
    Ok(smp)
}

/// One prefix checkpoint stored in host RAM. Its target attention KV rows `0..toks.len()` live in VRAM
/// (zero-copy rollback while `m.kv_prefix_len() >= toks.len()`); only GDN state (~30 MiB) and optional DFlash2
/// ring state are copied into RAM.
pub(super) struct CacheSlot {
    pub(super) toks: Vec<u32>,
    pub(super) gdn: super::forward::GdnSnap,
    pub(super) df: Option<super::dflash::DFlashSnap>,
    last_logits: Option<Vec<f32>>,
    anchor: bool,
    last_used: u64,
}

impl CacheSlot {
    fn byte_len(&self) -> usize {
        self.toks.len() * 4
            + self.gdn.byte_len()
            + self.df.as_ref().map_or(0, |d| d.byte_len())
            + self.last_logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

/// Multi-slot hybrid prefix cache for NemoChonk `serve`:
/// - exact retry cache (`last_logits` for identical prompts)
/// - anchor checkpoint at the `[SYSTEM_PROMPT] + [AVAILABLE_TOOLS] + [MODEL_SETTINGS]` boundary
/// - rolling turn checkpoints for fast rollback when clients rewrite/trim history or strip thinking
/// - short side-request backup/restore so title/smart-approve requests never wipe a 180k session
pub(super) struct PrefixCache {
    pub(super) slots: Vec<CacheSlot>,
    max_slots: usize,
    max_bytes: usize,
    tick: u64,
    last_logits: Option<(Vec<u32>, Vec<f32>)>,
    side_enabled: bool,
}

impl PrefixCache {
    fn from_env() -> Self {
        let max_slots = std::env::var("STRATA_NEMO_CACHE_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let max_mb: usize = std::env::var("STRATA_NEMO_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let side_enabled = std::env::var("STRATA_NEMO_SIDECACHE").ok().as_deref() != Some("0");
        Self { slots: Vec::new(), max_slots, max_bytes: max_mb.saturating_mul(1 << 20), tick: 0, last_logits: None, side_enabled }
    }

    fn total_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.byte_len()).sum()
    }

    fn has_anchor(&self, toks: &[u32]) -> bool {
        self.slots.iter().any(|s| s.anchor && s.toks == toks)
    }

    /// Drop any checkpoints strictly longer than `valid_len` whose KV rows are about to be overwritten.
    fn invalidate_after(&mut self, valid_len: usize) {
        self.slots.retain(|s| s.toks.len() <= valid_len);
    }

    /// Longest checkpoint matching a prefix of `ids` whose KV rows are still intact (`<= kv_valid`).
    /// Never returns an exact-length match (`n == ids.len()`) unless `last_logits` is present.
    fn best_match(&mut self, ids: &[u32], kv_valid: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, s) in self.slots.iter().enumerate() {
            let n = s.toks.len();
            if n == 0 || n > ids.len() || n > kv_valid { continue; }
            if n == ids.len() && s.last_logits.is_none() { continue; }
            if ids[..n] == s.toks[..] && best.is_none_or(|(_, bn)| n > bn) {
                best = Some((idx, n));
            }
        }
        best.map(|(idx, _)| {
            self.tick += 1;
            self.slots[idx].last_used = self.tick;
            idx
        })
    }

    // Only reuse a checkpoint on an exact hit. A fresh prefill of the same
    // tokens may have followed a different numerical path.
    fn touch_exact(&mut self, ids: &[u32], kv_valid: usize, draft: bool) -> bool {
        if ids.len() > kv_valid { return false; }
        let Some(slot) = self.slots.iter_mut().find(|s| s.toks == ids && s.last_logits.is_some()
            && (!draft || s.df.as_ref().is_some_and(|d| d.pos == ids.len()))) else { return false; };
        self.tick += 1;
        slot.last_used = self.tick;
        true
    }

    fn insert(&mut self, mut slot: CacheSlot) {
        if self.max_slots == 0 || self.max_bytes == 0 { return; }
        let sb = slot.byte_len();
        if sb > self.max_bytes { return; }
        // Keep at least 2 GiB host headroom before retaining snapshots.
        if let Some(avail) = crate::deepseek::mat::dev::mem_available_opt() && avail < sb.saturating_add(2usize << 30) {
            return;
        }
        if let Some(pos) = self.slots.iter().position(|s| s.toks == slot.toks) {
            self.tick += 1;
            slot.last_used = self.tick;
            slot.anchor |= self.slots[pos].anchor;
            self.slots[pos] = slot;
            return;
        }
        while self.slots.len() >= self.max_slots || self.total_bytes().saturating_add(sb) > self.max_bytes {
            // Prefer evicting oldest non-anchor slot; fall back to oldest anchor only if all are anchors.
            let victim = self.slots.iter().enumerate()
                .filter(|(_, s)| !s.anchor)
                .min_by_key(|(_, s)| s.last_used)
                .or_else(|| self.slots.iter().enumerate().min_by_key(|(_, s)| s.last_used))
                .map(|(i, _)| i);
            match victim {
                Some(i) => { self.slots.remove(i); }
                None => break,
            }
        }
        self.tick += 1;
        slot.last_used = self.tick;
        self.slots.push(slot);
    }
}

/// Token count of the reusable system + tools + model-settings header prefix.
fn anchor_prefix_len(msgs: &[Msg], tools: &[Json], eff: &str, tok: &Tokenizer, ids: &[u32]) -> usize {
    let mut s = String::from("<s>");
    if let Some(m) = msgs.first().filter(|m| m.role == "system") {
        let th = m.reasoning.as_deref().filter(|r| !r.is_empty()).map_or(String::new(), |r| format!("{THINK}{r}{THINK_END}"));
        s += &format!("[SYSTEM_PROMPT]{th}{}[/SYSTEM_PROMPT]", msg_text(m));
    }
    if !tools.is_empty() {
        s += &format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", dump(&Json::Arr(tools.to_vec())));
    }
    s += &settings(eff);
    let Ok(hdr) = tok.encode(&s) else { return 0 };
    if hdr.len() >= 128 && hdr.len() < ids.len() && ids.starts_with(&hdr) { hdr.len() } else { 0 }
}

/// Save a checkpoint of the current live model + optional DFlash state.
fn capture_slot(
    m: &NemoModel,
    df: Option<&super::dflash::NemoDFlash>,
    last_logits: Option<Vec<f32>>,
    anchor: bool,
) -> Option<CacheSlot> {
    if !m.can_prefix_cache() || m.toks.is_empty() { return None; }
    let gdn = m.save_gdn_snap()?;
    let df_snap = if let Some(d) = df && d.pos == m.toks.len() {
        let dev_arc = crate::deepseek::mat::dev::get()?;
        let dev = dev_arc.lock().unwrap();
        d.save_snap(&dev).ok()
    } else {
        None
    };
    Some(CacheSlot { toks: m.toks.clone(), gdn, df: df_snap, last_logits, anchor, last_used: 0 })
}

fn side_backup_rows(prompt: usize, generation: usize, live: usize) -> Option<usize> {
    let rows = prompt.saturating_add(generation).min(live);
    (rows <= 12288).then_some(rows)
}

/// Saved state of a long conversation while a short side request (title/smart_approve) borrows the GPU.
struct SideBackup {
    toks: Vec<u32>,
    dev_rows: usize,
    gdn: super::forward::GdnSnap,
    kv: super::forward::KvBackup,
    df: Option<super::dflash::DFlashSnap>,
    last_logits: Option<(Vec<u32>, Vec<f32>)>,
}

use super::parking::*;

/// A partial upload must never leave a matching draft position behind.
fn restore_draft(
    draft: Option<&mut super::dflash::NemoDFlash<'_>>,
    snap: Option<&super::dflash::DFlashSnap>,
    pos: usize,
) -> bool {
    let Some(d) = draft else { return false };
    if let Some(ds) = snap && ds.pos == pos
        && let Some(dev) = crate::deepseek::mat::dev::get()
        && d.restore_snap(&dev.lock().unwrap(), ds).is_ok()
    {
        return true;
    }
    d.reset();
    false
}

/// Common prefix length of two token slices.
fn lcp_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The chat of `rustingstrata serve` for NemoChonk Nano (see `serve::Own`): one request at a time, JSON or SSE, the
/// request's sampling over the server's `smp`, `thinking_budget` over `budget`. The text between `[THINK]` and
/// `[/THINK]` arrives as `reasoning_content`, `[TOOL_CALLS]` as `tool_calls`; images are refused. Hybrid prefix
/// caching keeps the live KV + GDN state across turns, snapshots the system/tools anchor and turn boundaries for
/// fast rollback, and preserves long sessions across short side requests. A `draft` model (`--draft-model`) proposes
/// tokens with DFlash2; when the drafter drifts behind the target cache, the target cache is still preserved and the
/// turn falls back to exact target decoding instead of re-prefilling.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize, think_default: bool, draft: Option<&'a Gguf>, mtp: Option<&'a Gguf>, ngram_cfg: NgramConfig) -> Result<crate::serve::Own<'a>> {
    serve_with_stats(g, tok, name, smp, seed, budget, think_default, draft, mtp, None, ngram_cfg)
}

/// Like `serve`, also updating `stats` with live prefill progress and decode token counts for `/api/stats`.
#[allow(clippy::too_many_arguments)]
pub fn serve_with_stats<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize, think_default: bool, draft: Option<&'a Gguf>, mtp: Option<&'a Gguf>, stats: Option<std::sync::Arc<std::sync::Mutex<crate::serve::Stats>>>, ngram_cfg: NgramConfig) -> Result<crate::serve::Own<'a>> {
    use serde_json::json;
    gpu_defaults();
    let ngram_nt = spec_snap_width(&ngram_cfg);
    let use_ngram = ngram_nt > 0;
    let mut m = NemoModel::new_with_draft_mtp_spec(g, draft.is_some(), draft.is_none() && !use_ngram && mtp.is_some(), ngram_nt)?;
    // Compute the supported host K/V bound before the warm-up probe and cap/skip it, so a small
    // `--ctx` (for example 256 with the 512-token probe) cannot hit the prefill panic boundary.
    let max_ctx = supported_context(&m.cfg);
    crate::serve::warm_up_with_limit(tok, max_ctx, |ids| { m.prefill(ids); m.reset(); })?;
    m.hold_experts();
    if draft.is_none() && !use_ngram && let Some(mg) = mtp { m.attach_mtp(mg)?; }
    let mut ngram = make_ngram(ngram_cfg, tok, m.cfg.n_vocab)?;
    // The drafter is loaded here with the target and lives as long as it: the target keeps advancing its context.
    let mut df = match draft {
        Some(dg) => {
            let mut df = super::dflash::NemoDFlash::load(dg, &m.cfg, max_ctx)?;
            df.configure_mask_env(g)?;
            Some(df)
        }
        None => None,
    };
    let snap = match df.as_ref() {
        Some(d) => {
            let blk: usize = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(4).clamp(2, d.block_size);
            crate::say!("nemochonk: effective context {max_ctx}, DFlash block {blk}, suffix/ngram cap {}", ngram_nt.saturating_sub(1));
            Some(m.init_verify_snap(snap_width_for(blk, ngram_nt), d.target_layers.len())?)
        }
        None if use_ngram => Some(m.init_verify_snap(ngram_nt, 1)?),
        None => None,
    };
    let boot_ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let mut pcache = PrefixCache::from_env();
    let compat = park_compat_hash(name, &m.cfg, max_ctx, m.kv_f16(), df.as_ref());
    let parked = ParkedSessions::from_env(compat, boot_ns);
    if parked.disk_enabled() {
        crate::say!("nemochonk cache: parked sessions RAM={} MiB (slots={}), NVMe={} GiB (slots={}, dir={})",
            parked.max_bytes / (1 << 20), parked.max_slots,
            parked.max_disk_bytes / (1 << 30), parked.max_disk_slots,
            parked.disk_dir.as_ref().unwrap().display());
    }
    let read_lines = std::env::var("STRATA_NEMO_READ_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let profile_tools = std::env::var("STRATA_NEMO_TOOL_PROF").as_deref() == Ok("1");
    let parking_enabled = parked.enabled();
    let mut writer = SessionWriter { pool: std::sync::Arc::new(std::sync::Mutex::new(parked)), job: None };
    let mut req_seq: u64 = 0;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut smp = request_sampler(&smp, q, tok, name, seed)?;
        let mut steer = Steer::for_request(tok, q, budget)?;
        let eff = effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref());
        let page = read_page_size(&q.tools, read_lines);
        let paged = page.map(|lines| paged_tools(&q.tools, lines));
        let definitions = paged.as_deref().unwrap_or(&q.tools);
        let text = render(&q.messages, definitions, eff)?;
        steer.think_open = continues_thinking(&q.messages);
        let ids = tok.encode(&text).ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        req_seq = req_seq.wrapping_add(1);
        let resp_id = format!("chatcmpl-{boot_ns:x}-{req_seq}");
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let t = std::time::Instant::now();

        if profile_tools {
            // Profile only the latest batch. Never log paths, arguments or output.
            let count = q.messages.iter().rev().take_while(|m| m.role == "tool").count();
            let start = q.messages.len() - count;
            if count > 0 && let Some(prev) = start.checked_sub(1).map(|i| &q.messages[i]) {
                for (i, msg) in q.messages[start..].iter().enumerate() {
                    let name = prev.calls.get(i).filter(|_| prev.calls.len() == count).map_or("unknown", |c| c.name.as_str());
                    let body = msg_text(msg);
                    if let Ok(tokens) = tok.encode(&body) {
                        crate::say!("nemochonk tool result: tool={name:?} bytes={} tokens={}", body.len(), tokens.len());
                    }
                }
            }
        }
        let mut pending = None;
        let mut admit = |pool: &mut ParkedSessions, ps: ParkedSession| {
            // Defer only work that can require disk I/O. No extra snapshot copy.
            if q.cache_persist && pool.disk_enabled() && (pool.ram.len() >= pool.max_slots
                || pool.ram_bytes().saturating_add(ps.byte_len()) > pool.max_bytes) {
                pending = Some(ps);
                true
            } else if !q.cache_persist && (pool.ram.len() >= pool.max_slots
                || pool.ram_bytes().saturating_add(ps.byte_len()) > pool.max_bytes) {
                false
            } else { pool.insert(ps) }
        };
        // Check if this is a short side request (e.g. Vibe title / smart_approve / prompt_suggestion)
        // that does not share a prefix with a much longer live session. Back up only the KV rows it will
        // touch so the 180k session stays warm in VRAM.
        let lcp_live = lcp_len(&m.toks, &ids);
        let max_gen = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let mut side_backup: Option<SideBackup> = None;
        if pcache.side_enabled
            && m.can_prefix_cache()
            && m.toks.len() > 256
            && ids.len() <= 8192
            && ids.len() < m.toks.len()
            && lcp_live < 32
        {
            // Include the full decode bound. Larger writes use normal session parking.
            if let Some(backup_rows) = side_backup_rows(ids.len(), max_gen, m.kv_prefix_len()) {
                let row_bytes = if m.kv_f16() == Some(false) { PARK_KV_ROW_BYTES_F32 } else { PARK_KV_ROW_BYTES_F16 };
                let est_bytes = backup_rows * row_bytes + (32 << 20) + (48 << 20);
                let room_ok = room_for(est_bytes);
                if room_ok && let (Some(gdn), Some(kv)) = (m.save_gdn_snap(), m.save_kv_prefix(backup_rows)) {
                    let df_snap = if let Some(d) = df.as_ref() && d.pos == m.toks.len() {
                        crate::deepseek::mat::dev::get().and_then(|arc| d.save_snap(&arc.lock().unwrap()).ok())
                    } else { None };
                    side_backup = Some(SideBackup {
                        toks: m.toks.clone(),
                        dev_rows: m.kv_prefix_len(),
                        gdn,
                        kv,
                        df: df_snap,
                        last_logits: pcache.last_logits.take(),
                    });
                    crate::detail!("nemochonk cache: backing up {} rows to protect {}-tok session from {}-tok side request",
                        backup_rows, m.toks.len(), ids.len());
                }
            }
        }

        // Resolve the best prefix cache hit without wiping the target KV cache unnecessarily.
        // Compare in-VRAM checkpoints (`pcache`) against RAM-parked sessions (`parked`) and pick the longest match.
        let mut cache_source = "live";
        let mut cache_miss_reason: Option<&'static str> = None;
        let (keep, cached_logits, df_synced): (usize, Option<Vec<f32>>, bool) = if !q.cache_prompt {
            cache_miss_reason = Some("disabled");
            m.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            (0, None, df.is_some())
        } else if side_backup.is_some() {
            cache_miss_reason = Some("no_checkpoint");
            m.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            (0, None, df.is_some())
        } else if m.toks == ids && let Some((_, ref lg)) = pcache.last_logits && pcache.last_logits.as_ref().is_some_and(|(t, _)| t == &ids) {
            let sync = df.as_ref().is_some_and(|d| d.pos == m.toks.len());
            (ids.len(), Some(lg.clone()), sync)
        } else if m.toks.len() < ids.len() && !m.toks.is_empty() && ids.starts_with(&m.toks) {
            let sync = df.as_ref().is_some_and(|d| d.pos == m.toks.len());
            (m.toks.len(), None, sync)
        } else {
            writer.join();
            let mut parked = writer.pool.lock().unwrap();
            // Proactively spill RAM-parked sessions to NVMe when desktop memory gets tight
            // so stale 150k+ sessions do not stay pinned in RAM while the user browses.
            parked.free_ram_for(0);
            let pc_best = pcache.best_match(&ids, m.kv_prefix_len()).map(|i| (i, pcache.slots[i].toks.len()));
            let staging_budget = if parked.disk.is_empty() { 0 } else {
                crate::deepseek::mat::dev::mem_available_opt().unwrap_or(0).saturating_sub(super::parking::park_headroom_bytes())
            };
            let pk_best = parked.best_available(&ids, staging_budget);
            let pc_len = pc_best.map_or(0, |(_, l)| l);
            let pk_len = pk_best.map_or(0, |(_, l, _)| l);
            let prev_len = m.toks.len();
            let live_logits = || pcache.last_logits.as_ref().filter(|(t, _)| t == &m.toks).map(|(_, l)| l.clone());

            if let Some((pk_loc, match_len, use_fb)) = pk_best && pk_len > pc_len {
                // Do not give capture mutable access to either tier while pk_loc is live.
                // Under pressure skip outgoing capture rather than evict the selected prefix.
                let reserve = match pk_loc { ParkLoc::Disk(i) => parked.disk[i].staging_bytes, _ => 0 };
                let ps_out = if prev_len >= PARK_MIN_TOKS && room_for(reserve.saturating_add(park_estimate(&m, df.as_ref()))) {
                    capture_parked(&m, df.as_ref(), Some(&pcache), None, live_logits(), false)
                } else {
                    None
                };
                // Load from NVMe if needed (verifies magic, version, compat hash, and checksum).
                let mut deferred = false;
                let disk_loaded = match pk_loc {
                    ParkLoc::Ram(_) => None,
                    ParkLoc::Disk(d_idx) => {
                        let path = parked.disk[d_idx].path.clone();
                        let used = parked.disk[d_idx].last_used;
                        if !room_for(parked.disk[d_idx].staging_bytes) { deferred = true; None }
                        else { match read_snapshot(&path, parked.compat_hash, used, Some(&m)) {
                            Ok(ps) => Some(ps),
                            Err(e) => {
                                crate::say!("nemochonk cache: dropping corrupt/incompatible disk entry {} ({e})", path.display());
                                None
                            }
                        } }
                    }
                };
                let (ok, sync, lg, chosen_anchor, src_lbl) = match (pk_loc, disk_loaded.as_ref()) {
                    (ParkLoc::Disk(_), None) => (false, false, None, false, "NVMe"),
                    (loc, loaded) => {
                        let ps = match loc {
                            ParkLoc::Ram(r_idx) => &parked.ram[r_idx],
                            ParkLoc::Disk(_) => loaded.unwrap(),
                        };
                        let src_lbl = match loc { ParkLoc::Ram(_) => "RAM", ParkLoc::Disk(_) => "NVMe" };
                        let valid_fb = if use_fb {
                            ps.fallback.as_ref().is_some_and(|(fl, _, _)| *fl == match_len && match_len <= ps.kv.rows && match_len <= ps.toks.len())
                        } else {
                            match_len <= ps.kv.rows && match_len <= ps.toks.len()
                        };
                        if !valid_fb || ps.toks[..match_len] != ids[..match_len] {
                            (false, false, None, ps.anchor, src_lbl)
                        } else {
                            let (gdn_ref, df_ref) = if use_fb {
                                let (_, fg, fd) = ps.fallback.as_ref().unwrap();
                                (fg, fd.as_ref())
                            } else {
                                (&ps.gdn, ps.df.as_ref())
                            };
                            let ok = match loc {
                                ParkLoc::Disk(_) => m.finish_staged(gdn_ref, &ids[..match_len], match_len),
                                ParkLoc::Ram(_) => m.finish_restore(gdn_ref, &ps.kv, &ids[..match_len], match_len),
                            };
                            let sync = ok && restore_draft(df.as_mut(), df_ref, match_len);
                            let lg = (!use_fb && match_len == ids.len()).then(|| ps.last_logits.clone()).flatten();
                            (ok, sync, lg, ps.anchor, src_lbl)
                        }
                    }
                };
                if ok {
                    pcache.slots.clear();
                    pcache.last_logits = lg.as_ref().map(|l| (ids.clone(), l.clone()));
                    match pk_loc {
                        ParkLoc::Ram(r_idx) => {
                            if chosen_anchor { parked.touch(pk_loc); } else { parked.ram.remove(r_idx); }
                        }
                        ParkLoc::Disk(d_idx) => {
                            if chosen_anchor {
                                parked.touch(pk_loc);
                            } else {
                                parked.remove_disk(d_idx);
                            }
                        }
                    }
                    let did_park = ps_out.is_some_and(|p| admit(&mut parked, p));
                    let fb_tag = if use_fb { " fallback" } else { "" };
                    let disk_tag = if parked.disk_mb() > 0 { format!(" + {} MiB NVMe", parked.disk_mb()) } else { String::new() };
                    if did_park {
                        crate::say!("nemochonk cache: captured {prev_len}-tok session, restored {match_len}/{} tokens from {src_lbl} ({} MiB RAM{disk_tag}{fb_tag}, df_synced={sync})",
                            ids.len(), parked.total_mb());
                    } else {
                        crate::say!("nemochonk cache: restored {match_len}/{} tokens from {src_lbl} ({} MiB RAM{disk_tag}{fb_tag}, df_synced={sync})",
                            ids.len(), parked.total_mb());
                    }
                    cache_source = src_lbl;
                    (match_len, lg, sync)
                } else {
                    crate::say!("nemochonk cache: {src_lbl} restore failed for {match_len}-tok session; resetting cache");
                    match pk_loc {
                        ParkLoc::Ram(r_idx) if !chosen_anchor => { parked.ram.remove(r_idx); }
                        ParkLoc::Disk(d_idx) if !deferred => { parked.remove_disk(d_idx); }
                        _ => {}
                    }
                    if let Some(p) = ps_out { let _ = parked.insert(p); }
                    pcache.slots.clear();
                    pcache.last_logits = None;
                    m.reset();
                    if let Some(d) = df.as_mut() { d.reset(); }
                    (0, None, df.is_some())
                }
            } else if let Some((slot_idx, cp_len)) = pc_best {
                // When bouncing between sibling subagents via a shared anchor, park the outgoing subagent
                // before rolling back VRAM so its next turn restores from RAM/NVMe instead of re-prefilling.
                let park_outgoing = parked.enabled()
                    && prev_len >= PARK_MIN_TOKS
                    && prev_len > cp_len.saturating_add(256)
                    && lcp_live <= cp_len.saturating_add(64);
                let did_park = if park_outgoing {
                    capture_parked(&m, df.as_ref(), Some(&pcache), Some(&mut parked), live_logits(), false)
                        .is_some_and(|p| admit(&mut parked, p))
                } else {
                    false
                };
                let cp = &pcache.slots[slot_idx];
                if m.rollback_to_prefix(&cp.gdn, &cp.toks) {
                    let sync = restore_draft(df.as_mut(), cp.df.as_ref(), cp_len);
                    let lg = (cp_len == ids.len()).then(|| cp.last_logits.clone()).flatten();
                    if did_park {
                        let disk_tag = if parked.disk_mb() > 0 { format!(" + {} MiB NVMe", parked.disk_mb()) } else { String::new() };
                        crate::say!("nemochonk cache: captured {prev_len}-tok session before rollback to {cp_len}/{} tokens ({} MiB RAM{disk_tag}, df_synced={sync})",
                            ids.len(), parked.total_mb());
                    } else {
                        crate::detail!("nemochonk cache: restored checkpoint at {cp_len}/{} tokens (df_synced={sync})", ids.len());
                    }
                    pcache.invalidate_after(cp_len);
                    cache_source = "checkpoint";
                    (cp_len, lg, sync)
                } else {
                    pcache.slots.clear();
                    pcache.last_logits = None;
                    m.reset();
                    if let Some(d) = df.as_mut() { d.reset(); }
                    (0, None, df.is_some())
                }
            } else {
                let did_park = if q.cache_capture && parked.enabled() && prev_len >= PARK_MIN_TOKS {
                    capture_parked(&m, df.as_ref(), Some(&pcache), Some(&mut parked), live_logits(), false)
                        .is_some_and(|p| admit(&mut parked, p))
                } else {
                    false
                };
                if prev_len >= 512 {
                    if did_park {
                        let disk_tag = if parked.disk_mb() > 0 { format!(" + {} MiB NVMe", parked.disk_mb()) } else { String::new() };
                        crate::say!("nemochonk cache: miss (diverged at token {lcp_live}/{prev_len}, new prompt {} tokens; captured {prev_len}-tok session, {} MiB RAM{disk_tag})",
                            ids.len(), parked.total_mb());
                    } else {
                        crate::say!("nemochonk cache: miss (diverged at token {lcp_live}/{prev_len}, new prompt {} tokens)", ids.len());
                    }
                }
                pcache.slots.clear();
                pcache.last_logits = None;
                m.reset();
                if let Some(d) = df.as_mut() { d.reset(); }
                (0, None, df.is_some())
            }
        };

        let sse_started = q.stream;
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        // Verification may write past the accepted tokens. Unknown high-water marks
        // (including errors) must invalidate all dependent state.
        let restore_side = |m: &mut NemoModel, df: &mut Option<super::dflash::NemoDFlash>, pcache: &mut PrefixCache, sb: Option<SideBackup>, written: Option<usize>| {
            if written.is_none_or(|rows| sb.as_ref().is_some_and(|x| rows.min(x.dev_rows) > x.kv.rows)) {
                m.reset();
                if let Some(d) = df.as_mut() { d.reset(); }
                pcache.slots.clear();
                pcache.last_logits = None;
                return;
            }
            if let Some(sb) = sb {
                if !m.finish_restore(&sb.gdn, &sb.kv, &sb.toks, sb.dev_rows) {
                    crate::say!("nemochonk cache: side-request restore failed; resetting cache");
                    m.reset();
                    if let Some(d) = df.as_mut() { d.reset(); }
                    pcache.slots.clear();
                    pcache.last_logits = None;
                    return;
                }
                restore_draft(df.as_mut(), sb.df.as_ref(), sb.toks.len());
                pcache.last_logits = sb.last_logits;
            }
        };

        // Defensive guard: never enter decode with empty logits if an exact match lacked `last_logits`.
        let (keep, mut cached_logits, df_synced) = if keep == ids.len() && cached_logits.is_none() {
            crate::say!("nemochonk cache: exact match at {keep} tokens missing logits; resetting");
            pcache.slots.clear();
            pcache.last_logits = None;
            m.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            (0, None, df.is_some())
        } else {
            (keep, cached_logits, df_synced)
        };

        // Run prefill (if not already an exact cache hit), snapshotting the system+tools anchor on first sight
        // and cancelling promptly at chunk boundaries if the client disconnects.
        let anchor_len = if side_backup.is_none() && (pcache.max_slots > 0 || parking_enabled) {
            anchor_prefix_len(&q.messages, definitions, eff, tok, &ids)
        } else { 0 };
        let need_pc_anchor = pcache.max_slots > 0 && anchor_len > keep && !pcache.has_anchor(&ids[..anchor_len]);
        let need_pk_anchor = parking_enabled
            && (PARK_MIN_TOKS..=PARK_ANCHOR_MAX_TOKS).contains(&anchor_len)
            && anchor_len > keep
            && {
                writer.join();
                !writer.pool.lock().unwrap().has_anchor(&ids[..anchor_len])
            };
        let need_anchor = need_pc_anchor || need_pk_anchor;
        if let Some(ps) = pending { writer.submit(ps); }
        let mut cancelled = false;
        if let Some(st) = &stats {
            st.lock().unwrap().start_prefill(ids.len().saturating_sub(keep));
        }
        let progress = (q.stream && q.return_progress).then(|| {
            let first = json!({"id": resp_id, "object": "chat.completion.chunk", "created": created, "model": name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null}]});
            (ids.len(), keep, first)
        });
        let logits = if let Some(lg) = cached_logits.take() {
            if let Some((total, cached, mut ch)) = progress.clone() {
                ch["prompt_progress"] = json!({"total": total, "cache": cached, "processed": total,
                    "time_ms": t.elapsed().as_millis() as u64});
                let _ = write!(c, "data: {ch}\n\n");
            }
            lg
        } else {
            let prefill_res = crate::serve::alive_cancel_with_progress(c, q.stream, progress, |dead| -> Result<Option<Vec<f32>>> {
                use std::sync::atomic::Ordering::Relaxed;
                let mut segs: Vec<(usize, usize, bool)> = Vec::new();
                if need_anchor {
                    segs.push((keep, anchor_len, true));
                    segs.push((anchor_len, ids.len(), false));
                } else {
                    segs.push((keep, ids.len(), false));
                }
                let mut last_out = None;
                for (a, b, save_anchor) in segs {
                    let out = if df_synced && let Some(d) = df.as_mut() {
                        let taps = d.target_layers.clone();
                        m.prefill_with_taps_cancelable(&ids[a..b], &taps,
                            |dev, addr, nt| d.commit_prompt(dev, addr, nt, b),
                            || dead.load(Relaxed))?
                    } else {
                        m.prefill_cancelable(&ids[a..b], || dead.load(Relaxed))
                    };
                    let Some(out) = out else { return Ok(None); };
                    if save_anchor {
                        let d_ref = df_synced.then_some(df.as_ref()).flatten();
                        if pcache.max_slots > 0 && !pcache.has_anchor(&m.toks)
                            && let Some(slot) = capture_slot(&m, d_ref, None, true)
                        {
                            crate::detail!("nemochonk cache: saved anchor checkpoint at {} tokens (df_synced={})", m.toks.len(), d_ref.is_some());
                            pcache.insert(slot);
                        }
                        writer.join();
                        let mut parked = writer.pool.lock().unwrap();
                        if q.cache_capture && q.cache_persist && parked.enabled()
                            && (PARK_MIN_TOKS..=PARK_ANCHOR_MAX_TOKS).contains(&m.toks.len())
                            && !parked.has_anchor(&m.toks)
                            && let Some(ps) = capture_parked(&m, d_ref, None, Some(&mut parked), None, true)
                            && parked.insert(ps)
                        {
                            crate::detail!("nemochonk cache: parked anchor at {} tokens ({} MiB RAM, df_synced={})",
                                m.toks.len(), parked.total_mb(), d_ref.is_some());
                        }
                    }
                    last_out = Some(out);
                }
                Ok(last_out)
            });
            match prefill_res {
                Ok(Some(lg)) => {
                    if q.stream && q.return_progress {
                        let ch = json!({"id": resp_id, "object": "chat.completion.chunk", "created": created, "model": name,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null}],
                            "prompt_progress": {"total": ids.len(), "cache": keep, "processed": ids.len(),
                                "time_ms": t.elapsed().as_millis() as u64}});
                        let _ = write!(c, "data: {ch}\n\n");
                    }
                    lg
                }
                Ok(None) => {
                    cancelled = true;
                    vec![]
                }
                Err(e) => {
                    restore_side(&mut m, &mut df, &mut pcache, side_backup, None);
                    if sse_started {
                        let err_b = json!({"error": {"message": format!("{e:#}"), "type": "server_error"}});
                        let _ = write!(c, "data: {err_b}\n\ndata: [DONE]\n\n");
                        return Ok(crate::serve::Done { prompt: ids.len(), cached: keep, completion: 0, prefill_s: t.elapsed().as_secs_f64(), finish: "stop", drafts: None });
                    }
                    return Err(e);
                }
            }
        };
        let prefill_s = t.elapsed().as_secs_f64();
        if let Some(st) = &stats {
            st.lock().unwrap().finish_prefill(ids.len().saturating_sub(keep), prefill_s);
        }
        if cancelled {
            let done_prompt = m.toks.len();
            restore_side(&mut m, &mut df, &mut pcache, side_backup, Some(ids.len()));
            crate::say!("nemochonk: request {resp_id} cancelled during prefill (kept {done_prompt}/{} tokens)", ids.len());
            return Ok(crate::serve::Done { prompt: done_prompt, cached: keep, completion: 0, prefill_s, finish: "cancelled", drafts: None });
        }

        // Save exact prompt logits and turn checkpoint (for main session requests) before decoding.
        if side_backup.is_none() {
            pcache.last_logits = Some((ids.clone(), logits.clone()));
            if pcache.max_slots > 0 && ids.len() >= 128
                && !(keep == ids.len() && pcache.touch_exact(&ids, m.kv_prefix_len(), df_synced))
            {
                let d_ref = df_synced.then_some(df.as_ref()).flatten();
                if let Some(slot) = capture_slot(&m, d_ref, Some(logits.clone()), false) {
                    pcache.insert(slot);
                }
            }
        }

        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| {
            json!({"id": resp_id, "object": "chat.completion.chunk", "created": created, "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]})
        };
        let mut hold = crate::chat::Hold::new(false, q.stop.clone());
        let mut alive = std::time::Instant::now();
        let mut gone_check = std::time::Instant::now();
        let tools = q.tool_calls && !q.tools.is_empty();
        let (mut reasoning, mut bodies) = (String::new(), Vec::<String>::new());
        let mut live_n = 0usize;
        let mut client_gone = false;
        let mut piece = |p: Part, s: &str| -> bool {
            live_n += 1;
            if let Some(st) = &stats {
                st.lock().unwrap().live_tokens = live_n;
            }
            if gone_check.elapsed() >= std::time::Duration::from_millis(500) {
                gone_check = std::time::Instant::now();
                if crate::serve::gone_safe(c) { client_gone = true; return false; }
            }
            match p {
                Part::Think => {
                    reasoning += s;
                    if q.stream && write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": s}), None)).is_err() {
                        client_gone = true;
                        return false;
                    }
                    true
                }
                // held back until the reply ends: the calls go out parsed
                Part::Call => {
                    if s.is_empty() { bodies.push(String::new()); } else { *bodies.last_mut().unwrap() += s; }
                    if q.stream && !crate::serve::held(c, &mut alive) {
                        client_gone = true;
                        return false;
                    }
                    true
                }
                Part::Text => {
                    let t = hold.push(s);
                    if q.stream {
                        let ok = if t.is_empty() {
                            crate::serve::held(c, &mut alive)
                        } else {
                            write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok()
                        };
                        if !ok { client_gone = true; return false; }
                    }
                    !hold.stopped
                }
            }
        };
        let mut high_water = ids.len();
        if let Some(ng) = ngram.as_mut() { ng.begin(&m.toks); }
        let decoded: Result<(Vec<u32>, bool, Option<Drafted>)> = if df_synced && let (Some(d), Some(sn)) = (df.as_mut(), snap.as_ref()) {
            spec_decode(&mut m, d, sn, &mut high_water, tok, &mut smp, &mut steer, &mut ngram, logits, n, &mut piece).map(|(o, e, dr)| (o, e, Some(dr)))
        } else if let (Some(ng), Some(sn)) = (ngram.as_mut(), snap.as_ref()) {
            suffix_decode(&mut m, sn, ng, &mut high_water, tok, &mut smp, &mut steer, logits, n, &mut piece).map(|(o, e, dr)| (o, e, Some(dr)))
        } else {
            let (out, eof) = decode(&mut m, tok, &mut smp, &mut steer, logits, n, &mut piece);
            Ok((out, eof, None))
        };
        let (out, stopped, drafted) = match decoded {
            Ok(x) => x,
            Err(e) => {
                restore_side(&mut m, &mut df, &mut pcache, side_backup, None);
                if sse_started {
                    let err_b = json!({"error": {"message": format!("{e:#}"), "type": "server_error"}});
                    let _ = write!(c, "data: {err_b}\n\ndata: [DONE]\n\n");
                    return Ok(crate::serve::Done { prompt: ids.len(), cached: keep, completion: 0, prefill_s: t.elapsed().as_secs_f64(), finish: "stop", drafts: None });
                }
                return Err(e);
            }
        };
        let mut calls = if tools { parse_calls(&bodies, &q.tools, q.parallel_tool_calls) } else { None };
        if let Some(batch) = &mut calls && let Some(lines) = page {
            page_reads(batch, lines);
        }
        // calls that do not parse (or were not asked for) stay in the answer as the model wrote them
        let mut tail = String::new();
        if calls.is_none() && !bodies.is_empty() { tail += hold.push(&bodies.iter().map(|b| format!("{CALLS}{b}")).collect::<String>()); }
        tail += hold.rest();
        let done = if client_gone { "cancelled" } else if calls.is_some() { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
        let calls_json = |calls: &[(String, String)], stream: bool| -> Vec<serde_json::Value> {
            calls.iter().enumerate().map(|(k, (f, a))| {
                let mut c = json!({"id": crate::serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect()
        };
        let kind = crate::serve::draft_kind(
            if df.is_some() { crate::serve::DraftModel::DFlash }
            else if m.has_mtp() { crate::serve::DraftModel::Mtp }
            else { crate::serve::DraftModel::None },
            crate::serve::ngram_enabled(ngram.as_ref()),
        );
        let drafted = drafted.filter(|(proposed, _)| *proposed > 0).map(|(proposed, accepted)| (kind, proposed, accepted));
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: drafted };
        let mut timings = d.timings(t);
        timings["cache_source"] = json!(if keep == 0 { "cold" } else { cache_source });
        timings["cache_common_prefix_tokens"] = json!(lcp_live);
        if keep == 0 {
            let reason = cache_miss_reason.unwrap_or(if lcp_live > 0 { "no_compatible_boundary" } else { "no_checkpoint" });
            timings["cache_miss_reason"] = json!(reason);
        }
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            if !client_gone {
                if !tail.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": tail}), None)); }
                if let Some(x) = &calls { let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls_json(x, true)}), None)); }
                let mut last = chunk(json!({}), Some(done));
                last["usage"] = usage.clone();
                last["timings"] = timings;
                let _ = write!(c, "data: {last}\n\n");
                if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"id": resp_id, "object": "chat.completion.chunk", "created": created, "model": name, "choices": [], "usage": usage})); }
                let _ = write!(c, "data: [DONE]\n\n");
            }
        } else {
            // the whitespace before a call is not part of the answer; a text-only reply stays as written
            let content = if calls.is_some() { hold.text.trim_end() } else { hold.text.as_str() };
            let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
            if let Some(x) = &calls { message["tool_calls"] = calls_json(x, false).into(); }
            if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
            let b = json!({"id": resp_id, "object": "chat.completion", "created": created, "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        // Restore the main 180k session after finishing a short side request, provided the side request
        // stayed within the backed-up KV rows. Otherwise keep the new conversation and drop stale checkpoints.
        if let Some(sb) = side_backup {
            let written = m.toks.len().max(ids.len() + out.len()).max(high_water);
            if written.min(sb.dev_rows) <= sb.kv.rows {
                restore_side(&mut m, &mut df, &mut pcache, Some(sb), Some(written));
            } else {
                crate::detail!("nemochonk cache: side request wrote {written} rows > {} backup; switching to new session", sb.kv.rows);
                pcache.slots.clear();
                pcache.last_logits = None;
            }
        }
        Ok(d)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_backup_covers_the_write_bound_or_uses_parking() {
        assert_eq!(side_backup_rows(128, 1025, 180000), Some(1153));
        assert_eq!(side_backup_rows(128, 12160, 180000), Some(12288));
        assert_eq!(side_backup_rows(128, 12161, 180000), None);
        assert_eq!(side_backup_rows(128, 20000, 3000), Some(3000));
    }

    #[test]
    fn supported_context_caps_the_trained_context_at_the_host_kv_limit() {
        let trained = crate::nemochonk::memory::target_config(1_048_576);
        assert_eq!(supported_context(&trained), 262_144);
        let short = crate::nemochonk::memory::target_config(180_000);
        assert_eq!(supported_context(&short), 180_000);
        let tiny = crate::nemochonk::memory::target_config(1024);
        assert_eq!(supported_context(&tiny), 1024);
        // Generate/chat/serve reject `len >= max_ctx`; the boundary matches the enforced host K/V limit.
        let fits = |cfg, len| len < supported_context(cfg);
        assert!(fits(&trained, 262_143));
        assert!(!fits(&trained, 262_144));
        assert!(fits(&short, 179_999));
        assert!(!fits(&short, 180_000));
    }

    // The strings below come from rendering the GGUF's `tokenizer.chat_template` with jinja2
    // (`bos_token` `<s>`, `eos_token` `</s>`).
    #[test]
    fn template_matches_the_gguf() {
        let m = |r: &str, c: &str| Msg::new(r, c);
        let r = |msgs: &[Msg], e: &str| render(msgs, &[], e).unwrap();
        assert_eq!(r(&[m("user", "hi")], "low"),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "hi")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "q"), m("assistant", "a"), m("user", "q2")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]q[/INST]a</s>[INST]q2[/INST]");
        for e in ["low", "high", "max"] {
            assert_eq!(r(&[m("user", "hi")], e), format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{e}\"}}[/MODEL_SETTINGS][INST]hi[/INST]"));
        }
        // The template raises on any other level (`effort` maps the API's levels first).
        for e in ["medium", "none", "xhigh", ""] {
            assert!(render(&[m("user", "hi")], &[], e).is_err(), "{e:?}");
        }
        assert!(render(&[m("user", "a"), m("system", "b")], &[], "low").is_err());
        let mut img = m("user", "a");
        img.images.push("x".into());
        assert!(render(&[img], &[], "low").is_err());
    }

    #[test]
    fn count_tokens_matches_rendered_prompt() {
        let tok = tekken();
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}],"reasoning_effort":"max"}"#).unwrap();
        let want = tok.encode(&render(&q.messages, &q.tools, "max").unwrap()).unwrap().len();
        assert_eq!(count_tokens(&tok, &q, true).unwrap(), want);
        let tools = br#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}}}}}]"#;
        let q = crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{},"think":false}}"#, std::str::from_utf8(tools).unwrap()).as_bytes()).unwrap();
        let want = tok.encode(&render(&q.messages, &q.tools, "low").unwrap()).unwrap().len();
        assert_eq!(count_tokens(&tok, &q, true).unwrap(), want);
    }

    #[test]
    fn effort_levels() {
        assert_eq!(effort(None, None), "high");
        assert_eq!(effort(Some(false), None), "low");
        assert_eq!(effort(Some(true), None), "high");
        assert_eq!(effort(Some(true), Some("max")), "max");
        assert_eq!(effort(Some(false), Some("max")), "low");
        assert_eq!(effort(None, Some("LOW")), "low");
        assert_eq!(effort(Some(true), Some("medium")), "high");
        assert_eq!(effort(None, Some("none")), "low");
        assert_eq!(effort(None, Some("xhigh")), "max");
        assert_eq!(effort(None, Some("0.1")), "low");
        assert_eq!(effort(None, Some("0.5")), "high");
        assert_eq!(effort(None, Some("0.9")), "max");
        assert_eq!(effort(None, Some("foo")), "high");
    }

    /// The full tekken vocabulary: the GGUF of `STRATA_TEST_TEKKEN_GGUF`, else the IQ2_M one in `~/models`; None (and a
    /// line saying the test was skipped) when it is not on this machine.
    fn tekken_full(test: &str) -> Option<Tokenizer> {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf"));
        if !path.exists() {
            // Past the test harness's capture, so a plain `cargo test` shows it.
            let _ = writeln!(std::io::stderr(), "SKIPPED {test}: needs the full tekken vocabulary, {} not found (set STRATA_TEST_TEKKEN_GGUF to a NemoChonk Nano GGUF)", path.display());
            return None;
        }
        Some(Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap())
    }

    /// The tokenizer for the tests: `tests/fixtures/tekken-tokenizer.gguf` (`tools/gen_tekken_fixture.py`), the control
    /// tokens at their real ids and the ordinary ones the tests' strings need; `STRATA_TEST_TEKKEN_GGUF` names a full
    /// GGUF to run them with instead.
    pub(super) fn tekken() -> Tokenizer {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf"));
        Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
    }

    /// The fixture splits the tests' strings into the same pieces as the full vocabulary (its ordinary ids differ).
    #[test]
    fn fixture_tokenizes_as_the_full_vocabulary() {
        let fix = Tokenizer::from_gguf(&Gguf::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf")).unwrap()).unwrap();
        for t in [THINK, THINK_END, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]"] {
            assert!(fix.token_id(t).is_some_and(|id| id < 1000), "{t}");
        }
        let Some(full) = tekken_full("fixture_tokenizes_as_the_full_vocabulary") else { return };
        let pieces = |tok: &Tokenizer, s: &str| tok.encode(s).unwrap().iter().map(|&t| tok.decode(&[t]).unwrap()).collect::<Vec<_>>();
        let rendered = render(&[Msg::new("system", "S"), Msg::new("user", "q"), Msg::new("assistant", "a"), Msg::new("user", "q2")], &[], "low").unwrap();
        for s in ["[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4.", "plain answer", "a [THINK]b", " a b c d e f", &rendered] {
            assert_eq!(pieces(&fix, s), pieces(&full, s), "{s:?}");
            assert_eq!(fix.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>(), full.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>());
        }
    }

    /// The parts of a reply's tokens in order, a new entry at each part change.
    fn split(tok: &Tokenizer, text: &str) -> Vec<(Part, String)> {
        let mut got: Vec<(Part, String)> = vec![];
        let mut parts = Parts::new(tok);
        for t in tok.encode(text).unwrap() {
            parts.push(tok, t, &mut |p, s| {
                match got.last_mut() { Some((q, x)) if *q == p && !s.is_empty() => *x += s, _ => got.push((p, s.to_string())) }
                true
            });
        }
        got
    }

    #[test]
    fn reasoning_is_split_from_the_answer() {
        let tok = tekken();
        assert_eq!(split(&tok, "[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4."), [(Part::Think, "Der Nutzer fragt: 2+2 😀".into()), (Part::Text, "Das ist 4.".into())]);
        assert_eq!(split(&tok, "plain answer"), [(Part::Text, "plain answer".into())]);
        // [THINK] later than the first token is text
        assert_eq!(split(&tok, "a [THINK]b"), [(Part::Text, "a [THINK]b".into())]);
    }

    fn msgs(j: &str) -> Vec<Msg> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|m| Msg::from_json(m).unwrap()).collect(), _ => unreachable!() }
    }
    fn tools(j: &str) -> Vec<Json> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|t| crate::chat::tool_def(t).unwrap()).collect(), _ => unreachable!() }
    }

    /// The prompts of llama-server's `/apply-template` (`--jinja`, the GGUF's template, its Ministral 3 handler) for the
    /// same messages, with the BOS it adds when it tokenizes.
    #[test]
    fn template_matches_llama_cpp() {
        assert_eq!(render(&msgs(r#"[{"role":"user","content":"Hallo, wie geht's?"}]"#), &[], "high").unwrap(),
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hallo, wie geht's?[/INST]"#);
        let m = msgs(r#"[{"role":"system","content":"S"},{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"},{"role":"assistant","content":"a2"},{"role":"user","content":"q3"}]"#);
        assert_eq!(render(&m, &[], "max").unwrap(),
            r#"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]q1[/INST][THINK]r1[/THINK]a1</s>[INST]q2[/INST]a2</s>[INST]q3[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"Wetter in Berlin?"},{"role":"assistant","content":"","reasoning_content":"need tool","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Berlin\", \"days\": 2}"}}]},{"role":"tool","tool_call_id":"call_0","content":"sonnig, 5 Grad"},{"role":"assistant","content":"Sonnig, 5 Grad."},{"role":"user","content":"und morgen?"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"get_weather","description":"Weather <now> & 'later' für Städte","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City"},"days":{"type":"integer","minimum":1,"default":1}},"required":["city"]}}},{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & 'later' für Städte", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}, "days": {"type": "integer", "minimum": 1, "default": 1}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wetter in Berlin?[/INST][THINK]need tool[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Berlin", "days": 2}</s>[TOOL_RESULTS]sonnig, 5 Grad[/TOOL_RESULTS]Sonnig, 5 Grad.</s>[INST]und morgen?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1,\"y\":[1.5,\"z\"]}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"r1"},{"role":"tool","tool_call_id":"c2","content":"r2"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"f","description":"F","parameters":{"type":"object","properties":{"x":{"type":"number"}}}}},{"type":"function","function":{"name":"g","description":"G","parameters":{}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "F", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}}, {"type": "function", "function": {"name": "g", "description": "G", "parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST][TOOL_CALLS]f[ARGS]{"x": 1, "y": [1.5, "z"]}[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"#);
        // an empty reasoning_content adds no thinking block
        let m = msgs(r#"[{"role":"system","content":"Ä <x> & \"q\""},{"role":"user","content":"hi"},{"role":"assistant","content":"ok","reasoning_content":""},{"role":"user","content":"again"}]"#);
        assert_eq!(render(&m, &[], "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Ä <x> & "q"[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]ok</s>[INST]again[/INST]"#);
        // an earlier answer with reasoning and no text keeps its thinking block (llama.cpp)
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"},{"role":"user","content":"q2"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]</s>[INST]q2[/INST]"));
        assert!(render(&msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":""},{"role":"user","content":"q2"}]"#), &[], "high").is_err());
        // an assistant message last is continued: its reasoning alone stays open, with text the block is closed
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r") && continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]a") && !continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK][/THINK]a"));
        // the calls of a Msg built in code
        let mut a = Msg::new("assistant", "");
        a.calls = vec![crate::chat::Call { name: "f".into(), args: serde_json::from_str("{}").unwrap() }];
        assert!(render(&[Msg::new("user", "u"), a], &[], "high").unwrap().ends_with("[INST]u[/INST][TOOL_CALLS]f[ARGS]{}</s>"));
    }

    /// Content given as a list of parts: the template joins their texts without a separator (llama-server
    /// `/apply-template` on the same messages); the prompt's tokens (its `/tokenize` of that prompt with the BOS: 80).
    #[test]
    fn parts_and_count() {
        let body = r#"{"messages":[{"role":"system","content":[{"type":"text","text":"Sei kurz."},{"type":"text","text":" Antworte auf Deutsch."}]},{"role":"user","content":[{"type":"text","text":"Wie spät"},{"type":"text","text":" ist es?"}]}],"tools":[{"type":"function","function":{"name":"clock","description":"Uhrzeit","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}]}"#;
        let q = crate::serve::chat_request(body.as_bytes()).unwrap();
        assert_eq!(render(&q.messages, &q.tools, "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Sei kurz. Antworte auf Deutsch.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "clock", "description": "Uhrzeit", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wie spät ist es?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]},{"role":"user","content":"q"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]a[/INST]xy</s>[INST]q[/INST]"));
        let tok = tekken();
        assert_eq!(tok.encode(&render(&q.messages, &q.tools, "high").unwrap()).unwrap().len(), 80);
    }

    #[test]
    fn tool_call_parts() {
        let tok = tekken();
        let r = split(&tok, r#"[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "München"}[TOOL_CALLS]ping[ARGS]{}"#);
        assert_eq!(r, [(Part::Think, "need weather".into()), (Part::Call, r#"get_weather[ARGS]{"city": "München"}"#.into()), (Part::Call, "ping[ARGS]{}".into())]);
        let bodies: Vec<String> = r[1..].iter().map(|x| x.1.clone()).collect();
        assert_eq!(parse_calls(&bodies, &[], true), Some(vec![("get_weather".into(), r#"{"city": "München"}"#.into()), ("ping".into(), "{}".into())]));
        // [TOOL_CALLS] also ends the reasoning
        assert_eq!(split(&tok, "[THINK]r[TOOL_CALLS]f[ARGS]{}"), [(Part::Think, "r".into()), (Part::Call, "f[ARGS]{}".into())]);
    }

    #[test]
    fn tool_calls_parse() {
        let b = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let tools = tools(r#"[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"g","parameters":{}}}]"#);
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "Berlin"}"#]), &tools, true), Some(vec![("get_weather".into(), r#"{"city": "Berlin"}"#.into())]));
        // a [TOOL_CALLS] inside a string is text: the calls are split at the token, not here
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "[TOOL_CALLS]x"} "#, "g[ARGS]{}"]), &tools, true),
            Some(vec![("get_weather".into(), r#"{"city": "[TOOL_CALLS]x"}"#.into()), ("g".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&["get_weather[ARGS]{}", "g[ARGS]{}"]), &tools, false), Some(vec![("get_weather".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"x": "#]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather[ARGS][1, 2]"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["unknown[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather{}"]), &tools, true), None);
        assert_eq!(parse_calls(&[], &tools, true), None);
        // Partial batch recovery: one malformed JSON call (missing quote, real Vibe leak) must NOT discard valid siblings.
        let leak_tools = self::tools(r#"[{"type":"function","function":{"name":"bash","parameters":{}}},{"type":"function","function":{"name":"read_file","parameters":{}}}]"#);
        let got = parse_calls(&b(&[
            r#"bash[ARGS]{"command": "cat Cargo.toml",timeout_seconds": 10}"#,
            r#"bash[ARGS]{"command": "ls src/", "timeout_seconds": 10}"#,
            r#"read_file[ARGS]{"path": "README.md"}"#,
        ]), &leak_tools, true);
        assert_eq!(got, Some(vec![
            ("bash".into(), r#"{"command": "ls src/", "timeout_seconds": 10}"#.into()),
            ("read_file".into(), r#"{"path": "README.md"}"#.into()),
        ]));
    }

    #[test]
    fn auto_tool_calls_attach_and_reset_json_grammar() {
        let tok = tekken();
        let calls = tok.token_id(CALLS).unwrap();
        let args = tok.token_id(ARGS).unwrap();
        let name = tok.encode("get_weather").unwrap();
        let req = |extra: &str| crate::serve::chat_request(
            format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{}}}}}}]{extra}}}"#).as_bytes()
        ).unwrap();

        // parallel=true: [ARGS] attaches json_object grammar allowing [TOOL_CALLS] after closing },
        // and a second [TOOL_CALLS] clears the limit so the next call name is free.
        let mut st = Steer::for_request(&tok, &req(""), 0).unwrap();
        let mut smp = Sampler::greedy();
        let mut parts = Parts::new(&tok);
        let feed = |t: u32, parts: &mut Parts, st: &mut Steer, smp: &mut Sampler| {
            let was = parts.part;
            parts.push(&tok, t, &mut |_, _| true);
            st.took(t, was, parts.part, smp, &tok);
        };
        feed(calls, &mut parts, &mut st, &mut smp);
        assert!(smp.limit.is_none());
        assert!(st.needs_plain(parts.part, 2));
        for &t in &name { feed(t, &mut parts, &mut st, &mut smp); }
        assert!(smp.limit.is_none());
        feed(args, &mut parts, &mut st, &mut smp);
        let lim = smp.limit.as_ref().expect("auto tool call must attach json_object grammar at [ARGS]");
        assert!(lim.eos.contains(&calls), "parallel=true must allow [TOOL_CALLS] after JSON closes");
        assert!(!lim.allows(calls), "must not allow [TOOL_CALLS] before JSON object closes");
        // After feeding a complete JSON object `{}`, both EOS and [TOOL_CALLS] become allowed.
        for &t in &tok.encode("{}").unwrap() { smp.limit.as_mut().unwrap().accept(t); }
        assert!(smp.limit.as_ref().unwrap().allows(calls), "must allow [TOOL_CALLS] once JSON object closes");
        // Second [TOOL_CALLS] clears the limit and re-arms [ARGS].
        feed(calls, &mut parts, &mut st, &mut smp);
        assert!(smp.limit.is_none());
        assert!(!st.in_call_args);

        // parallel=false: [TOOL_CALLS] must NOT be added to constraint eos.
        let mut st2 = Steer::for_request(&tok, &req(r#","parallel_tool_calls":false"#), 0).unwrap();
        let mut smp2 = Sampler::greedy();
        let mut parts2 = Parts::new(&tok);
        feed(calls, &mut parts2, &mut st2, &mut smp2);
        for &t in &name { feed(t, &mut parts2, &mut st2, &mut smp2); }
        feed(args, &mut parts2, &mut st2, &mut smp2);
        let lim2 = smp2.limit.as_ref().unwrap();
        assert!(!lim2.eos.contains(&calls), "parallel=false must not allow second [TOOL_CALLS]");
    }

    /// `decode`'s forcing without a model: the "model" prefers `script[i]` at step i (logit 10, the rest 0).
    fn steered(tok: &Tokenizer, steer: &mut Steer, smp: &mut Sampler, script: &[u32]) -> Vec<u32> {
        let mut parts = Parts::new(tok);
        if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
        let mut out = vec![];
        for (i, &want) in script.iter().enumerate() {
            let mut logits = vec![0f32; tok.vocab_size()];
            logits[want as usize] = 10.0;
            let t = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap() as u32,
            };
            out.push(t);
            let was = parts.part;
            parts.push(tok, t, &mut |_, _| true);
            steer.took(t, was, parts.part, smp, tok);
        }
        out
    }

    #[test]
    fn budget_and_tool_choice() {
        let tok = tekken();
        let id = |t: &str| tok.token_id(t).unwrap();
        let (think, end, calls, args, eos) = (id(THINK), id(THINK_END), id(CALLS), id(ARGS), 2);
        let words = tok.encode(" a b c d e f").unwrap();
        // the budget: three reasoning tokens, then [/THINK] forced and the answer goes on
        let script: Vec<u32> = [think].into_iter().chain(words.iter().copied()).collect();
        let out = steered(&tok, &mut Steer::new(&tok, 3), &mut Sampler::greedy(), &script);
        assert_eq!(out[..5], [think, words[0], words[1], words[2], end]);
        assert_eq!(out[5..], script[5..]);
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}},"required":["city"]}}}}}},{{"type":"function","function":{{"name":"ping","parameters":{{}}}}}}]{extra}}}"#).as_bytes()).unwrap();
        // a named function: after the think block its call starts, EOS held off before
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let script: Vec<u32> = [think, words[0], eos, end].into_iter().chain(std::iter::repeat_n(words[1], 8)).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        let name = tok.encode("get_weather").unwrap();
        assert_eq!(out[..2], [think, words[0]]);
        assert_ne!(out[2], eos, "EOS before the forced call");
        let at = out.iter().position(|&t| t == calls).expect("a call");
        assert_eq!(out[at + 1..at + 1 + name.len()], name[..]);
        assert_eq!(out[at + 1 + name.len()], args);
        // the arguments follow the function's schema: the grammar is in place, and a word is not a JSON object
        assert!(smp.limit.is_some());
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [words[0]].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        assert_eq!(out[0], calls, "no think block: the call starts at once");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        assert!(tok.decode(&out[1 + name.len() + 1..]).unwrap().trim_start().starts_with("{"));
        // "required": [TOOL_CALLS] forced, the name is the model's
        let q = req(r#","tool_choice":"required""#);
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [calls, words[1]]);
        // "none": the model cannot start a call; "auto": it may
        let q = req(r#","tool_choice":"none""#);
        assert_ne!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        let q = req("");
        assert_eq!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        // a sampler that does not take the argmax at step 0 (here a penalty on [THINK]) still starts the forced call,
        // and the reply does not run on with EOS banned
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        let script: Vec<u32> = [think].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[0], calls, "the sampler's pick at step 0 is the call");
        assert_eq!(out[1..1 + name.len()], name[..]);
        assert_eq!(out[1 + name.len()], args);
        // [TOOL_CALLS] right in the reasoning, without [/THINK]: the named call's name and [ARGS] still follow
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [think, words[0], calls].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[..3], [think, words[0], calls]);
        assert_eq!(out[3..3 + name.len()], name[..]);
        assert_eq!(out[3 + name.len()], args);
        assert!(smp.limit.is_some(), "the arguments' grammar is in place");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        // a continued reasoning: no call before the think block ends
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        st.think_open = true;
        let out = steered(&tok, &mut st, &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [words[0], words[1]]);
        // a name outside the tools is an error
        assert!(Steer::for_request(&tok, &req(r#","tool_choice":{"type":"function","function":{"name":"nope"}}"#), 0).is_err());
    }

    /// A grammar is decided on the first token the sampler takes, not on the argmax: a penalty on the argmax makes
    /// them differ.
    #[test]
    fn grammar_follows_the_sampled_first_token() {
        let tok = tekken();
        let think = tok.token_id(THINK).unwrap();
        let word = tok.encode(" a b c d e f").unwrap()[0];
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}"#).unwrap();
        let mut logits = vec![0f32; tok.vocab_size()];
        // argmax [THINK], penalised: the sampler takes another token, and the grammar holds for it and from then on
        (logits[think as usize], logits[word as usize]) = (10.0, 5.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        think_or_grammar(&mut smp, &tok, false);
        let t = smp.pick(&logits).unwrap() as u32;
        assert!(t != think && t != word, "the grammar refuses a word as the start of a JSON object");
        assert!(tok.decode(&[t]).unwrap().trim_start().starts_with('{'));
        let c = smp.limit.as_ref().unwrap();
        assert!(!c.waiting() && !c.allows(think));
        // argmax a word, penalised: the sampler takes [THINK], and the grammar waits for [/THINK]
        (logits[think as usize], logits[word as usize]) = (9.0, 10.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![word as usize]);
        think_or_grammar(&mut smp, &tok, false);
        assert_eq!(smp.pick(&logits).unwrap() as u32, think);
        let c = smp.limit.as_ref().unwrap();
        assert!(c.waiting() && c.allows(word));
    }

    /// As the main engine's server: DRY gets the breaker tokens, and the random state starts from the request's seed,
    /// else the server's, else the clock.
    #[test]
    fn request_sampler_as_the_main_engine() {
        let tok = tekken();
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes()).unwrap();
        let smp = request_sampler(&Sampler::greedy(), &req(r#","dry_multiplier":0.8"#), &tok, "nemochonk-test", None).unwrap();
        let nl = tok.encode("\n").unwrap();
        assert_eq!(smp.dry_breakers.len(), tok.vocab_size());
        assert!(smp.dry_breakers[nl[0] as usize] && !smp.dry_breakers[tok.encode(" a").unwrap()[0] as usize]);
        assert!(request_sampler(&Sampler::greedy(), &req(""), &tok, "nemochonk-test", None).unwrap().dry_breakers.is_empty());
        let rng = |extra: &str, seed: Option<u64>| request_sampler(&Sampler::greedy(), &req(extra), &tok, "nemochonk-test", seed).unwrap().rng;
        assert_ne!(rng("", None), rng("", None), "two requests without a seed draw the same");
        assert_eq!(rng("", Some(5)), rng("", Some(5)));
        assert_eq!(rng(r#","seed":7"#, Some(5)), crate::ops::seed(Some(7)));
    }

    /// The prompt of the GGUF's template tokenizes to what llama.cpp gives (ids from `llama-tokenize --ids`, one BOS
    /// from the `<s>` of the template). Needs the full vocabulary: skipped without it.
    #[test]
    fn rendered_prompt_tokenizes_with_one_bos() {
        let Some(tok) = tekken_full("rendered_prompt_tokenizes_with_one_bos") else { return };
        let text = render(&[Msg::new("system", "You are helpful."), Msg::new("user", "Hi")], &[], "low").unwrap();
        assert_eq!(tok.encode(&text).unwrap(), [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]);
    }

    #[test]
    fn read_pages_preserve_explicit_limits_and_other_tools() {
        let t = tools(r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer","exclusiveMinimum":0,"maximum":512,"default":400}}}}}]"#);
        assert_eq!(read_page_size(&t, 256), Some(256));
        assert_eq!(read_page_size(&t, 0), None);
        assert_eq!(read_page_size(&t, 513), None);
        assert!(dump(&paged_tools(&t, 256)[0]).contains("256 lines"));
        assert!(!dump(&t[0]).contains("256 lines"));
        assert!(!dump(&paged_tools(&t, 256)[0]).contains("400"));
        assert_eq!(read_page_size(&[], 256), None);
        let mut calls = vec![
            ("read_file".into(), r#"{"file_path":"a","offset":301}"#.into()),
            ("read_file".into(), r#"{"file_path":"a","limit":700}"#.into()),
            ("other".into(), r#"{"file_path":"a"}"#.into()),
        ];
        let before = calls.clone();
        page_reads(&mut calls, 256);
        assert_eq!(calls[0].1, r#"{"file_path": "a", "offset": 301, "limit": 256}"#);
        assert_eq!(calls[1..], before[1..]);
    }

    #[test]
    fn adaptive_plain_requires_a_local_win() {
        assert!(PlainProbe::candidate(100, 39., 32, 13));
        assert!(!PlainProbe::candidate(100, 45., 32, 13));
        assert!(!PlainProbe::candidate(80000, 31., 32, 17));
        assert!(PlainProbe::candidate(80000, 31., 32, 13));
        for (rate, expected) in [(31., false), (32., false), (35., true)] {
            let mut probe = PlainProbe { reference: 31., ..Default::default() };
            for _ in 0..7 { assert_eq!(probe.record(1. / rate), None); }
            assert_eq!(probe.record(1. / rate), Some(expected));
            assert!(!probe.active());
        }
    }

    #[test]
    fn prefix_cache_anchor_and_eviction() {
        let empty_gdn = || super::super::forward::GdnSnap::empty_for_test();
        let slot = |toks: Vec<u32>, anchor: bool| CacheSlot { toks, gdn: empty_gdn(), df: None, last_logits: None, anchor, last_used: 0 };
        let mut pc = PrefixCache { slots: vec![], max_slots: 3, max_bytes: 1 << 20, tick: 0, last_logits: None, side_enabled: true };
        pc.insert(slot(vec![1, 2, 3], true));
        pc.insert(slot(vec![1, 2, 3, 4], false));
        pc.insert(slot(vec![1, 2, 3, 4, 5], false));
        // Inserting a 4th slot evicts the oldest non-anchor ([1,2,3,4]), keeping the anchor ([1,2,3]).
        pc.insert(slot(vec![1, 2, 3, 6], false));
        assert_eq!(pc.slots.len(), 3);
        assert!(pc.has_anchor(&[1, 2, 3]));
        assert!(pc.best_match(&[1, 2, 3, 4, 5, 9], 10).is_some());
        let m_idx = pc.best_match(&[1, 2, 3, 4, 5, 9], 3).unwrap();
        assert_eq!(pc.slots[m_idx].toks, vec![1, 2, 3]);
        pc.invalidate_after(3);
        assert_eq!(pc.slots.len(), 1);
        assert!(pc.has_anchor(&[1, 2, 3]));
        let ids = [1, 2, 3];
        assert!(!pc.touch_exact(&ids, 3, false));
        pc.slots[0].last_logits = Some(vec![1.0]);
        assert!(!pc.touch_exact(&ids, 2, false));
        assert!(!pc.touch_exact(&[1, 2, 4], 3, false));
        assert!(!pc.touch_exact(&ids, 3, true));
        pc.slots[0].df = Some(super::super::dflash::DFlashSnap::fake_for_test(3, 0));
        let tick = pc.tick;
        assert!(pc.touch_exact(&ids, 3, true));
        assert_eq!(pc.slots[0].last_used, tick + 1);
        assert!(pc.has_anchor(&ids));
        assert_eq!(lcp_len(&[1, 2, 3, 9], &[1, 2, 4, 9]), 2);
    }

    #[test]
    fn steer_needs_plain_respects_budget_and_calls() {
        let tok = tekken();
        let mut s = Steer::new(&tok, 10);
        assert!(!s.needs_plain(Part::Think, 2));
        s.think_n = 8;
        assert!(s.needs_plain(Part::Think, 2));
        assert!(!s.needs_plain(Part::Text, 2));
        s.call = Some(vec![1]);
        assert!(s.needs_plain(Part::Text, 2));
    }

    #[test]
    fn anchor_prefix_len_accepts_short_user_turn() {
        let tok = tekken();
        let sys = "a b c d e f ".repeat(40);
        let msgs = [Msg::new("system", &sys), Msg::new("user", "hi")];
        let full = render(&msgs, &[], "high").unwrap();
        let ids = tok.encode(&full).unwrap();
        let a = anchor_prefix_len(&msgs, &[], "high", &tok, &ids);
        assert!(a >= 128 && a < ids.len(), "expected anchor in [128, {}), got {a}", ids.len());
    }

    #[test]
    fn suffix_verify_width_tracks_draft_max_and_caps_at_max_verify_nt() {
        let mut cfg = NgramConfig { types: vec![crate::ngram::SpecType::Suffix], ..NgramConfig::default() };
        assert_eq!(spec_snap_width(&cfg), super::super::memory::MAX_VERIFY_NT);
        cfg.draft_max = 3;
        assert_eq!(spec_snap_width(&cfg), 4);
        cfg.types.clear();
        assert_eq!(spec_snap_width(&cfg), 0);
    }

    #[test]
    fn short_add_preserves_pinned_top_tokens() {
        let mut ids = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for i in 0..HEAD_SHORT_CAP as u32 {
            short_add(&mut ids, &mut seen, i, HEAD_SHORT_PIN);
        }
        // Adding beyond cap evicts starting after HEAD_SHORT_PIN, keeping top seeded ids intact.
        short_add(&mut ids, &mut seen, HEAD_SHORT_CAP as u32 + 1, HEAD_SHORT_PIN);
        assert!(seen.contains(&0));
        assert!(seen.contains(&(HEAD_SHORT_PIN as u32 - 1)));
        assert!(!seen.contains(&(HEAD_SHORT_PIN as u32)));
        assert!(seen.contains(&(HEAD_SHORT_CAP as u32 + 1)));
    }

}

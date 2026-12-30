//! `rustingstrata generate|chat|serve` for NemoChonk Nano: the engine's sampler, the thinking budget and the
//! template's reasoning effort; the projections and resident experts on the GPU when it is open, the K/V and the
//! recurrent state kept across requests while the new prompt extends them.
//! Tool calls (`[TOOL_CALLS]name[ARGS]{..}`) go out as OpenAI `tool_calls`, `tool_choice` is enforced; images are refused.
use super::forward::NemoModel;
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

/// Samples up to `n` tokens after `logits`, stepping each through the model, with what `steer` forces; `piece` gets
/// each new piece of text with its part (see `Parts`) and returns false to stop. Returns the tokens and whether the
/// model ended the reply itself (EOS).
fn decode(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let base = smp.temp;
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    for i in 0..n {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() { smp.temp = smp.phase_temp(parts.part == Part::Think, base); }
        let next = match steer.next(i, parts.part, &mut logits) {
            Some(t) => { smp.note(t as usize); t }
            None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
        };
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        crate::term::decoded(1);
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) { return (out, false); }
        steer.took(next, was, parts.part, smp, tok);
        if i + 1 < n { logits = m.step(next); }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

fn copy_min() -> Option<usize> {
    std::env::var("STRATA_DFLASH_COPY_MIN").ok()?.parse().ok()
        .filter(|n| (2..=64).contains(n))
}

fn snap_width(blk: usize) -> usize {
    if copy_min().is_some() { blk.max(4) } else { blk }
}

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

#[allow(clippy::too_many_arguments)]
fn spec_decode(
    m: &mut NemoModel,
    df: &mut super::dflash::NemoDFlash,
    snap: &super::forward::VerifySnap,
    tok: &Tokenizer,
    smp: &mut Sampler,
    steer: &mut Steer,
    mut logits: Vec<f32>,
    n: usize,
    mut piece: impl FnMut(Part, &str) -> bool,
) -> Result<(Vec<u32>, bool, Drafted)> {
    use crate::deepseek::mat::dev;
    let eos = tok.eos_ids();
    let (mut parts, mut out) = (Parts::new(tok), Vec::new());
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    let blk: usize = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(4).clamp(2, df.block_size);
    let prof = std::env::var_os("STRATA_DFLASH_PROF").is_some();
    // A measured local plain-decode rate makes the decision portable. Once we
    // stop capturing taps, the draft KV is stale for the rest of this request.
    let plain_rate = std::env::var("STRATA_DFLASH_PLAIN_TPS").ok()
        .and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0);
    let mut fallback = false;
    let mut plain_steps = 0usize;
    if prof {
        crate::say!("dflash2: initial context {} tokens, draft KV limit {}", m.toks.len(), df.kv_cap);
    }
    let decode_start = std::time::Instant::now();
    let (mut rounds, mut tot_draft, mut tot_acc) = (0usize, 0usize, 0usize);
    let (mut t_draft, mut t_verify, mut t_rb, mut t_commit) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut v_submit, mut v_read, mut v_sample, mut v_bonus) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    let mut next = match steer.next(0, parts.part, &mut logits) {
        Some(t) => { smp.note(t as usize); t }
        None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
    };
    let mut head_short: Vec<u32> = Vec::with_capacity(HEAD_SHORT_CAP);
    let mut head_seen: std::collections::HashSet<u32> = std::collections::HashSet::with_capacity(HEAD_SHORT_CAP);
    if smp.temp > 0.0 {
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
    let copy_threshold = copy_min().filter(|_| pure_greedy && blk <= 4);
    let (mut copies, mut hits) = (0usize, 0usize);
    let can_spec = smp.presence == 0.0 && smp.frequency == 0.0
        && (smp.repeat - 1.0).abs() < 1e-6 && smp.dry_mult == 0.0 && smp.limit.is_none();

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
        // Compare complete rounds only. Require a 5% deficit to avoid switching
        // on timing noise. The next anchor already belongs to the target.
        if !fallback && rounds >= 16 && rounds % 8 == 0 && k_eff == blk - 1
            && let Some(rate) = plain_rate {
            let elapsed = t_draft + t_verify + t_rb + t_commit;
            fallback = ((rounds + tot_acc) as f64) < 0.95 * rate * elapsed;
            if prof && fallback {
                crate::say!("dflash2: switching to plain after {rounds} rounds (baseline {rate:.2} tok/s)");
            }
        }
        // Respect active steering constraints (forced tool calls, queued tokens, thinking budget cutoff, grammar).
        let steer_plain = steer.needs_plain(parts.part, blk);
        if k_eff == 0 || !can_spec || fallback || steer_plain || smp.limit.is_some() {
            logits = m.step(next);
            plain_steps += 1;
            next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
            };
            continue;
        }

        let t0 = std::time::Instant::now();
        let copied = copy_threshold.filter(|_| room >= 3 && n - i >= 3)
            .and_then(|min| copy_draft(&m.toks, next, min));
        let (draft, _qdists) = if let Some(ids) = copied {
            (ids.to_vec(), None)
        } else {
            if std::env::var_os("STRATA_DFLASH_SHORT_SORT").is_some() { head_short.sort_unstable(); }
            df.set_head_shortlist(&head_short);
            let d = d_arc.lock().unwrap();
            df.draft_block(&d, next, k_eff, |t, dst| m.embed_tok(t, dst), m.out_w(), smp)?
        };
        t_draft += t0.elapsed().as_secs_f64();

        // If tool_choice="none" banned a token that the drafter proposed, or if the drafter jumped into
        // tool-call arguments ([ARGS]) before grammar masking is attached, drop into exact single-token step.
        if steer.ban.is_some_and(|ban| draft.contains(&ban))
            || (steer.json_obj_g.is_some() && steer.ids[2].is_some_and(|a| draft.contains(&a)))
        {
            logits = m.step(next);
            plain_steps += 1;
            next = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
            };
            continue;
        }

        let k_eff = draft.len();
        let mut vtoks = Vec::with_capacity(k_eff + 1);
        vtoks.push(next);
        vtoks.extend_from_slice(&draft);
        let t1 = std::time::Instant::now();
        let use_argmax = pure_greedy && matches!(vtoks.len(), 2 | 4) && steer.ban.is_none();
        let (p0, fused_argmax) = if use_argmax {
            m.verify_block_argmax(&vtoks, snap, &df.target_layers)?
        } else {
            (m.verify_block(&vtoks, snap, &df.target_layers)?, false)
        };
        v_submit += t1.elapsed().as_secs_f64();
        let (n_match, corr) = if pure_greedy {
            let top1 = if fused_argmax {
                m.read_verify_argmax(snap, vtoks.len())?
                    .context("nemochonk verify: fused argmax returned None")?
            } else if steer.ban.is_some() {
                m.read_verify_logits_topk(snap, vtoks.len(), 2)?
                    .context("nemochonk verify: topk_rows returned None")?
            } else {
                m.read_verify_logits_topk(snap, vtoks.len(), 1)?
                    .context("nemochonk verify: topk_rows returned None")?
            };
            let stride = if steer.ban.is_some() && !fused_argmax { 2 } else { 1 };
            let pick_row = |j: usize| -> u32 {
                let row = &top1[j * stride..(j + 1) * stride];
                row.iter().find(|&&(id, _)| Some(id) != steer.ban).map_or(row[0].0, |&(id, _)| id)
            };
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
                    let res = if let Some(q_row) = _qdists.as_ref().and_then(|q| q.get(j)) {
                        smp.accept_filtered_dist(row, d_tok as usize, q_row)?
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
                    c = smp.pick_filtered(&rows[k_eff])? as u32;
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
                    let res = if let Some(q_row) = _qdists.as_ref().and_then(|q| q.get(j)) {
                        smp.accept_dist(row, d_tok as usize, q_row)?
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
                    c = smp.pick(&full[k_eff * nv..(k_eff + 1) * nv])? as u32;
                    v_bonus += tb.elapsed().as_secs_f64();
                }
            }
            v_sample += t_samp0.elapsed().as_secs_f64();
            (matched, c)
        };
        t_verify += t1.elapsed().as_secs_f64();

        if smp.temp > 0.0 {
            short_add(&mut head_short, &mut head_seen, next, HEAD_SHORT_PIN);
            short_add(&mut head_short, &mut head_seen, corr, HEAD_SHORT_PIN);
            for &dt in &draft { short_add(&mut head_short, &mut head_seen, dt, HEAD_SHORT_PIN); }
        }
        let accepted = n_match + 1;
        let t2 = std::time::Instant::now();
        m.rollback_verify(snap, p0, accepted);
        t_rb += t2.elapsed().as_secs_f64();

        let t3 = std::time::Instant::now();
        {
            let d = d_arc.lock().unwrap();
            df.commit_ctx_dev(&d, snap.taps_addr(), accepted)?;
        }
        t_commit += t3.elapsed().as_secs_f64();

        rounds += 1;
        tot_draft += k_eff;
        tot_acc += n_match;
        if copied.is_some() {
            copies += 1;
            hits += n_match;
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
        let tot_ms = (t_draft + t_verify + t_rb + t_commit) * 1e3;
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
    let _ = stop_by_piece;
    Ok((out, eof, (tot_draft, tot_acc)))
}

/// Supported prompt limit used by `generate`, `chat` and `serve`: the configured context
/// capped at the accounted host K/V row limit (`memory::host_kv_rows`, 262,144 rows). The
/// trained context (`cfg.n_ctx == 1,048,576` when `--ctx` is omitted) is not reachable by the
/// host K/V cache, so callers must validate against this bound to avoid an attention panic.
pub(crate) fn supported_context(cfg: &super::NemoConfig) -> usize { super::memory::host_kv_rows(cfg) }

/// `rustingstrata generate`: raw prompt (no template, BOS in front), sampled with `smp`, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize, mut smp: Sampler, draft: Option<&Gguf>) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new_with_draft(g, draft.is_some())?;
    let max_ctx = supported_context(&m.cfg);
    let ids = tok.encode_special(prompt, true)?;
    ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let out = if let Some(dg) = draft {
        let kv_cap = max_ctx;
        let mut df = super::dflash::NemoDFlash::load(dg, m.cfg.n_embd, m.cfg.n_vocab, kv_cap)?;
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
        let snap = m.init_verify_snap(snap_width(blk), df.target_layers.len())?;
        let taps = df.target_layers.clone();
        let logits = m.prefill_with_taps(&ids, &taps, |d, addr, nt| df.commit_prompt(d, addr, nt, ids.len()))?;
        let (out, _, _) = spec_decode(&mut m, &mut df, &snap, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s))?;
        out
    } else {
        let logits = m.prefill(&ids);
        let (out, _) = decode(&mut m, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s));
        out
    };
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

/// `rustingstrata chat`: the first turn renders the template, later turns add the end of the reply and the next user
/// turn to the cache. Reasoning prints dimmed in brackets; `budget` caps it.
pub fn chat(g: &Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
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
        decode(&mut m, &tok, &mut turn, &mut Steer::new(&tok, budget), logits, n.min(left), |p, s| {
            if p != last {
                let on = crate::term::out();
                print!("{}", match (last, p) {
                    (_, Part::Think) => if on { "\x1b[2m[" } else { "[" },
                    (Part::Think, _) => if on { "]\x1b[0m\n" } else { "]\n" },
                    _ => "\n",
                });
                last = p;
            }
            show(s)
        });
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
struct CacheSlot {
    toks: Vec<u32>,
    gdn: super::forward::GdnSnap,
    df: Option<super::dflash::DFlashSnap>,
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
struct PrefixCache {
    slots: Vec<CacheSlot>,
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

/// Saved state of a long conversation while a short side request (title/smart_approve) borrows the GPU.
struct SideBackup {
    toks: Vec<u32>,
    dev_rows: usize,
    gdn: super::forward::GdnSnap,
    kv: super::forward::KvBackup,
    df: Option<super::dflash::DFlashSnap>,
    last_logits: Option<(Vec<u32>, Vec<f32>)>,
}

const PARK_MIN_TOKS: usize = 1024;
const PARK_ANCHOR_MAX_TOKS: usize = 16384;
const PARK_LONG_TOKS: usize = 10240;
const PARK_KV_ROW_BYTES_F16: usize = 10_240;
const PARK_KV_ROW_BYTES_F32: usize = 20_480;
const PARK_HEADROOM_BYTES: usize = 2usize << 30;
const PARK_DISK_HEADROOM_BYTES: u64 = 2u64 << 30;
const PARK_MAGIC: &[u8; 8] = b"NMPARK01";
const PARK_VERSION: u32 = 1;

/// Full session state (target KV + GDN + optional DFlash2 ring) parked in host RAM (or spilled to NVMe)
/// so switching between a long root agent and multiple concurrent subagents takes milliseconds instead of re-prefilling.
struct ParkedSession {
    toks: Vec<u32>,
    kv: super::forward::KvBackup,
    gdn: super::forward::GdnSnap,
    df: Option<super::dflash::DFlashSnap>,
    last_logits: Option<Vec<f32>>,
    /// Optional earlier checkpoint (e.g. pre-decode prompt boundary) sharing the same `kv`.
    /// Catches clients that re-serialize assistant replies or strip trailing thinking on the next turn.
    fallback: Option<(usize, super::forward::GdnSnap, Option<super::dflash::DFlashSnap>)>,
    anchor: bool,
    last_used: u64,
}

impl ParkedSession {
    fn byte_len(&self) -> usize {
        self.toks.len() * 4
            + self.kv.byte_len()
            + self.gdn.byte_len()
            + self.df.as_ref().map_or(0, |d| d.byte_len())
            + self.last_logits.as_ref().map_or(0, |l| l.len() * 4)
            + self.fallback.as_ref().map_or(0, |(_, g, d)| g.byte_len() + d.as_ref().map_or(0, |x| x.byte_len()))
    }
}

/// Lightweight in-RAM index entry for a parked session spilled to NVMe.
struct DiskParkedMeta {
    path: std::path::PathBuf,
    toks: Vec<u32>,
    kv_rows: usize,
    has_last_logits: bool,
    fallback_len: Option<usize>,
    disk_bytes: usize,
    anchor: bool,
    last_used: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParkLoc {
    Ram(usize),
    Disk(usize),
}

/// Fast chunk-boundary-independent 64-bit streaming hash for parked-session disk checksums.
struct FastHash64 {
    h: u64,
    len: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl FastHash64 {
    fn new() -> Self {
        Self { h: 0x243f6a8885a308d3, len: 0, tail: [0; 8], tail_len: 0 }
    }
    #[inline]
    fn mix_word(&mut self, w: u64) {
        let mut x = w.wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        self.h = (self.h ^ x).rotate_left(27).wrapping_mul(0x94d049bb133111eb);
    }
    fn update(&mut self, mut bytes: &[u8]) {
        self.len = self.len.saturating_add(bytes.len() as u64);
        if self.tail_len > 0 {
            let take = (8 - self.tail_len).min(bytes.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&bytes[..take]);
            self.tail_len += take;
            bytes = &bytes[take..];
            if self.tail_len == 8 {
                let w = u64::from_le_bytes(self.tail);
                self.tail_len = 0;
                self.mix_word(w);
            }
        }
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.mix_word(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }
    fn finish(mut self) -> u64 {
        if self.tail_len > 0 {
            self.tail[self.tail_len..].fill(0);
            self.mix_word(u64::from_le_bytes(self.tail));
        }
        self.mix_word(self.len);
        self.h ^ (self.h >> 32)
    }
}

struct HashWriter<W> {
    inner: W,
    hasher: FastHash64,
}

impl<W: std::io::Write> std::io::Write for HashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> { self.inner.flush() }
}

struct HashReader<R> {
    inner: R,
    hasher: FastHash64,
}

impl<R: std::io::Read> std::io::Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

fn write_u32_slice(w: &mut impl std::io::Write, s: &[u32]) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes)
}

fn read_u32_vec(r: &mut impl std::io::Read, max_len: usize) -> std::io::Result<Vec<u32>> {
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let n = u64::from_le_bytes(b8) as usize;
    if n > max_len { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "vec length exceeds cap")); }
    let mut v = vec![0u32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn write_f32_slice(w: &mut impl std::io::Write, s: &[f32]) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes)
}

fn read_f32_vec(r: &mut impl std::io::Read, max_len: usize) -> std::io::Result<Vec<f32>> {
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let n = u64::from_le_bytes(b8) as usize;
    if n > max_len { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "logits length exceeds cap")); }
    let mut v = vec![0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn write_parked_file(path: &std::path::Path, ps: &ParkedSession, compat_hash: u64) -> std::io::Result<usize> {
    use std::io::Write;
    let tmp = path.with_extension("park.tmp");
    let res = (|| -> std::io::Result<usize> {
        let f = std::fs::File::create(&tmp)?;
        let mut hw = HashWriter { inner: std::io::BufWriter::with_capacity(1 << 20, f), hasher: FastHash64::new() };
        hw.write_all(PARK_MAGIC)?;
        hw.write_all(&PARK_VERSION.to_le_bytes())?;
        hw.write_all(&compat_hash.to_le_bytes())?;
        let flags = [
            u8::from(ps.anchor),
            u8::from(ps.df.is_some()),
            u8::from(ps.last_logits.is_some()),
            u8::from(ps.fallback.is_some()),
        ];
        hw.write_all(&flags)?;
        hw.write_all(&(ps.kv.rows as u64).to_le_bytes())?;
        write_u32_slice(&mut hw, &ps.toks)?;
        ps.kv.write_to(&mut hw)?;
        ps.gdn.write_to(&mut hw)?;
        if let Some(d) = &ps.df { d.write_to(&mut hw)?; }
        if let Some(lg) = &ps.last_logits { write_f32_slice(&mut hw, lg)?; }
        if let Some((fb_len, fg, fd)) = &ps.fallback {
            hw.write_all(&(*fb_len as u64).to_le_bytes())?;
            fg.write_to(&mut hw)?;
            hw.write_all(&[u8::from(fd.is_some())])?;
            if let Some(d) = fd { d.write_to(&mut hw)?; }
        }
        let payload_len = hw.hasher.len;
        let digest = hw.hasher.finish();
        let mut w = hw.inner;
        w.write_all(&payload_len.to_le_bytes())?;
        w.write_all(&digest.to_le_bytes())?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)?;
        Ok(payload_len.saturating_add(16) as usize)
    })();
    if res.is_err() { let _ = std::fs::remove_file(&tmp); }
    res
}

fn read_parked_file(path: &std::path::Path, expect_compat: u64, last_used: u64) -> std::io::Result<ParkedSession> {
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut hr = HashReader { inner: std::io::BufReader::with_capacity(1 << 20, f), hasher: FastHash64::new() };
    let mut magic = [0u8; 8];
    hr.read_exact(&mut magic)?;
    if &magic != PARK_MAGIC { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad park magic")); }
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    hr.read_exact(&mut b4)?;
    if u32::from_le_bytes(b4) != PARK_VERSION {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported park version"));
    }
    hr.read_exact(&mut b8)?;
    if u64::from_le_bytes(b8) != expect_compat {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "park compatibility mismatch"));
    }
    let mut flags = [0u8; 4];
    hr.read_exact(&mut flags)?;
    let (anchor, has_df, has_logits, has_fb) = (flags[0] == 1, flags[1] == 1, flags[2] == 1, flags[3] == 1);
    if flags.iter().any(|&v| v > 1) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid park flags"));
    }
    hr.read_exact(&mut b8)?;
    let kv_rows_hdr = u64::from_le_bytes(b8) as usize;
    let toks = read_u32_vec(&mut hr, 1 << 20)?;
    let kv = super::forward::KvBackup::read_from(&mut hr)?;
    if kv.rows != kv_rows_hdr || kv.rows < toks.len() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "inconsistent park kv rows"));
    }
    let gdn = super::forward::GdnSnap::read_from(&mut hr)?;
    let df = if has_df { Some(super::dflash::DFlashSnap::read_from(&mut hr)?) } else { None };
    let last_logits = if has_logits { Some(read_f32_vec(&mut hr, 1 << 20)?) } else { None };
    let fallback = if has_fb {
        hr.read_exact(&mut b8)?;
        let fb_len = u64::from_le_bytes(b8) as usize;
        let fg = super::forward::GdnSnap::read_from(&mut hr)?;
        let mut b1 = [0u8; 1];
        hr.read_exact(&mut b1)?;
        let fd = match b1[0] {
            0 => None,
            1 => Some(super::dflash::DFlashSnap::read_from(&mut hr)?),
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid fallback df tag")),
        };
        if fb_len == 0 || fb_len > toks.len() || fb_len > kv.rows {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid fallback length"));
        }
        Some((fb_len, fg, fd))
    } else {
        None
    };
    let actual_len = hr.hasher.len;
    let actual_digest = hr.hasher.finish();
    let mut r = hr.inner;
    r.read_exact(&mut b8)?;
    let expect_len = u64::from_le_bytes(b8);
    r.read_exact(&mut b8)?;
    let expect_digest = u64::from_le_bytes(b8);
    if actual_len != expect_len || actual_digest != expect_digest {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "park checksum mismatch"));
    }
    Ok(ParkedSession { toks, kv, gdn, df, last_logits, fallback, anchor, last_used })
}

fn default_park_base_dir() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_NEMO_PARK_DIR").filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(p));
    }
    if let Some(xdg) = std::env::var_os("XDG_STATE_HOME").filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(xdg).join("rustingstrata/park"));
    }
    std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/state/rustingstrata/park"))
}

fn prune_stale_park_dirs(base: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(base) else { return };
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("pid-") else { continue };
        let Some((pid_s, _)) = rest.split_once('-') else { continue };
        let Ok(pid) = pid_s.parse::<u32>() else { continue };
        if pid == std::process::id() { continue; }
        let proc_dir = std::path::PathBuf::from(format!("/proc/{pid}"));
        if !proc_dir.exists() {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

fn disk_free_bytes(dir: &std::path::Path) -> Option<u64> {
    let out = std::process::Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(dir)
        .output()
        .ok()?;
    if !out.status.success() { return None; }
    let txt = String::from_utf8_lossy(&out.stdout);
    txt.lines().last()?.trim().parse::<u64>().ok()
}

fn park_compat_hash(
    model_name: &str,
    cfg: &super::NemoConfig,
    max_ctx: usize,
    kv_f16: Option<bool>,
    df: Option<&super::dflash::NemoDFlash>,
) -> u64 {
    let mut h = FastHash64::new();
    h.update(model_name.as_bytes());
    for v in [
        cfg.n_layer as u64, cfg.n_embd as u64, cfg.head_dim as u64,
        cfg.idx_dim as u64, cfg.n_vocab as u64, max_ctx as u64,
        kv_f16.map_or(2, u64::from),
    ] {
        h.update(&v.to_le_bytes());
    }
    if let Some(d) = df {
        let (nl, ring, kv_w, df_f16) = d.compat_tag();
        for v in [1u64, nl as u64, ring as u64, kv_w as u64, u64::from(df_f16)] {
            h.update(&v.to_le_bytes());
        }
    } else {
        h.update(&0u64.to_le_bytes());
    }
    h.finish()
}

/// Eviction tier for parked sessions: short non-anchors (0) < long root sessions (1) < anchors (2).
fn park_tier_raw(anchor: bool, len: usize) -> u8 {
    if anchor { 2 } else if len >= PARK_LONG_TOKS { 1 } else { 0 }
}

/// Two-tier bounded pool of parked sessions: hot host RAM with atomic, checksummed NVMe spillover.
struct ParkedSessions {
    ram: Vec<ParkedSession>,
    disk: Vec<DiskParkedMeta>,
    max_slots: usize,
    max_bytes: usize,
    disk_dir: Option<std::path::PathBuf>,
    max_disk_slots: usize,
    max_disk_bytes: usize,
    compat_hash: u64,
    tick: u64,
    next_file_id: u64,
}

impl Drop for ParkedSessions {
    fn drop(&mut self) {
        if let Some(dir) = &self.disk_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

impl ParkedSessions {
    fn from_env(compat_hash: u64, boot_ns: u128) -> Self {
        let max_slots = std::env::var("STRATA_NEMO_PARK_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let max_mb: usize = std::env::var("STRATA_NEMO_PARK_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let max_disk_slots = std::env::var("STRATA_NEMO_PARK_DISK_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
        let max_disk_gb: usize = std::env::var("STRATA_NEMO_PARK_DISK_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let disk_dir = if max_disk_slots > 0 && max_disk_gb > 0 {
            default_park_base_dir().and_then(|base| {
                if std::fs::create_dir_all(&base).is_err() { return None; }
                prune_stale_park_dirs(&base);
                let run_dir = base.join(format!("pid-{}-{boot_ns:x}", std::process::id()));
                std::fs::create_dir_all(&run_dir).ok()?;
                Some(run_dir)
            })
        } else {
            None
        };
        Self {
            ram: Vec::new(),
            disk: Vec::new(),
            max_slots,
            max_bytes: max_mb.saturating_mul(1 << 20),
            disk_dir,
            max_disk_slots,
            max_disk_bytes: max_disk_gb.saturating_mul(1 << 30),
            compat_hash,
            tick: 0,
            next_file_id: 0,
        }
    }

    fn ram_enabled(&self) -> bool { self.max_slots > 0 && self.max_bytes > 0 }
    fn disk_enabled(&self) -> bool { self.disk_dir.is_some() && self.max_disk_slots > 0 && self.max_disk_bytes > 0 }
    fn enabled(&self) -> bool { self.ram_enabled() || self.disk_enabled() }

    fn ram_bytes(&self) -> usize { self.ram.iter().map(ParkedSession::byte_len).sum() }
    fn disk_bytes(&self) -> usize { self.disk.iter().map(|d| d.disk_bytes).sum() }
    fn total_mb(&self) -> usize { self.ram_bytes() / (1 << 20) }
    fn disk_mb(&self) -> usize { self.disk_bytes() / (1 << 20) }

    fn has_anchor(&self, toks: &[u32]) -> bool {
        self.ram.iter().any(|s| s.anchor && s.toks == toks)
            || self.disk.iter().any(|s| s.anchor && s.toks == toks)
    }

    /// Longest prefix match across RAM and NVMe tiers (checking both full `toks` and `fallback`).
    /// Never returns an exact-length match (`n == ids.len()`) unless `last_logits` is present.
    /// Prefers longer match -> non-fallback -> RAM over Disk -> most recently used.
    fn peek_best_match(&self, ids: &[u32]) -> Option<(ParkLoc, usize, bool)> {
        let mut best: Option<(ParkLoc, usize, bool, bool, u64)> = None;
        let consider = |best: &mut Option<(ParkLoc, usize, bool, bool, u64)>, loc: ParkLoc, len: usize, fb: bool, is_ram: bool, used: u64| {
            let better = match *best {
                None => true,
                Some((_, blen, bfb, bram, bused)) => (len, !fb, is_ram, used) > (blen, !bfb, bram, bused),
            };
            if better { *best = Some((loc, len, fb, is_ram, used)); }
        };
        for (idx, s) in self.ram.iter().enumerate() {
            let n = s.toks.len();
            if n > 0 && n <= ids.len() && n <= s.kv.rows && (n < ids.len() || s.last_logits.is_some()) && ids[..n] == s.toks[..] {
                consider(&mut best, ParkLoc::Ram(idx), n, false, true, s.last_used);
            }
            if let Some((fb_len, _, _)) = s.fallback.as_ref() {
                let fn_ = *fb_len;
                if fn_ > 0 && fn_ < ids.len() && fn_ <= s.kv.rows && fn_ <= s.toks.len() && ids[..fn_] == s.toks[..fn_] {
                    consider(&mut best, ParkLoc::Ram(idx), fn_, true, true, s.last_used);
                }
            }
        }
        for (idx, d) in self.disk.iter().enumerate() {
            let n = d.toks.len();
            if n > 0 && n <= ids.len() && n <= d.kv_rows && (n < ids.len() || d.has_last_logits) && ids[..n] == d.toks[..] {
                consider(&mut best, ParkLoc::Disk(idx), n, false, false, d.last_used);
            }
            if let Some(fn_) = d.fallback_len {
                if fn_ > 0 && fn_ < ids.len() && fn_ <= d.kv_rows && fn_ <= d.toks.len() && ids[..fn_] == d.toks[..fn_] {
                    consider(&mut best, ParkLoc::Disk(idx), fn_, true, false, d.last_used);
                }
            }
        }
        best.map(|(loc, len, fb, _, _)| (loc, len, fb))
    }

    fn touch(&mut self, loc: ParkLoc) {
        self.tick += 1;
        match loc {
            ParkLoc::Ram(i) => self.ram[i].last_used = self.tick,
            ParkLoc::Disk(i) => self.disk[i].last_used = self.tick,
        }
    }

    fn remove_disk(&mut self, idx: usize) {
        let meta = self.disk.remove(idx);
        let _ = std::fs::remove_file(&meta.path);
    }

    fn spill_ram_idx_to_disk(&mut self, ram_idx: usize) -> bool {
        if !self.disk_enabled() { return false; }
        let ps = self.ram.remove(ram_idx);
        let ok = self.insert_disk(ps);
        if !ok {
            crate::detail!("nemochonk cache: failed to spill evicted RAM session to NVMe");
        }
        ok
    }

    /// Free enough RAM parked sessions (spilling to NVMe if enabled) so live `MemAvailable` can cover `need_bytes`.
    fn free_ram_for(&mut self, need_bytes: usize) {
        if !self.disk_enabled() || self.ram.is_empty() { return; }
        let target = need_bytes.saturating_add(PARK_HEADROOM_BYTES);
        while !self.ram.is_empty() {
            let Some(avail) = crate::deepseek::mat::dev::mem_available_opt() else { break };
            if avail >= target { break; }
            let Some((victim, _)) = self.ram.iter().enumerate()
                .min_by_key(|(_, s)| (park_tier_raw(s.anchor, s.toks.len()), s.last_used))
            else { break };
            let vlen = self.ram[victim].toks.len();
            let ps = self.ram.remove(victim);
            if !self.insert_disk(ps) {
                crate::say!("nemochonk cache: stopped spilling {vlen}-tok session to NVMe (disk unavailable/full)");
                break;
            }
        }
    }

    /// Dry-run victim selection: returns `Some(indices_to_remove)` only if evicting eligible entries
    /// frees enough slots and bytes for `add_bytes`; otherwise returns `None` without mutating anything.
    fn plan_evictions(
        items: &[(u8, u64, usize)], // (tier, last_used, byte_len)
        max_slots: usize,
        max_bytes: usize,
        cur_bytes: usize,
        add_bytes: usize,
        allow_higher_tier: bool,
        new_tier: u8,
    ) -> Option<Vec<usize>> {
        if add_bytes > max_bytes || max_slots == 0 { return None; }
        let mut cur_slots = items.len();
        let mut bytes = cur_bytes;
        let mut order: Vec<usize> = items.iter().enumerate()
            .filter(|(_, (t, _, _))| allow_higher_tier || *t <= new_tier)
            .map(|(i, _)| i)
            .collect();
        order.sort_by_key(|&i| (items[i].0, items[i].1));
        let mut victims = Vec::new();
        for idx in order {
            if cur_slots < max_slots && bytes.saturating_add(add_bytes) <= max_bytes { break; }
            cur_slots -= 1;
            bytes = bytes.saturating_sub(items[idx].2);
            victims.push(idx);
        }
        if cur_slots < max_slots && bytes.saturating_add(add_bytes) <= max_bytes {
            victims.sort_unstable_by(|a, b| b.cmp(a));
            Some(victims)
        } else {
            None
        }
    }

    fn insert_disk(&mut self, mut ps: ParkedSession) -> bool {
        let Some(dir) = self.disk_dir.clone() else { return false };
        if !self.disk_enabled() { return false; }
        let sb = ps.byte_len();
        if sb > self.max_disk_bytes { return false; }

        if let Some(pos) = self.disk.iter().position(|s| s.toks == ps.toks) {
            ps.anchor |= self.disk[pos].anchor;
            self.remove_disk(pos);
        }
        if !ps.anchor {
            let mut rm: Vec<usize> = self.disk.iter().enumerate()
                .filter(|(_, s)| !s.anchor && ps.toks.len() > s.toks.len() && ps.toks.starts_with(&s.toks))
                .map(|(i, _)| i)
                .collect();
            rm.sort_unstable_by(|a, b| b.cmp(a));
            for i in rm { self.remove_disk(i); }
        }

        let new_tier = park_tier_raw(ps.anchor, ps.toks.len());
        let meta_items: Vec<(u8, u64, usize)> = self.disk.iter()
            .map(|d| (park_tier_raw(d.anchor, d.toks.len()), d.last_used, d.disk_bytes))
            .collect();
        let Some(victims) = Self::plan_evictions(
            &meta_items, self.max_disk_slots, self.max_disk_bytes, self.disk_bytes(), sb, new_tier >= 1, new_tier,
        ) else {
            crate::say!("nemochonk cache: disk park pool full ({} MiB / {} MiB); skipping {}-tok session",
                self.disk_mb(), self.max_disk_bytes / (1 << 20), ps.toks.len());
            return false;
        };
        let free_reclaim: u64 = victims.iter().map(|&i| self.disk[i].disk_bytes as u64).sum();
        if let Some(free) = disk_free_bytes(&dir)
            && free.saturating_add(free_reclaim) < (sb as u64).saturating_add(PARK_DISK_HEADROOM_BYTES)
        {
            crate::say!("nemochonk cache: low disk space ({} MiB free); skipping spill of {}-tok session",
                free / (1 << 20), ps.toks.len());
            return false;
        }
        for i in victims { self.remove_disk(i); }

        self.next_file_id += 1;
        let path = dir.join(format!("s-{:06}.park", self.next_file_id));
        let disk_bytes = match write_parked_file(&path, &ps, self.compat_hash) {
            Ok(n) => n,
            Err(e) => {
                crate::say!("nemochonk cache: failed writing {} ({e}); skipping disk spill", path.display());
                return false;
            }
        };
        self.tick += 1;
        let used = if ps.last_used > 0 { ps.last_used } else { self.tick };
        self.disk.push(DiskParkedMeta {
            path,
            toks: ps.toks,
            kv_rows: ps.kv.rows,
            has_last_logits: ps.last_logits.is_some(),
            fallback_len: ps.fallback.as_ref().map(|(l, _, _)| *l),
            disk_bytes,
            anchor: ps.anchor,
            last_used: used,
        });
        true
    }

    fn insert(&mut self, mut ps: ParkedSession) -> bool {
        if !self.enabled() { return false; }
        let sb = ps.byte_len();

        // Deduplicate exact match across both tiers.
        if let Some(pos) = self.ram.iter().position(|s| s.toks == ps.toks) {
            self.tick += 1;
            ps.last_used = self.tick;
            ps.anchor |= self.ram[pos].anchor;
            self.ram[pos] = ps;
            return true;
        }
        if let Some(pos) = self.disk.iter().position(|s| s.toks == ps.toks) {
            ps.anchor |= self.disk[pos].anchor;
            self.remove_disk(pos);
        }
        // Replace any strictly shorter non-anchor prefix of the same growing conversation across both tiers.
        if !ps.anchor {
            self.ram.retain(|s| s.anchor || !(ps.toks.len() > s.toks.len() && ps.toks.starts_with(&s.toks)));
            let mut rm: Vec<usize> = self.disk.iter().enumerate()
                .filter(|(_, s)| !s.anchor && ps.toks.len() > s.toks.len() && ps.toks.starts_with(&s.toks))
                .map(|(i, _)| i)
                .collect();
            rm.sort_unstable_by(|a, b| b.cmp(a));
            for i in rm { self.remove_disk(i); }
        }

        self.tick += 1;
        ps.last_used = self.tick;

        // If too large for RAM tier, spill directly to NVMe.
        if !self.ram_enabled() || sb > self.max_bytes {
            return self.insert_disk(ps);
        }

        let new_tier = park_tier_raw(ps.anchor, ps.toks.len());
        let ram_items: Vec<(u8, u64, usize)> = self.ram.iter()
            .map(|s| (park_tier_raw(s.anchor, s.toks.len()), s.last_used, s.byte_len()))
            .collect();
        // With disk spillover enabled, any LRU victim can safely spill to NVMe without data loss.
        // Without disk, dry-run strictly prevents deleting anything unless eligible victims free enough bytes.
        let allow_higher = self.disk_enabled();
        let Some(victims) = Self::plan_evictions(
            &ram_items, self.max_slots, self.max_bytes, self.ram_bytes(), sb, allow_higher, new_tier,
        ) else {
            return false;
        };
        for i in victims {
            if self.disk_enabled() {
                let _ = self.spill_ram_idx_to_disk(i);
            } else {
                self.ram.remove(i);
            }
        }
        self.ram.push(ps);
        true
    }
}

/// Capture the full live model + optional DFlash2 state into a `ParkedSession` if RAM headroom allows.
fn capture_parked(
    m: &NemoModel,
    df: Option<&super::dflash::NemoDFlash>,
    pcache: Option<&PrefixCache>,
    parked: Option<&mut ParkedSessions>,
    last_logits: Option<Vec<f32>>,
    anchor: bool,
) -> Option<ParkedSession> {
    if !m.can_prefix_cache() || m.toks.len() < PARK_MIN_TOKS || m.kv_prefix_len() < m.toks.len() {
        return None;
    }
    let rows = m.toks.len();
    let row_bytes = if m.kv_f16() == Some(false) { PARK_KV_ROW_BYTES_F32 } else { PARK_KV_ROW_BYTES_F16 };
    let est_bytes = rows.saturating_mul(row_bytes) + (32 << 20) + usize::from(df.is_some()) * (48 << 20);
    if let Some(pool) = parked {
        pool.free_ram_for(est_bytes);
    }
    if let Some(avail) = crate::deepseek::mat::dev::mem_available_opt()
        && avail < est_bytes.saturating_add(PARK_HEADROOM_BYTES)
    {
        crate::say!("nemochonk cache: skipped parking {rows}-tok session (avail {} MiB, need {} MiB + 2 GiB headroom)",
            avail / (1 << 20), est_bytes / (1 << 20));
        return None;
    }
    let gdn = m.save_gdn_snap()?;
    let kv = m.save_kv_prefix(rows)?;
    if kv.rows < rows { return None; }
    let df_snap = if let Some(d) = df && d.pos == rows {
        crate::deepseek::mat::dev::get().and_then(|arc| d.save_snap(&arc.lock().unwrap()).ok())
    } else { None };
    let fallback = if !anchor {
        pcache.and_then(|pc| {
            pc.slots.iter()
                .filter(|s| s.toks.len() < rows && s.toks.len() >= 128 && m.toks.starts_with(&s.toks))
                .max_by_key(|s| s.toks.len())
                .map(|s| (s.toks.len(), s.gdn.clone(), s.df.clone()))
        })
    } else {
        None
    };
    Some(ParkedSession { toks: m.toks.clone(), kv, gdn, df: df_snap, last_logits, fallback, anchor, last_used: 0 })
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
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize, think_default: bool, draft: Option<&'a Gguf>) -> Result<crate::serve::Own<'a>> {
    serve_with_stats(g, tok, name, smp, seed, budget, think_default, draft, None)
}

/// Like `serve`, also updating `stats` with live prefill progress and decode token counts for `/api/stats`.
#[allow(clippy::too_many_arguments)]
pub fn serve_with_stats<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize, think_default: bool, draft: Option<&'a Gguf>, stats: Option<std::sync::Arc<std::sync::Mutex<crate::serve::Stats>>>) -> Result<crate::serve::Own<'a>> {
    use serde_json::json;
    gpu_defaults();
    let mut m = NemoModel::new_with_draft(g, draft.is_some())?;
    // Compute the supported host K/V bound before the warm-up probe and cap/skip it, so a small
    // `--ctx` (for example 256 with the 512-token probe) cannot hit the prefill panic boundary.
    let max_ctx = supported_context(&m.cfg);
    crate::serve::warm_up_with_limit(tok, max_ctx, |ids| { m.prefill(ids); m.reset(); })?;
    m.hold_experts();
    // The drafter is loaded here with the target and lives as long as it: the target keeps advancing its context.
    let mut df = match draft {
        Some(dg) => {
            let mut df = super::dflash::NemoDFlash::load(dg, m.cfg.n_embd, m.cfg.n_vocab, max_ctx)?;
            df.configure_mask_env(g)?;
            Some(df)
        }
        None => None,
    };
    let snap = match df.as_ref() {
        Some(d) => {
            let blk: usize = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or(4).clamp(2, d.block_size);
            Some(m.init_verify_snap(snap_width(blk), d.target_layers.len())?)
        }
        None => None,
    };
    let boot_ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let mut pcache = PrefixCache::from_env();
    let compat = park_compat_hash(name, &m.cfg, max_ctx, m.kv_f16(), df.as_ref());
    let mut parked = ParkedSessions::from_env(compat, boot_ns);
    if parked.disk_enabled() {
        crate::say!("nemochonk cache: parked sessions RAM={} MiB (slots={}), NVMe={} GiB (slots={}, dir={})",
            parked.max_bytes / (1 << 20), parked.max_slots,
            parked.max_disk_bytes / (1 << 30), parked.max_disk_slots,
            parked.disk_dir.as_ref().unwrap().display());
    }
    let mut req_seq: u64 = 0;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut smp = request_sampler(&smp, q, tok, name, seed)?;
        let mut steer = Steer::for_request(tok, q, budget)?;
        let eff = effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref());
        let text = render(&q.messages, &q.tools, eff)?;
        steer.think_open = continues_thinking(&q.messages);
        let ids = tok.encode(&text).ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        req_seq = req_seq.wrapping_add(1);
        let resp_id = format!("chatcmpl-{boot_ns:x}-{req_seq}");
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let t = std::time::Instant::now();

        // Check if this is a short side request (e.g. Vibe title / smart_approve / prompt_suggestion)
        // that does not share a prefix with a much longer live session. Back up only the KV rows it will
        // touch so the 180k session stays warm in VRAM.
        let lcp_live = lcp_len(&m.toks, &ids);
        let max_gen = q.max_tokens.unwrap_or(1024).min(max_ctx - ids.len());
        let mut side_backup: Option<SideBackup> = None;
        if pcache.side_enabled
            && m.can_prefix_cache()
            && m.toks.len() > 256
            && ids.len() <= 8192
            && ids.len() < m.toks.len()
            && lcp_live < 32
        {
            let backup_rows = (ids.len() + max_gen.min(1024)).min(m.kv_prefix_len());
            if backup_rows <= 12288 {
                let row_bytes = if m.kv_f16() == Some(false) { PARK_KV_ROW_BYTES_F32 } else { PARK_KV_ROW_BYTES_F16 };
                let est_bytes = backup_rows * row_bytes + (32 << 20) + (48 << 20);
                let room_ok = crate::deepseek::mat::dev::mem_available_opt().is_none_or(|a| a > est_bytes.saturating_add(1 << 30));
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
        let (keep, cached_logits, df_synced): (usize, Option<Vec<f32>>, bool) = if side_backup.is_some() {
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
            let pc_best = pcache.best_match(&ids, m.kv_prefix_len()).map(|i| (i, pcache.slots[i].toks.len()));
            let pk_best = if parked.enabled() { parked.peek_best_match(&ids) } else { None };
            let pc_len = pc_best.map_or(0, |(_, l)| l);
            let pk_len = pk_best.map_or(0, |(_, l, _)| l);
            let prev_len = m.toks.len();
            let live_logits = || pcache.last_logits.as_ref().filter(|(t, _)| t == &m.toks).map(|(_, l)| l.clone());

            if let Some((pk_loc, match_len, use_fb)) = pk_best && pk_len > pc_len {
                // Capture outgoing live session before VRAM KV rows are overwritten.
                let ps_out = if parked.enabled() && prev_len >= PARK_MIN_TOKS {
                    capture_parked(&m, df.as_ref(), Some(&pcache), Some(&mut parked), live_logits(), false)
                } else {
                    None
                };
                // Load from NVMe if needed (verifies magic, version, compat hash, and checksum).
                let disk_loaded = match pk_loc {
                    ParkLoc::Ram(_) => None,
                    ParkLoc::Disk(d_idx) => {
                        let path = parked.disk[d_idx].path.clone();
                        let used = parked.disk[d_idx].last_used;
                        match read_parked_file(&path, parked.compat_hash, used) {
                            Ok(ps) => Some(ps),
                            Err(e) => {
                                crate::say!("nemochonk cache: dropping corrupt/incompatible disk entry {} ({e})", path.display());
                                parked.remove_disk(d_idx);
                                None
                            }
                        }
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
                        if !valid_fb {
                            (false, false, None, ps.anchor, src_lbl)
                        } else {
                            let (gdn_ref, df_ref) = if use_fb {
                                let (_, fg, fd) = ps.fallback.as_ref().unwrap();
                                (fg, fd.as_ref())
                            } else {
                                (&ps.gdn, ps.df.as_ref())
                            };
                            let ok = m.finish_restore(gdn_ref, &ps.kv, &ps.toks[..match_len], match_len);
                            let sync = if ok {
                                match (df.as_mut(), df_ref) {
                                    (Some(d), Some(ds)) if ds.pos == match_len => {
                                        crate::deepseek::mat::dev::get()
                                            .is_some_and(|arc| d.restore_snap(&arc.lock().unwrap(), ds).is_ok())
                                    }
                                    (Some(d), _) => { d.reset(); false }
                                    (None, _) => false,
                                }
                            } else {
                                false
                            };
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
                    let did_park = ps_out.is_some_and(|p| parked.insert(p));
                    let fb_tag = if use_fb { " fallback" } else { "" };
                    let disk_tag = if parked.disk_mb() > 0 { format!(" + {} MiB NVMe", parked.disk_mb()) } else { String::new() };
                    if did_park {
                        crate::say!("nemochonk cache: parked {prev_len}-tok session, restored {match_len}/{} tokens from {src_lbl} ({} MiB RAM{disk_tag}{fb_tag}, df_synced={sync})",
                            ids.len(), parked.total_mb());
                    } else {
                        crate::say!("nemochonk cache: restored {match_len}/{} tokens from {src_lbl} ({} MiB RAM{disk_tag}{fb_tag}, df_synced={sync})",
                            ids.len(), parked.total_mb());
                    }
                    (match_len, lg, sync)
                } else {
                    crate::say!("nemochonk cache: {src_lbl} restore failed for {match_len}-tok session; resetting cache");
                    match pk_loc {
                        ParkLoc::Ram(r_idx) if !chosen_anchor => { parked.ram.remove(r_idx); }
                        ParkLoc::Disk(d_idx) if !chosen_anchor && d_idx < parked.disk.len() => { parked.remove_disk(d_idx); }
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
                        .is_some_and(|p| parked.insert(p))
                } else {
                    false
                };
                let cp = &pcache.slots[slot_idx];
                if m.rollback_to_prefix(&cp.gdn, &cp.toks) {
                    let sync = match (df.as_mut(), cp.df.as_ref()) {
                        (Some(d), Some(ds)) if ds.pos == cp_len => {
                            crate::deepseek::mat::dev::get().is_some_and(|arc| d.restore_snap(&arc.lock().unwrap(), ds).is_ok())
                        }
                        (Some(d), _) => { d.reset(); false }
                        (None, _) => false,
                    };
                    let lg = (cp_len == ids.len()).then(|| cp.last_logits.clone()).flatten();
                    if did_park {
                        let disk_tag = if parked.disk_mb() > 0 { format!(" + {} MiB NVMe", parked.disk_mb()) } else { String::new() };
                        crate::say!("nemochonk cache: parked {prev_len}-tok session before rollback to {cp_len}/{} tokens ({} MiB RAM{disk_tag}, df_synced={sync})",
                            ids.len(), parked.total_mb());
                    } else {
                        crate::detail!("nemochonk cache: restored checkpoint at {cp_len}/{} tokens (df_synced={sync})", ids.len());
                    }
                    pcache.invalidate_after(cp_len);
                    (cp_len, lg, sync)
                } else {
                    pcache.slots.clear();
                    pcache.last_logits = None;
                    m.reset();
                    if let Some(d) = df.as_mut() { d.reset(); }
                    (0, None, df.is_some())
                }
            } else {
                let did_park = if parked.enabled() && prev_len >= PARK_MIN_TOKS {
                    capture_parked(&m, df.as_ref(), Some(&pcache), Some(&mut parked), live_logits(), false)
                        .is_some_and(|p| parked.insert(p))
                } else {
                    false
                };
                if prev_len >= 512 {
                    if did_park {
                        let disk_tag = if parked.disk_mb() > 0 { format!(" + {} MiB NVMe", parked.disk_mb()) } else { String::new() };
                        crate::say!("nemochonk cache: miss (diverged at token {lcp_live}/{prev_len}, new prompt {} tokens; parked {prev_len}-tok session, {} MiB RAM{disk_tag})",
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
        let restore_side = |m: &mut NemoModel, df: &mut Option<super::dflash::NemoDFlash>, pcache: &mut PrefixCache, sb: Option<SideBackup>| {
            if let Some(sb) = sb {
                if !m.finish_restore(&sb.gdn, &sb.kv, &sb.toks, sb.dev_rows) {
                    crate::say!("nemochonk cache: side-request restore failed; resetting cache");
                    m.reset();
                    if let Some(d) = df.as_mut() { d.reset(); }
                    pcache.slots.clear();
                    pcache.last_logits = None;
                    return;
                }
                if let (Some(d), Some(ds)) = (df.as_mut(), sb.df.as_ref()) {
                    if let Some(arc) = crate::deepseek::mat::dev::get() {
                        if d.restore_snap(&arc.lock().unwrap(), ds).is_err() { d.reset(); }
                    }
                } else if let Some(d) = df.as_mut() {
                    d.reset();
                }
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
        let anchor_len = if side_backup.is_none() && (pcache.max_slots > 0 || parked.enabled()) {
            anchor_prefix_len(&q.messages, &q.tools, eff, tok, &ids)
        } else { 0 };
        let need_pc_anchor = pcache.max_slots > 0 && anchor_len > keep && !pcache.has_anchor(&ids[..anchor_len]);
        let need_pk_anchor = parked.enabled()
            && (PARK_MIN_TOKS..=PARK_ANCHOR_MAX_TOKS).contains(&anchor_len)
            && anchor_len > keep
            && !parked.has_anchor(&ids[..anchor_len]);
        let need_anchor = need_pc_anchor || need_pk_anchor;
        let mut cancelled = false;
        if let Some(st) = &stats {
            st.lock().unwrap().start_prefill(ids.len().saturating_sub(keep));
        }
        let logits = if let Some(lg) = cached_logits.take() {
            lg
        } else {
            let prefill_res = crate::serve::alive_cancel(c, q.stream, |dead| -> Result<Option<Vec<f32>>> {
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
                        if parked.enabled()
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
                Ok(Some(lg)) => lg,
                Ok(None) => {
                    cancelled = true;
                    vec![]
                }
                Err(e) => {
                    restore_side(&mut m, &mut df, &mut pcache, side_backup);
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
            restore_side(&mut m, &mut df, &mut pcache, side_backup);
            crate::say!("nemochonk: request {resp_id} cancelled during prefill (kept {done_prompt}/{} tokens)", ids.len());
            return Ok(crate::serve::Done { prompt: done_prompt, cached: keep, completion: 0, prefill_s, finish: "cancelled", drafts: None });
        }

        // Save exact prompt logits and turn checkpoint (for main session requests) before decoding.
        if side_backup.is_none() {
            pcache.last_logits = Some((ids.clone(), logits.clone()));
            if pcache.max_slots > 0 && ids.len() >= 128 {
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
        let (out, stopped, drafted) = if df_synced && let (Some(d), Some(sn)) = (df.as_mut(), snap.as_ref()) {
            match spec_decode(&mut m, d, sn, tok, &mut smp, &mut steer, logits, n, &mut piece) {
                Ok((out, eof, dr)) => (out, eof, Some(dr)),
                Err(e) => {
                    restore_side(&mut m, &mut df, &mut pcache, side_backup);
                    if sse_started {
                        let err_b = json!({"error": {"message": format!("{e:#}"), "type": "server_error"}});
                        let _ = write!(c, "data: {err_b}\n\ndata: [DONE]\n\n");
                        return Ok(crate::serve::Done { prompt: ids.len(), cached: keep, completion: 0, prefill_s: t.elapsed().as_secs_f64(), finish: "stop", drafts: None });
                    }
                    return Err(e);
                }
            }
        } else {
            let (out, eof) = decode(&mut m, tok, &mut smp, &mut steer, logits, n, &mut piece);
            (out, eof, None)
        };
        let calls = if tools { parse_calls(&bodies, &q.tools, q.parallel_tool_calls) } else { None };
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
        let drafted = drafted.filter(|(proposed, _)| *proposed > 0).map(|(proposed, accepted)| ("dflash2", proposed, accepted));
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: drafted };
        let timings = d.timings(t);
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
            let written = m.toks.len().max(ids.len() + out.len());
            if written <= sb.kv.rows {
                restore_side(&mut m, &mut df, &mut pcache, Some(sb));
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

    #[test]
    fn parked_sessions_match_fallback_and_tier_eviction() {
        let mk = |toks: Vec<u32>, anchor: bool, fb_len: Option<usize>, payload: usize| ParkedSession {
            kv: super::super::forward::KvBackup::fake_for_test(toks.len(), payload),
            gdn: super::super::forward::GdnSnap::empty_for_test(),
            df: None,
            last_logits: Some(vec![1.0; 4]),
            fallback: fb_len.map(|n| (n, super::super::forward::GdnSnap::empty_for_test(), None)),
            toks,
            anchor,
            last_used: 0,
        };
        let mut pool = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 3, max_bytes: 1 << 20,
            disk_dir: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        let anchor: Vec<u32> = (0..2000).collect();
        let long_root: Vec<u32> = (0..12000).collect();
        let mut sub1: Vec<u32> = (0..2000).collect();
        sub1.extend(10000..11000);
        let mut sub2: Vec<u32> = (0..2000).collect();
        sub2.extend(20000..21000);

        assert!(pool.insert(mk(anchor.clone(), true, None, 100)));
        assert!(pool.insert(mk(long_root.clone(), false, Some(11500), 100)));
        assert!(pool.insert(mk(sub1.clone(), false, None, 100)));
        // Inserting a 4th session (sub2, tier 0) evicts sub1 (tier 0), preserving anchor (tier 2) and long_root (tier 1).
        assert!(pool.insert(mk(sub2.clone(), false, None, 100)));
        assert_eq!(pool.ram.len(), 3);
        assert!(pool.has_anchor(&anchor));
        assert!(pool.peek_best_match(&long_root).is_some_and(|(loc, len, fb)| loc == ParkLoc::Ram(1) && len == 12000 && !fb));

        // If client alters the tail of long_root past token 11500, fallback still catches the pre-decode boundary.
        let mut altered_root = long_root[..11500].to_vec();
        altered_root.extend([99999, 99998]);
        assert!(pool.peek_best_match(&altered_root).is_some_and(|(_, len, fb)| len == 11500 && fb));

        // BUG #1 regression: a tight RAM-only pool must NOT evict sub1 and THEN fail to insert huge_root.
        let anchor_b = anchor.len() * 4 + 16 + 100;
        let sub1_b = sub1.len() * 4 + 16 + 100;
        let mut nodestroy = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 4, max_bytes: anchor_b + sub1_b + 500,
            disk_dir: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        assert!(nodestroy.insert(mk(anchor.clone(), true, None, 100)));
        assert!(nodestroy.insert(mk(sub1.clone(), false, None, 100)));
        assert!(!nodestroy.insert(mk(long_root.clone(), false, None, 100)));
        // sub1 MUST still be present (dry-run prevented destructive partial eviction).
        assert_eq!(nodestroy.ram.len(), 2);
        assert!(nodestroy.has_anchor(&anchor));
        assert!(nodestroy.peek_best_match(&sub1).is_some());

        // BUG #9 regression: exact-length match WITHOUT last_logits must NOT be returned.
        let mut nolog = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 4, max_bytes: 1 << 20,
            disk_dir: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        let mut ps_nolg = mk(sub1.clone(), false, None, 10);
        ps_nolg.last_logits = None;
        assert!(nolog.insert(ps_nolg));
        assert!(nolog.peek_best_match(&sub1).is_none());
        let mut longer_sub1 = sub1.clone();
        longer_sub1.push(777);
        assert!(nolog.peek_best_match(&longer_sub1).is_some_and(|(_, len, fb)| len == sub1.len() && !fb));

        // A growing non-anchor session replaces its strictly shorter prefix instead of duplicating it.
        let mut grow = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 4, max_bytes: 1 << 20,
            disk_dir: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        let short_r: Vec<u32> = (0..12000).collect();
        let long_r: Vec<u32> = (0..12500).collect();
        assert!(grow.insert(mk(anchor.clone(), true, None, 10)));
        assert!(grow.insert(mk(short_r, false, None, 10)));
        assert!(grow.insert(mk(long_r.clone(), false, None, 10)));
        assert_eq!(grow.ram.len(), 2);
        assert!(grow.has_anchor(&anchor));
        assert!(grow.peek_best_match(&long_r).is_some_and(|(_, len, _)| len == 12500));
    }

    #[test]
    fn parked_sessions_nvme_spillover_roundtrip_and_integrity() {
        let dir = std::env::temp_dir().join(format!("strata-park-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mk = |toks: Vec<u32>, anchor: bool, fb_len: Option<usize>, payload: usize, val: f32| ParkedSession {
            kv: super::super::forward::KvBackup::fake_for_test(toks.len(), payload),
            gdn: super::super::forward::GdnSnap::fake_for_test(val),
            df: Some(super::super::dflash::DFlashSnap::fake_for_test(toks.len(), 0x33)),
            last_logits: Some(vec![val, val + 1.0, val + 2.0, val + 3.0]),
            fallback: fb_len.map(|n| (n, super::super::forward::GdnSnap::fake_for_test(val * 0.5), Some(super::super::dflash::DFlashSnap::fake_for_test(n, 0x77)))),
            toks,
            anchor,
            last_used: 0,
        };

        let anchor: Vec<u32> = (0..1500).collect();
        let root: Vec<u32> = (0..12000).collect();
        let mut sub1: Vec<u32> = (0..1500).collect();
        sub1.extend(5000..6500);
        let mut sub2: Vec<u32> = (0..1500).collect();
        sub2.extend(8000..9500);

        {
            // Small RAM budget (64 KiB) forces spillover to disk immediately.
            let mut pool = ParkedSessions {
                ram: vec![], disk: vec![], max_slots: 2, max_bytes: 64 * 1024,
                disk_dir: Some(dir.clone()), max_disk_slots: 8, max_disk_bytes: 64 << 20,
                compat_hash: 0xDEADBEEF, tick: 0, next_file_id: 0,
            };
            assert!(pool.insert(mk(anchor.clone(), true, None, 1024, 1.0)));
            assert!(pool.insert(mk(sub1.clone(), false, Some(2000), 1024, 2.0)));
            // root (12000*4 + ~1KiB) is ~50 KiB; inserting it spills anchor/sub1 to disk instead of dropping anything!
            assert!(pool.insert(mk(root.clone(), false, Some(11500), 2048, 3.0)));
            assert!(pool.insert(mk(sub2.clone(), false, None, 1024, 4.0)));

            // ALL 4 sessions must still be findable across RAM + Disk!
            assert!(pool.has_anchor(&anchor));
            assert!(pool.peek_best_match(&root).is_some_and(|(_, len, fb)| len == 12000 && !fb));
            assert!(pool.peek_best_match(&sub1).is_some_and(|(_, len, fb)| len == sub1.len() && !fb));
            assert!(pool.peek_best_match(&sub2).is_some_and(|(_, len, fb)| len == sub2.len() && !fb));

            // Confirm disk fallback match & full binary roundtrip integrity.
            let mut altered_sub1 = sub1[..2000].to_vec();
            altered_sub1.push(999999);
            let (loc, mlen, fb) = pool.peek_best_match(&altered_sub1).unwrap();
            assert_eq!((mlen, fb), (2000, true));
            let path = match loc {
                ParkLoc::Disk(i) => pool.disk[i].path.clone(),
                ParkLoc::Ram(_) => panic!("expected sub1 on disk"),
            };
            let rt = read_parked_file(&path, 0xDEADBEEF, 7).unwrap();
            assert_eq!(rt.toks, sub1);
            assert_eq!(rt.last_logits.as_deref(), Some(&[2.0, 3.0, 4.0, 5.0][..]));
            assert_eq!(rt.fallback.as_ref().unwrap().0, 2000);
            assert_eq!(rt.df.as_ref().unwrap().pos, sub1.len());

            // Wrong compat_hash must be rejected.
            assert!(read_parked_file(&path, 0xBAD0BEEF, 7).is_err());

            // Single-bit corruption must fail checksum verification.
            let mut raw = std::fs::read(&path).unwrap();
            let mid = raw.len() / 2;
            raw[mid] ^= 0x01;
            let bad_path = dir.join("corrupt.park");
            std::fs::write(&bad_path, &raw).unwrap();
            assert!(read_parked_file(&bad_path, 0xDEADBEEF, 7).is_err());

            // Truncated file must be rejected.
            let trunc_path = dir.join("trunc.park");
            std::fs::write(&trunc_path, &raw[..raw.len() - 10]).unwrap();
            assert!(read_parked_file(&trunc_path, 0xDEADBEEF, 7).is_err());

            // Streaming hash must be invariant across chunk splits.
            let data: Vec<u8> = (0u8..=255).cycle().take(1000).collect();
            let mut h1 = FastHash64::new();
            h1.update(&data);
            let mut h2 = FastHash64::new();
            for c in data.chunks(13) { h2.update(c); }
            assert_eq!(h1.finish(), h2.finish());

            // Drop cleans up disk_dir automatically.
        }
        assert!(!dir.exists(), "ParkedSessions::drop must clean up disk_dir");
    }
}

// Unit tests extracted from src/main.rs (included under #[cfg(test)]).

#[cfg(test)]
mod kv_host_tests {
    use super::parse_kv_host;
    #[test]
    fn kv_host_switches_back_to_the_environment() {
        use rusting_strata::host_attn::{on_host, set_kv_host};
        let before = on_host(0);
        set_kv_host(Some("all"));
        assert!(on_host(0));
        set_kv_host(Some("2"));
        assert!(!on_host(1) && on_host(2));
        set_kv_host(None);
        assert_eq!(on_host(0), before);
    }

    #[test]
    fn kv_host_values() {
        assert_eq!(parse_kv_host("all"), Ok("all".into()));
        assert_eq!(parse_kv_host("0"), Ok("0".into()));
        assert!(parse_kv_host("ALL").is_err());
        assert!(parse_kv_host("-1").is_err());
    }
}

#[cfg(test)]
mod status_interval_tests {
    use super::{configured_status_interval, parse_status_interval};
    use std::time::Duration;

    #[test]
    fn parses_supported_intervals_and_rejects_out_of_range_values() {
        for (input, ms) in [("100ms", 100), ("250ms", 250), ("500ms", 500), ("1s", 1000), ("5s", 5000)] {
            assert_eq!(parse_status_interval(input).unwrap(), Duration::from_millis(ms));
        }
        for input in ["99ms", "5001ms", "", "1m", "250", "0s", "1.5s"] {
            assert!(parse_status_interval(input).is_err(), "{input:?}");
        }
    }

    #[test]
    fn defaults_to_500ms_with_the_panel_and_cli_overrides_the_environment() {
        assert_eq!(configured_status_interval(None, None, true).unwrap(), Duration::from_millis(500));
        assert_eq!(configured_status_interval(None, None, false).unwrap(), Duration::from_secs(2));
        assert_eq!(configured_status_interval(None, Some("1s"), false).unwrap(), Duration::from_secs(1));
        assert_eq!(configured_status_interval(Some(Duration::from_millis(250)), Some("bad"), false).unwrap(), Duration::from_millis(250));
    }
}

#[cfg(test)]
mod perplexity_tests {
    use super::ppl_chunk;

    #[test]
    fn a_chunk_starts_with_bos_only_when_the_vocabulary_asks_for_one() {
        assert_eq!(ppl_chunk(&[7, 8, 9], Some(1)), [1, 8, 9]);
        assert_eq!(ppl_chunk(&[1, 8, 9], Some(1)), [1, 8, 9]);
        assert_eq!(ppl_chunk(&[7, 8, 9], None), [7, 8, 9]);
    }
}

#[cfg(test)]
mod pending_action_tests {
    use super::reserve_action;

    #[test]
    fn a_second_model_action_does_not_replace_the_first() {
        let mut pending = None;
        assert_eq!(reserve_action(&mut pending, "first"), Ok(()));
        assert_eq!(reserve_action(&mut pending, "second"), Err("second"));
        assert_eq!(pending, Some("first"));
    }
}

#[cfg(test)]
mod messages_api_tests {
    use super::*;

    /// The events a Messages API stream wrote, one line each.
    fn events(out: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(out).split("\n\n").filter_map(|e| e.lines().find_map(|l| l.strip_prefix("data: "))).map(|d| {
            let e: serde_json::Value = serde_json::from_str(d).unwrap();
            let (i, d) = (&e["index"], &e["delta"]);
            match e["type"].as_str().unwrap() {
                "content_block_start" => format!("start {i} {}", e["content_block"]["type"].as_str().unwrap()),
                "content_block_stop" => format!("stop {i}"),
                _ => match d["type"].as_str().unwrap() {
                    "thinking_delta" => format!("{i} thinking {:?}", d["thinking"].as_str().unwrap()),
                    "text_delta" => format!("{i} text {:?}", d["text"].as_str().unwrap()),
                    t => format!("{i} {t} {:?}", d["signature"].as_str().unwrap_or("")),
                },
            }
        }).collect()
    }

    #[test]
    fn streamed_reasoning_is_a_thinking_block_before_the_text() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(true));
        for p in ["Let me", " think.\n</th", "ink>\n\nThe answer", " is 4."] { b.feed(&mut out, p).unwrap(); }
        b.finish(&mut out, "").unwrap();
        assert_eq!(events(&out), ["start 0 thinking", r#"0 thinking "Let me""#, r#"0 thinking " think.\n""#, r#"0 signature_delta """#,
            "stop 0", "start 1 text", r#"1 text "The answer""#, r#"1 text " is 4.""#, "stop 1"]);
        assert_eq!(b.next, 2);  // a tool call would be block 2
        // The thinking block starts with the same fields as a whole reply's: an empty signature included.
        let start: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&out).lines()
            .find_map(|l| l.strip_prefix("data: ")).unwrap()).unwrap();
        assert_eq!(start["content_block"], json!({"type": "thinking", "thinking": "", "signature": ""}));
    }

    #[test]
    fn streamed_reply_without_think_block_is_one_text_block() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(false));
        b.feed(&mut out, "Hi").unwrap();
        b.finish(&mut out, " there").unwrap();
        assert_eq!(events(&out), ["start 0 text", r#"0 text "Hi""#, r#"0 text " there""#, "stop 0"]);
        assert_eq!(b.next, 1);
    }

    #[test]
    fn reasoning_cut_off_by_max_tokens_still_stops_its_block() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(true));
        b.feed(&mut out, "still thinking").unwrap();
        b.finish(&mut out, "").unwrap();
        assert_eq!(events(&out), ["start 0 thinking", r#"0 thinking "still thinking""#, r#"0 signature_delta """#, "stop 0"]);
    }

    #[test]
    fn whole_reply_puts_reasoning_in_a_thinking_block() {
        let (r, a) = split_think(true, "Reasoning.\n</think>\n\n391");
        assert_eq!((r.as_str(), a.as_str()), ("Reasoning.", "391"));
        assert_eq!(split_think(false, "no think block"), (String::new(), "no think block".to_string()));
        let types = |c: Vec<serde_json::Value>| c.iter().map(|b| b["type"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(types(anthropic_content(&r, &a, vec![json!({"type": "tool_use"})])), ["thinking", "text", "tool_use"]);
        assert_eq!(types(anthropic_content("", "391", vec![])), ["text"]);
        assert_eq!(anthropic_content(&r, &a, vec![])[0], json!({"type": "thinking", "thinking": "Reasoning.", "signature": ""}));
    }
}

#[cfg(test)]
mod interface_tests {
    #[test]
    fn answers_become_the_arguments_of_the_command() {
        let models = vec![("a.gguf".to_string(), "/m/a.gguf".into(), 1), ("b.gguf".to_string(), "/m/b.gguf".into(), 2)];
        // Model 9 does not exist, row 3 asks for a path and /no/such is not one, and mode 7 does not exist: each is
        // asked again. Then model 2, API server, GPU, 8192, default address.
        // GPUs "x" are asked again; the default takes the one GPU.
        let args = super::interface_args(&mut &b"9\n3\n/no/such\n2\n7\n3\n\nx\n\nmany\n8192\n\n"[..], models.clone(), 1).unwrap();
        assert_eq!(args, ["serve", "--model", "/m/b.gguf", "--gpu", "--ctx", "8192", "--addr", "127.0.0.1:8080"]);
        // Two GPUs: both by default, or the one asked for.
        let args = super::interface_args(&mut &b"1\n4\n\n\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--gpu", "--device", "0,1"]);
        let args = super::interface_args(&mut &b"1\n4\n\n1\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--gpu", "--device", "1"]);
        // Every default, on the CPU: chat with the first model.
        let args = super::interface_args(&mut &b"\n\nn\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["chat", "--model", "/m/a.gguf"]);
        assert!(super::interface_args(&mut &b"1\n"[..], models, 1).is_err(), "the input ended before the last answer");
    }
}

#[cfg(test)]
mod name_tests {
    #[test]
    fn a_split_model_is_named_without_its_shard() {
        let n = |f| super::stem(std::path::Path::new(f));
        assert_eq!(n("/m/Big-Q4_K_M-00001-of-00002.gguf"), "Big-Q4_K_M");
        assert_eq!(n("/m/small.Q4.gguf"), "small.Q4");
    }
}

#[cfg(test)]
mod preset_tests {
    #[test]
    fn router_file_has_sections() {
        let (top, v) = super::parse_router("# x\nctx = 4096\n\n[\"fast one\"] # note\nmodel = \"a.gguf\"\n[big]\nmodel = 'b.gguf'\ndevice = [0, 1]\n").unwrap();
        let top: Vec<_> = top.into_iter().map(|(_, k, v)| (k, v.join(","))).collect();
        let v: Vec<_> = v.into_iter().map(|(_, name, l)| (name, l.into_iter().map(|(_, k, v)| (k, v.join(","))).collect::<Vec<_>>())).collect();
        let s = |x: &str| x.to_string();
        assert_eq!(top, [(s("ctx"), s("4096"))]);
        assert_eq!(v, [(s("fast one"), vec![(s("model"), s("a.gguf"))]),
            (s("big"), vec![(s("model"), s("b.gguf")), (s("device"), s("0,1"))])]);
        for bad in ["[a]\nctx\n", "[a]\n[a]\n", "[]\n", "[a\n", "[a] x\n"] { assert!(super::parse_router(bad).is_err(), "{bad}"); }
        // `=` in a header's name or comment does not make it a key line.
        let (_, v) = super::parse_router("[fast] # use temp=0.8\nmodel = \"a.gguf\"\n[\"a=b\"]\nmodel = \"b.gguf\"\n").unwrap();
        assert_eq!(v.iter().map(|x| (x.1.as_str(), x.2.len())).collect::<Vec<_>>(), [("fast", 1), ("a=b", 1)]);
    }
    #[test]
    fn router_sections_override_shared_flags_and_the_command_line_overrides_both() {
        let p = std::env::temp_dir().join(format!("strata-router-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\naddr = \"127.0.0.1:9000\"\ngpu = true\nvram-margin = 1024\n\n[small]\nmodel = \"s.gguf\"\nctx = 16384\nkv = \"q4\"\ntemp = 0.3\nthink-temp = 0.9\nanswer-temp = 0.6\nple = \"t.gguf\"\n\n[big]\nmodel = \"b.gguf\"\ndevice = [0, 1]\n").unwrap();
        let f = p.to_str().unwrap();
        let args = |extra: &[&str]| ["rustingstrata", "serve", "--router", f].iter().chain(extra).map(std::ffi::OsString::from).collect::<Vec<_>>();
        let (out, r) = super::expand_router(args(&["--kv", "f16"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--addr=127.0.0.1:9000", "--gpu", "--vram-margin=1024", "--router", f, "--kv", "f16"]);
        let rf = r.unwrap();
        assert_eq!(rf.path, p);
        let e = &rf.entries;
        let got: Vec<_> = e.iter().map(|e| (e.alias.as_str(), e.model.as_str(), e.engine.ctx, e.engine.kv.as_str(), e.engine.device.clone(), e.ctx_given)).collect();
        assert_eq!(got, [("small", "s.gguf", 16384, "f16", vec![0], true), ("big", "b.gguf", 4096, "f16", vec![0, 1], true)]);
        assert_eq!((e[0].engine.temp, e[1].engine.temp), (Some(0.3), None), "a section's sampling flag reaches its model only");
        assert_eq!((e[0].engine.ple.as_deref(), e[1].engine.ple.as_deref()), (Some(std::path::Path::new("t.gguf")), None), "a section's ple reaches its model only");
        assert_eq!((e[0].engine.think_temp, e[0].engine.answer_temp, e[1].engine.think_temp), (Some(0.9), Some(0.6), None), "a section's think-temp and answer-temp reach its model only");
        assert_eq!((e[0].forced.as_slice(), e[1].forced.as_slice()), (&["temp".to_string(), "think_temp".to_string(), "answer_temp".to_string()][..], &[][..]), "only the sampling flags the file sets are forced over a request's");
        let mut req = super::serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"temperature":1.0,"top_p":0.5,"think_temperature":1.0,"answer_temperature":1.0}"#).unwrap();
        req.drop_sampling_of(&e[0].forced);
        assert_eq!((req.temperature, req.top_p, req.think_temperature, req.answer_temperature), (None, Some(0.5), None, None), "a forced flag drops the request's value and no other");
        assert!(e.iter().all(|e| e.engine.gpu && e.engine.vram_margin == ["1024"]), "the server's flags above the sections reach every model");
        std::fs::write(&p, "default_model = \"small\"\nctx = 4096\n[small]\nmodel = \"s.gguf\"\n").unwrap();
        let (out, _) = super::expand_router(args(&[])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--default-model=small", "--ctx=4096", "--router", f], "`default-model` is a flag of serve, forwarded as one");
        let (out, _) = super::expand_router(args(&["--default-model", "other"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--router", f, "--default-model", "other"], "the command line's `--default-model` wins");
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--default-model", "small"]).is_err(), "`--default-model` needs `--router`");
        for (text, msg) in [
            ("[a]\nmodel = \"a.gguf\"\naddr = \"x:1\"\n", "`addr` is a flag of the server"),
            ("[a]\nctx = 1\n", "needs `model"),
            ("model = \"a.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "cannot go above the first [name]"),
            ("ple = \"t.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`ple` cannot go above the first [name]"),
            ("draft-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`draft-model` cannot go above the first [name]"),
            ("mtp-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`mtp-model` cannot go above the first [name]"),
            ("mmproj = \"none\"\n[a]\nmodel = \"a.gguf\"\n", "`mmproj` cannot go above the first [name]"),
            ("lora = \"l.gguf:1\"\n[a]\nmodel = \"a.gguf\"\n", "`lora` cannot go above the first [name]"),
            ("ctx = 1\n", "no [name] section"),
            ("preset = \"p.toml\"\n[a]\nmodel = \"a.gguf\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\npreset = \"p.toml\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\ndefault-model = \"a\"\n", "`default-model` is a flag of the server: put it above the first [name]"),
            ("default-model = \"a\"\ndefault-model = \"a\"\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("default-model = [\"a\", \"b\"]\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("[a]\nmodel = \"a.gguf\"\nctxx = 1\n", "`ctxx` is not a flag of serve"),
        ] {
            std::fs::write(&p, text).unwrap();
            let err = super::expand_router(args(&[])).err().expect(text);
            assert!(format!("{err:#}").contains(msg), "{text}: {err:#}");
        }
        for line in ["gpu = true", "backend = \"vulkan\"", "pin = true", "vram-margin = 512", "addr = \"x:1\""] {
            std::fs::write(&p, format!("[a]\nmodel = \"a.gguf\"\n{line}\n")).unwrap();
            let err = super::expand_router(args(&[])).err().expect(line);
            assert!(format!("{err:#}").contains("is a flag of the server: put it above the first [name]"), "{line}: {err:#}");
        }
        assert!(super::expand_router(args(&["--preset", "x.toml"])).is_err());
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--router", f, "--model", "m.gguf"]).is_err());
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn router_models_resolve_and_are_listed_by_alias() {
        let d = std::env::temp_dir().join(format!("strata-router-models-{}", std::process::id()));
        std::fs::create_dir_all(d.join("owner")).unwrap();
        for f in ["a.gguf", "b.gguf", "owner/x-Q4_K_M.gguf"] { std::fs::write(d.join(f), b"GGUF").unwrap(); }
        assert_eq!(super::resolve_model("a.gguf", &d, std::path::Path::new("/nonexistent")).unwrap(), d.join("a.gguf"));
        assert_eq!(super::resolve_model("owner/repo/x-Q4_K_M.gguf", std::path::Path::new(""), &d).unwrap(), d.join("owner/x-Q4_K_M.gguf"));
        let err = super::resolve_model("missing.gguf", &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        assert_eq!(super::default_target("fast", &routed, &d, &d).unwrap().path, d.join("a.gguf"));
        assert_eq!(super::default_target("b.gguf", &routed, &d, &d).unwrap().path, d.join("b.gguf"));
        let err = super::default_target("missing.gguf", &routed, &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let ids: Vec<_> = super::offered(&d, None, &[], &routed).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        // A relative or dot-segment router path to the same file must still deduplicate against `--models-dir`.
        let sub = d.join("cfg");
        std::fs::create_dir_all(&sub).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed_dot = [super::Routed { alias: "fast".into(), path: sub.join("../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let ids_dot: Vec<_> = super::offered(&d, None, &[], &routed_dot).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids_dot, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        assert!(super::same_file(&d.join("a.gguf"), &sub.join("../a.gguf")));
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_switches_presets_on_the_same_file() {
        let p = std::env::temp_dir().join(format!("strata-router-presets-{}.toml", std::process::id()));
        std::fs::write(&p, "[precise]\nmodel = 'a.gguf'\ntemp = 0\n[creative]\nmodel = 'a.gguf'\ntemp = 0.9\ntop-p = 0.8\n").unwrap();
        let (_, router) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        std::fs::remove_file(&p).unwrap();
        let routed: Vec<_> = router.unwrap().entries.into_iter().map(|r| super::Routed {
            alias: r.alias, path: r.model.into(), engine: r.engine, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced,
        }).collect();
        let dir = p.parent().unwrap();
        let first = super::ModelTarget::by_path("a.gguf".into(), &routed);
        let second = super::default_target("creative", &routed, dir, dir).unwrap();
        assert_eq!(first.path, second.path);
        assert!(!first.same(&second));
        let switch = |want, loaded: &super::ModelTarget| {
            let name = loaded.route(&routed).unwrap().alias.clone();
            super::Serving::other_model(want, Some((loaded, name)), &routed, || panic!("section lookup scanned the folders"))
        };
        let creative = switch("creative", &first).unwrap();
        assert!(creative.same(&second));
        let r = creative.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.9));
        assert_eq!(r.forced, ["temp", "top_p"]);
        assert!(switch("creative", &creative).is_none(), "a parked chat must not switch again after the load");
        let precise = switch("precise", &creative).unwrap();
        assert!(precise.same(&first));
        let r = precise.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.0));
        assert_eq!(r.forced, ["temp"]);
    }
    #[test]
    fn router_section_name_beats_even_the_loaded_filename() {
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let route = |alias: &str, file: &str| super::Routed {
            alias: alias.into(), path: file.into(), engine: engine.clone(), ctx_given: false, device_given: false, forced: vec![],
        };
        for (alias, file) in [("fast", "fast.gguf"), ("big-00001-of-00002", "big-00001-of-00002.gguf")] {
            let mut routed = [route("legacy", file), route(alias, "new.gguf")];
            for _ in 0..2 {
                let pick = |want, loaded: Option<&str>| {
                    let current = loaded.map(|name| super::ModelTarget::by_alias(name, &routed).unwrap());
                    super::Serving::other_model(want, current.as_ref().zip(loaded.map(String::from)), &routed,
                        || routed.iter().enumerate().map(|(i, r)| (r.alias.clone(), super::ModelTarget::routed(i, r), 0)).collect())
                        .map(|t| t.path)
                };
                assert_eq!(pick(alias, None), Some("new.gguf".into()));
                assert_eq!(pick(alias, Some("legacy")), Some("new.gguf".into()));
                assert_eq!(pick("legacy", Some(alias)), Some(file.into()));
                assert_eq!(pick(alias, Some(alias)), None);
                assert_eq!(pick("legacy", Some("legacy")), None);
                assert_eq!(pick("new", None), Some("new.gguf".into()));
                assert_eq!(pick("unknown", None), None);
                routed.reverse();
            }
        }
    }
    #[test]
    fn router_section_name_finds_the_loaded_file_by_another_path() {
        let d = std::env::temp_dir().join(format!("strata-router-other-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("cfg")).unwrap();
        std::fs::write(d.join("a.gguf"), b"GGUF").unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("cfg/../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let other = super::ModelTarget::by_path(d.join("a.gguf"), &routed);
        assert!(super::Serving::other_model("fast", Some((&other, "fast".into())), &routed, Vec::new).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_device_zero_marks_device_given_and_updates_ds_devices() {
        let p = std::env::temp_dir().join(format!("strata-router-dev0-{}.toml", std::process::id()));
        std::fs::write(&p, "device = [0, 1]\n[small]\nmodel = \"a.gguf\"\ndevice = 0\n[big]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0, 1][..], true));
        // Without top-level `device`, only the section setting `device = 0` marks `device_given`.
        std::fs::write(&p, "[small]\nmodel = \"a.gguf\"\ndevice = 0\n[plain]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0][..], false));
        // `ds_env_with(true)` must overwrite an inherited multi-GPU `STRATA_DS_DEVICES` with "0".
        let prev = std::env::var_os("STRATA_DS_DEVICES");
        unsafe { std::env::set_var("STRATA_DS_DEVICES", "0,1") };
        e[0].engine.ds_env_with(e[0].device_given).unwrap();
        let got = std::env::var("STRATA_DS_DEVICES").ok();
        match prev {
            Some(v) => unsafe { std::env::set_var("STRATA_DS_DEVICES", v) },
            None => unsafe { std::env::remove_var("STRATA_DS_DEVICES") },
        }
        assert_eq!(got.as_deref(), Some("0"));
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn kv_overrides_lower_layer_k_and_v_in_router_and_preset() {
        let p = std::env::temp_dir().join(format!("strata-kv-override-{}.toml", std::process::id()));
        std::fs::write(&p, "k = \"q8\"\nv = \"q4\"\n[sym]\nmodel = \"a.gguf\"\nkv = \"f16\"\n[mix]\nmodel = \"b.gguf\"\nkv = \"f16\"\nv = \"q2\"\n[inherit]\nmodel = \"c.gguf\"\n").unwrap();
        let f = p.to_str().unwrap();
        let eff = |e: &super::Engine| super::effective_kv(&e.kv, e.k.as_deref(), e.v.as_deref()).unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", f].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!(eff(&e[0].engine), ("f16".into(), "f16".into()), "section kv must override top-level k/v");
        assert_eq!(eff(&e[1].engine), ("f16".into(), "q2".into()), "section kv+v must override top-level k/v");
        assert_eq!(eff(&e[2].engine), ("q8".into(), "q4".into()), "section without kv keeps top-level k/v");
        // CLI `--kv` wins over both top-level and section `k`/`v`.
        let (out, r) = super::expand_router(["rustingstrata", "serve", "--router", f, "--kv", "f16"].map(std::ffi::OsString::from).to_vec()).unwrap();
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!(eff(&engine), ("f16".into(), "f16".into()), "CLI --kv must override router top-level k/v");
        assert_eq!(eff(&r.unwrap().entries[2].engine), ("f16".into(), "f16".into()), "CLI --kv must override router section k/v");
        // Top-level `kv` still combines with a section overriding only one half (`k`).
        std::fs::write(&p, "kv = \"q8\"\n[half]\nmodel = \"a.gguf\"\nk = \"f16\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", f].map(std::ffi::OsString::from).to_vec()).unwrap();
        assert_eq!(eff(&r.unwrap().entries[0].engine), ("f16".into(), "q8".into()));
        // Same for `--preset`: CLI `--kv` replaces preset `k`/`v`.
        std::fs::write(&p, "k = \"q8\"\nv = \"q4\"\n").unwrap();
        let out = super::expand_preset(["rustingstrata", "serve", "--preset", f, "--kv", "f16"].map(std::ffi::OsString::from).to_vec()).unwrap();
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!(eff(&engine), ("f16".into(), "f16".into()), "CLI --kv must override preset k/v");
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn parses_values() {
        let v = super::parse_preset("# x\nctx = 4096\nkv = \"q8\" # note\nmodel = 'C:\\m.gguf'\ndevice = [0, 1]\nx_y = true\n").unwrap();
        let v: Vec<_> = v.into_iter().map(|(_, k, v)| (k, v)).collect();
        assert_eq!(v, [("ctx", vec!["4096"]), ("kv", vec!["q8"]), ("model", vec!["C:\\m.gguf"]), ("device", vec!["0", "1"]), ("x_y", vec!["true"])]
            .map(|(k, v)| (k.to_string(), v.into_iter().map(String::from).collect::<Vec<_>>())));
        assert_eq!(super::preset_values(r#""a\"b""#).unwrap(), ["a\"b"]);
        for bad in ["ctx", "= 1", "ctx = ", "ctx = 1 2", "ctx = \"x", "d = [1, 2", "a b = 1"] { assert!(super::parse_preset(bad).is_err(), "{bad}"); }
    }
    #[test]
    fn command_line_wins_and_other_commands_keys_are_skipped() {
        let p = std::env::temp_dir().join(format!("strata-preset-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\nfixed_experts = true\nllama_numerics = false\napi_key = \"x\"\n").unwrap();
        let args = ["rustingstrata", "chat", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"].map(std::ffi::OsString::from).to_vec();
        let out = super::expand_preset(args).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "chat", "--kv=q8", "--fixed-experts", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"]);
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Chat { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!((engine.ctx, engine.kv.as_str(), engine.fixed_experts), (8192, "q8", true));
        std::fs::write(&p, "ctxx = 1\n").unwrap();
        let err = super::expand_preset(["rustingstrata", "chat", "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
        assert!(format!("{err:#}").contains("`ctxx` is not a flag"), "{err:#}");
        // A preset does not name a router, for `serve` or for the commands that would skip the key.
        std::fs::write(&p, "router = \"r.toml\"\n").unwrap();
        for cmd in ["serve", "chat"] {
            let err = super::expand_preset(["rustingstrata", cmd, "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
            assert!(format!("{err:#}").contains("`router` cannot go in a preset"), "{cmd}: {err:#}");
        }
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn calibration_replaces_keys_in_place() {
        let t = "# mine\nmodel = \"m.gguf\"\nchunk = 512 # old\n#mtp = 9\n";
        assert_eq!(super::set_preset_keys(t, &[("chunk", "2048".into()), ("mtp", "2".into())]),
            "# mine\nmodel = \"m.gguf\"\nchunk = 2048\n#mtp = 9\nmtp = 2\n");
    }
}

#[cfg(test)]
mod flag_tests {
    use super::{calibrated_split, pick_mtp_head, resolve_flags, vram_margins};
    use std::path::{Path, PathBuf};
    use clap::Parser;

    #[test]
    fn reasoning_effort_flag_takes_levels_and_inkling_numbers() {
        for ok in ["none", "off", "low", "high", "xhigh", "max", "0", "0.5", "0.99"] { assert_eq!(super::parse_effort(ok).as_deref(), Ok(ok)); }
        for bad in ["hgih", "", "1", "-0.1", "medium-ish"] { assert!(super::parse_effort(bad).is_err(), "{bad}"); }
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "hgih"]).is_err());
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "xhigh"]).is_ok());
    }

    #[test]
    fn calibrated_split_needs_the_same_devices_in_the_same_order() {
        let v = serde_json::json!({"split": {"devices": [0, 1], "gpus": ["A", "B"], "layers": [12, 28]}});
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "B"])), Some(vec![12.0, 28.0]));
        assert_eq!(calibrated_split(&v, &[1, 0], &names(&["A", "B"])), None);
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "C"])), None);
        assert_eq!(calibrated_split(&v, &[0], &names(&["A"])), None);
        assert_eq!(calibrated_split(&serde_json::json!({"chunk": 4096}), &[0, 1], &names(&["A", "B"])), None);
    }

    #[test]
    fn calibration_from_another_gpu_is_refused() {
        let v = serde_json::json!({"chunk": 4096, "gpu": "NVIDIA GeForce RTX 5080"});
        assert!(super::calibration_fits(&v, "NVIDIA GeForce RTX 5080"));
        assert!(!super::calibration_fits(&v, "NVIDIA GeForce RTX 3060"));
        assert!(super::calibration_fits(&serde_json::json!({"chunk": 4096}), "NVIDIA GeForce RTX 3060"));  // older file
        assert!(super::calibration_fits(&v, ""));  // the driver gave no name
    }

    #[test]
    fn calibration_file_per_backend_and_device_set() {
        let name = |b, d: &[usize]| super::calibration_path(std::path::Path::new("/m/Q-8B.gguf"), b, d).file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name("cuda", &[0]), "strata-Q-8B.json");
        assert_eq!(name("cuda", &[1]), "strata-Q-8B.json");
        assert_eq!(name("vulkan", &[0]), "strata-Q-8B-vulkan.json");
        assert_eq!(name("vulkan", &[0, 1]), "strata-Q-8B-vulkan-dev0-1.json");
        assert_eq!(name("cuda", &[1, 0]), "strata-Q-8B-dev1-0.json");
    }
    #[cfg(target_os = "linux")]
    use super::cpu_topology_groups;

    #[test]
    fn serve_takes_an_mcp_file() {
        use clap::Parser;
        let Some(super::Cmd::Serve { mcp, .. }) = super::Cli::try_parse_from(["rustingstrata", "serve", "--mcp", "/tmp/m.json"]).unwrap().cmd else { panic!() };
        assert_eq!(mcp, Some(std::path::PathBuf::from("/tmp/m.json")));
    }

    /// The floor and the reserves follow the flag: unset, the engine reads the 512 MB default and nothing else changes;
    /// `/api/load` and an explicit `0` both count as given.
    #[test]
    fn an_unset_vram_margin_stays_unset() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        assert!(!e.margin_given());
        assert_eq!(e.margin_spec(), ["512"]);
        // A load that does not mention the margin leaves it unset; one that does, sets it.
        assert!(!e.with(&serde_json::json!({"ctx": 8192})).unwrap().margin_given());
        assert!(e.with(&serde_json::json!({"vram_margin": 0})).unwrap().margin_given());
        let given = <T as clap::Parser>::parse_from(["t", "--vram-margin", "0"]).e;
        assert!(given.margin_given());
        assert_eq!(given.margin_spec(), ["0"]);
    }

    #[test]
    fn load_options_apply_and_validate() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        let n = e.with(&serde_json::json!({"ctx": 8192, "kv": "q8", "mtp": 2, "vram_margin": 256})).unwrap();
        assert_eq!((n.ctx, n.kv.as_str(), n.mtp, n.vram_margin, n.cache_ram), (8192, "q8", Some(2), vec!["256".to_string()], e.cache_ram));
        // The flag's per-device forms, as a string or a number (the default server has one device).
        for (v, want) in [(serde_json::json!("1024"), vec!["1024"]), (serde_json::json!("0: 768"), vec!["0: 768"]),
                          (serde_json::json!(0), vec!["0"])] {
            assert_eq!(e.with(&serde_json::json!({"vram_margin": v})).unwrap().vram_margin, want, "{v}");
        }
        assert_eq!(e.with(&serde_json::json!({"vram_margin": null})).unwrap().vram_margin, e.vram_margin);
        // A per-device margin is read against the `device` of the same body.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert_eq!((&two.device[..], two.vram_margin), (&[0, 1][..], vec!["0:512".to_string(), "1:256".to_string()]));
        assert!(e.with(&serde_json::json!({"device": "0", "vram_margin": "512,256"})).is_err());
        assert_eq!(e.with(&serde_json::json!({"kv": "q4"})).unwrap().kv, "q4");
        assert_eq!(e.with(&serde_json::json!({"kv": "q2"})).unwrap().kv, "q2");
        assert_eq!(e.with(&serde_json::Value::Null).unwrap().ctx, e.ctx);
        let n = e.with(&serde_json::json!({"parallel": 3, "device": "1, 0"})).unwrap();
        assert_eq!((n.parallel, &n.device[..]), (3, &[1, 0][..]));
        let mut slots = n.clone();
        slots.mtp = Some(0);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1})).unwrap().mtp, None);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1, "mtp": 2})).unwrap().mtp, Some(2));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().threads, Some(4));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().with(&serde_json::json!({"threads": 0})).unwrap().threads, None);
        for bad in [serde_json::json!({"ctx": 8}), serde_json::json!({"ctx": "big"}), serde_json::json!({"kv": "q1"}), serde_json::json!({"mtp": -1}),
            serde_json::json!({"vram_margin": -1}), serde_json::json!({"vram_margin": 1 << 21}), serde_json::json!({"vram_margin": "big"}),
            serde_json::json!({"vram_margin": "x:512"}), serde_json::json!({"vram_margin": ""}), serde_json::json!({"vram_margin": true}),
            serde_json::json!({"parallel": 0}), serde_json::json!({"device": ""}), serde_json::json!({"device": "0,x"}), serde_json::json!({"device": 1}),
            serde_json::json!({"threads": 2000}), serde_json::json!({"threads": -2})] {
            assert!(e.with(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn device_change_validates_carried_vram_margin_and_split() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;

        // Per-device positional margin (`512,256`) must be rejected when `/api/load` narrows `device` without updating `vram_margin`.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512,256"})).unwrap();
        let err = two.with(&serde_json::json!({"device": "0"})).err().expect("mismatched carried margin must fail").to_string();
        assert!(err.contains("--vram-margin"), "expected --vram-margin mismatch error, got: {err}");

        // Indexed margin (`0:512,1:256`) must fail if a referenced GPU is dropped, and succeed if reordered (`1,0`).
        let indexed = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert!(indexed.with(&serde_json::json!({"device": "0"})).is_err());
        assert_eq!(indexed.with(&serde_json::json!({"device": "1,0"})).unwrap().device, vec![1, 0]);

        // A single uniform margin stays valid across any device count.
        let uniform = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512"})).unwrap();
        assert_eq!(uniform.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);

        // A carried `--split` with 2 shares must fail when `/api/load` widens `device` to 3 GPUs, and pass on 1 GPU.
        let split = <T as clap::Parser>::parse_from(["t", "--device", "0,1", "--split", "30,70"]).e;
        assert!(split.with(&serde_json::json!({"device": "0,1,2"})).is_err());
        assert_eq!(split.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);
    }

    #[test]
    fn projector_and_table_stay_with_their_model() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let mut e = <T as clap::Parser>::parse_from(["t"]).e;
        let dir = std::env::temp_dir().join(format!("strata-aux-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf, other) = (dir.join("mmproj.gguf"), dir.join("notes.txt"));
        std::fs::write(&gguf, b"GGUF\x03\0\0\0").unwrap();
        std::fs::write(&other, b"hello").unwrap();
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        let s = |p: &std::path::Path| p.display().to_string();
        let flag = dir.join("flag.gguf");
        e.ple = Some(flag.clone());
        assert_eq!(e.ple_for(&b), Some(flag.as_path()), "no page choice gives the flag");
        e.set_aux(&serde_json::json!({"mmproj": s(&gguf), "ple": s(&gguf)}), &a).unwrap();
        e.set_aux(&serde_json::json!({"mmproj": "none"}), &b).unwrap();
        assert_eq!((e.mmproj_for(&a), e.mmproj_for(&b)), (Some(gguf.clone()), None));
        assert_eq!(e.aux[&a].1.as_ref(), Some(&gguf));
        assert_eq!(e.ple_for(&a), Some(gguf.as_path()), "the page's choice wins");
        // Absent keeps, "" takes the default back, and an entry with nothing left goes.
        e.set_aux(&serde_json::json!({"ple": ""}), &a).unwrap();
        assert_eq!(e.ple_for(&a), Some(flag.as_path()), "back to the flag");
        assert_eq!(e.aux[&a], (Some(gguf.clone()), None));
        e.set_aux(&serde_json::json!({"mmproj": ""}), &a).unwrap();
        assert!(!e.aux.contains_key(&a));
        // Only a GGUF file by its full path; a bad value changes nothing.
        for bad in [serde_json::json!({"mmproj": s(&other)}), serde_json::json!({"mmproj": "mmproj.gguf"}), serde_json::json!({"ple": "none"}),
            serde_json::json!({"ple": s(&dir.join("missing.gguf"))}), serde_json::json!({"mmproj": s(&dir)}), serde_json::json!({"mmproj": 1})] {
            assert!(e.clone().set_aux(&bad, &b).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_rows_takes_its_three_modes() {
        use super::PleRows;
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        assert_eq!(<T as clap::Parser>::parse_from(["t"]).e.ple_rows(), None, "no flag: the environment decides");
        for (m, rows) in [("auto", PleRows::Auto), ("ram", PleRows::Ram), ("disk", PleRows::Disk)] {
            assert_eq!(<T as clap::Parser>::try_parse_from(["t", "--ple-rows", m]).unwrap().e.ple_rows(), Some(rows));
        }
        assert!(<T as clap::Parser>::try_parse_from(["t", "--ple-rows", "ssd"]).is_err());
    }

    #[test]
    fn load_options_set_and_clear_ple_rows() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t", "--ple-rows", "ram"]).e;
        assert_eq!(e.with(&serde_json::json!({})).unwrap().ple_rows.as_deref(), Some("ram"), "absent keeps the flag's");
        assert_eq!(e.with(&serde_json::json!({"ple_rows": "disk"})).unwrap().ple_rows.as_deref(), Some("disk"));
        assert_eq!(e.with(&serde_json::json!({"ple_rows": ""})).unwrap().ple_rows, None, "`serve` puts the server's own back");
        for bad in [serde_json::json!({"ple_rows": "ssd"}), serde_json::json!({"ple_rows": true})] { assert!(e.with(&bad).is_err(), "{bad}"); }
    }

    #[test]
    fn a_router_section_sets_ple_rows_for_its_model_only() {
        let p = std::env::temp_dir().join(format!("strata-router-ple-rows-{}.toml", std::process::id()));
        std::fs::write(&p, "ple-rows = \"ram\"\n\n[a]\nmodel = \"a.gguf\"\nple-rows = \"disk\"\n\n[b]\nmodel = \"b.gguf\"\n").unwrap();
        let args = ["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec();
        let e = super::expand_router(args).unwrap().1.unwrap().entries;
        assert_eq!((e[0].engine.ple_rows.as_deref(), e[1].engine.ple_rows.as_deref()), (Some("disk"), Some("ram")),
            "a section's own, else the shared one");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn load_margin_parses_the_flag_forms() {
        let spec = |v: serde_json::Value| super::load_margin(&v, &[0, 1]);
        let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(spec(serde_json::json!(512)).unwrap(), Some(strs(&["512"])));
        assert_eq!(spec(serde_json::json!("512,256")).unwrap(), Some(strs(&["512", "256"])));
        assert_eq!(spec(serde_json::json!("0:512,1:256")).unwrap(), Some(strs(&["0:512", "1:256"])));
        assert_eq!(spec(serde_json::Value::Null).unwrap(), None);
        assert!(spec(serde_json::json!("512.5")).is_err());
        assert!(spec(serde_json::json!("512,big")).is_err());
        assert!(spec(serde_json::json!("512,256,128")).is_err(), "one value per device of the two");
        assert!(spec(serde_json::json!("0:512,0:256")).is_err());
        assert!(spec(serde_json::json!(",")).is_err());
        assert!(spec(serde_json::json!("512,,256")).is_err());
        assert!(spec(serde_json::json!("512,")).is_err());
        assert!(spec(serde_json::json!("")).is_err());
        assert_eq!(spec(serde_json::json!(" 512 , 256 ")).unwrap(), Some(strs(&["512", "256"])));
        assert!(spec(serde_json::json!([512, 256])).is_err());
        // Per-GPU indices are checked against the server's devices too.
        assert!(super::load_margin(&serde_json::json!("2:512"), &[0, 1]).is_err());
    }

    #[test]
    fn vram_margins_are_per_device() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(vram_margins(&spec(&["512"]), &[0, 1]).unwrap(), [512, 512]);
        assert_eq!(vram_margins(&spec(&["512", "256"]), &[1, 0]).unwrap(), [512, 256]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[1, 0]).unwrap(), [256, 512]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[0, 1]).unwrap(), [512, 256]);
    }

    #[test]
    fn vram_margins_reject_bad_specs() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [&["512", "256"][..], &["0:512", "0:256"][..], &["0:512", "256"][..]] {
            let e = vram_margins(&spec(bad), &[0]).unwrap_err().to_string();
            assert!(e.starts_with("--vram-margin"), "{bad:?}: {e}");
        }
        assert!(vram_margins(&spec(&["2:512"]), &[0, 1]).unwrap_err().to_string().contains("not in --device"));
        assert!(vram_margins(&spec(&["x:512"]), &[0]).unwrap_err().to_string().contains("not a GPU index"));
    }

    /// SMT siblings share one `thread_siblings_list`: 4 logical CPUs, 2 physical cores.
    #[cfg(target_os = "linux")]
    #[test]
    fn physical_cores_count_distinct_sibling_groups() {
        let d = std::env::temp_dir().join(format!("strata_cpu_topology_{}", std::process::id()));
        for (cpu, siblings) in [(0, "0,2"), (2, "0,2"), (1, "1,3"), (3, "1,3")] {
            let p = d.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("thread_siblings_list"), siblings).unwrap();
        }
        std::fs::create_dir_all(d.join("cpufreq")).unwrap();
        assert_eq!(cpu_topology_groups(&d), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// One `GetLogicalProcessorInformationEx` record per core, each as long as its size field says.
    #[test]
    fn info_records_follow_their_sizes() {
        let rec = |size: u32| { let mut r = vec![0u8; size as usize]; r[4..8].copy_from_slice(&size.to_ne_bytes()); r };
        let buf: Vec<u8> = [48, 48, 80, 48].into_iter().flat_map(rec).collect();
        assert_eq!(super::count_info_records(&buf), 4);
        assert_eq!(super::count_info_records(&buf[..100]), 2);  // the third header is cut off
        assert_eq!(super::count_info_records(&[]), 0);
        assert_eq!(super::count_info_records(&[0; 16]), 0);  // a zero size ends the walk
    }

    /// An MTP depth wins only when its decode beats every lower depth measured; a prefill swing cannot carry it.
    #[test]
    fn calibrate_keeps_mtp_depths_the_decode_backs() {
        use rusting_strata::calibrate::{Knobs, Measurement, SearchResult, Trial};
        let t = |mtp: f64, prefill: f64, decode: f64, score: f64| {
            let mut k = Knobs::default();
            k.set("chunk", 4096.0); k.set("mtp", mtp); k.set("short", 32.0);
            Trial { knobs: k, measurements: vec![Measurement { prefill_tok_s: prefill, decode_tok_s: decode, ..Default::default() }],
                    score, error: None, elapsed_ms: 0, workloads: 1 }
        };
        // The 1.5.1 run of the issue: baseline 181/12.2, mtp 2 at 236/9.7 scored above it on prefill alone.
        let base = t(0.0, 181.0, 12.2, 1.02);
        let trials = vec![base.clone(), t(1.0, 239.0, 8.5, 0.959), t(4.0, 236.0, 8.7, 0.963), t(2.0, 236.0, 9.7, 1.03)];
        let result = |best: &Trial| SearchResult { best: best.clone(), baseline: vec![], trials: trials.clone(), samples_used: 3,
                                                    stop_reason: "converged".into(), elapsed_ms: 0, seed: 1 };
        assert!(!super::mtp_supported(&trials[3], &trials));
        assert_eq!(super::backed_best(&result(&trials[3])).unwrap().knobs, base.knobs);
        // Depth 4 must also beat depth 1, not only the baseline.
        let mut more = trials.clone();
        more.push(t(1.0, 180.0, 20.0, 1.2));
        assert!(super::mtp_supported(&more[4], &more));
        assert!(!super::mtp_supported(&t(4.0, 180.0, 19.0, 1.3), &more));
        assert!(super::mtp_supported(&t(4.0, 180.0, 21.0, 1.3), &more));
        // A backed winner stays.
        assert!(super::backed_best(&result(&base)).is_none());
    }

    #[test]
    fn parallel_mtp_are_explained() {
        // `--parallel` with MTP: MTP off, one message naming both flags.
        let (n, p, k) = resolve_flags(true, 4, 1, 1).unwrap();
        assert_eq!((p, k), (4, 0));
        assert_eq!(n, ["--parallel 4 and --mtp 1: not supported together, decoding without MTP drafts"]);
    }

    #[test]
    fn mtp_without_a_head_runs_without_drafts() {
        let (n, _, k) = resolve_flags(true, 1, 3, 0).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--mtp 3: this model has no MTP head: decoding without drafts"]);
        // A model with a head keeps its drafts.
        let (n, _, k) = resolve_flags(true, 1, 3, 1).unwrap();
        assert!(n.is_empty() && k == 3);
    }

    /// The head named for the model wins; else the only head is taken, and of several unnamed heads none.
    #[test]
    fn mtp_head_named_for_the_model_wins() {
        let m = Path::new("/m/Qwen-Q4_K_M.gguf");
        let p = |s: &[&str]| s.iter().map(PathBuf::from).collect::<Vec<_>>();
        assert_eq!(pick_mtp_head(m, p(&["/m/a-mtp.gguf", "/m/MTP-qwen-q4_k_m.gguf"])), Some("/m/MTP-qwen-q4_k_m.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf"])), Some("/m/mtp-Q8_0.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf", "/m/mtp-BF16.gguf"])), None);
        assert_eq!(pick_mtp_head(m, vec![]), None);
    }

    #[test]
    fn cpu_requires_the_gpu_for_both() {
        let (n, _, k) = resolve_flags(false, 2, 1, 1).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--parallel 2: requires --gpu (the CPU answers one request at a time)",
                       "--mtp 1: requires --gpu: decoding without drafts"]);
        // No flags set (0 means unset) prints nothing.
        assert_eq!(resolve_flags(false, 0, 0, 0).unwrap(), (vec![], 1, 0));
    }

    #[test]
    fn parallel_range_is_rejected() {
        for n in [256, 1000] {
            let e = resolve_flags(true, n, 0, 0).unwrap_err().to_string();
            assert_eq!(e, format!("--parallel {n}: 1 to 255 slots"));
        }
        assert!(resolve_flags(true, 255, 0, 0).is_ok());
        assert_eq!(resolve_flags(true, 1, 0, 0).unwrap(), (vec![], 1, 0));
    }
}

#[cfg(test)]
mod timing_tests {
    use super::{llama_timings, serve::Last};

    #[test]
    fn timings_match_llama_server() {
        let last = Last { prompt_tokens: 100, cached_tokens: 40, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        let t = llama_timings(&last, None);
        // llama-server counts the uncached prompt in prompt_n and the reused part in cache_n.
        assert_eq!(t["prompt_n"], 60);
        assert_eq!(t["cache_n"], 40);
        assert_eq!(t["prompt_ms"], 60.0);
        assert_eq!(t["prompt_per_second"], 1000.0);
        assert_eq!(t["prompt_per_token_ms"], 1.0);
        assert_eq!(t["predicted_n"], 20);
        assert_eq!(t["predicted_ms"], 400.0);
        assert_eq!(t["predicted_per_second"], 50.0);
        assert_eq!(t["predicted_per_token_ms"], 20.0);
        // No drafts proposed: the counters are absent, not zero.
        assert!(t.get("draft_n").is_none());
        assert!(t.get("draft_n_accepted").is_none());
    }

    #[test]
    fn timings_carry_draft_counts() {
        let last = Last { prompt_tokens: 100, cached_tokens: 0, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        // The names and meanings are llama-server's: drafted tokens and accepted ones.
        let t = llama_timings(&last, Some((37, 27)));
        assert_eq!(t["draft_n"], 37);
        assert_eq!(t["draft_n_accepted"], 27);
    }
}

#[cfg(test)]
mod bench_tests {
    use super::{bench_record, round1, BenchMeta, BenchResult, Cli, ExpertStats, Stat};
    use clap::Parser;
    use serde_json::Value;
    use std::path::Path;

    #[test]
    fn cpu_inference_loader_selects_requested_numerics() {
        use super::{Cmd, Gguf, Model, State, ops};
        let Some(path) = std::env::var_os("STRATA_CPU_PARITY_MODEL") else { return };
        let g = Gguf::open(Path::new(&path)).unwrap();
        let reference = Model::load(&g).unwrap();
        let Some(Cmd::Bench { mut engine, .. }) = Cli::parse_from(["rustingstrata", "bench", "--model", "fixture"]).cmd else { unreachable!() };
        let model = engine.load_inference_model(&g, None).unwrap();
        let mut a = State::new(&reference.cfg);
        let mut b = State::new(&model.cfg);
        let mut token = 42;
        for _ in 0..4 {
            let want = reference.step(&mut a, token);
            let got = model.step(&mut b, token);
            assert_eq!(got, want, "CPU generation logits changed at step {}", b.pos);
            token = ops::argmax(&want) as u32;
        }
        engine.fast_cpu = true;
        let fast = engine.load_inference_model(&g, None).unwrap();
        let expected = Model::load_with_matvec(&g, None, &[], true).unwrap();
        assert_eq!(fast.step(&mut State::new(&fast.cfg), token), expected.step(&mut State::new(&expected.cfg), token));
    }

    fn meta() -> BenchMeta<'static> {
        BenchMeta {
            backend: "cpu",
            backend_arg: None,
            device: &[],
            model: Path::new("/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"),
            ctx: 32896,
            chunk: 4096,
            kv: "f16",
            mtp: 0,
            tg: 128,
            reps: 3,
        }
    }

    fn result(pp: usize, prefill: Stat, decode: Stat) -> BenchResult {
        BenchResult { pp, prefill, decode, bytes_per_token: 0, decode_median: decode.mean }
    }

    fn parsed(record: &Value) -> Value {
        // One compact object plus a newline is what reaches the file: it must parse back unchanged.
        let mut line = serde_json::to_string(record).unwrap();
        line.push('\n');
        assert!(line.ends_with("}\n") && line.matches('\n').count() == 1);
        serde_json::from_slice::<Value>(line.as_bytes()).unwrap()
    }

    #[test]
    fn bench_record_schema_and_one_result_per_pp_in_order() {
        let st = |x: f64| Stat { mean: round1(x), min: round1(x), max: round1(x) };
        let results = [result(512, st(2135.7), st(129.5)), result(4096, st(1900.0), st(120.0)), result(32768, st(1500.0), st(80.0))];
        let v = parsed(&bench_record(&meta(), &results, None, 1_762_617_600));
        assert_eq!(v["schema"], "strata.bench.v1");
        assert_eq!(v["unix_time"], 1_762_617_600u64);
        assert_eq!(v["backend"], "cpu");
        assert!(v.get("backend_arg").is_none());
        assert_eq!(v["device"], serde_json::json!([]));
        assert_eq!(v["model"]["name"], "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!(v["model"]["path"], "/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!((v["ctx"].as_u64(), v["chunk"].as_u64(), v["mtp"].as_u64()), (Some(32896), Some(4096), Some(0)));
        assert_eq!((v["tg"].as_u64(), v["reps"].as_u64()), (Some(128), Some(3)));
        let rs = v["results"].as_array().unwrap();
        assert_eq!(rs.iter().map(|r| r["pp"].as_u64().unwrap()).collect::<Vec<_>>(), [512, 4096, 32768]);
        assert_eq!(rs[0]["prefill_tok_s"]["mean"], 2135.7);
    }

    #[test]
    fn bench_record_rates_match_the_text_rendering() {
        let raw_p = [2144.9, 2129.6, 2132.6];
        let raw_d = [128.9, 129.8, 129.8];
        let (p, d) = (Stat::of(&raw_p), Stat::of(&raw_d));
        let text = format!("pp {:6}: prefill {} tok/s | tg {}: decode {} tok/s", 512, p.text(), 32, d.text());
        let v = parsed(&bench_record(&meta(), &[result(512, p, d)], None, 0));
        for (key, stat) in [("prefill_tok_s", p), ("decode_tok_s", d)] {
            let o = &v["results"][0][key];
            assert_eq!(o["mean"], stat.mean);
            assert_eq!(o["min"], stat.min);
            assert_eq!(o["max"], stat.max);
            // The same decimal strings the text line carries.
            assert!(text.contains(&format!("{:.1}", o["mean"].as_f64().unwrap())));
        }
        assert_eq!(format!("{:.1}", p.mean), "2135.7");
        assert_eq!(format!("{:.1}", p.min), "2129.6");
        assert_eq!(format!("{:.1}", p.max), "2144.9");
        assert!(text.starts_with("pp    512: prefill 2135.7 (2129.6-2144.9) tok/s | tg 32: decode 129.5 (128.9-129.8) tok/s"));
    }

    #[test]
    fn bench_record_omits_expert_without_a_cache() {
        let v = parsed(&bench_record(&meta(), &[result(512, Stat { mean: 1.0, min: 1.0, max: 1.0 }, Stat { mean: 2.0, min: 2.0, max: 2.0 })], None, 0));
        assert!(v.get("expert").is_none());
        assert!(v["results"][0].get("expert").is_none());
    }

    #[test]
    fn bench_record_expert_object_uses_the_printed_numbers() {
        let stats = ExpertStats {
            hits: 1024, misses: 0, swaps: 3, resident: 10240, total: 10240,
            bytes_per_token: 329_006_694, cached: true, all_fast: true,
        };
        let mut r = result(512, Stat { mean: 2135.7, min: 2129.6, max: 2144.9 }, Stat { mean: 129.5, min: 128.9, max: 129.8 });
        r.bytes_per_token = 329_006_694;
        r.decode_median = 129.7;
        let mut m = meta();
        m.backend = "vulkan";
        m.backend_arg = Some("vulkan");
        m.device = &[0];
        let v = parsed(&bench_record(&m, &[r], Some(&stats), 0));
        assert_eq!(v["backend"], "vulkan");
        assert_eq!(v["backend_arg"], "vulkan");
        assert_eq!(v["device"], serde_json::json!([0]));
        let e = &v["expert"];
        assert_eq!(e["hit_rate_pct"], 100.0);
        assert_eq!((e["misses"].as_u64(), e["swaps"].as_u64()), (Some(0), Some(3)));
        assert_eq!((e["resident"].as_u64(), e["total"].as_u64()), (Some(10240), Some(10240)));
        assert_eq!(e["bytes_per_token"], 329_006_694u64);
        assert_eq!(e["mb_per_token"], 313.8);
        let pe = &v["results"][0]["expert"];
        assert_eq!(pe["bytes_per_token"], 329_006_694u64);
        assert_eq!(pe["mb_per_token"], 313.8);
        assert_eq!(pe["gb_per_s"], round1(329_006_694.0 * 129.7 / 1e9));
        assert_eq!(pe["at_decode_tok_s"], 129.7);
    }

    /// A model outside the main engine leaves no `STRATA_*` default behind for the next model.
    #[test]
    fn own_state_restores_the_environment() {
        // Safety: no other test reads this variable.
        unsafe { std::env::remove_var("STRATA_GLM_PREFETCH") };
        let st = super::OwnState::new();
        unsafe { std::env::set_var("STRATA_GLM_PREFETCH", "2") };
        drop(st);
        assert!(std::env::var_os("STRATA_GLM_PREFETCH").is_none());
    }

    #[test]
    fn bench_record_rejects_json_out_dash() {
        let e = Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "-"]).err().unwrap();
        assert!(e.to_string().contains("stdout carries the text block"), "{e}");
        assert!(Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "/tmp/x.json"]).is_ok());
    }
}

#[cfg(test)]
mod calibrate_cli_tests {
    use super::*;

    #[test]
    fn a_failing_baseline_does_not_abort_the_search_setup() {
        let (ms, ok) = baseline_samples(Ok(vec![Measurement { prefill_tok_s: 10.0, decode_tok_s: 5.0, ..Default::default() }])).unwrap();
        assert!(ok.is_none());
        assert_eq!(ms.len(), 1);
        let (ms, failed) = baseline_samples(Err::<Vec<Measurement>, _>(anyhow::anyhow!("out of memory\nmore"))).unwrap();
        assert_eq!(failed.as_deref(), Some("out of memory"));
        assert!(ms.is_empty());
    }

    #[test]
    fn lost_device_stops_baseline_and_thread_search() {
        let lost = || anyhow::Error::new(serve::GpuLost).context("bench failed");
        assert!(baseline_samples(Err(lost())).is_err());
        let mut calls = 0;
        let result = thread_pass(&[2, 4], &Knobs::default(), &[], &[], &mut |_, _| {
            calls += 1;
            Err(lost())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_failed_bench_reports_its_error_not_its_banner() {
        let out = "[23:37:48] cuda device 0: RTX, sm_86\n[23:37:49] error: out of memory\n";
        assert_eq!(bench_failure(out, "exit status: 1"), "out of memory");
        assert_eq!(bench_failure("[23:37:48] cuda device 0: RTX, sm_86\n\n", "signal: 9 (SIGKILL)"),
                   "signal: 9 (SIGKILL), last output: [23:37:48] cuda device 0: RTX, sm_86");
    }

    #[test]
    fn spec_defaults_are_added_when_the_lists_omit_them() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into()];
        s.draft_max = vec![4, 8];
        s.ngram_n = vec![3, 6];
        s.mtp_values = vec![2, 0];
        ensure_spec_defaults(&mut s);
        assert!(s.spec_types.contains(&"none".to_string()));
        assert!(s.draft_max.contains(&16));
        assert!(s.ngram_n.contains(&12));
        let b = spec_baseline(&s);
        // The mtp knob is an index: index 1 is the value 0, not the value 1.
        assert_eq!(b.i("mtp"), Some(1));
        assert_eq!(s.mtp_values[b.i("mtp").unwrap()], 0);
    }

    #[test]
    fn the_calibration_file_is_named_like_the_reader_looks_for_it() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        let measured = RefCell::new(String::new());
        assert_eq!(calib_backend_name(&s, &measured), "cuda");
        // CUDA requested but Vulkan really opened: runs look for the Vulkan file, so that is where we write.
        *measured.borrow_mut() = "vulkan".into();
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
        s.backend = Some("cuda".into());
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
    }

    #[test]
    fn gemma_bench_reports_the_chunk_it_actually_used() {
        assert_eq!(gemma_bench_chunk(Some("512")), 512);
        assert_eq!(gemma_bench_chunk(Some("nonsense")), 256);
        assert_eq!(gemma_bench_chunk(None), 256);
    }

    #[test]
    fn a_new_calibration_clears_the_stale_v1_split() {
        let mut v = serde_json::json!({"chunk": 4096, "split": {"devices": [0, 1], "layers": [12, 28]}, "gpu": "RTX"});
        drop_split(&mut v);
        assert!(v.get("split").is_none());
        assert_eq!(v["chunk"], 4096);
        assert_eq!(v["gpu"], "RTX");
    }

    #[test]
    fn explicit_chunk_environment_variables_are_not_overwritten() {
        let all = chunk_env_updates(512, |_| false);
        assert_eq!(all.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                   vec!["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"]);
        assert!(all.iter().all(|(_, v)| v == "512"));
        let kept = chunk_env_updates(512, |k| k == "STRATA_DS_CHUNK");
        assert_eq!(kept.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                   vec!["STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"]);
        assert!(chunk_env_updates(512, |_| true).is_empty());
    }

    #[test]
    fn calibration_chunk_environment_is_restored_for_the_next_model() {
        const KEY: &str = "STRATA_TEST_CALIB_RESTORE";
        let original = std::env::var_os(KEY);
        unsafe { std::env::remove_var(KEY) }
        CALIB_ENV.lock().unwrap().push((KEY, original.clone()));
        unsafe { std::env::set_var(KEY, "256") }
        assert_eq!(std::env::var_os(KEY).as_deref(), Some(std::ffi::OsStr::new("256")));
        restore_calib_env();
        assert_eq!(std::env::var_os(KEY), original, "the next model must not inherit this chunk");
    }

    #[test]
    fn workloads_must_fit_the_context_being_measured() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048; s.pp = vec![128, 4096]; s.tg = 16;
        let e = check_workload_ctx(&s).unwrap_err();
        assert!(e.to_string().contains("exceeds --ctx 2048"), "{e}");
        s.pp = vec![128, 512];
        assert!(check_workload_ctx(&s).is_ok());
    }

    #[test]
    fn cli_parses_the_v2_calibration_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--samples", "7", "--reps", "2",
            "--pp", "128,512", "--tg", "16", "--chunk-values", "1024,2048", "--task", "user:prompts.txt",
            "--seed", "9", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { samples, reps, pp, tg, chunk_values, task, seed, dry_run, sub, .. } => {
                assert_eq!((samples, reps, tg, seed), (7, 2, 16, 9));
                assert_eq!(pp, vec![128, 512]);
                assert_eq!(chunk_values, Some(vec![1024, 2048]));
                assert_eq!(task, vec!["user:prompts.txt"]);
                assert!(dry_run);
                assert!(sub.is_none());
            }
            _other => panic!("wrong command"),
        }
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--chunk-values", "1024,0"]).is_err(), "chunk 0 is the server's own chunk, not a size");
    }

    #[test]
    fn calibrate_takes_the_setup_flags_of_the_runs_and_hands_them_to_bench() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--kv", "turbo4-3", "--k", "q8", "--v", "f16", "--ple", "t.gguf",
            "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0", "--arena", "--host-share", "4",
        ]).unwrap();
        let Some(Cmd::Calibrate { kv, setup, .. }) = cli.cmd else { panic!("wrong command") };
        assert_eq!(kv, "turbo4-3");
        assert_eq!(setup.ple, Some(PathBuf::from("t.gguf")));
        let args = setup.args();
        assert_eq!(args, ["--k", "q8", "--v", "f16", "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0", "--host-share", "4", "--arena"]);
        // `bench` must take every one of them, with the flags calibrate always passes.
        let bench = ["rustingstrata", "bench", "--model", "m.gguf", "--kv", "turbo4-3"].into_iter().chain(args.iter().map(String::as_str));
        assert!(matches!(Cli::try_parse_from(bench).unwrap().cmd, Some(Cmd::Bench { .. })));
        let spec = Cli::try_parse_from(["rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--v", "q4", "--ple", "t.gguf"]).unwrap();
        let Some(Cmd::Calibrate { sub: Some(CalibrateSub::Spec { setup, .. }), .. }) = spec.cmd else { panic!("wrong command") };
        assert_eq!(setup.args(), ["--v", "q4"]);
    }

    #[test]
    fn serve_calibrate_forwards_kv_setup_and_aux_flag() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--ctx", "32768", "--kv", "turbo4-3", "--k", "q8", "--v", "f16", "--kv-host", "3", "--ple-rows", "disk",
            "--threads", "6", "--cache-ram", "0", "--ram-margin", "1024", "--max-ram", "8192",
            "--cpu-frac", "0.5", "--host-share", "4", "--arena", "--pin", "--prefill-cpu",
            "--backend", "vulkan", "--device", "1,0", "--split", "30,70", "--vram-margin", "0:512,1:256",
            "--mtp-model", "head.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("wrong command") };
        let mb = vram_margins(&engine.vram_margin, &engine.device).unwrap();
        let s = serve_calib_settings(Path::new("m.gguf"), &engine, &mb);
        assert_eq!(s.ctx, 32768);
        assert_eq!(s.kv, "turbo4-3");
        assert_eq!(s.backend.as_deref(), Some("vulkan"));
        assert_eq!(s.device, vec![1, 0]);
        assert_eq!(s.vram_margin, vec!["256", "512"]);
        assert_eq!(s.aux, Some(("--mtp-model", PathBuf::from("head.gguf"))));
        assert_eq!(s.extra, [
            "--k", "q8", "--v", "f16", "--kv-host", "3", "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0",
            "--ram-margin", "1024", "--max-ram", "8192", "--cpu-frac", "0.5", "--host-share", "4",
            "--arena", "--pin", "--prefill-cpu",
        ]);

        // Every forwarded flag must round-trip cleanly through `bench_sample_args` into `Cmd::Bench`.
        let mut bench_args = vec![std::ffi::OsString::from("rustingstrata")];
        bench_args.extend(bench_sample_args(&s, &Knobs::default(), &s.pp, s.reps, Path::new("out.json"), None));
        let Some(Cmd::Bench { engine: bench, .. }) = Cli::try_parse_from(&bench_args).unwrap().cmd else { panic!("wrong command") };
        assert_eq!(bench.ctx, 32768);
        assert_eq!(bench.kv, "turbo4-3");
        assert_eq!(bench.k.as_deref(), Some("q8"));
        assert_eq!(bench.v.as_deref(), Some("f16"));
        assert_eq!(bench.kv_host.as_deref(), Some("3"));
        assert_eq!(bench.ple_rows.as_deref(), Some("disk"));
        assert_eq!(bench.threads, Some(6));
        assert_eq!(bench.cache_ram, 0);
        assert_eq!(bench.ram_margin, 1024);
        assert_eq!(bench.max_ram, 8192);
        assert_eq!(bench.cpu_frac, Some(0.5));
        assert_eq!(bench.host_share, 4);
        assert!(bench.arena && bench.pin && bench.prefill_cpu);
        assert_eq!(bench.backend.as_deref(), Some("vulkan"));
        assert_eq!(bench.device, vec![1, 0]);
        // `calibrate` intentionally uses the free-VRAM split across `--device` and ignores `--split` (docs/CALIBRATION.md).
        assert_eq!(bench.split, None);
        assert_eq!(bench.vram_margin, vec!["256", "512"]);
        assert_eq!(bench.mtp_model, Some(PathBuf::from("head.gguf")));
        assert_eq!(bench.draft_model, None);

        // Web load options clear stale --k/--v when `kv` is changed and update `threads`/`cache_ram`.
        let updated = engine.with(&json!({"kv": "q4", "threads": 8, "cache_ram": 4096})).unwrap();
        let s2 = serve_calib_settings(Path::new("m.gguf"), &updated, &[256, 512]);
        assert_eq!(s2.kv, "q4");
        assert!(!s2.extra.iter().any(|a| a == "--k" || a == "--v" || a == "--cache-ram"));
        assert!(s2.extra.windows(2).any(|w| w == ["--threads", "8"]));

        // `--draft-model` maps to `--draft-model` (and takes precedence over `--mtp-model`), while defaults emit no extra flags.
        let cli_draft = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--mtp-model", "head.gguf", "--draft-model", "draft.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine: e_draft, .. }) = cli_draft.cmd else { panic!("wrong command") };
        let s_draft = serve_calib_settings(Path::new("m.gguf"), &e_draft, &[512]);
        assert_eq!(s_draft.kv, "f16");
        assert_eq!(s_draft.aux, Some(("--draft-model", PathBuf::from("draft.gguf"))));
        assert!(s_draft.extra.is_empty());
    }

    #[test]
    fn bench_sample_args_maps_direct_and_indexed_knobs() {
        let parse = |args: Vec<std::ffi::OsString>| {
            let mut argv = vec![std::ffi::OsString::from("rustingstrata")];
            argv.extend(args);
            let Some(Cmd::Bench { engine, .. }) = Cli::try_parse_from(&argv).unwrap().cmd else { panic!("wrong command") };
            engine
        };

        // Main calibration: chunk, short, and mtp knobs are literal values (no --spec-* flags).
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let mut main_knobs = Knobs::default();
        main_knobs.set("chunk", 1024.0);
        main_knobs.set("short", 513.0);
        main_knobs.set("mtp", 3.0);
        let main_args = bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None);
        assert!(!main_args.iter().any(|a| a == "--spec-type"));
        let bench = parse(main_args);
        assert_eq!((bench.chunk, bench.short, bench.mtp), (Some(ChunkArg::Fixed(1024)), Some(513), Some(3)));
        assert_eq!("dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("Dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("2048".parse::<ChunkArg>(), Ok(ChunkArg::Fixed(2048)));
        assert!("fast".parse::<ChunkArg>().is_err());
        assert_eq!(bench.threads, None, "no threads knob, no --threads: the engine keeps its own default");
        main_knobs.set("threads", 4.0);
        let bench = parse(bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.threads, Some(4));

        // Spec sweep: mtp, spec_type, draft_max, and ngram_n are indices (distinct from values) and clamp at len - 1.
        let mut spec = CalibSettings::new(PathBuf::from("m.gguf"));
        spec.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into()];
        spec.draft_max = vec![4, 10, 16];
        spec.ngram_n = vec![3, 7, 12];
        spec.mtp_values = vec![0, 4, 2];
        let mut spec_knobs = Knobs::default();
        spec_knobs.set("mtp", 1.0);       // index 1 -> value 4 (not literal 1)
        spec_knobs.set("spec_type", 2.0); // index 2 -> "ngram-mod"
        spec_knobs.set("draft_max", 1.0); // index 1 -> value 10 (not literal 1)
        spec_knobs.set("ngram_n", 99.0);  // out-of-range -> clamps to last element 12
        let bench = parse(bench_sample_args(&spec, &spec_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(4));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 10);
        assert_eq!(bench.spec_ngram_size_n, 12);

        // Out-of-range mtp / spec_type / draft_max indices also clamp safely to the last entry.
        let mut clamped = Knobs::default();
        clamped.set("mtp", 99.0);
        clamped.set("spec_type", 99.0);
        clamped.set("draft_max", 99.0);
        clamped.set("ngram_n", 1.0);      // index 1 -> value 7
        let bench = parse(bench_sample_args(&spec, &clamped, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(2));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 16);
        assert_eq!(bench.spec_ngram_size_n, 7);
    }

    #[test]
    fn cli_parses_the_spec_subcommand() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--tasks", "prose,coding",
            "--spec-types", "none,ngram-simple,ngram-mod", "--draft-max", "4,8", "--ngram-n", "3,6",
            "--samples", "5", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { sub: Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, samples, dry_run, .. }), .. } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(tasks, vec!["prose", "coding"]);
                assert_eq!(spec_types, vec!["none", "ngram-simple", "ngram-mod"]);
                assert_eq!((draft_max, ngram_n, samples), (vec![4, 8], vec![3, 6], 5));
                assert!(dry_run);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    fn draft_counts_are_read_from_both_json_and_stdout() {
        let v = serde_json::json!({"drafts": {"made": 300, "accepted": 285}});
        assert_eq!(parse_drafts(&v, ""), (300, 285));
        // The arch-specific benchners print "accepted <accepted>/<made>".
        assert_eq!(parse_drafts(&serde_json::Value::Null, "speculative drafts accepted 285/300 (95.0%)"), (300, 285));
        assert_eq!(parse_drafts(&serde_json::Value::Null, "no drafts here"), (0, 0));
    }

    #[test]
    fn workload_groups_keep_task_and_depth_order() {
        let ws = vec![
            Workload::new(128, 16, "prose"), Workload::new(512, 16, "coding"),
            Workload::new(2048, 16, "prose"), Workload::new(96, 16, "coding"),
        ];
        let g = workload_groups(&ws);
        assert_eq!(g.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["prose", "coding"]);
        assert_eq!(g[0].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![128, 2048]);
        assert_eq!(g[1].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![512, 96]);
        assert_eq!(g[0].1[0].0, 0);
        assert_eq!(g[0].1[1].0, 2);
    }

    #[test]
    fn spec_space_stores_indices_not_actual_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into(), "ngram-cache".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        s.mtp_values = vec![0, 2];
        let space = spec_space(&s);
        assert_eq!(space[0].values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(space[1].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[2].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[3].values, vec![0.0, 1.0]);
    }

    #[test]
    fn a_spec_sweep_preserves_the_engine_calibration() {
        let old = serde_json::json!({"chunk": 2048, "mtp": 2, "ctx": 8192, "short": 32, "threads": 6,
                                     "measured": {"prefill_tok_s": 100}, "best": {"chunk": 2048}});
        let spec = serde_json::json!({"prose": {"spec_type": "ngram-mod"}});
        let v = merge_spec_calibration(old, &spec, "inkling2_loop", "RTX", 1234);
        assert_eq!(v["chunk"], 2048);
        assert_eq!(v["mtp"], 2);
        assert_eq!(v["ctx"], 8192);
        assert_eq!(v["measured"]["prefill_tok_s"], 100);
        assert_eq!(v["spec"]["prose"]["spec_type"], "ngram-mod");
        assert_eq!(v["gpu"], "RTX");
        assert_eq!(v["bytes"], 1234);
    }

    #[test]
    fn thread_candidates_run_from_half_the_cores_to_all_of_them() {
        assert_eq!(thread_candidates(None), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(2)), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(3)), vec![2, 3]);
        assert_eq!(thread_candidates(Some(4)), vec![2, 3, 4]);
        assert_eq!(thread_candidates(Some(6)), vec![3, 4, 5, 6]);
        assert_eq!(thread_candidates(Some(8)), vec![4, 6, 7, 8]);
        assert_eq!(thread_candidates(Some(16)), vec![8, 12, 14, 15, 16]);
    }

    #[test]
    fn a_pinned_threads_flag_is_not_searched_in_either_spelling() {
        for flags in [vec!["--threads", "4"], vec!["--threads=4"]] {
            let argv = ["rustingstrata", "calibrate", "--model", "m.gguf"].into_iter().chain(flags);
            let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(argv).unwrap().cmd else { panic!("wrong command") };
            assert_eq!(setup.args(), ["--threads", "4"]);
            assert!(threads_to_search(setup.threads, Some(6)).is_empty());
        }
        let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap().cmd
            else { panic!("wrong command") };
        assert_eq!(threads_to_search(setup.threads, Some(6)), vec![3, 4, 5, 6]);
    }

    #[test]
    fn a_calibration_file_keeps_threads_only_when_this_run_searched_it() {
        let mut v = json!({"chunk": 2048, "threads": 4});
        let mut k = Knobs::default();
        set_calibrated_threads(&mut v, &k);
        assert!(v.get("threads").is_none(), "an earlier run's threads must not survive a run that did not search it");
        assert_eq!(v["chunk"], 2048);
        k.set("threads", 5.0);
        set_calibrated_threads(&mut v, &k);
        assert_eq!(v["threads"], 5);
    }

    #[test]
    fn threads_are_not_a_knob_of_the_search() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.threads_values = vec![3, 4, 5, 6];
        let space = build_space("qwen35moe", &s, true);
        assert_eq!(space.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), ["chunk", "mtp", "short"]);
        assert_eq!(baseline_knobs(&space, "qwen35moe").i("threads"), None);
    }

    #[test]
    fn a_thread_count_is_picked_only_when_it_beats_all_cores_by_min_gain() {
        let all = 6;
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.01), (4, 1.015), (3, 0.9)], all), None, "inside the noise");
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.03), (4, 1.08), (3, 1.05)], all), Some(4));
        assert_eq!(pick_threads(&[(6, 1.00), (4, 1.0201)], all), Some(4));
        assert_eq!(pick_threads(&[(4, 1.5), (3, 1.4)], all), None, "all cores did not measure: nothing to compare with");
        assert_eq!(pick_threads(&[(6, 0.0), (4, 1.0)], all), None);
        assert_eq!(pick_threads(&[(6, 1.0)], all), None);
    }

    #[test]
    fn the_thread_pass_holds_the_winners_knobs_and_measures_all_cores_too() {
        let mut winner = Knobs::default();
        for (k, v) in [("chunk", 2048.0), ("mtp", 1.0), ("short", 32.0)] { winner.set(k, v); }
        let wl = vec![Workload::new(128, 16, "prose"), Workload::new(512, 16, "prose")];
        let base = vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; 2];
        let seen = std::cell::RefCell::new(Vec::new());
        // Decode is 20 % faster with 4 threads than with the other counts; prefill does not depend on them.
        let mut measure = |k: &Knobs, w: &[Workload]| {
            seen.borrow_mut().push((k.i("threads"), k.i("chunk"), k.i("mtp"), k.i("short")));
            let d = if k.i("threads") == Some(4) { 24.0 } else { 20.0 };
            Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: d, ..Default::default() }; w.len()])
        };
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut measure).unwrap(), Some(4));
        assert_eq!(seen.borrow().iter().map(|s| s.0).collect::<Vec<_>>(), [Some(6), Some(5), Some(4), Some(3)], "all cores first");
        assert!(seen.borrow().iter().all(|s| (s.1, s.2, s.3) == (Some(2048), Some(1), Some(32))));
        // Nothing to compare below 2 candidates, and no gain: no value.
        assert_eq!(thread_pass(&[6], &winner, &wl, &base, &mut measure).unwrap(), None);
        let mut flat = |_: &Knobs, w: &[Workload]| Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; w.len()]);
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut flat).unwrap(), None);
    }

    #[test]
    fn knob_space_is_only_chunk_mtp_and_short() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let main = build_space("qwen35moe", &s, true);
        let names: Vec<_> = main.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["chunk", "mtp", "short"]);
        let base = baseline_knobs(&main, "qwen35moe");
        assert_eq!((base.i("chunk"), base.i("mtp"), base.i("short")), (Some(4096), Some(0), Some(32)));

        // No MTP head: don't spend samples on drafts that the engine cannot use.
        let no_head = build_space("qwen35moe", &s, false);
        assert_eq!(no_head[1].values, vec![0.0]);

        // Own-arch models have only the chunk knob.
        let own = build_space("inkling2_loop", &s, false);
        assert_eq!(own.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), vec!["chunk"]);
    }

    #[test]
    fn chunks_larger_than_the_context_are_dropped() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048;
        let space = build_space("qwen35moe", &s, true);
        let chunks = &space[0].values;
        assert!(chunks.iter().all(|&c| c <= 2048.0), "{chunks:?}");
        assert!(!chunks.contains(&4096.0));
        assert!(!chunks.is_empty());
        s.ctx = 4096;
        assert!(build_space("qwen35moe", &s, true)[0].values.contains(&4096.0));
    }

    #[test]
    fn chunks_that_tie_the_default_on_every_workload_are_not_searched() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.pp, s.ctx) = (vec![512], 8192);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [4096.0], "pp512 cannot tell a chunk from the default 4096");
        (s.pp, s.chunk_values) = (vec![128, 4096], vec![1024, 2048, 4096, 8192]);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "8192 splits no workload differently");
        s.pp = vec![6000];
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0, 8192.0]);
        (s.pp, s.small_chunks) = (vec![512], true);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "a default that fails ties nothing");
    }

    #[test]
    fn dropped_and_added_chunks_say_why() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.ctx, s.chunk_values) = (8192, vec![1024, 2048, 8192, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [4096.0]);
        assert_eq!(notes, [
            "chunk 16384 dropped: larger than --ctx 8192",
            "chunk 1024,2048 dropped: no --pp is 4096 or longer, so each ties the default 4096 on every prompt",
            "chunk 8192 dropped: no --pp is longer than 4096, so each ties the default 4096 on every prompt",
            "chunk 4096 added: the engine default is the baseline",
        ]);
        (s.pp, s.chunk_values) = (vec![4096], vec![1024, 1024, 16384, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [1024.0, 4096.0], "a repeated value is searched once");
        assert_eq!(notes, ["chunk 16384 dropped: larger than --ctx 8192", "chunk 4096 added: the engine default is the baseline"]);
        s.chunk_values = vec![256, 4096];
        s.pp = vec![4096];
        assert!(chunk_candidates("qwen35moe", &s).unwrap().1.is_empty());
        assert!(chunk_candidates("deepseek41", &s).is_none());
    }

    #[test]
    fn the_baseline_chunk_is_each_engines_own_default() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        for (arch, want) in [("gemma4", 256), ("glm5-next", 512), ("hy_v4_flash", 1024), ("kolibri1", 1024), ("gigachat4", 1024),
                             ("inkling2_loop", 256), ("inkling2", 256), ("nemochonk", 256), ("qwen35moe", 4096)] {
            let space = build_space(arch, &s, true);
            let base = baseline_knobs(&space, arch);
            assert_eq!(base.i("chunk"), Some(want), "{arch}");
            assert!(space[0].values.contains(&(want as f64)), "{arch} baseline must be searchable");
        }
        // DeepSeek prefills one token at a time: there is no chunk to search or write.
        assert!(build_space("deepseek41", &s, true).is_empty());
        assert_eq!(arch_default_chunk("deepseek41"), None);
    }

    #[test]
    fn inkling_chunks_larger_than_its_gpu_cap_are_not_searched() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("inkling2_loop", &s, false);
        assert!(space[0].values.iter().all(|&c| c <= 256.0), "{:?}", space[0].values);
    }

    /// The prefill chunk each own forward really uses without a calibration file, and its own variable when one is
    /// set. Process-wide env, so the test drives `own_chunk_with` instead of setting the variables.
    #[test]
    fn own_chunk_follows_each_forward_default_and_its_variable() {
        let unset = |_: &str| None;
        assert_eq!(["gemma4", "glm5-next", "deepseek41", "hy_v4_flash", "kolibri1", "gigachat4", "raon1", "inkling2_loop", "nemochonk"]
            .map(|a| own_chunk_with(a, unset)), [256, 512, 512, 1024, 1024, 1024, 256, 2048, 256]);
        // The variable each architecture reads, and only that one.
        let (gemma, glm, ds) = (|k: &str| (k == "STRATA_G4_CHUNK").then_some(128),
                                |k: &str| (k == "STRATA_GLM_CHUNK").then_some(768),
                                |k: &str| (k == "STRATA_DS_CHUNK").then_some(2048));
        assert_eq!([own_chunk_with("gemma4", gemma), own_chunk_with("glm5-next", gemma), own_chunk_with("hy_v4_flash", gemma)], [128, 512, 1024]);
        assert_eq!([own_chunk_with("glm5-next", glm), own_chunk_with("gemma4", glm), own_chunk_with("kolibri1", glm)], [768, 256, 1024]);
        assert_eq!([own_chunk_with("hy_v4_flash", ds), own_chunk_with("gemma4", ds), own_chunk_with("glm5-next", ds)], [2048, 256, 512]);
    }

    /// Sampling flags take the ranges `serve` checks per request: out of them every reply would end in NaN logits.
    #[test]
    fn sampling_flags_are_range_checked() {
        use clap::Parser;
        let ok = |a: &str| Cli::try_parse_from(["rs", "generate", "--model", "m.gguf", "--prompt", "hi", a]).is_ok();
        assert!(ok("--repeat-penalty=1.1") && ok("--min-p=0.05") && ok("--presence-penalty=-1.5") && ok("--temp=0"));
        assert!(!ok("--repeat-penalty=0") && !ok("--min-p=5") && !ok("--top-p=0") && !ok("--temp=-1") && !ok("--temp=inf"));
    }

    /// The six sampling flags tell "not given" from a given value, so the GGUF's defaults can fill the gap; an
    /// explicit `--temp 0` is still greedy over a GGUF that sets a temperature.
    #[test]
    fn sampling_flags_keep_not_given_apart_from_zero() {
        use clap::Parser;
        let engine = |a: &[&str]| -> super::Engine {
            let mut args = vec!["rs", "chat", "--model", "m.gguf"];
            args.extend_from_slice(a);
            let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(args).unwrap().cmd else { panic!("expected chat") };
            engine
        };
        let e = engine(&[]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (None, None, None, None, None, None));
        let e = engine(&["--temp", "0", "--top-k", "0", "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1", "--penalty-last-n", "0"]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (Some(0.0), Some(0), Some(1.0), Some(0.0), Some(1.0), Some(0)));
    }

    #[test]
    fn short_candidates_cross_the_workload_depths() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        let short = &space.last().unwrap().values;
        assert_eq!(short, &vec![32.0, 129.0, 513.0, 2049.0]);
        // Every threshold above its depth makes that workload take the short path; none is inert.
        for &pp in &s.pp { assert!(short.iter().any(|&t| t > pp as f64 && t <= (pp + 1) as f64)); }
        let mut deep = CalibSettings::new(PathBuf::from("m.gguf"));
        deep.pp = vec![512, 4096, 16384];
        assert_eq!(build_space("qwen35moe", &deep, true).last().unwrap().values, vec![32.0, 513.0, 4097.0]);
    }

    #[test]
    fn spec_baseline_uses_current_defaults_not_first_list_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into(), "none".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        let b = spec_baseline(&s);
        assert_eq!((b.i("spec_type"), b.i("draft_max"), b.i("ngram_n"), b.i("mtp")),
                   (Some(1), Some(2), Some(2), Some(0)));
    }

    #[test]
    fn done_line_includes_per_request_draft_acceptance() {
        let last = serve::Last {
            at: 0,
            model: "Inkling-2-Mini".into(),
            system_tokens: 0,
            cached_tokens: 0,
            prompt_tokens: 185,
            completion_tokens: 318,
            prefill_ms: 204.06,
            decode_ms: 3750.0,
            finish: "stop".into(),
        };
        let plain = format_done_line("open", &last, "", "");
        assert!(!plain.contains("drafts accepted"), "{plain}");
        assert!(plain.ends_with(", finish=stop"), "{plain}");

        let suffix = serve::format_drafts_suffix(serve::draft_delta("speculative ngram", (10, 4), (130, 88)));
        let with_drafts = format_done_line("open", &last, "", &suffix);
        assert!(with_drafts.contains(", speculative ngram drafts accepted 84/120 (70.0%), finish=stop"), "{with_drafts}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_drafts), (120, 84));

        let mtp_suffix = serve::format_drafts_suffix(serve::draft_delta("MTP", (0, 0), (300, 210)));
        let with_both = format_done_line("open", &last, ", expert hit rate 92.5%", &mtp_suffix);
        assert!(with_both.contains(", expert hit rate 92.5%, MTP drafts accepted 210/300 (70.0%), finish=stop"), "{with_both}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_both), (300, 210));
    }
}

#[cfg(test)]
mod nemochonk_bench_bound_tests {
    use super::nemochonk_bench_bounds;

    #[test]
    fn bench_pp_and_tg_are_bounded_by_supported_context() {
        let limit = 262_144;
        assert!(nemochonk_bench_bounds(&[512, 4096], 64, limit).is_ok());
        assert!(nemochonk_bench_bounds(&[limit], 1, limit).is_ok(), "full prompt with no decode forward fits");
        assert!(nemochonk_bench_bounds(&[limit], 2, limit).is_err(), "one decode forward past the limit errors");
        assert!(nemochonk_bench_bounds(&[limit + 1], 1, limit).is_err(), "pp past the limit errors");
        assert!(nemochonk_bench_bounds(&[512], limit, limit).is_err(), "tg past the limit errors");
        // Small --ctx: the error triggers before prefill/step rather than panicking later.
        assert!(nemochonk_bench_bounds(&[256], 16, 256).is_err(), "256 + 15 decode tokens exceeds 256");
        assert!(nemochonk_bench_bounds(&[256], 1, 256).is_ok());
    }
}

#[cfg(test)]
mod kv_type_tests {
    use super::effective_kv;

    fn pair(kv: &str, k: Option<&str>, v: Option<&str>) -> (String, String) {
        effective_kv(kv, k, v).unwrap()
    }

    #[test]
    fn symmetric_flag_and_overrides() {
        assert_eq!(pair("f16", None, None), ("f16".into(), "f16".into()));
        assert_eq!(pair("turbo4", None, None), ("turbo4".into(), "turbo4".into()));
        assert_eq!(pair("4", None, None), ("turbo4".into(), "turbo4".into()));
        assert_eq!(pair("3", None, None), ("turbo3".into(), "turbo3".into()));
        assert_eq!(pair("2", None, None), ("turbo2".into(), "turbo2".into()));
        assert_eq!(pair("4-3", None, None), ("turbo4".into(), "turbo3".into()));
        assert_eq!(pair("f16", Some("turbo4"), None), ("turbo4".into(), "f16".into()));
        assert_eq!(pair("f16", None, Some("q8")), ("f16".into(), "q8".into()));
    }

    #[test]
    fn turbo_aliases_expand_to_independent_types() {
        assert_eq!(pair("turbo4-3", None, None), ("turbo4".into(), "turbo3".into()));
        assert_eq!(pair("turbo4-2", None, None), ("turbo4".into(), "turbo2".into()));
        assert_eq!(pair("turbo3-2", None, None), ("turbo3".into(), "turbo2".into()));
    }

    #[test]
    fn arbitrary_kv_pairs_are_allowed() {
        assert_eq!(pair("f16", Some("f16"), Some("q4")), ("f16".into(), "q4".into()));
        assert_eq!(pair("f16", Some("q8"), Some("turbo4")), ("q8".into(), "turbo4".into()));
        assert_eq!(pair("f16", Some("turbo3"), Some("turbo2")), ("turbo3".into(), "turbo2".into()));
        assert_eq!(pair("f16", Some("turbo4"), Some("turbo3")), ("turbo4".into(), "turbo3".into()));
    }

    #[test]
    fn invalid_types_are_rejected() {
        assert!(effective_kv("f16", Some("bogus"), None).is_err());
        assert!(effective_kv("f16", None, Some("turbo9")).is_err());
    }
}

#[cfg(test)]
mod pretty_cli_tests {
    use super::{Cli, Cmd};
    use clap::Parser;

    #[test]
    fn serve_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(!engine.pretty);
        assert!(!engine.graph);

        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--ugly"]).is_err());

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--pretty", "--graph"]).unwrap();
        let Some(Cmd::Serve { engine, host, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(engine.pretty);
        assert!(engine.graph);
        assert_eq!(host.max_body, 8);

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--max-body", "64"]).unwrap();
        let Some(Cmd::Serve { host, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(host.max_body, 64);
    }

    #[test]
    fn calibrate_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(!pretty);
        assert!(!graph);

        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--ugly"]).is_err());

        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--pretty", "--graph",
        ]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(pretty);
        assert!(graph);
    }
}

#[cfg(test)]
mod effort_levels_tests {
    use super::*;

    #[test]
    fn levels_by_family() {
        let e = |arch: &str, tpl: Template, names: Option<Vec<String>>| effort_levels(arch, tpl, names.as_deref());
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(e("qwen4", Template::Qwen4 { effort: None }, None), ["off", "low", "high", "xhigh"]);
        assert_eq!(e("qwen3", Template::Json { reasoning: false, hybrid: true }, None), ["none", "high"]);
        for arch in ["gemma4", "glm5-next", "deepseek41", "hy_v4_flash", "gigachat4"] {
            assert_eq!(e(arch, Template::Xml, None), ["none", "high"], "{}", arch);
        }
        for arch in ["inkling2_loop", "inkling2"] {
            assert_eq!(e(arch, Template::Xml, None), ["none", "minimal", "low", "medium", "high", "xhigh"], "{}", arch);
        }
        assert_eq!(e("kolibri1", Template::Xml, None), ["none", "low", "medium", "high"]);
        assert_eq!(e("nemochonk", Template::Xml, None), ["low", "high", "max"]);
        assert_eq!(e("raon1", Template::Xml, Some(names(&["low", "medium", "high"]))), ["none", "low", "medium", "high"]);
        assert_eq!(e("raon1", Template::Xml, Some(names(&["none", "brief", "none"]))), ["none", "brief"]);
        assert_eq!(e("raon1", Template::Xml, None), ["none", "high"]);
    }

    /// A video among the request's sources gets the ids `video_prompt` gives it, which follow mtmd: the text around the
    /// stamps is tokenized apart from them. Needs a tokenizer (`STRATA_QWEN4`).
    #[test]
    fn media_prompt_lays_a_video_out_like_video_prompt() {
        let Ok(path) = std::env::var("STRATA_QWEN4") else { eprintln!("skip: STRATA_QWEN4 unset"); return; };
        let g = rusting_strata::gguf::Gguf::open(Path::new(&path)).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let stamps: Vec<String> = ["<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"].map(String::from).into();
        let mark = rusting_strata::chat::IMAGE_MARK;
        for (before, after) in [("<|im_start|>user\n", "\nWhat happens?<|im_end|>\n<|im_start|>assistant\n"), ("Describe it. ", " Thanks."), ("", "")] {
            let want = vision::video::video_prompt(&tok, before, &stamps, after, &[(10, 8); 3]).unwrap();
            let input = ImageInput { grids: vec![(10, 8); 3], embeddings: vec![], hashes: vec![] };
            let got = build_media_prompt(&tok, &input, &[stamps.clone()], &format!("{before}{mark}{after}")).unwrap();
            assert_eq!(got.ids, want.ids, "{before:?} {after:?}");
        }
        // An image beside it keeps its single span, and the order of the marks is the order of the sources.
        let input = ImageInput { grids: vec![(4, 4), (10, 8), (10, 8), (10, 8)], embeddings: vec![], hashes: vec![] };
        let p = build_media_prompt(&tok, &input, &[vec![], stamps.clone()], &format!("a{mark}b{mark}c")).unwrap();
        assert_eq!(p.images.len(), 4);
        assert_eq!(p.images.iter().map(|s| s.n_tokens()).collect::<Vec<_>>(), [16, 80, 80, 80]);
    }

    #[test]
    fn image_cache_lru_keeps_multiple_contexts_and_evicts_oldest() {
        // Budget of 32 bytes = two 16-byte (4-f32) entries.
        let mut c = ImageCache::with_max_bytes(32);
        let make = |n: usize, v: f32| std::sync::Arc::new(vec![vec![v; n]]);
        c.insert(1, (2, 2), make(4, 1.0));
        c.insert(2, (3, 3), make(4, 2.0));
        // Accessing key 1 promotes it to MRU (and does not consume it).
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(1).unwrap().1[0][0], 1.0);
        // Inserting key 3 evicts the LRU entry (key 2), keeping key 1 and key 3.
        c.insert(3, (4, 4), make(4, 3.0));
        assert!(c.get(2).is_none());
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(3).unwrap().0, (4, 4));
        // An entry larger than the cache budget is skipped and does not evict existing entries.
        c.insert(4, (8, 8), make(16, 4.0));
        assert!(c.get(4).is_none());
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(3).unwrap().0, (4, 4));
    }

    #[test]
    fn default_mtp_caps_partially_offloaded_moe_only_when_unset() {
        assert_eq!(cap_default_mtp(7, false, false, true), 3);
        assert_eq!(cap_default_mtp(4, false, false, true), 3);
        assert_eq!(cap_default_mtp(2, false, false, true), 2);
        assert_eq!(cap_default_mtp(7, true, false, true), 7);
        assert_eq!(cap_default_mtp(7, false, true, true), 7);
        assert_eq!(cap_default_mtp(7, false, false, false), 7);
    }
}

#[cfg(test)]
mod prompt_cache_path_tests {
    use super::{Cli, Cmd, prompt_cache_path};
    use clap::Parser;
    use std::path::{Path, PathBuf};

    fn assert_hashed_stratapc(path: &Path, dir: &Path, prefix: &str) {
        assert_eq!(path.parent(), Some(dir));
        let name = path.file_name().unwrap().to_str().unwrap();
        let rest = name
            .strip_prefix(&format!("{prefix}-"))
            .and_then(|s| s.strip_suffix(".stratapc"))
            .unwrap_or_else(|| panic!("unexpected cache filename: {name}"));
        assert_eq!(rest.len(), 16, "expected 16-hex hash in {name}");
        assert!(rest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "bad hash in {name}");
    }

    #[test]
    fn existing_directory_resolves_per_model_stratapc_files() {
        let dir = std::env::temp_dir().join(format!("strata_pc_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf"));
        assert_hashed_stratapc(&p1, &dir, "Qwen3-8B-Q4_K_M");
        assert_eq!(p1, prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")));
        // Split-shard model strips -00001-of-00002 to match the server's model name.
        let p2 = prompt_cache_path(&dir, Path::new("/models/Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf"));
        assert_hashed_stratapc(&p2, &dir, "Qwen4-35B-A3B-Q6_K");
        // Empty / dot stems fall back safely instead of writing dotfiles or parent traversals.
        let p3 = prompt_cache_path(&dir, Path::new("/models/.gguf"));
        assert_hashed_stratapc(&p3, &dir, "model");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trailing_separator_selects_directory_mode_before_dir_exists() {
        let non_existent = PathBuf::from(format!("/tmp/strata-nonexistent-pc-{}/", std::process::id()));
        let resolved = prompt_cache_path(&non_existent, Path::new("/models/Gemma4-26B-Q6_K.gguf"));
        assert_hashed_stratapc(&resolved, &non_existent, "Gemma4-26B-Q6_K");
    }

    #[test]
    fn file_path_without_trailing_separator_stays_single_file() {
        let file = PathBuf::from(format!("/tmp/strata-single-pc-{}.stratapc", std::process::id()));
        assert_eq!(
            prompt_cache_path(&file, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            file
        );
        let no_ext = PathBuf::from(format!("/tmp/strata-single-pc-{}", std::process::id()));
        assert_eq!(
            prompt_cache_path(&no_ext, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            no_ext
        );
    }

    #[test]
    fn serve_cli_accepts_prompt_cache_directory() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--prompt-cache", "/var/cache/strata/"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(engine.prompt_cache.as_deref(), Some(Path::new("/var/cache/strata/")));
    }

    #[test]
    fn directory_mode_disambiguates_same_stem_across_directories_and_sanitizes_names() {
        let dir = std::env::temp_dir().join(format!("strata_pc_disambig_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_a = dir.join("q4");
        let dir_b = dir.join("q6");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        // Same stem in different directories must not collide (plain and split-shard).
        let a = prompt_cache_path(&dir, Path::new("/models/a/Qwen.gguf"));
        let b = prompt_cache_path(&dir, Path::new("/models/b/Qwen.gguf"));
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_str().unwrap().starts_with("Qwen-"));
        assert!(a.file_name().unwrap().to_str().unwrap().ends_with(".stratapc"));

        let s1 = prompt_cache_path(&dir, Path::new("/models/q4/Qwen4-00001-of-00002.gguf"));
        let s2 = prompt_cache_path(&dir, Path::new("/models/q6/Qwen4-00001-of-00002.gguf"));
        assert_ne!(s1, s2);
        assert!(s1.file_name().unwrap().to_str().unwrap().starts_with("Qwen4-"));

        // Equivalent paths to the same existing file resolve to the same cache file.
        let real_model = dir_a.join("Qwen.gguf");
        std::fs::write(&real_model, b"").unwrap();
        let via_dotdot = dir_b.join("..").join("q4").join("Qwen.gguf");
        assert_eq!(prompt_cache_path(&dir, &real_model), prompt_cache_path(&dir, &via_dotdot));

        // Windows-invalid characters and long / multi-byte stems produce safe, bounded file names.
        let weird = prompt_cache_path(&dir, Path::new("/models/bad:name*with?chars<1>2|3\"4.gguf"));
        let weird_name = weird.file_name().unwrap().to_str().unwrap();
        assert!(!weird_name.chars().any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')));
        assert!(weird_name.ends_with(".stratapc"));

        let long_model = PathBuf::from(format!("/models/{}.gguf", "模型a".repeat(80)));
        let long_path = prompt_cache_path(&dir, &long_model);
        let long_name = long_path.file_name().unwrap().to_str().unwrap();
        assert!(long_name.len() + ".tmp".len() <= 200, "filename too long: {} bytes", long_name.len());
        assert!(long_name.ends_with(".stratapc"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod dockerignore_tests {
    use std::path::{Component, Path, PathBuf};

    struct IgnoreRule {
        negated: bool,
        pattern: String,
    }

    fn parse_dockerignore(text: &str) -> Vec<IgnoreRule> {
        let mut rules = Vec::new();
        for raw in text.lines() {
            if raw.starts_with('#') {
                continue;
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (negated, rest) = match trimmed.strip_prefix('!') {
                Some(r) => (true, r.trim()),
                None => (false, trimmed),
            };
            let normalized = rest
                .replace('\\', "/")
                .trim_start_matches("./")
                .trim_matches('/')
                .to_string();
            if !normalized.is_empty() {
                rules.push(IgnoreRule { negated, pattern: normalized });
            }
        }
        rules
    }

    fn glob_match_segment(pat: &[char], text: &[char]) -> bool {
        match (pat.first(), text.first()) {
            (None, None) => true,
            (Some('*'), _) => {
                glob_match_segment(&pat[1..], text)
                    || (!text.is_empty() && glob_match_segment(pat, &text[1..]))
            }
            (Some('?'), Some(_)) => glob_match_segment(&pat[1..], &text[1..]),
            (Some(p), Some(t)) if p == t => glob_match_segment(&pat[1..], &text[1..]),
            _ => false,
        }
    }

    fn glob_match_segments(pat: &[&str], path: &[&str]) -> bool {
        match (pat.first(), path.first()) {
            (None, None) => true,
            (Some(&"**"), _) => {
                glob_match_segments(&pat[1..], path)
                    || (!path.is_empty() && glob_match_segments(pat, &path[1..]))
            }
            (Some(&p), Some(&s)) => {
                let pc: Vec<char> = p.chars().collect();
                let sc: Vec<char> = s.chars().collect();
                glob_match_segment(&pc, &sc) && glob_match_segments(&pat[1..], &path[1..])
            }
            _ => false,
        }
    }

    fn rule_matches(pattern: &str, rel_path: &str) -> bool {
        let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        let path_segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        glob_match_segments(&pat_segs, &path_segs)
    }

    /// Docker/Podman (`moby/patternmatcher`) rule evaluation: top-to-bottom, last matching rule wins,
    /// matching either the path itself or an ancestor directory prefix.
    fn is_dockerignored(rules: &[IgnoreRule], rel_path: &str) -> bool {
        let segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
        let mut ignored = false;
        for rule in rules {
            let mut matched = false;
            let mut prefix = String::new();
            for (i, seg) in segs.iter().enumerate() {
                if i > 0 {
                    prefix.push('/');
                }
                prefix.push_str(seg);
                if rule_matches(&rule.pattern, &prefix) {
                    matched = true;
                    break;
                }
            }
            if matched {
                ignored = !rule.negated;
            }
        }
        ignored
    }

    fn normalize_components(path: &Path) -> Option<Vec<String>> {
        let mut stack: Vec<String> = Vec::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    stack.pop()?;
                }
                Component::Normal(s) => stack.push(s.to_str()?.to_string()),
                Component::RootDir | Component::Prefix(_) => {
                    stack.clear();
                }
            }
        }
        Some(stack)
    }

    fn normalize_rel(root: &Path, path: &Path) -> Option<String> {
        let root_segs = normalize_components(root)?;
        let stack = normalize_components(path)?;
        if stack.len() <= root_segs.len() || stack[..root_segs.len()] != root_segs[..] {
            return None;
        }
        Some(stack[root_segs.len()..].join("/"))
    }

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn extract_embedded_files(root: &Path) -> Vec<String> {
        const MACROS: [&str; 2] = ["include_str!", "include_bytes!"];
        let mut rs_files = Vec::new();
        collect_rs_files(&root.join("src"), &mut rs_files);
        let mut found = Vec::new();
        for file in rs_files {
            let text = std::fs::read_to_string(&file).unwrap();
            let dir = file.parent().unwrap();
            for line in text.lines() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for mac in MACROS {
                    let mut rest = line;
                    while let Some(idx) = rest.find(mac) {
                        rest = &rest[idx + mac.len()..];
                        let after_ws = rest.trim_start();
                        let Some(after_lparen) = after_ws.strip_prefix('(') else { continue };
                        let Some(after_quote) = after_lparen.trim_start().strip_prefix('"') else {
                            continue;
                        };
                        let Some(end_quote) = after_quote.find('"') else { continue };
                        let rel = &after_quote[..end_quote];
                        if let Some(norm) = normalize_rel(root, &dir.join(rel)) {
                            found.push(norm);
                        }
                        rest = &after_quote[end_quote + 1..];
                    }
                }
            }
        }
        found.sort();
        found.dedup();
        found
    }

    #[test]
    fn dockerignore_matcher_respects_order_and_parent_directory_pruning() {
        let bare_dir = parse_dockerignore("docs\n!docs/USAGE.md\n");
        assert!(is_dockerignored(&bare_dir, "docs"), "bare 'docs' excludes the parent directory itself");

        let wrong_order = parse_dockerignore("!docs/USAGE.md\ndocs/*\n");
        assert!(is_dockerignored(&wrong_order, "docs/USAGE.md"), "later rule must win");

        let scoped = parse_dockerignore("# comment\n.git\ndocs/*\n!docs/USAGE.md\n");
        assert!(!is_dockerignored(&scoped, "docs"));
        assert!(!is_dockerignored(&scoped, "docs/USAGE.md"));
        assert!(is_dockerignored(&scoped, "docs/HOSTING.md"));
        assert!(is_dockerignored(&scoped, "docs/parity/cross-backend.json"));
        assert!(is_dockerignored(&scoped, ".git/HEAD"));
    }

    #[test]
    fn dockerignore_keeps_all_embedded_build_files_and_excludes_other_docs() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let ignore_path = root.join(".dockerignore");
        // Cargo.toml excludes .dockerignore from packaged crates, so skip only when absent.
        let Ok(ignore_text) = std::fs::read_to_string(&ignore_path) else {
            return;
        };
        let rules = parse_dockerignore(&ignore_text);
        let embedded = extract_embedded_files(root);
        assert!(embedded.iter().any(|p| p == "docs/USAGE.md"), "expected docs/USAGE.md in embedded files");
        assert!(embedded.iter().any(|p| p == "src/calibrate.rs"), "expected src/calibrate.rs in embedded files");
        assert!(embedded.iter().any(|p| p == "src/web/index.html"), "expected src/web/index.html in embedded files");

        for rel in &embedded {
            assert!(root.join(rel).is_file(), "embedded file {rel} missing on disk");
            // Ensure neither the file nor any ancestor directory is excluded (guards directory pruning too).
            let mut ancestor = String::new();
            for seg in rel.split('/') {
                if !ancestor.is_empty() {
                    ancestor.push('/');
                }
                ancestor.push_str(seg);
                assert!(
                    !is_dockerignored(&rules, &ancestor),
                    "embedded build input {rel:?} is excluded by .dockerignore at {ancestor:?}"
                );
            }
        }

        // Unrelated docs and build/VCS directories remain excluded from the Docker build context.
        assert!(is_dockerignored(&rules, "docs/HOSTING.md"));
        assert!(is_dockerignored(&rules, "docs/BENCHMARKS.md"));
        assert!(is_dockerignored(&rules, "docs/parity/cross-backend.json"));
        assert!(is_dockerignored(&rules, "target/release/rustingstrata"));
        assert!(is_dockerignored(&rules, ".git/HEAD"));
        assert!(is_dockerignored(&rules, ".github/workflows/ci.yml"));
        assert!(is_dockerignored(&rules, "examples/ds_run.rs"));
    }
}

#[cfg(test)]
mod reply_cache_tests {
    use super::{reply_keep_len, think_close_str};
    use rusting_strata::chat::Template;

    #[test]
    fn only_keep_eos_when_it_ended_the_reply() {
        let keep = |ids: &[u32], n, ended| reply_keep_len(ids, n, ended, |s| Ok(s.last() == Some(&88))).unwrap();
        assert_eq!(keep(&[1, 2, 99], 2, true), 3);
        assert_eq!(keep(&[1, 2, 3, 99, 4, 5], 3, true), 4);
        assert_eq!(keep(&[1, 2, 3, 4, 5], 3, false), 3);
        assert_eq!(keep(&[1, 2, 88, 88, 4], 4, false), 2);
        // EOS after a length limit, or just after a stop string, was never consumed.
        assert_eq!(keep(&[1, 2, 3, 4, 99], 3, false), 3);
        assert_eq!(keep(&[1, 2, 3, 99], 3, false), 3);
    }

    #[test]
    fn forced_close_matches_template() {
        // Template-aware thinking_budget close string.
        assert_eq!(think_close_str(false, "hello"), "</think>");
        assert_eq!(think_close_str(false, "hello\n"), "</think>");
        assert_eq!(think_close_str(true, "hello"), "\n</think>\n\n");
        assert_eq!(think_close_str(true, "hello\n"), "</think>\n\n");
        assert!(!Template::Qwen4 { effort: None }.think_close_newlines());
        assert!(Template::Xml.think_close_newlines());
    }
}

#[cfg(test)]
mod tokenize_score_tests {
    use super::{Cli, Cmd};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn tokenize_cli_parses_with_and_without_parse_special() {
        let cli = Cli::try_parse_from(["rs", "tokenize", "--model", "m.gguf", "--input", "hello"]).unwrap();
        match cli.cmd {
            Some(Cmd::Tokenize { model, input, parse_special }) => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(input, "hello");
                assert!(!parse_special);
            }
            _ => panic!("expected Tokenize"),
        }
        let cli = Cli::try_parse_from(["rs", "tokenize", "--model", "m.gguf", "--input", "-", "--parse-special"]).unwrap();
        match cli.cmd {
            Some(Cmd::Tokenize { model, input, parse_special }) => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(input, "-");
                assert!(parse_special);
            }
            _ => panic!("expected Tokenize"),
        }
    }

    #[test]
    fn score_cli_parses_optional_full_logits() {
        let cli = Cli::try_parse_from(["rs", "score", "--model", "m.gguf", "--input", "in.json"]).unwrap();
        match cli.cmd {
            Some(Cmd::Score { full_logits, .. }) => assert!(full_logits.is_none()),
            _ => panic!("expected Score"),
        }
        let cli = Cli::try_parse_from([
            "rs", "score", "--model", "m.gguf", "--input", "-", "--full-logits", "logits.bin",
        ]).unwrap();
        match cli.cmd {
            Some(Cmd::Score { full_logits, .. }) => assert_eq!(full_logits, Some(PathBuf::from("logits.bin"))),
            _ => panic!("expected Score"),
        }
    }
}

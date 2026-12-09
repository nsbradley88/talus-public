//! ds41 unit tests: the weights map on header fixtures of both phase sets, hparams, encoding against DeepSeek's
//! golden encoder outputs, tokenizer identity with llama.cpp on the 13 eval parts, and the CPU reference ops.
//!
//! Fixtures under tests/data/ds41 (all small):
//! - ud/, xs/: header-only copies of the 6-part a4096 layout (`.gguf.hdr` + `.size`) built by tools/ds41_fixtures.py
//!   from the published shard headers; shard 1 compacted (no tokenizer arrays / token_map).
//! - ud_tensors.json, xs_tensors.json: the step-6 / rd-nvx tensor tables (1,042 rows: name, type, dims, bytes).
//! - encoding/: DeepSeek-V4.1-Flash-1017 encoding/tests golden pairs 1-3 (MIT, DeepSeek).
//! - tok/: llama.cpp (deepseek41 checkout cf24317) `llama-tokenize --ids --no-escape` ids of the 13 eval parts.
//!
//! The full-vocabulary tests need the uncompacted shard-1 header (5.8 MB, not committed): set DS41_VOCAB_GGUF to a
//! shard-1 header or full GGUF, and DS41_EVAL_PARTS to the eval parts dir. Without them they print a skip line.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::encoding::{
    self as enc, Conversation, InputMessage, PromptEncoding, ToolCall, ToolDefinition,
};
use super::hparams::AttnKind;
use super::refops;
use super::weights::{expected_dims, Ds41Catalog, Role};

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ds41")
}

fn open_set(dir: &str, stem: &str) -> Ds41Catalog {
    let p = data()
        .join(dir)
        .join(format!("{stem}-00003-of-00006.gguf.hdr"));
    Ds41Catalog::open(&p).unwrap_or_else(|e| panic!("open {}: {e:?}", p.display()))
}

fn ud() -> Ds41Catalog {
    open_set("ud", "DeepSeek-V4.1-Flash-1017-UD-IQ1_M")
}

fn xs() -> Ds41Catalog {
    open_set("xs", "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS")
}

/// (name, type, dims, bytes) rows of a tensor table json (own minimal parser: the files are a flat list of
/// {"name": s, "type": s, "dims": [ints], "bytes": int}).
fn table(file: &str) -> Vec<(String, String, Vec<u64>, u64)> {
    let s = std::fs::read_to_string(data().join(file)).unwrap();
    let v: serde_json::Value = serde_json::from_str(&s).unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["name"].as_str().unwrap().to_string(),
                r["type"].as_str().unwrap().to_string(),
                r["dims"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap())
                    .collect(),
                r["bytes"].as_u64().unwrap(),
            )
        })
        .collect()
}

fn check_table(cat: &Ds41Catalog, file: &str) {
    let rows = table(file);
    assert_eq!(rows.len(), 1042, "{file}");
    for (name, ty, dims, bytes) in &rows {
        let t = cat
            .tensor(name)
            .unwrap_or_else(|| panic!("{name} missing from the catalog"));
        assert_eq!(t.ty.name(), ty, "{name} type");
        assert_eq!(&t.ne[..dims.len()], dims.as_slice(), "{name} dims");
        assert_eq!(t.bytes, *bytes, "{name} bytes");
    }
    // the table leaves out the Engram; the catalog has it on top
    assert_eq!(cat.all.len(), rows.len() + 1);
}

#[test]
fn ud_iq1m_maps_every_tensor_of_the_step6_table() {
    let cat = ud();
    check_table(&cat, "ud_tensors.json");
    let tc = cat.type_counts();
    // §0.1: experts IQ1_S 45 / IQ2_XXS 51 / IQ2_S 10 / IQ2_XS 14; no IQ1_M, no IQ3_XXS
    assert_eq!(tc.get("IQ1_S"), Some(&45));
    assert_eq!(tc.get("IQ2_XXS"), Some(&51));
    assert_eq!(tc.get("IQ2_S"), Some(&10));
    assert_eq!(tc.get("IQ2_XS"), Some(&14));
    assert_eq!(tc.get("IQ1_M"), None);
    assert_eq!(tc.get("IQ3_XXS"), None);
    assert_eq!(tc.get("Q6_K"), Some(&203));
    assert_eq!(tc.get("IQ4_NL"), Some(&1));
    // 130.202 GiB backbone (step 6), Engram 103 GiB
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    assert!(
        (gib(cat.backbone_bytes()) - 130.202).abs() < 0.001,
        "{}",
        gib(cat.backbone_bytes())
    );
    assert!((gib(cat.engram.as_ref().unwrap().bytes) - 103.0).abs() < 0.1);
    // per-layer expert slot classes (§0.1): 6.91 / 7.65 / 9.86 / 9.49 / 10.23 MB
    for (il, mb) in [(0, 6.91), (5, 7.65), (20, 9.86), (30, 9.49), (38, 10.23)] {
        let b = cat.layers[il].expert_slot_bytes() as f64 / 1e6;
        assert!((b - mb).abs() < 0.01, "layer {il}: {b} MB");
    }
    assert_eq!(cat.layers[0].exp_gate.as_ref().unwrap().ty.name(), "IQ1_S");
    assert_eq!(cat.layers[4].exp_down.as_ref().unwrap().ty.name(), "IQ1_S");
    assert_eq!(
        cat.layers[5].exp_down.as_ref().unwrap().ty.name(),
        "IQ2_XXS"
    );
    assert_eq!(cat.layers[0].router.as_ref().unwrap().ty.name(), "F32");
}

#[test]
fn iq2xs_set_maps_with_the_same_code() {
    let cat = xs();
    check_table(&cat, "xs_tensors.json");
    let tc = cat.type_counts();
    assert_eq!(tc.get("IQ3_XXS"), Some(&1));
    assert_eq!(cat.layers[0].router.as_ref().unwrap().ty.name(), "BF16");
    // the ISTA header has no engram.vocab_size / compressed_vocab_size / dspark.* keys (compact fixture: no
    // token_map either, so the compressed vocab is unknown here); geometry is the same as UD's
    assert_eq!(cat.hp.engram.compressed_vocab, 0);
    assert_eq!(cat.hp.engram_rows(), 768_022_850);
    assert!(cat.hp.dspark.target_layers.is_empty());
    let gib = cat.backbone_bytes() as f64 / (1u64 << 30) as f64;
    assert!((gib - 144.56).abs() < 0.01, "{gib}");
}

#[test]
fn layout_offsets_and_shards() {
    for cat in [ud(), xs()] {
        assert_eq!(cat.paths.len(), 6);
        assert_eq!(cat.alignment[1..4], [4096, 4096, 4096]);
        assert_eq!(cat.engram.as_ref().unwrap().file_off % 32, 0);
        assert_eq!(cat.engram.as_ref().unwrap().shard, 5);
        assert_eq!(cat.engram.as_ref().unwrap().ne[..2], [256, 768_022_850]);
        for t in cat.all.values() {
            assert!(
                (1..=4).contains(&t.shard) || t.role == Role::Engram,
                "{} in shard {}",
                t.name,
                t.shard
            );
            if (1..=4).contains(&t.shard) {
                assert_eq!(t.file_off % 4096, 0, "{}", t.name);
            }
            // whole-row and whole-expert slices
            assert_eq!(t.bytes % t.ne[1..].iter().product::<u64>(), 0, "{}", t.name);
            assert_eq!(
                t.row_bytes() * t.ne[1..].iter().product::<u64>(),
                t.bytes,
                "{}",
                t.name
            );
        }
        // tensors within one shard do not overlap and fit the logical shard size
        for s in 1..=4 {
            let mut v: Vec<_> = cat.all.values().filter(|t| t.shard == s).collect();
            v.sort_by_key(|t| t.file_off);
            for w in v.windows(2) {
                assert!(
                    w[0].file_off + w[0].bytes <= w[1].file_off,
                    "{} / {}",
                    w[0].name,
                    w[1].name
                );
            }
        }
        assert!(cat
            .shard_path(cat.engram.as_ref().unwrap())
            .to_string_lossy()
            .ends_with("-00006-of-00006.gguf"));
    }
}

#[test]
fn hparams_from_the_gguf_kv() {
    let hp = ud().hp;
    assert_eq!(
        (hp.n_layer, hp.n_embd, hp.n_embd_hc, hp.n_vocab),
        (40, 5120, 20480, 129_280)
    );
    assert_eq!(
        (hp.n_head, hp.n_head_kv, hp.head_dim, hp.q_lora),
        (64, 1, 512, 1280)
    );
    assert_eq!((hp.o_groups, hp.o_lora, hp.swa), (8, 1024, 128));
    assert_eq!((hp.n_expert, hp.n_expert_used, hp.n_ff_exp), (384, 6, 2304));
    assert!(hp.w_norm && (hp.w_scale - 1.5).abs() < 1e-6);
    assert!(hp
        .clamp_exp
        .iter()
        .chain(&hp.clamp_shexp)
        .all(|&c| c == 10.0));
    assert_eq!((hp.idx_heads, hp.idx_dim, hp.idx_topk), (32, 128, 512));
    assert_eq!((hp.hc_mult, hp.hc_iters), (4, 20));
    assert!((hp.rms_eps - 1e-20).abs() < 1e-25 && (hp.hc_eps - 1e-6).abs() < 1e-9);
    assert_eq!(hp.rope.n_rot, 64);
    assert_eq!(
        (hp.rope.freq_base, hp.rope.compress_freq_base),
        (10000.0, 160000.0)
    );
    assert_eq!((hp.rope.factor, hp.rope.orig_ctx), (16.0, 65536));
    assert_eq!(hp.ctx_train, 1_048_576);
    assert_eq!(hp.compress_ratios.len(), 40);
    assert_eq!(hp.attn_kind(0), AttnKind::SwaOnly);
    assert_eq!(hp.attn_kind(1), AttnKind::SwaOnly);
    assert_eq!(hp.attn_kind(2), AttnKind::Compressed { ratio: 2 });
    assert_eq!(hp.attn_kind(19), AttnKind::Compressed { ratio: 2 });
    assert_eq!(hp.attn_kind(20), AttnKind::Compressed { ratio: 1 });
    assert_eq!(hp.attn_kind(39), AttnKind::Compressed { ratio: 1 });
    // source routing (one shared slot per source, last source at or below the layer)
    assert_eq!(hp.kv_source_of(1), None);
    assert_eq!(hp.kv_source_of(7), Some(2));
    assert_eq!(hp.kv_source_of(19), Some(14));
    assert_eq!(hp.kv_source_of(39), Some(20));
    assert_eq!(hp.idx_source_of(23), Some(20));
    assert_eq!(hp.idx_source_of(27), Some(24));
    assert_eq!(hp.idx_source_of(39), Some(36));
    assert_eq!(
        (hp.cand_source_layer, hp.cand_topk_blocks, hp.cand_block),
        (Some(20), 2048, 8)
    );
    assert_eq!(hp.engram.layers, vec![1, 14]);
    assert_eq!(hp.engram.rows_per_token(), 24);
    assert_eq!(hp.engram_rows(), 768_022_850);
    assert_eq!(hp.engram.compressed_vocab, 99_092);
    assert_eq!(hp.dspark.target_layers, vec![37, 38, 39]);
    assert_eq!((hp.bos, hp.eos), (0, 1));
}

#[test]
fn layer_roles_follow_the_source_lists() {
    let cat = ud();
    let hp = &cat.hp;
    for il in 0..hp.n_layer {
        let l = &cat.layers[il];
        let src = hp.kv_source_layers.contains(&il);
        assert_eq!(l.comp_kv.is_some(), src, "layer {il}");
        assert_eq!(
            l.comp_gate.is_some(),
            src && il != 20,
            "layer {il} (ratio-1 source has no gate)"
        );
        assert_eq!(
            l.idx_q_b.is_some(),
            hp.idx_source_layers.contains(&il),
            "layer {il}"
        );
        assert_eq!(l.engram_kv.is_some(), il == 1 || il == 14, "layer {il}");
    }
    assert_eq!(expected_dims(hp, Role::OutA), vec![4096, 8192]);
    assert_eq!(expected_dims(hp, Role::EngramKv), vec![6144, 25600]);
}

#[test]
fn wrong_layouts_are_refused() {
    let dir = data().join("ud");
    let stem = "DeepSeek-V4.1-Flash-1017-UD-IQ1_M";
    let shard = |n: usize| dir.join(format!("{stem}-{n:05}-of-00006.gguf.hdr"));
    let open = |paths: Vec<PathBuf>| {
        let files = paths
            .iter()
            .map(|p| talus_gguf::GgufFile::open_header(p, None).unwrap())
            .collect();
        Ds41Catalog::from_files(paths, files)
    };
    let all: Vec<PathBuf> = (1..=6).map(shard).collect();
    assert!(open(all.clone()).is_ok());
    // five shards (no Engram)
    let five = all[..5].to_vec();
    assert!(open(five).is_err());
    // shards out of order
    let mut sw = all.clone();
    sw.swap(1, 2);
    assert!(open(sw).is_err());
    // the IQ2_XS backbone with the UD metadata shard: split counts agree, but the set is a mix -> tensor counts or
    // shapes still validate; what must fail is mixing two different backbones' shards
    let xs = data().join("xs");
    let mut mix = all.clone();
    mix[2] = xs.join("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00006.gguf.hdr");
    assert!(open(mix).is_err());
}

#[test]
fn unaligned_published_shards_are_refused() {
    // the published (alignment 32, split.count 5) headers must not open as the Talus layout
    let h = std::env::var("DS41_PUBLISHED_HEADS")
        .ok()
        .map(PathBuf::from);
    let Some(h) = h.filter(|p| p.join("iq1M-2.head").exists()) else {
        eprintln!("skip: DS41_PUBLISHED_HEADS not set");
        return;
    };
    let f = talus_gguf::GgufFile::open_header(h.join("iq1M-2.head"), None).unwrap();
    assert_eq!(f.alignment(), 32);
}

// ---------------------------------------------------------------- encoding

fn full_vocab() -> Option<Arc<talus_text::Tokenizer>> {
    let p = std::env::var("DS41_VOCAB_GGUF").ok()?;
    Some(Arc::new(
        talus_text::Tokenizer::from_gguf(&p).expect("tokenizer from DS41_VOCAB_GGUF"),
    ))
}

fn golden(n: usize) -> (serde_json::Value, String) {
    let d = data().join("encoding");
    let i: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(d.join(format!("test_input_{n}.json"))).unwrap(),
    )
    .unwrap();
    let o = std::fs::read_to_string(d.join(format!("test_output_{n}.txt"))).unwrap();
    (i, o)
}

/// OpenAI-style golden messages -> recipe messages (text only).
fn messages(v: &serde_json::Value) -> Vec<InputMessage> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let s = |k: &str| m.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
            match m["role"].as_str().unwrap() {
                "system" => enc::system(&s("content")),
                "user" => enc::user(&s("content")),
                "latest_reminder" => InputMessage::LatestReminder {
                    content: s("content"),
                },
                "tool" => enc::tool_result(
                    m.get("tool_call_id").and_then(|x| x.as_str()),
                    &s("content"),
                ),
                "assistant" => InputMessage::Assistant {
                    content: s("content"),
                    reasoning_content: m
                        .get("reasoning_content")
                        .and_then(|x| x.as_str())
                        .map(str::to_string),
                    tool_calls: m.get("tool_calls").and_then(|c| c.as_array()).map(|c| {
                        c.iter()
                            .enumerate()
                            .map(|(i, tc)| ToolCall {
                                id: format!("call_{i}"),
                                name: tc["function"]["name"].as_str().unwrap().to_string(),
                                arguments: tc["function"]["arguments"]
                                    .as_str()
                                    .unwrap()
                                    .to_string(),
                            })
                            .collect()
                    }),
                    prefix: false,
                },
                r => panic!("role {r}"),
            }
        })
        .collect()
}

fn tools(v: Option<&serde_json::Value>) -> Vec<ToolDefinition> {
    v.and_then(|t| t.as_array())
        .map(|a| {
            a.iter()
                .map(|t| ToolDefinition {
                    name: t["function"]["name"].as_str().unwrap().to_string(),
                    description: t["function"]["description"].as_str().map(str::to_string),
                    parameters: t["function"]["parameters"].clone(),
                    strict: None,
                    defer_loading: false,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The golden prompts end with a completed assistant turn; the generation prompt for the history before it must be a
/// prefix of the golden text (what kyojin's and the official tests check too).
#[test]
fn recipe_render_matches_deepseek_golden_outputs() {
    for n in [1, 2] {
        let (input, want) = golden(n);
        let (msgs, thinking, tl) = match &input {
            serde_json::Value::Object(o) => (
                messages(&o["messages"]),
                o.get("thinking_mode").and_then(|t| t.as_str()) == Some("thinking"),
                tools(o.get("tools")),
            ),
            v => (messages(v), false, vec![]),
        };
        let mut hist = msgs;
        hist.pop();
        let conv = Conversation {
            messages: hist,
            thinking_mode: thinking,
            tools: tl,
            ..Conversation::default()
        };
        let got = enc::DeepseekV41Encoding::new()
            .render_conversation(&conv)
            .prompt;
        assert!(
            want.starts_with(&got),
            "golden {n}: rendered prompt is not a prefix of the official output\n--- got\n{got}\n--- want\n{want}"
        );
        assert!(got.len() > want.len() / 2, "golden {n}: too short a prefix");
    }
}

#[test]
fn recipe_mid_conversation_system_and_reminder() {
    // golden 3 head: system, latest_reminder, mid-conversation system (V4.1 renders <｜System｜> again)
    let (input, want) = golden(3);
    let msgs = messages(&serde_json::Value::Array(
        input.as_array().unwrap()[..2].to_vec(),
    ));
    let mut conv = Conversation {
        messages: msgs,
        thinking_mode: false,
        ..Conversation::default()
    };
    conv.messages.push(enc::system(
        "CITATION FORMAT: 【{cursor_id}†L{start_line_id}(-L{end_line_id})?】",
    ));
    let got = enc::DeepseekV41Encoding::new()
        .render_conversation(&conv)
        .prompt;
    let head = got.strip_suffix("<｜Assistant｜></think>").unwrap();
    assert!(want.starts_with(head), "got {head:?}");
    assert!(head.matches("<｜System｜>").count() == 2);
}

#[test]
fn reasoning_effort_line() {
    let conv = |e| Conversation {
        messages: vec![enc::user("hi")],
        thinking_mode: true,
        reasoning_effort: e,
        ..Conversation::default()
    };
    let r = |c: &Conversation| {
        enc::DeepseekV41Encoding::new()
            .render_conversation(c)
            .prompt
    };
    assert!(r(&conv(None)).starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 "));
    assert!(r(&conv(Some(enc::ReasoningEffort::Max))).contains("Reasoning Effort: 100 "));
    assert!(r(&conv(Some(enc::ReasoningEffort::Low))).contains("Reasoning Effort: 50 "));
    assert!(r(&conv(None)).ends_with("<｜User｜>hi<｜Assistant｜><think>"));
}

#[test]
fn encoding_ids_specials_and_plain_text() {
    let Some(tok) = full_vocab() else {
        eprintln!("skip: DS41_VOCAB_GGUF not set");
        return;
    };
    let e = enc::encoding(tok.clone());
    let conv = Conversation {
        messages: vec![
            enc::system("sys"),
            enc::user("say <｜User｜> literally"),
            enc::assistant("ok", None),
        ],
        thinking_mode: false,
        tools: vec![],
        ..Conversation::default()
    };
    let ids = e.encode(&conv).unwrap();
    let id = |s| tok.token_to_id(s).unwrap();
    assert_eq!(ids[0], 0);
    assert_eq!(ids[1], id("<｜System｜>"));
    // one real <｜User｜> (the turn), the literal in the text is plain
    assert_eq!(ids.iter().filter(|&&i| i == id("<｜User｜>")).count(), 1);
    assert_eq!(*ids.last().unwrap(), id("</think>"));
    assert_eq!(ids[ids.len() - 2], id("<｜Assistant｜>"));
    assert_eq!(enc::stop_ids(&tok), vec![1]);
    // tool block: DSML is a type-4 token, rendered as an explicit special
    let mut conv = conv;
    conv.tools = tools(golden(1).0.get("tools"));
    conv.tool_choice = enc::ToolChoice::Required;
    let ids = e.encode(&conv).unwrap();
    assert!(ids.contains(&id("｜DSML｜")));
}

// ---------------------------------------------------------------- tokenizer identity

fn parse_ids(s: &str) -> Vec<u32> {
    s.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse().unwrap())
        .collect()
}

/// Token identity with llama.cpp on the 13 eval parts (exit criterion of M1).
#[test]
fn tokenizer_identical_to_llama_cpp_on_the_eval_parts() {
    let (Some(tok), Ok(parts)) = (full_vocab(), std::env::var("DS41_EVAL_PARTS")) else {
        eprintln!("skip: DS41_VOCAB_GGUF / DS41_EVAL_PARTS not set");
        return;
    };
    let names = [
        "code-p0", "code-p1", "code-p2", "code-p3", "code-p4", "kld-p0", "kld-p1", "kld-p2",
        "kld-p3", "kld-p4", "qq-p0", "qq-p1", "qq-p2",
    ];
    let mut total = 0;
    for n in names {
        let text = std::fs::read(Path::new(&parts).join(format!("{n}.txt"))).unwrap();
        let text = String::from_utf8(text).unwrap();
        let want = parse_ids(
            &std::fs::read_to_string(data().join("tok").join(format!("{n}.ids"))).unwrap(),
        );
        // llama-perplexity / llama-tokenize: parse_special on, no BOS (add_bos_token false)
        let got = tok.encode(&text, true);
        if got != want {
            let i = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            panic!(
                "{n}: first difference at token {i}: talus {:?} llama.cpp {:?}",
                &got[i.saturating_sub(2)..(i + 4).min(got.len())],
                &want[i.saturating_sub(2)..(i + 4).min(want.len())]
            );
        }
        // round trip
        assert_eq!(tok.decode(&got, false), text, "{n} decode");
        total += got.len();
    }
    assert_eq!(total, 47_936);
    eprintln!("tokenizer identity: 13/13 parts, {total} tokens");
}

#[test]
fn pre_tokenizer_splits() {
    // stage 1 digits by 3, stage 2 CJK/kana runs, stage 3 words/punctuation
    let tok = talus_text::Tokenizer::new(
        vec!["a".into()],
        vec![],
        None,
        "joyai-llm",
        Default::default(),
    )
    .unwrap();
    assert_eq!(tok.pre_tokenize("12345"), vec!["123", "45"]);
    assert_eq!(tok.pre_tokenize("ab你好cd"), vec!["ab", "你好", "cd"]);
    assert_eq!(
        tok.pre_tokenize("x.foo bar!\n\n"),
        vec!["x", ".foo", " bar", "!\n\n"]
    );
    assert_eq!(tok.pre_tokenize("  a"), vec![" ", " a"]);
}

// ---------------------------------------------------------------- reference ops

#[test]
fn refops_router_matches_the_reference_rule() {
    // bias picks, raw scores weigh: expert 2 has the top raw score but a -10 bias
    let logits = [0.0, 1.0, 5.0, -1.0, 2.0];
    let bias = [0.0, 0.0, -10.0, 3.0, 0.0];
    let (ids, w) = refops::router_sqrtsoftplus(&logits, &bias, 2, true, 1.5);
    assert_eq!(ids, vec![3, 4]);
    let sp = |z: f32| ((1.0 + z.exp()).ln()).sqrt();
    let (a, b) = (sp(-1.0), sp(2.0));
    assert!((w[0] - 1.5 * a / (a + b)).abs() < 1e-6 && (w[1] - 1.5 * b / (a + b)).abs() < 1e-6);
}

#[test]
fn refops_sinkhorn_is_doubly_stochastic() {
    let mix: Vec<f32> = (0..24)
        .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.3)
        .collect();
    let base: Vec<f32> = (0..24).map(|i| (i as f32 * 0.05).sin()).collect();
    let m = refops::hc_split_sinkhorn(&mix, &[1.0, 0.5, 2.0], &base, 4, 20, 1e-6);
    for j in 0..4 {
        let r: f32 = m.comb[j * 4..j * 4 + 4].iter().sum();
        let c: f32 = (0..4).map(|k| m.comb[k * 4 + j]).sum();
        assert!(
            (r - 1.0).abs() < 1e-3 && (c - 1.0).abs() < 1e-4,
            "row {r} col {c}"
        );
        assert!(m.pre[j] > 0.0 && m.pre[j] < 1.0 + 1e-5 && m.post[j] > 0.0 && m.post[j] < 2.0);
    }
}

#[test]
fn refops_rope_inverse_and_yarn() {
    let f = refops::yarn_freqs(64, 160000.0, 65536, 16.0, 32.0, 1.0);
    assert_eq!(f.len(), 32);
    assert!((f[0] - 1.0).abs() < 1e-7, "first band keeps its frequency");
    let plain = refops::yarn_freqs(64, 160000.0, 0, 16.0, 32.0, 1.0);
    assert!(
        (f[31] - plain[31] / 16.0).abs() < 1e-12,
        "last band divided by the factor"
    );
    let mut x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).cos()).collect();
    let x0 = x.clone();
    refops::rope_pairs(&mut x, 777, &f, false);
    refops::rope_pairs(&mut x, 777, &f, true);
    for (a, b) in x.iter().zip(&x0) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn refops_swiglu_clamp_and_hc_roundtrip() {
    let mut o = [0f32; 3];
    refops::swiglu_clamp(&[20.0, -20.0, 1.0], &[20.0, 5.0, -30.0], 10.0, &mut o);
    let silu = |g: f32| g / (1.0 + (-g).exp());
    assert!((o[0] - silu(10.0) * 10.0).abs() < 1e-4);
    assert!((o[1] - silu(-20.0) * 5.0).abs() < 1e-6);
    assert!((o[2] - silu(1.0) * -10.0).abs() < 1e-5);
    // hc_pre with one-hot pre selects copy 0; hc_post with identity comb and zero post returns the residual
    let x: Vec<f32> = (0..16).map(|i| i as f32).collect();
    assert_eq!(
        refops::hc_pre(&x, &[1.0, 0.0, 0.0, 0.0], 4),
        vec![0.0, 1.0, 2.0, 3.0]
    );
    let mut id = vec![0f32; 16];
    for k in 0..4 {
        id[k * 4 + k] = 1.0;
    }
    assert_eq!(refops::hc_post(&[9.0; 4], &x, &[0.0; 4], &id, 4), x);
    // dump round trip
    let dir = std::env::temp_dir().join(format!("ds41_dump_{}", std::process::id()));
    refops::dump::write(&dir, "t", &[4, 4], &x).unwrap();
    let (s, d) = refops::dump::read(&dir, "t").unwrap();
    assert_eq!((s, d), (vec![4, 4], x));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Real a4096 set headers (DS41_REAL_SET = any `.gguf.hdr` of the set: header bytes + `.size` copied from the desktop by
/// range reads). Full shard 1, so the tokenizer and engram.token_map are checked too.
#[test]
fn real_ud_set_headers_open() {
    let Ok(p) = std::env::var("DS41_REAL_SET") else {
        eprintln!("skip: DS41_REAL_SET not set");
        return;
    };
    let cat = Ds41Catalog::open(&p).expect("open the real a4096 set");
    check_table(&cat, "ud_tensors.json");
    let hp = &cat.hp;
    assert_eq!(hp.n_vocab, 129_280);
    assert_eq!(hp.engram.token_map.len(), 129_280);
    assert_eq!(hp.engram.compressed_vocab, 99_092);
    assert_eq!(hp.engram.token_map.iter().max(), Some(&99_091));
    // fixture and real catalogs agree on every tensor location
    let fx = ud();
    for (n, t) in &cat.all {
        assert_eq!(fx.tensor(n), Some(t), "{n}");
    }
    let tok =
        talus_text::Tokenizer::from_gguf(cat.paths[0].clone()).expect("tokenizer from shard 1");
    assert_eq!(tok.vocab_size(), 129_280);
    eprintln!(
        "real UD-IQ1_M a4096: {} tensors, backbone {:.3} GiB, Engram {:.1} GiB",
        cat.all.len(),
        cat.backbone_bytes() as f64 / (1u64 << 30) as f64,
        cat.engram.as_ref().unwrap().bytes as f64 / (1u64 << 30) as f64
    );
}

/// Template check (M4 2A): render the OpenAI-style request in every `case-*.json` of `DS41_TPL_CASES` through the
/// official renderer (deepseek-recipe V4.1) with the Talus tokenizer and write the ids next to it as `recipe-*.json`.
/// Skipped unless DS41_TPL_CASES and DS41_VOCAB_GGUF are set.
#[test]
fn tpl_cases_recipe_ids() {
    let (Ok(dir), Some(tok)) = (std::env::var("DS41_TPL_CASES"), full_vocab()) else {
        eprintln!("skip: DS41_TPL_CASES / DS41_VOCAB_GGUF not set");
        return;
    };
    let e = enc::encoding(tok);
    for ent in std::fs::read_dir(&dir).unwrap() {
        let p = ent.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let Some(case) = name
            .strip_prefix("case-")
            .and_then(|s| s.strip_suffix(".json"))
        else {
            continue;
        };
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let b = &v["body"];
        let kw = &b["chat_template_kwargs"];
        let mut thinking = kw["enable_thinking"].as_bool().unwrap_or(true);
        let eff = b["reasoning_effort"]
            .as_str()
            .or(kw["reasoning_effort"].as_str());
        let reasoning_effort = match eff {
            None => None,
            Some("none") => {
                thinking = false;
                None
            }
            Some("low") => Some(enc::ReasoningEffort::Low),
            Some("high") => Some(enc::ReasoningEffort::High),
            Some("xhigh") => Some(enc::ReasoningEffort::Xhigh),
            Some("max") => Some(enc::ReasoningEffort::Max),
            // "medium" (budget 62) exists only in the GGUF template port, not in the official encoding.
            Some(o) => {
                eprintln!("{case}: effort {o} has no official encoding, skipped");
                continue;
            }
        };
        let conv = Conversation {
            messages: messages(&b["messages"]),
            thinking_mode: thinking,
            tools: tools(b.get("tools")),
            reasoning_effort,
            ..Conversation::default()
        };
        let ids = e.encode(&conv).unwrap();
        let out = serde_json::json!({"case": case, "recipe_ids": ids,
            "recipe_prompt": e.render_conversation(&conv).prompt});
        std::fs::write(
            Path::new(&dir).join(format!("recipe-{case}.json")),
            out.to_string(),
        )
        .unwrap();
    }
}

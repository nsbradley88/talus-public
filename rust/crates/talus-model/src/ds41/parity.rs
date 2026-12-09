//! M2b attention parity: the CPU attention reference (attn_ref) against llama.cpp tensor dumps of the same mini model
//! (tools/ds41_mini.py: layers 0,1,2,3,20,21 -> 0..5, 8 experts; tools/ds41_dump). Ignored by default (needs the
//! 2.5 GB mini GGUF + dumps): DS41_MINI=<mini.gguf> DS41_DUMPS=<dump dir> cargo test -p talus-model --lib
//! ds41::parity -- --ignored --nocapture. Inputs per layer come from llama.cpp's own `attn_norm-<il>` dump, so each
//! layer is checked in isolation (errors do not compound).

use std::path::{Path, PathBuf};

use super::attn_ref::{attention, AttnWeights, CompState};
use super::deq::dequant;
use super::hparams::Ds41Hparams;
use super::refops::dump;
use talus_gguf::GgufFile;

fn tensor(g: &GgufFile, name: &str) -> Option<Vec<f32>> {
    let e = g.find_tensor(name)?;
    let b = g.tensor_data(e).ok()?;
    Some(dequant(e.qtype, b, e.elements() as usize))
}

fn layer_weights(g: &GgufFile, il: usize) -> AttnWeights {
    let t = |s: &str| tensor(g, &format!("blk.{il}.{s}")).unwrap_or_default();
    AttnWeights {
        q_a: t("attn_q_a.weight"),
        q_a_norm: t("attn_q_a_norm.weight"),
        q_b: t("attn_q_b.weight"),
        kv: t("attn_kv.weight"),
        kv_norm: t("attn_kv_a_norm.weight"),
        sinks: t("attn_sinks.weight"),
        out_a: t("attn_output_a.weight"),
        out_b: t("attn_output_b.weight"),
        comp_kv: t("attn_compressor_kv.weight"),
        comp_gate: t("attn_compressor_gate.weight"),
        comp_norm: t("attn_compressor_norm.weight"),
        idx_k: t("indexer.attn_k.weight"),
        idx_k_norm: t("indexer.k_norm.weight"),
        idx_q_b: t("indexer.attn_q_b.weight"),
        idx_proj: t("indexer.proj.weight"),
    }
}

/// Dump rows per token. Most named tensors are [ne0, (ne1,) nt] with tokens last; attn_wo_a is [o_lora, nt, groups]
/// (llama.cpp multiplies per group with tokens in dim 1): regroup to [nt][groups * o_lora].
fn rows(dir: &Path, name: &str) -> Option<(usize, Vec<Vec<f32>>)> {
    let (shape, d) = dump::read(dir, name).ok()?;
    let w = shape[0];
    if name.starts_with("attn_wo_a") && shape.len() == 3 {
        let (r, nt, g) = (shape[0], shape[1], shape[2]);
        let out = (0..nt)
            .map(|t| {
                (0..g)
                    .flat_map(|gi| d[(gi * nt + t) * r..(gi * nt + t + 1) * r].iter().copied())
                    .collect()
            })
            .collect();
        return Some((w, out));
    }
    let nt = *shape.last().unwrap();
    let per = d.len() / nt;
    Some((w, d.chunks(per).map(|c| c.to_vec()).collect()))
}

/// Per-tensor comparison: max |a-b| relative to the reference's max |b| (scale-free), plus max-abs.
fn cmp(name: &str, ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> f32 {
    assert_eq!(ours.len(), theirs.len(), "{name}: token count");
    let (mut mabs, mut mref) = (0f32, 0f32);
    for (a, b) in ours.iter().zip(theirs) {
        assert_eq!(a.len(), b.len(), "{name}: row width");
        let (x, _) = dump::compare(a, b, 1.0);
        mabs = mabs.max(x);
        mref = mref.max(b.iter().fold(0f32, |m, v| m.max(v.abs())));
    }
    let rel = mabs / mref.max(1e-30);
    eprintln!("  {name:<18} max-abs {mabs:.3e}  max|ref| {mref:.3e}  rel {rel:.3e}");
    rel
}

#[test]
#[ignore]
fn attention_matches_llama_cpp_dumps() {
    let (Ok(m), Ok(d)) = (std::env::var("DS41_MINI"), std::env::var("DS41_DUMPS")) else {
        eprintln!("skip: DS41_MINI / DS41_DUMPS not set");
        return;
    };
    let dir = PathBuf::from(d);
    let g = GgufFile::open(&m).expect("mini gguf");
    let hp = Ds41Hparams::from_meta(&g).expect("mini hparams");
    let tol: f32 = std::env::var("DS41_TOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2e-2);
    let mut kv_state = CompState::default();
    let mut idx_state = CompState::default();
    let mut worst = 0f32;
    for il in 0..hp.n_layer {
        let Some((_, xs)) = rows(&dir, &format!("attn_norm-{il}")) else {
            panic!("missing attn_norm-{il} dump");
        };
        eprintln!("layer {il} ({:?}, {} tokens)", hp.attn_kind(il), xs.len());
        let w = layer_weights(&g, il);
        let tr = attention(&hp, il, &w, &xs, &mut kv_state, &mut idx_state);
        for (name, ours) in [
            ("qr_norm", &tr.qr_norm),
            ("q", &tr.q),
            ("kv", &tr.kv),
            ("attn_derope", &tr.attn_derope),
            ("attn_wo_a", &tr.attn_wo_a),
            ("attn_out", &tr.attn_out),
        ] {
            if let Some((_, theirs)) = rows(&dir, &format!("{name}-{il}")) {
                worst = worst.max(cmp(name, ours, &theirs));
            } else {
                eprintln!("  {name:<18} (no dump)");
            }
        }
        // indexer: compare chosen sets (llama.cpp top_k is unordered)
        if let Some((_, theirs)) = rows(&dir, &format!("idx_top_k-{il}")) {
            let (mut same, mut tot) = (0usize, 0usize);
            for (t, row) in theirs.iter().enumerate() {
                let mut a: Vec<usize> = row.iter().map(|&v| v as usize).collect();
                a.sort_unstable();
                let b = &tr.topk[t];
                tot += b.len();
                same += a.iter().filter(|x| b.binary_search(x).is_ok()).count();
            }
            eprintln!("  idx_top_k          overlap {same}/{tot}");
        }
    }
    eprintln!("worst relative error {worst:.3e} (tolerance {tol:.1e})");
    assert!(
        worst <= tol,
        "attention parity: worst relative error {worst:.3e} > {tol:.1e}"
    );
}

/// Two llama.cpp backends' dumps of the same run (DS41_DUMPS vs DS41_DUMPS_B, e.g. ROCm vs CUDA): per tensor name
/// present in both, max relative error; bitwise-equal tensors are counted. Informational (prints, no bound) except
/// that the MoE top-k ids must agree on >= 99 % of slots.
#[test]
#[ignore]
fn backends_agree() {
    let (Ok(a), Ok(b)) = (std::env::var("DS41_DUMPS"), std::env::var("DS41_DUMPS_B")) else {
        eprintln!("skip: DS41_DUMPS / DS41_DUMPS_B not set");
        return;
    };
    let (a, b) = (PathBuf::from(a), PathBuf::from(b));
    let mut names: Vec<String> = std::fs::read_dir(&a)
        .unwrap()
        .filter_map(|e| {
            e.ok()?
                .file_name()
                .into_string()
                .ok()?
                .strip_suffix(".json")
                .map(str::to_string)
        })
        .filter(|n| b.join(format!("{n}.json")).exists() && !n.contains('@'))
        .collect();
    names.sort();
    let (mut bitwise, mut worst) = (0usize, 0f32);
    for n in &names {
        let (sa, da) = dump::read(&a, n).unwrap();
        let (sb, db) = dump::read(&b, n).unwrap();
        assert_eq!(sa, sb, "{n} shape");
        if n.starts_with("ffn_moe_topk") || n.starts_with("idx_top_k") {
            // unordered id sets per row
            let w = sa[0];
            let (mut same, mut tot) = (0usize, 0usize);
            for (ra, rb) in da.chunks(w).zip(db.chunks(w)) {
                let mut x: Vec<i64> = ra.iter().map(|&v| v as i64).collect();
                let mut y: Vec<i64> = rb.iter().map(|&v| v as i64).collect();
                x.sort_unstable();
                y.sort_unstable();
                same += x.iter().filter(|v| y.binary_search(v).is_ok()).count();
                tot += w;
            }
            eprintln!("  {n:<26} ids overlap {same}/{tot}");
            if n.starts_with("ffn_moe_topk") {
                assert!(
                    same * 100 >= tot * 99,
                    "{n}: MoE top-k agreement {same}/{tot}"
                );
            }
            continue;
        }
        if da.iter().zip(&db).all(|(x, y)| x.to_bits() == y.to_bits()) {
            bitwise += 1;
            continue;
        }
        let (abs, _) = dump::compare(&da, &db, 1.0);
        let r = abs / db.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        worst = worst.max(r);
        eprintln!("  {n:<26} max-abs {abs:.3e} rel {r:.3e}");
    }
    eprintln!(
        "{} tensors, {bitwise} bitwise equal, worst rel {worst:.3e}",
        names.len()
    );
}

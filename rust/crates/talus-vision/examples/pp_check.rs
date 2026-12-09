//! pp_check CAP DIR... : gate P check. For every <stem>.rgb (stb_image RGB from vhip-dump) in each DIR, run the Rust
//! preprocessing (letterbox, the pin) at CAP and compare with <stem>.pix (mtmd's normalized f32) bit for bit.
use std::fs;
use talus_vision::{preprocess, Mode};

fn read_i32x2(b: &[u8]) -> (i32, i32) {
    (
        i32::from_le_bytes(b[0..4].try_into().unwrap()),
        i32::from_le_bytes(b[4..8].try_into().unwrap()),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cap: i64 = args[1].parse().expect("CAP");
    let (mut n, mut same) = (0, 0);
    for dir in &args[2..] {
        let mut stems: Vec<String> = fs::read_dir(dir)
            .expect("dir")
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|f| f.strip_suffix(".rgb").map(str::to_string))
            .collect();
        stems.sort();
        for s in stems {
            let rgb = fs::read(format!("{dir}/{s}.rgb")).expect("rgb");
            let pix = fs::read(format!("{dir}/{s}.pix")).expect("pix");
            let (w, h) = read_i32x2(&rgb);
            let (pw, ph) = read_i32x2(&pix);
            let (p, gx, gy) = preprocess(&rgb[8..], w, h, cap, Mode::Letterbox);
            n += 1;
            let ours: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ok = gx * 16 == pw && gy * 16 == ph && ours == pix[8..];
            if ok {
                same += 1;
            } else {
                let diff = if ours.len() == pix.len() - 8 {
                    ours.chunks(4)
                        .zip(pix[8..].chunks(4))
                        .filter(|(a, b)| a != b)
                        .count()
                } else {
                    usize::MAX
                };
                println!(
                    "DIFF {dir}/{s}: src {w}x{h} ours {}x{} mtmd {pw}x{ph} differing floats {diff}",
                    gx * 16,
                    gy * 16
                );
            }
        }
    }
    println!(
        "GATE-P cap {cap}: {same}/{n} bit-identical {}",
        if same == n && n > 0 { "PASS" } else { "FAIL" }
    );
}

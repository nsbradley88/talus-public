//! xstore-bench: expert-read benchmark of the store's reader (io_uring vs pread, O_DIRECT) on local NVMe.
//! Read-only over existing files (no writes). Each "request" is one expert-part-sized read at a random offset;
//! QD = requests in flight; `--piece` splits a request into smaller reads (0 = one read per request).
//!
//!   xstore-bench --files A[,B..] [--secs 4] [--qd 1,2,4,8] [--sizes 1M,2M,4M,7450624,8978432,9M]
//!                [--readers uring,pread] [--pieces 0,2M] [--phases 0,32] [--memcpy]
//!
//! phase = file offset misalignment in bytes (GGUF tensors are 32-byte aligned: phase 32 exercises the bounce
//! head/tail path). Output: one JSON line per configuration.

use std::time::{Duration, Instant};

use talus_xstore::reader::{
    open_best, AlignedBuf, ExpertReader, FileSet, ReadDone, ReadReq, ReaderKind,
};
use talus_xstore::XorShift;

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter()
        .position(|a| a == k)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn size(s: &str) -> usize {
    let s = s.trim();
    let (n, m) = match s.chars().last() {
        Some('K') => (&s[..s.len() - 1], 1 << 10),
        Some('M') => (&s[..s.len() - 1], 1 << 20),
        Some('G') => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    (n.parse::<f64>().expect("size") * m as f64) as usize
}

fn list(args: &[String], k: &str, d: &str) -> Vec<String> {
    arg(args, k)
        .unwrap_or_else(|| d.to_string())
        .split(',')
        .filter(|x| !x.is_empty())
        .map(|x| x.to_string())
        .collect()
}

fn cpu_secs() -> f64 {
    // SAFETY: getrusage fills a plain struct.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    t(u.ru_utime) + t(u.ru_stime)
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let files = list(&args, "--files", "");
    if files.is_empty() {
        eprintln!("usage: xstore-bench --files A[,B] [--secs S] [--qd ..] [--sizes ..] [--readers uring,pread] [--pieces 0,2M] [--phases 0,32] [--memcpy]");
        std::process::exit(2);
    }
    let secs: f64 = arg(&args, "--secs")
        .map(|s| s.parse().unwrap())
        .unwrap_or(4.0);
    let qds: Vec<usize> = list(&args, "--qd", "1,2,4,8")
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();
    let sizes: Vec<usize> = list(&args, "--sizes", "1M,2M,4M,7450624,8978432,9M")
        .iter()
        .map(|s| size(s))
        .collect();
    let readers = list(&args, "--readers", "uring,pread");
    let pieces: Vec<usize> = list(&args, "--pieces", "0")
        .iter()
        .map(|s| size(s))
        .collect();
    // force the bounce path for direct middles whose memory address is not aligned to this (e.g. 4096)
    let mem_align: Option<u32> = arg(&args, "--mem-align").map(|s| s.parse().unwrap());
    // performance rule for direct reads (default 4096) and the destination's offset inside its buffer
    let direct_align: Option<u32> = arg(&args, "--direct-align").map(|s| s.parse().unwrap());
    let dst_phase: usize = arg(&args, "--dst-phase")
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    assert!(dst_phase < 8192, "--dst-phase must be < 8192");
    let phases: Vec<u64> = list(&args, "--phases", "0")
        .iter()
        .map(|s| s.parse().unwrap())
        .collect();
    {
        let fs = FileSet::open(&files, false).expect("open O_DIRECT");
        eprintln!(
            "files {:?} dio align {:?} direct {}",
            files, fs.align, fs.direct
        );
    }
    if args.iter().any(|a| a == "--memcpy") {
        // bounce cost: copy an expert-sized buffer (what a fully bounced read adds)
        for &n in &[8978432usize, 2304000] {
            let src = AlignedBuf::new(n, 4096);
            let mut dst = AlignedBuf::new(n, 4096);
            let it = 200;
            let t = Instant::now();
            for _ in 0..it {
                // SAFETY: disjoint n-byte buffers.
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), n) };
            }
            let dt = t.elapsed().as_secs_f64();
            println!(
                "{{\"memcpy_bytes\":{n},\"gbs\":{:.2},\"us_per_copy\":{:.1}}}",
                n as f64 * it as f64 / dt / 1e9,
                dt / it as f64 * 1e6
            );
        }
    }
    for rk in &readers {
        let kind = if rk == "pread" {
            ReaderKind::Pread
        } else {
            ReaderKind::Uring
        };
        for &piece in &pieces {
            for &phase in &phases {
                for &bs in &sizes {
                    for &qd in &qds {
                        let mut fs = FileSet::open(&files, false).expect("open");
                        if let Some(m) = mem_align {
                            fs.align.mem = fs.align.mem.max(m);
                        }
                        if let Some(d) = direct_align {
                            fs.direct_mem_align = d;
                        }
                        let fsz: Vec<u64> =
                            (0..fs.len() as u32).map(|i| fs.size(i).unwrap()).collect();
                        let mp = if piece == 0 { bs + 8192 } else { piece };
                        // pieces in flight: enough for qd requests of bs/piece reads each
                        let per = if piece == 0 {
                            1
                        } else {
                            bs.div_ceil(piece) + 2
                        };
                        let mut rd = match open_best(fs, kind, qd * per, mp) {
                            Ok(r) => r,
                            Err(e) => {
                                println!("{{\"reader\":\"{rk}\",\"error\":\"{e}\"}}");
                                break;
                            }
                        };
                        let mut bufs: Vec<AlignedBuf> =
                            (0..qd).map(|_| AlignedBuf::new(bs + 8192, 4096)).collect();
                        let mut rng = XorShift::new(bs as u64 * 31 + qd as u64);
                        let mut lat = Vec::new();
                        let mut t_sub = vec![Instant::now(); qd];
                        let issue = |i: usize,
                                     rd: &mut dyn ExpertReader,
                                     bufs: &mut [AlignedBuf],
                                     rng: &mut XorShift,
                                     t_sub: &mut [Instant]| {
                            let f = rng.below(fsz.len() as u64) as usize;
                            let span = (fsz[f] - bs as u64 - 8192) / 4096;
                            let off = rng.below(span) * 4096 + phase;
                            let r = ReadReq {
                                file: f as u32,
                                offset: off,
                                len: bs as u64,
                                // SAFETY: dst_phase < 8192 slack in the buffer.
                                dst: unsafe { bufs[i].as_mut_ptr().add(dst_phase) },
                                tag: i as u64,
                            };
                            t_sub[i] = Instant::now();
                            // SAFETY: buffer i is not in flight (its previous request completed).
                            unsafe { rd.submit(&[r]).expect("submit") };
                        };
                        let c0 = cpu_secs();
                        let t0 = Instant::now();
                        for i in 0..qd {
                            issue(i, &mut rd, &mut bufs, &mut rng, &mut t_sub);
                        }
                        let mut done: Vec<ReadDone> = Vec::new();
                        let mut n = 0u64;
                        let end = t0 + Duration::from_secs_f64(secs);
                        loop {
                            done.clear();
                            rd.reap(1, &mut done).expect("reap");
                            let now = Instant::now();
                            for d in &done {
                                assert_eq!(d.err, 0, "read error {}", d.err);
                                let i = d.tag as usize;
                                lat.push((now - t_sub[i]).as_secs_f64() * 1e3);
                                n += 1;
                                if now < end {
                                    issue(i, &mut rd, &mut bufs, &mut rng, &mut t_sub);
                                }
                            }
                            if now >= end && rd.pending() == 0 {
                                break;
                            }
                        }
                        let wall = t0.elapsed().as_secs_f64();
                        let cpu = cpu_secs() - c0;
                        let st = rd.stats();
                        let mean = lat.iter().sum::<f64>() / lat.len().max(1) as f64;
                        println!(
                            "{{\"reader\":\"{}\",\"bytes\":{bs},\"qd\":{qd},\"piece\":{piece},\"phase\":{phase},\"mem_align\":{},\"dst_phase\":{dst_phase},\"direct_align\":{},\"reqs\":{n},\"gbs\":{:.3},\"mean_ms\":{:.3},\"p50_ms\":{:.3},\"p99_ms\":{:.3},\"cpu_cores\":{:.2},\"bounce_mb\":{:.1},\"copied_mb\":{:.1}}}",
                            rd.name(),
                            rd.files().align.mem,
                            rd.files().direct_mem_align,
                            n as f64 * bs as f64 / wall / 1e9,
                            mean,
                            pct(&mut lat, 0.5),
                            pct(&mut lat, 0.99),
                            cpu / wall,
                            st.bounce_bytes as f64 / 1e6,
                            st.copied_bytes as f64 / 1e6
                        );
                    }
                }
            }
        }
    }
}

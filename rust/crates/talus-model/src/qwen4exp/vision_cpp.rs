//! Qwen4 images on the C++ engine (`--cpp-engine`, the engine Qwen4-35B-A3B ships on): the pixel form of `GENI`.
//!
//! The C++ serve loop (generate.cpp) already takes `GENI <max_new> <SVE1 file> <ids>`: it reads the embedding rows into host
//! memory, lays them out on the `<|image_pad|>` cells, builds the M-RoPE table and the picture keys, and its prompt path
//! (prefill.cpp `embd_rows`) uploads the rows per chunk. What it lacks is the pixel form the server sends
//! (`GENI ... img_keys=.. img_px=.. @px <ids>` + a raw RGB frame). Under `--cpp-engine` stdin is still read by the Rust reader
//! (engine.rs `StdinReader`), which takes the frame off the pipe; this module is the rest: check the frame against the line,
//! run the in-process encoder, and copy the rows to host memory in the order and layout of an SVE1 file, so the C++ loop's own
//! GENI block (positions, rows, keys, ERR texts) and the prompt path run unchanged.
//!
//! Qwen4 build only (`cfg(feature = "qwen4_35b")`, pairs with `STRATA_GEOMETRY_QWEN4_35B` in generate.cpp).

use crate::qwen4exp::vision::{
    parse_img_px, EncodedImage, ImageEncoder, PixelImage, PixelSpec, MAX_FRAME_BYTES,
};
use core::ffi::c_void;

/// The raw `img_px=` value of a GENI line (None = the line has none before its `@px` / path token).
pub fn img_px_of_line(line: &str) -> Option<&str> {
    for tok in line.split(' ') {
        if let Some(v) = tok.strip_prefix("img_px=") {
            return Some(v);
        }
        if tok == "@px" {
            break;
        }
    }
    None
}

/// The checks of the Rust serve loop's pixel block (engine.rs, D3b-2), in its order and with its ERR texts: the `img_px` list,
/// the frame, its size, one key per picture.
pub fn check_frame(line: &str, frame: Option<&[u8]>, n_keys: usize) -> Result<PixelSpec, String> {
    let Some(spec) = img_px_of_line(line).and_then(parse_img_px) else {
        return Err("img_px: expected <w>x<h>,... for the pixel form (@px)".into());
    };
    let Some(frame) = frame else {
        return Err("img_px: the pixel frame is missing".into());
    };
    if spec.bytes > MAX_FRAME_BYTES || frame.len() != spec.bytes {
        return Err(format!(
            "the pixel frame is {} bytes; at most {} are accepted",
            spec.bytes, MAX_FRAME_BYTES
        ));
    }
    if n_keys != spec.sizes.len() {
        return Err("img_keys: one key per picture is required with the pixel form".into());
    }
    Ok(spec)
}

/// The checks on what an encoder returned (the Rust serve loop's, same texts): the row budget, then every grid.
pub fn check_encoded(grids: &[(i64, i64, i64)], max_rows: i64) -> Result<(), String> {
    let total: i64 = grids.iter().map(|g| g.0).sum();
    if total > max_rows {
        return Err(format!(
            "the pictures need {total} rows; the image encoder takes at most {max_rows}"
        ));
    }
    if let Some(bad) = grids
        .iter()
        .position(|&(n, nx, ny)| n < 1 || nx < 1 || ny < 1 || n != nx * ny)
    {
        return Err(format!(
            "the image encoder returned a bad grid for image {}",
            bad + 1
        ));
    }
    Ok(())
}

/// One request's pictures in host memory: `rows` = every picture's rows back to back (`n_embd` f32 each, merge order), `grids` =
/// (n, nx, ny) per picture. The same content an SVE1 file of the request would hold.
#[derive(Default)]
pub struct HostPictures {
    pub rows: Vec<f32>,
    /// 3 per picture: n, nx, ny
    pub grids: Vec<i64>,
    pub vision_ms: f64,
}

/// Copies device rows to host. A seam so the layout logic is testable without a device.
pub trait RowFetch {
    /// `dst.len()` f32 from device pointer `src`
    fn fetch(&mut self, src: *const f32, dst: &mut [f32]) -> Result<(), String>;
}

/// The device copy (a blocking `hipMemcpy`, device to host).
pub struct HipFetch;
impl RowFetch for HipFetch {
    fn fetch(&mut self, src: *const f32, dst: &mut [f32]) -> Result<(), String> {
        // SAFETY: `src` is the encoder's resident output (valid until its release()), `dst` a live host slice of the same size
        let rc = unsafe {
            hip_sys::hipMemcpy(
                dst.as_mut_ptr().cast::<c_void>(),
                src.cast::<c_void>(),
                std::mem::size_of_val(dst),
                hip_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
            )
        };
        if rc != hip_sys::hipSuccess {
            return Err("the image rows could not be read back from the device".into());
        }
        Ok(())
    }
}

/// Lays the encoder's output out as [`HostPictures`] (checks first, then one fetch per picture).
pub fn gather(
    encoded: &[EncodedImage],
    n_embd: i64,
    max_rows: i64,
    fetch: &mut dyn RowFetch,
    out: &mut HostPictures,
) -> Result<(), String> {
    let grids: Vec<(i64, i64, i64)> = encoded.iter().map(|e| (e.n, e.nx, e.ny)).collect();
    check_encoded(&grids, max_rows)?;
    let total: i64 = grids.iter().map(|g| g.0).sum();
    out.rows.clear();
    out.rows.resize((total * n_embd) as usize, 0.0);
    out.grids.clear();
    let mut at = 0usize;
    for e in encoded {
        let len = (e.n * n_embd) as usize;
        fetch.fetch(e.rows, &mut out.rows[at..at + len])?;
        at += len;
        out.grids.extend_from_slice(&[e.n, e.nx, e.ny]);
    }
    Ok(())
}

/// The whole pixel step of one request: checks, encode (waited for), rows to host, encoder rows released. Err = the text after
/// `ERR ` (the C++ loop prints it and puts the M-RoPE table back to the identity, as for any GENI error).
pub fn encode_to_host(
    enc: &mut dyn ImageEncoder,
    line: &str,
    frame: Option<&[u8]>,
    keys: &[u64],
    n_embd: i64,
    out: &mut HostPictures,
) -> Result<(), String> {
    let spec = check_frame(line, frame, keys.len())?;
    let frame = frame.expect("check_frame saw the frame");
    if enc.n_embd() != n_embd {
        return Err(format!(
            "the image encoder's width {} is not the model's {n_embd}",
            enc.n_embd()
        ));
    }
    let mut at = 0usize;
    let imgs: Vec<PixelImage> = spec
        .sizes
        .iter()
        .zip(keys)
        .map(|(&(w, h), &key)| {
            let len = w as usize * h as usize * 3;
            let im = PixelImage {
                w,
                h,
                rgb: &frame[at..at + len],
                key,
            };
            at += len;
            im
        })
        .collect();
    let mut done: *mut c_void = std::ptr::null_mut();
    // SAFETY: plain HIP runtime calls (as the Rust serve loop's pixel block)
    if unsafe { hip_sys::hipEventCreateWithFlags(&mut done as *mut _ as *mut _, 0x2) }
        != hip_sys::hipSuccess
    {
        return Err("the image encoder event could not be created".into());
    }
    let t0 = std::time::Instant::now();
    let res = enc.encode(&imgs, std::ptr::null_mut(), done);
    let synced = unsafe { hip_sys::hipEventSynchronize(done as _) } == hip_sys::hipSuccess;
    unsafe { hip_sys::hipEventDestroy(done as _) };
    let max_rows = enc.max_rows();
    let r = match res {
        Ok(v) if synced => gather(&v, n_embd, max_rows, &mut HipFetch, out),
        Ok(_) => Err("the image encoder did not finish".into()),
        Err(e) => Err(e),
    };
    // the rows are in host memory (or the request failed): the encoder's device rows are not needed past this point
    enc.release();
    out.vision_ms = t0.elapsed().as_secs_f64() * 1e3;
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_checks_follow_the_rust_loop() {
        let line = "GENI 8 temperature=0 img_keys=ab,cd img_px=4x2,2x2 @px 1,2";
        let frame = vec![7u8; 36];
        let s = check_frame(line, Some(&frame), 2).unwrap();
        assert_eq!(s.sizes, vec![(4, 2), (2, 2)]);
        assert_eq!(s.bytes, 36);
        assert_eq!(
            check_frame("GENI 8 img_px=bad @px 1", Some(&frame), 1).unwrap_err(),
            "img_px: expected <w>x<h>,... for the pixel form (@px)"
        );
        assert_eq!(
            check_frame("GENI 8 @px 1", Some(&frame), 1).unwrap_err(),
            "img_px: expected <w>x<h>,... for the pixel form (@px)"
        );
        assert_eq!(
            check_frame(line, None, 2).unwrap_err(),
            "img_px: the pixel frame is missing"
        );
        // a frame over the cap arrives empty (read and dropped by the reader); a short one is refused the same way
        assert!(
            check_frame("GENI 8 img_px=2049x2048 @px 1", Some(&[]), 1)
                .unwrap_err()
                .starts_with("the pixel frame is 12589056 bytes; at most 12582912")
        );
        assert!(check_frame(line, Some(&frame[..35]), 2)
            .unwrap_err()
            .starts_with("the pixel frame is 36 bytes"));
        assert_eq!(
            check_frame(line, Some(&frame), 1).unwrap_err(),
            "img_keys: one key per picture is required with the pixel form"
        );
        // an img_px after the @px token belongs to the ids: not a key
        assert!(img_px_of_line("GENI 8 @px img_px=4x2").is_none());
    }

    struct FakeFetch;
    impl RowFetch for FakeFetch {
        fn fetch(&mut self, src: *const f32, dst: &mut [f32]) -> Result<(), String> {
            // the "device" pointer is a host slice in this test
            dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src, dst.len()) });
            Ok(())
        }
    }

    #[test]
    fn rows_land_back_to_back_in_picture_order() {
        let a: Vec<f32> = (0..6 * 4).map(|v| v as f32).collect(); // 6 rows (3 x 2), width 4
        let b: Vec<f32> = (100..100 + 2 * 4).map(|v| v as f32).collect(); // 2 rows (2 x 1)
        let enc = [
            EncodedImage {
                rows: a.as_ptr(),
                n: 6,
                nx: 3,
                ny: 2,
            },
            EncodedImage {
                rows: b.as_ptr(),
                n: 2,
                nx: 2,
                ny: 1,
            },
        ];
        let mut out = HostPictures::default();
        gather(&enc, 4, 4096, &mut FakeFetch, &mut out).unwrap();
        assert_eq!(out.grids, vec![6, 3, 2, 2, 2, 1]);
        assert_eq!(out.rows.len(), 8 * 4);
        assert_eq!(&out.rows[..24], &a[..]);
        assert_eq!(&out.rows[24..], &b[..]);
        // the budget and the grid checks, with the Rust loop's texts
        assert_eq!(
            gather(&enc, 4, 7, &mut FakeFetch, &mut out).unwrap_err(),
            "the pictures need 8 rows; the image encoder takes at most 7"
        );
        let bad = [EncodedImage {
            rows: a.as_ptr(),
            n: 6,
            nx: 4,
            ny: 2,
        }];
        assert_eq!(
            gather(&bad, 4, 4096, &mut FakeFetch, &mut out).unwrap_err(),
            "the image encoder returned a bad grid for image 1"
        );
    }
}

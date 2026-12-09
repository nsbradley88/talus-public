//! Compressed image decoding (PNG / JPEG / GIF / BMP) to RGB u8 + Qwen-VL preprocessing.
//!
//! Used by `talus-server` to decode HTTP base64 image payloads and resize them into the exact
//! multiple-of-32 RGB u8 grid expected by the native HIP encoder (`GENI ... img_px=WxH @px`).

use std::io::Cursor;

use image::{ImageReader, Limits};

use crate::{fit, target_size, Mode};

/// One preprocessed picture ready for the `GENI @px` binary frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocessedImage {
    /// Interleaved row-major RGB u8 pixels, length `w * h * 3`.
    pub rgb: Vec<u8>,
    /// Resized width in pixels (positive multiple of 32).
    pub w: u32,
    /// Resized height in pixels (positive multiple of 32).
    pub h: u32,
    /// Merged token columns (`w / 32`).
    pub nx: u32,
    /// Merged token rows (`h / 32`).
    pub ny: u32,
}

impl PreprocessedImage {
    /// Merged vision token count (`nx * ny`).
    pub fn n_tokens(&self) -> usize {
        self.nx as usize * self.ny as usize
    }
}

/// Decode compressed image bytes (PNG, JPEG, GIF, BMP) to interleaved RGB u8 `(rgb, width, height)`.
///
/// Enforces `max_pixels` before full allocation so decompression bombs are rejected cleanly.
pub fn decode_rgb(bytes: &[u8], max_pixels: u64) -> Result<(Vec<u8>, u32, u32), String> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot identify image format: {e}"))?;
    let mut reader = reader;
    let mut limits = Limits::default();
    limits.max_alloc = Some(max_pixels.saturating_mul(16).max(64 << 20));
    reader.limits(limits);

    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| format!("cannot read image dimensions: {e}"))?;
    if w == 0 || h == 0 {
        return Err("image has zero width or height".to_string());
    }
    let pixels = u64::from(w) * u64::from(h);
    if pixels > max_pixels {
        return Err(format!(
            "image is {w}x{h} ({pixels} pixels), over the {max_pixels} pixel limit"
        ));
    }

    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot identify image format: {e}"))?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(max_pixels.saturating_mul(16).max(64 << 20));
    reader.limits(limits);

    let img = reader
        .decode()
        .map_err(|e| format!("cannot decode image: {e}"))?;
    let rgb = img.to_rgb8();
    let (dw, dh) = rgb.dimensions();
    if dw == 0 || dh == 0 {
        return Err("decoded image has zero dimensions".to_string());
    }
    if u64::from(dw) * u64::from(dh) > max_pixels {
        return Err(format!(
            "decoded image is {dw}x{dh}, over the {max_pixels} pixel limit"
        ));
    }
    Ok((rgb.into_raw(), dw, dh))
}

/// Decode compressed image bytes and fit/resize them onto the Qwen-VL 32-pixel grid (`cap` tokens).
pub fn preprocess_image_rgb(
    bytes: &[u8],
    cap: i64,
    max_pixels: u64,
    mode: Mode,
) -> Result<PreprocessedImage, String> {
    let (src_rgb, sw, sh) = decode_rgb(bytes, max_pixels)?;
    let (gw, gh) = target_size(sw as i32, sh as i32, cap, mode);
    if gw <= 0 || gh <= 0 || gw % 32 != 0 || gh % 32 != 0 {
        return Err(format!(
            "invalid target grid {gw}x{gh} for source {sw}x{sh}"
        ));
    }
    let rgb = fit(&src_rgb, sw as i32, sh as i32, gw, gh, mode);
    Ok(PreprocessedImage {
        rgb,
        w: gw as u32,
        h: gh as u32,
        nx: (gw / 32) as u32,
        ny: (gh / 32) as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};

    fn encode_png(w: u32, h: u32) -> Vec<u8> {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(
                    x,
                    y,
                    Rgb([(x * 7) as u8, (y * 13) as u8, ((x + y) * 3) as u8]),
                );
            }
        }
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn decode_and_preprocess_png_roundtrip() {
        let png = encode_png(64, 32);
        let pp = preprocess_image_rgb(&png, 1024, 1_000_000, Mode::Letterbox).unwrap();
        // 64x32 = 2 tokens -> below 8-token floor, scaled up to >= 8 tokens (128x64 = 8 tokens)
        assert_eq!(pp.w % 32, 0);
        assert_eq!(pp.h % 32, 0);
        assert!(pp.n_tokens() >= 8);
        assert_eq!(pp.rgb.len(), pp.w as usize * pp.h as usize * 3);

        // Exact 128x64 = 8 tokens stays 128x64
        let png2 = encode_png(128, 64);
        let pp2 = preprocess_image_rgb(&png2, 1024, 1_000_000, Mode::Letterbox).unwrap();
        assert_eq!((pp2.w, pp2.h, pp2.nx, pp2.ny), (128, 64, 4, 2));
        assert_eq!(pp2.n_tokens(), 8);
    }

    #[test]
    fn decode_rejects_over_max_pixels_and_garbage() {
        let png = encode_png(64, 64);
        assert!(decode_rgb(&png, 1000).unwrap_err().contains("pixel limit"));
        assert!(decode_rgb(b"not an image", 1_000_000).is_err());
    }
}

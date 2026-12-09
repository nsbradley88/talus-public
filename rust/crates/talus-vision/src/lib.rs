//! Host side of the native image encoder (w3/vision-hip): turn decoded RGB into the normalized pixels the HIP encoder
//! reads. Our own implementation, written from the algorithm (see `own.rs`); its output is bit-identical to llama.cpp
//! mtmd at the pinned commit (3cf03257f) for Qwen3-VL towers (Flash-Next, 27B), checked by gate P. Credit: the
//! resampling scheme is Pillow's; the grid rule and letterbox follow llama.cpp mtmd (THIRD_PARTY_NOTICES section 8).
//!
//! Steps:
//! 1. grid: [`target_size`] = `calc_size_preserved_ratio` (align 32, std::round, f32 math), min 8 / max `cap` tokens;
//! 2. resize: Pillow-style separable fixed-point bicubic (a = -0.5, 22 fraction bits), horizontal pass then vertical;
//! 3. [`Mode::Letterbox`] (the pin): aspect-fit with ceil, centred on black; [`Mode::Direct`] (HF / mtmd >= f711c8f3):
//!    resize straight to the grid (that mode also rounds the grid half to even);
//! 4. normalize: `(u8 / 255.0f - 0.5f) / 0.5f` in f32, interleaved RGB.
//!
//! Decoding (PNG / JPEG / GIF / BMP) is not here: the server decodes; gate P checks its RGB against stb_image.

#[cfg(feature = "decode")]
pub mod decode;
#[cfg(feature = "hip")]
pub mod hip_encoder;
mod own;
#[cfg(feature = "hip")]
pub use hip_encoder as hip;
#[cfg(feature = "hip")]
pub use hip_encoder::{HipVisionEncoder, TalusVitInfo};

/// How the picture is fitted to the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// mtmd at the pin (PAD_CEIL): aspect-fit, black bars. What the shipped CPU and Vulkan encoders do.
    Letterbox,
    /// HF Qwen-VL processor (PAD_NONE, round half to even): stretch to the grid.
    Direct,
}

/// `(v / 255.0f - 0.5f) / 0.5f` per channel (mean = std = 0.5, as the Qwen-VL processor and mtmd use).
pub fn normalize(rgb: &[u8]) -> Vec<f32> {
    rgb.iter()
        .map(|&v| (f32::from(v) / 255.0f32 - 0.5f32) / 0.5f32)
        .collect()
}

pub use own::{fit, grid as target_size, preprocess, resize as resize_bicubic};

#[cfg(feature = "decode")]
pub use decode::{decode_rgb, preprocess_image_rgb, PreprocessedImage};

/// Decoded RGB u8 to `(resized_rgb_u8, grid_w_px, grid_h_px)` ready for `GENI @px` binary frames.
pub fn preprocess_rgb(rgb: &[u8], w: i32, h: i32, cap: i64, mode: Mode) -> (Vec<u8>, u32, u32) {
    let (gw, gh) = target_size(w, h, cap, mode);
    let px = fit(rgb, w, h, gw, gh, mode);
    (px, gw as u32, gh as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_matches_mtmd_cases() {
        // a few hand-checked sizes (pin, cap 1024): 1024x768 -> 1024x768; 1024x686 -> 1024x672 (round(21.44) = 21)
        assert_eq!(target_size(1024, 768, 1024, Mode::Letterbox), (1024, 768));
        assert_eq!(target_size(1024, 686, 1024, Mode::Letterbox), (1024, 672));
        assert_eq!(target_size(309, 343, 1024, Mode::Letterbox), (320, 352));
        // f711c8f3's own test vectors for the Direct (round half even) mode at cap 4096
        assert_eq!(target_size(768, 400, 4096, Mode::Direct), (768, 384));
        assert_eq!(target_size(800, 336, 4096, Mode::Direct), (800, 320));
        assert_eq!(target_size(400, 400, 4096, Mode::Direct), (384, 384));
        assert_eq!(target_size(640, 240, 4096, Mode::Direct), (640, 256));
    }

    #[test]
    fn identity_resize_copies() {
        let src: Vec<u8> = (0..(32 * 32 * 3)).map(|i| (i % 251) as u8).collect();
        assert_eq!(resize_bicubic(&src, 32, 32, 32, 32), src);
    }

    #[test]
    fn normalize_endpoints() {
        assert_eq!(normalize(&[0, 255]), vec![-1.0, 1.0]);
    }
}

//! Opt-in multimodal image input for `talus-server` (native HIP in-process vision path).
//!
//! Server responsibilities:
//! 1. Validate base64 image parts from OpenAI chat, Anthropic Messages, and OpenAI Responses requests,
//!    placing a per-process random marker in the rendered message text.
//! 2. Decode + resize images in-process via `talus_vision::preprocess_image_rgb` (Gate P bit-identical
//!    to `mtmd` / `qwen3vl`), caching resized RGB frames in a bounded in-memory LRU keyed by
//!    `SHA-256(identity || raw_image_bytes)` so `img_keys` stays deterministic for KV prefix caching.
//! 3. Expand markers into `<|vision_start|>`, `n_tokens` copies of `<|image_pad|>`, and `<|vision_end|>`,
//!    and package the concatenated raw RGB8 payload for the engine's `GENI ... img_keys=... img_px=... @px <ids>`
//!    binary frame handoff.
//!
//! All GPU ViT execution happens inside `talus-cli` via `talus_vision::HipVisionEncoder` (zero temp
//! `.sve` files, zero external `strata-vision` subprocesses).

use crate::json::JsonValue;
use crate::tokenizer::ByteTokenizer;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use talus_vision::Mode;

/// Special tokens placed in the prompt for each image (`qwen3vl` / Flash-Next layout).
pub const IMAGE_START: &str = "<|vision_start|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const IMAGE_END: &str = "<|vision_end|>";

/// Largest raw RGB binary frame accepted by the engine (`talus_model::qwen4exp::vision::MAX_FRAME_BYTES`:
/// 4096 tokens * 32 * 32 * 3 = 12 MiB).
pub const MAX_FRAME_BYTES: usize = 12 << 20;

/// Error prefixes so handlers return the right HTTP status and OpenAI error code without
/// changing `Result<_, String>` across `frontend` / `server`.
pub const ERR_INVALID: &str = "invalid image: ";
pub const ERR_LIMIT: &str = "image limit: ";
pub const ERR_ENCODER: &str = "vision encoder failed: ";

const MARK: char = '\u{E001}';

/// HTTP status for an error message from this module (500 on internal vision failure, 400 on bad client input).
pub fn err_status(msg: &str) -> u16 {
    if msg.starts_with(ERR_ENCODER) {
        500
    } else {
        400
    }
}

/// OpenAI error `code` for a vision error message.
pub fn err_code(msg: &str) -> Option<&'static str> {
    if msg.starts_with(ERR_INVALID) {
        Some("invalid_image")
    } else if msg.starts_with(ERR_LIMIT) {
        Some("image_too_large")
    } else if msg.starts_with(ERR_ENCODER) {
        Some("vision_encoder_failed")
    } else {
        None
    }
}

/// Run-config `vision` block for native HIP vision encoding.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    /// Path to the vision projector GGUF (`mmproj`), passed to `talus-cli --mmproj`.
    pub mmproj: PathBuf,
    /// Per-image merged vision token cap (default 1024; passed to `--vision-max-tokens`).
    pub max_image_tokens: usize,
    /// Per-request total vision token cap across all images (default 4096; passed to `--vision-max-rows`).
    pub max_total_image_tokens: usize,
    /// Maximum number of images per request (default 8).
    pub max_images: usize,
    /// Maximum decoded input file size per image in bytes (default 20 MiB).
    pub max_image_bytes: usize,
    /// Maximum decoded source pixel count (`width * height`) per image (default 50M).
    pub max_pixels: u64,
    /// Bounded in-memory LRU cache capacity for resized RGB frames (default 128 MiB).
    pub cache_bytes: u64,
    /// Image resize geometry (`Letterbox` default matches Gate P / `mtmd`; `Direct` opt-in).
    pub preprocess: Mode,
}

impl VisionConfig {
    /// Measured on 40 DocVQA pages: 1,024 tokens matches 4,096 accuracy while cutting latency and memory.
    pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 1024;
    /// Default total vision token budget across all images in one request (matches `MAX_FRAME_BYTES` = 12 MiB).
    pub const DEFAULT_MAX_TOTAL_IMAGE_TOKENS: usize = 4096;

    pub fn new(mmproj: PathBuf) -> Self {
        Self {
            mmproj,
            max_image_tokens: Self::DEFAULT_MAX_IMAGE_TOKENS,
            max_total_image_tokens: Self::DEFAULT_MAX_TOTAL_IMAGE_TOKENS,
            max_images: 8,
            max_image_bytes: 20 * 1024 * 1024,
            max_pixels: 50_000_000,
            cache_bytes: 128 * 1024 * 1024,
            preprocess: Mode::Letterbox,
        }
    }
}

// ---- request side ----------------------------------------------------------------------------------------------------

static MARKER_ID: OnceLock<String> = OnceLock::new();
static MAX_IMAGE_BYTES: AtomicU64 = AtomicU64::new(0);

/// `Ok(None)`: vision is off or this is not an image part, so the caller refuses it as before.
/// `Ok(Some(text))`: the marker to place in the rendered message text.
pub fn image_part_text(part_type: &str, part: &JsonValue) -> Result<Option<String>, String> {
    let Some(id) = MARKER_ID.get() else {
        return Ok(None);
    };
    if !(part_type.to_ascii_lowercase().contains("image") || part.contains_key("image_url")) {
        return Ok(None);
    }
    let b64 = base64_of_part(part)?;
    // Early pre-check on base64 length before copying into rendered prompt text.
    let max = MAX_IMAGE_BYTES.load(Ordering::Relaxed) as usize;
    if max > 0 && b64.len() / 4 * 3 > max + 3 {
        return Err(format!(
            "{ERR_LIMIT}an image is over the {max} byte limit of this server"
        ));
    }
    Ok(Some(format!("{MARK}{id}:{b64}{MARK}")))
}

fn base64_of_part(part: &JsonValue) -> Result<&str, String> {
    // Anthropic: {"source": {"type": "base64", "data": ...}} or {"type": "url", ...}
    if let Some(src) = part.get("source") {
        return match src.get_str("type") {
            Some("base64") => src
                .get_str("data")
                .ok_or_else(|| format!("{ERR_INVALID}image source has no data")),
            Some(other) => Err(format!(
                "{ERR_INVALID}image source type {other:?} is not accepted; send base64 data"
            )),
            None => Err(format!("{ERR_INVALID}image source has no type")),
        };
    }
    // OpenAI chat: {"image_url": {"url": ...}} or a plain string; Responses: {"image_url": "..."}
    let url = match part.get("image_url") {
        Some(JsonValue::Str(s)) => Some(s.as_str()),
        Some(v) => v.get_str("url"),
        None => part.get_str("url").or_else(|| part.get_str("image")),
    };
    let Some(url) = url else {
        return Err(format!("{ERR_INVALID}image part has no image_url.url"));
    };
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(format!(
            "{ERR_INVALID}only base64 data: URLs are accepted (http(s) and file URLs are not fetched by this server)"
        ));
    };
    let Some((meta, data)) = rest.split_once(',') else {
        return Err(format!("{ERR_INVALID}malformed data: URL"));
    };
    if !meta
        .split(';')
        .any(|m| m.trim().eq_ignore_ascii_case("base64"))
    {
        return Err(format!("{ERR_INVALID}the data: URL is not base64"));
    }
    Ok(data)
}

/// Strict standard or URL-safe base64; whitespace is ignored, padding optional. `None` on any other byte or bad length.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let (mut acc, mut bits, mut n, mut pad) = (0u32, 0u32, 0usize, 0usize);
    for &b in s.as_bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pad += 1;
                continue;
            }
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        if pad > 0 {
            return None;
        }
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        n += 1;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    if n % 4 == 1 || pad > 2 {
        return None;
    }
    Some(out)
}

/// Format and pixel count from the file header. Only PNG, JPEG, GIF, and BMP reach the decoder.
pub fn image_info(b: &[u8]) -> Result<(&'static str, u64), String> {
    let be16 = |o: usize| u64::from(b[o]) << 8 | u64::from(b[o + 1]);
    let le16 = |o: usize| u64::from(b[o]) | u64::from(b[o + 1]) << 8;
    let be32 = |o: usize| be16(o) << 16 | be16(o + 2);
    let le32 = |o: usize| le16(o) | le16(o + 2) << 16;
    if b.starts_with(b"\x89PNG\r\n\x1a\n") && b.len() >= 24 {
        return Ok(("png", be32(16).saturating_mul(be32(20))));
    }
    if b.starts_with(b"GIF8") && b.len() >= 10 {
        return Ok(("gif", le16(6).saturating_mul(le16(8))));
    }
    if b.starts_with(b"BM") && b.len() >= 26 {
        let w = le32(18);
        let h = (le32(22) as u32 as i32).unsigned_abs() as u64;
        return Ok(("bmp", w.saturating_mul(h)));
    }
    if b.starts_with(&[0xFF, 0xD8, 0xFF]) {
        let mut p = 2usize;
        while p + 9 < b.len() {
            if b[p] != 0xFF {
                p += 1;
                continue;
            }
            let m = b[p + 1];
            // SOF0-15 except DHT, JPG, and DAC carry the image dimensions.
            if (0xC0..=0xCF).contains(&m) && m != 0xC4 && m != 0xC8 && m != 0xCC {
                return Ok(("jpeg", be16(p + 5).saturating_mul(be16(p + 7))));
            }
            if m == 0xFF || m == 0xD8 || (0xD0..=0xD7).contains(&m) {
                p += if m == 0xFF { 1 } else { 2 };
                continue;
            }
            let seg = be16(p + 2) as usize;
            if seg < 2 {
                break;
            }
            p += 2 + seg;
        }
        return Err(format!("{ERR_INVALID}truncated JPEG"));
    }
    if b.starts_with(b"RIFF") && b.len() >= 12 && &b[8..12] == b"WEBP" {
        return Err(format!(
            "{ERR_INVALID}WebP is not supported yet; send PNG, JPEG, GIF or BMP"
        ));
    }
    Err(format!(
        "{ERR_INVALID}not a PNG, JPEG, GIF or BMP file ({} bytes)",
        b.len()
    ))
}

fn random_hex() -> String {
    let mut seed = [0u8; 16];
    let read = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut seed));
    let mut h = Sha256::new();
    h.update(seed);
    if read.is_err() {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        h.update(t.to_le_bytes());
        h.update(std::process::id().to_le_bytes());
    }
    hex(&h.finalize()[..16])
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn file_id(h: &mut Sha256, p: &Path) {
    h.update(p.as_os_str().as_encoded_bytes());
    if let Ok(m) = std::fs::metadata(p) {
        h.update(m.len().to_le_bytes());
        h.update(m.mtime().to_le_bytes());
    }
}

/// Returns `true` if `text` contains at least one active image marker for this process.
pub fn has_images(text: &str) -> bool {
    let Some(id) = MARKER_ID.get() else {
        return false;
    };
    text.contains(&format!("{MARK}{id}:"))
}

struct SplitParts<'a> {
    text: Vec<(usize, usize)>,
    images: Vec<&'a str>,
}

fn split_markers(text: &str) -> SplitParts<'_> {
    let Some(id) = MARKER_ID.get() else {
        return SplitParts {
            text: vec![(0, text.len())],
            images: Vec::new(),
        };
    };
    let open = format!("{MARK}{id}:");
    let mut out = SplitParts {
        text: Vec::new(),
        images: Vec::new(),
    };
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find(&open) {
        let start = pos + rel;
        let payload_start = start + open.len();
        let Some(end_rel) = text[payload_start..].find(MARK) else {
            break;
        };
        let payload_end = payload_start + end_rel;
        out.text.push((pos, start));
        out.images.push(&text[payload_start..payload_end]);
        pos = payload_end + MARK.len_utf8();
    }
    out.text.push((pos, text.len()));
    out
}

// ---- per-request image payload ---------------------------------------------------------------------------------------

/// Preprocessed resized RGB pixel payload for one request's `GENI ... @px` command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInput {
    /// 16 lowercase hex digits per image, in prompt order (content-hash key for KV prefix cache).
    pub keys: Vec<String>,
    /// Resized pixel dimensions `(width, height)` per image (each a multiple of 32).
    pub sizes: Vec<(u32, u32)>,
    /// Concatenated raw RGB8 bytes (`sum(w * h * 3)`), written immediately after the `GENI` line.
    pub frame: Vec<u8>,
    /// Host-side decode + resize duration in milliseconds (rounded up to 0.1 ms in logs).
    pub prep_ms_tenths: u64,
}

impl ImageInput {
    /// `img_keys=<hex,...> img_px=<w>x<h>,... @px`, placed after sampling keys on the `GENI` line.
    pub fn geni_args(&self) -> String {
        let px = self
            .sizes
            .iter()
            .map(|(w, h)| format!("{w}x{h}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("img_keys={} img_px={} @px", self.keys.join(","), px)
    }

    /// Host preprocessing duration in milliseconds.
    pub fn prep_ms(&self) -> f64 {
        self.prep_ms_tenths as f64 / 10.0
    }
}

// ---- bounded LRU preprocessed RGB cache ------------------------------------------------------------------------------

#[derive(Clone)]
struct CachedRgb {
    width: u32,
    height: u32,
    n_tokens: usize,
    rgb: Arc<Vec<u8>>,
    last_use: u64,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<String, CachedRgb>,
    bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
}

/// In-process image preprocessor + bounded LRU RGB cache feeding the native HIP vision encoder in `talus-cli`.
pub struct VisionEncoder {
    config: VisionConfig,
    /// Identity hash of what determines the resized pixels & embeddings: mmproj metadata, token cap, preprocess mode.
    identity: [u8; 32],
    cache: Mutex<CacheState>,
    pad_tokens: OnceLock<Result<(u32, u32, u32), String>>,
}

impl VisionEncoder {
    /// Registers vision image markers for this process and creates the bounded RGB preprocessor cache.
    pub fn new(config: VisionConfig) -> Arc<Self> {
        let mut h = Sha256::new();
        file_id(&mut h, &config.mmproj);
        h.update(config.max_image_tokens.to_le_bytes());
        h.update([match config.preprocess {
            Mode::Letterbox => 0u8,
            Mode::Direct => 1u8,
        }]);
        let identity: [u8; 32] = h.finalize().into();
        let _ = MARKER_ID.get_or_init(random_hex);
        // Use fetch_max so concurrent tests with smaller per-instance limits do not break larger instances;
        // `encode_prompt` always enforces this instance's exact `self.config.max_image_bytes`.
        MAX_IMAGE_BYTES.fetch_max(config.max_image_bytes as u64, Ordering::Relaxed);
        Arc::new(Self {
            config,
            identity,
            cache: Mutex::new(CacheState::default()),
            pad_tokens: OnceLock::new(),
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Cache statistics `(entries, bytes, hits, misses)` for diagnostics and unit tests.
    pub fn cache_stats(&self) -> (usize, u64, u64, u64) {
        let st = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        (st.entries.len(), st.bytes, st.hits, st.misses)
    }

    fn pads(&self, tok: &ByteTokenizer) -> Result<(u32, u32, u32), String> {
        self.pad_tokens
            .get_or_init(|| {
                let one = |s: &str| match tok.encode(s, true).as_slice() {
                    [id] => Ok(*id),
                    _ => Err(format!(
                        "{ERR_ENCODER}this tokenizer has no single token for {s}"
                    )),
                };
                Ok((one(IMAGE_START)?, one(IMAGE_PAD)?, one(IMAGE_END)?))
            })
            .clone()
    }

    fn preprocess_one(&self, data: &[u8]) -> Result<(CachedRgb, String), String> {
        let (_, pixels) = image_info(data)?;
        if pixels == 0 {
            return Err(format!("{ERR_INVALID}the image has no pixels"));
        }
        if pixels > self.config.max_pixels {
            return Err(format!(
                "{ERR_LIMIT}an image has {pixels} pixels, over the limit of {}",
                self.config.max_pixels
            ));
        }

        let mut h = Sha256::new();
        h.update(self.identity);
        h.update(data);
        let full = hex(&h.finalize());
        let key = full[..16].to_string();

        {
            let mut st = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            st.tick += 1;
            let tick = st.tick;
            if let Some(entry) = st.entries.get_mut(&full) {
                entry.last_use = tick;
                let cloned = entry.clone();
                st.hits += 1;
                return Ok((cloned, key));
            }
            st.misses += 1;
        }

        let pre = talus_vision::preprocess_image_rgb(
            data,
            self.config.max_image_tokens as i64,
            self.config.max_pixels,
            self.config.preprocess,
        )
        .map_err(|e| format!("{ERR_INVALID}{e}"))?;

        let entry = CachedRgb {
            width: pre.w,
            height: pre.h,
            n_tokens: pre.n_tokens(),
            rgb: Arc::new(pre.rgb),
            last_use: 0,
        };

        if self.config.cache_bytes > 0 {
            let mut st = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            st.tick += 1;
            let tick = st.tick;
            let bytes = entry.rgb.len() as u64;
            if bytes <= self.config.cache_bytes && !st.entries.contains_key(&full) {
                let mut inserted = entry.clone();
                inserted.last_use = tick;
                st.bytes += bytes;
                st.entries.insert(full.clone(), inserted);
                while st.bytes > self.config.cache_bytes {
                    let oldest = st
                        .entries
                        .iter()
                        .filter(|(k, _)| k.as_str() != full.as_str())
                        .min_by_key(|(_, e)| e.last_use)
                        .map(|(k, _)| k.clone());
                    let Some(victim) = oldest else { break };
                    if let Some(removed) = st.entries.remove(&victim) {
                        st.bytes = st.bytes.saturating_sub(removed.rgb.len() as u64);
                    }
                }
            }
        }

        Ok((entry, key))
    }

    /// Expands image markers in `prompt` into `<|vision_start|><|image_pad|>...<|vision_end|>` token IDs
    /// and returns the concatenated raw RGB binary frame for `GENI ... @px`.
    /// `plain` holds the plain-text spans from template literal-tag marking (never crossing a marker).
    pub fn encode_prompt(
        &self,
        prompt: &str,
        plain: &[(usize, usize)],
        tok: &ByteTokenizer,
    ) -> Result<(Vec<u32>, ImageInput), String> {
        let (start, pad, end) = self.pads(tok)?;
        let parts = split_markers(prompt);
        if parts.images.len() > self.config.max_images {
            return Err(format!(
                "{ERR_LIMIT}{} images in the request, over the limit of {}",
                parts.images.len(),
                self.config.max_images
            ));
        }
        // Validate every image header and byte limit before doing any decode/resize work.
        let mut datas = Vec::with_capacity(parts.images.len());
        for (i, b64) in parts.images.iter().enumerate() {
            let data = base64_decode(b64)
                .filter(|d| !d.is_empty())
                .ok_or_else(|| format!("{ERR_INVALID}image {} is not valid base64", i + 1))?;
            if data.len() > self.config.max_image_bytes {
                return Err(format!(
                    "{ERR_LIMIT}an image is over the {} byte limit of this server",
                    self.config.max_image_bytes
                ));
            }
            image_info(&data)
                .map_err(|e| e.replace(ERR_INVALID, &format!("{ERR_INVALID}image {}: ", i + 1)))?;
            datas.push(data);
        }

        let t0 = Instant::now();
        let mut items = Vec::with_capacity(datas.len());
        let mut total_tokens = 0usize;
        let mut total_bytes = 0usize;
        for d in &datas {
            let (entry, key) = self.preprocess_one(d)?;
            total_tokens += entry.n_tokens;
            if total_tokens > self.config.max_total_image_tokens {
                return Err(format!(
                    "{ERR_LIMIT}the images need more than {} image tokens",
                    self.config.max_total_image_tokens
                ));
            }
            total_bytes = total_bytes.checked_add(entry.rgb.len()).ok_or_else(|| {
                format!("{ERR_LIMIT}the pixel frame exceeds {MAX_FRAME_BYTES} bytes")
            })?;
            if total_bytes > MAX_FRAME_BYTES {
                return Err(format!(
                    "{ERR_LIMIT}the resized images need {total_bytes} bytes, over the {MAX_FRAME_BYTES} byte engine limit"
                ));
            }
            items.push((entry, key));
        }

        let mut ids = Vec::new();
        for (i, seg) in parts.text.iter().enumerate() {
            let spans: Vec<(usize, usize)> = plain
                .iter()
                .filter(|(a, b)| *a >= seg.0 && *b <= seg.1)
                .map(|(a, b)| (a - seg.0, b - seg.0))
                .collect();
            if seg.1 > seg.0 {
                ids.extend(tok.encode_with_plain_spans(&prompt[seg.0..seg.1], true, &spans));
            }
            if let Some((entry, _)) = items.get(i) {
                ids.push(start);
                ids.resize(ids.len() + entry.n_tokens, pad);
                ids.push(end);
            }
        }

        let mut keys = Vec::with_capacity(items.len());
        let mut sizes = Vec::with_capacity(items.len());
        let mut frame = Vec::with_capacity(total_bytes);
        for (entry, key) in items {
            keys.push(key);
            sizes.push((entry.width, entry.height));
            frame.extend_from_slice(&entry.rgb);
        }

        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let prep_ms_tenths = (prep_ms * 10.0).round() as u64;
        eprintln!(
            "[vision] {} image(s), {total_tokens} tokens, {} KiB RGB frame: prep {prep_ms:.1} ms",
            keys.len(),
            frame.len() / 1024
        );

        Ok((
            ids,
            ImageInput {
                keys,
                sizes,
                frame,
                prep_ms_tenths,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bmp(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let row_bytes = (w as usize * 3 + 3) & !3;
        let pix_bytes = row_bytes * h as usize;
        let file_size = 54 + pix_bytes;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&w.to_le_bytes());
        out[22..26].copy_from_slice(&h.to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = 54 + y * row_bytes + x * 3;
                out[off] = rgb[2]; // BGR
                out[off + 1] = rgb[1];
                out[off + 2] = rgb[0];
            }
        }
        out
    }

    fn base64_encode(data: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
        for c in data.chunks(3) {
            let b0 = c[0] as u32;
            let b1 = if c.len() > 1 { c[1] as u32 } else { 0 };
            let b2 = if c.len() > 2 { c[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(T[((n >> 18) & 63) as usize] as char);
            out.push(T[((n >> 12) & 63) as usize] as char);
            out.push(if c.len() > 1 {
                T[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if c.len() > 2 {
                T[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn base64_roundtrip_and_reject_bad() {
        let msg = b"hello vision 2.0!";
        let enc = base64_encode(msg);
        assert_eq!(base64_decode(&enc).unwrap(), msg);
        assert!(base64_decode("!!!").is_none());
        assert!(base64_decode("a").is_none());
    }

    #[test]
    fn image_info_detects_headers_and_rejects_webp() {
        let bmp = make_bmp(64, 32, [10, 20, 30]);
        assert_eq!(image_info(&bmp).unwrap(), ("bmp", 64 * 32));
        let webp = b"RIFF\x24\x00\x00\x00WEBPVP8 ";
        assert!(image_info(webp).unwrap_err().starts_with(ERR_INVALID));
        assert!(image_info(b"not an image")
            .unwrap_err()
            .starts_with(ERR_INVALID));
    }

    #[test]
    fn image_input_geni_args_and_error_classification() {
        let im = ImageInput {
            keys: vec![
                "0123456789abcdef".to_string(),
                "fedcba9876543210".to_string(),
            ],
            sizes: vec![(64, 32), (32, 64)],
            frame: vec![0u8; 64 * 32 * 3 + 32 * 64 * 3],
            prep_ms_tenths: 15,
        };
        assert_eq!(
            im.geni_args(),
            "img_keys=0123456789abcdef,fedcba9876543210 img_px=64x32,32x64 @px"
        );
        assert!((im.prep_ms() - 1.5).abs() < 1e-9);
        assert_eq!(err_status("invalid image: bad"), 400);
        assert_eq!(err_status("image limit: too big"), 400);
        assert_eq!(err_status("vision encoder failed: oops"), 500);
        assert_eq!(err_code("invalid image: bad"), Some("invalid_image"));
        assert_eq!(err_code("image limit: too big"), Some("image_too_large"));
        assert_eq!(
            err_code("vision encoder failed: oops"),
            Some("vision_encoder_failed")
        );
        assert_eq!(err_code("other error"), None);
    }
}

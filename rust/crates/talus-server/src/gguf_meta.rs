//! The few GGUF metadata values `talus-server` checks before it starts an engine: integer keys read from the file
//! header, nothing else. (The engines parse GGUF files themselves; this reader exists so a wrong pairing of files is
//! refused with a plain message at start instead of surfacing later as a failed request.)

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

fn rd<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// Bytes of a fixed-size GGUF value type, `None` for strings (8) and arrays (9).
fn fixed(ty: u32) -> io::Result<Option<i64>> {
    Ok(Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 | 9 => return Ok(None),
        _ => return Err(bad("unknown GGUF value type")),
    }))
}

fn skip_string(r: &mut BufReader<File>) -> io::Result<()> {
    let n = u64::from_le_bytes(rd(r)?);
    r.seek_relative(i64::try_from(n).map_err(|_| bad("GGUF string length"))?)
}

/// Every integer metadata value (u8 ... u64, non-negative i8 ... i64) of a GGUF file, by key.
pub fn int_metadata(path: &Path) -> io::Result<HashMap<String, u64>> {
    let mut r = BufReader::new(File::open(path)?);
    if &rd::<4>(&mut r)? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let _version = u32::from_le_bytes(rd(&mut r)?);
    let _tensors = u64::from_le_bytes(rd(&mut r)?);
    let n_kv = u64::from_le_bytes(rd(&mut r)?);
    if n_kv > 1 << 20 {
        return Err(bad("GGUF metadata count"));
    }
    let mut out = HashMap::new();
    for _ in 0..n_kv {
        let klen = u64::from_le_bytes(rd(&mut r)?);
        if klen > 4096 {
            return Err(bad("GGUF key length"));
        }
        let mut key = vec![0u8; klen as usize];
        r.read_exact(&mut key)?;
        let ty = u32::from_le_bytes(rd(&mut r)?);
        let v: Option<i128> = match ty {
            0 => Some(rd::<1>(&mut r)?[0] as i128),
            1 => Some(rd::<1>(&mut r)?[0] as i8 as i128),
            2 => Some(u16::from_le_bytes(rd(&mut r)?) as i128),
            3 => Some(i16::from_le_bytes(rd(&mut r)?) as i128),
            4 => Some(u32::from_le_bytes(rd(&mut r)?) as i128),
            5 => Some(i32::from_le_bytes(rd(&mut r)?) as i128),
            10 => Some(u64::from_le_bytes(rd(&mut r)?) as i128),
            11 => Some(i64::from_le_bytes(rd(&mut r)?) as i128),
            8 => {
                skip_string(&mut r)?;
                None
            }
            9 => {
                let ety = u32::from_le_bytes(rd(&mut r)?);
                let n = u64::from_le_bytes(rd(&mut r)?);
                match fixed(ety)? {
                    Some(sz) => {
                        let bytes = i64::try_from(n)
                            .ok()
                            .and_then(|n| n.checked_mul(sz))
                            .ok_or_else(|| bad("GGUF array length"))?;
                        r.seek_relative(bytes)?;
                    }
                    None if ety == 8 => {
                        for _ in 0..n {
                            skip_string(&mut r)?;
                        }
                    }
                    None => return Err(bad("nested GGUF array")),
                }
                None
            }
            _ => {
                let sz = fixed(ty)?.ok_or_else(|| bad("GGUF value type"))?;
                r.seek_relative(sz)?;
                None
            }
        };
        if let (Some(v), Ok(k)) = (v, String::from_utf8(key)) {
            if let Ok(v) = u64::try_from(v) {
                out.insert(k, v);
            }
        }
    }
    Ok(out)
}

/// The message when a vision projector does not fit the model, `None` when it fits or when either width cannot be
/// read (an unreadable file is the engine's to report, as before).
///
/// A projector turns a picture into rows of `clip.vision.projection_dim` values; the model reads rows of its
/// `<architecture>.embedding_length`. With different widths the engine has no usable image encoder and every picture
/// request fails, so the server refuses to start.
pub fn projector_mismatch(mmproj: &Path, model: &Path) -> Option<String> {
    let proj = *int_metadata(mmproj)
        .ok()?
        .get("clip.vision.projection_dim")?;
    let meta = int_metadata(model).ok()?;
    let width = meta
        .iter()
        .find(|(k, _)| k.ends_with(".embedding_length") && !k.starts_with("clip."))
        .map(|(_, v)| *v)?;
    (proj != width).then(|| {
        format!(
            "vision: the projector {} produces rows of width {proj}, but the model {} has an embedding width of {width}: this is another model's projector (set \"vision\".\"mmproj\" to this model's mmproj file, or remove the \"vision\" block)",
            mmproj.display(),
            model.display()
        )
    })
}

/// The model GGUF an engine command line names (`--native`, `--model`, `-m`), else `model_path` when it is a GGUF.
pub fn model_gguf(engine_args: &[String], model_path: &str) -> Option<std::path::PathBuf> {
    let from_args = engine_args
        .windows(2)
        .find(|w| matches!(w[0].as_str(), "--native" | "--model" | "-m"))
        .map(|w| w[1].clone());
    from_args
        .or_else(|| (!model_path.is_empty()).then(|| model_path.to_string()))
        .filter(|p| p.ends_with(".gguf"))
        .map(std::path::PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &mut Vec<u8>, t: &str) {
        v.extend((t.len() as u64).to_le_bytes());
        v.extend(t.as_bytes());
    }

    /// A GGUF header with a string, a string array, a u8 array and the given u32 keys.
    fn gguf(name: &str, ints: &[(&str, u32)]) -> std::path::PathBuf {
        let mut v = b"GGUF".to_vec();
        v.extend(3u32.to_le_bytes());
        v.extend(0u64.to_le_bytes());
        v.extend((3 + ints.len() as u64).to_le_bytes());
        s(&mut v, "general.architecture");
        v.extend(8u32.to_le_bytes());
        s(&mut v, "clip");
        s(&mut v, "tokenizer.ggml.tokens");
        v.extend(9u32.to_le_bytes());
        v.extend(8u32.to_le_bytes());
        v.extend(3u64.to_le_bytes());
        for t in ["a", "bb", ""] {
            s(&mut v, t);
        }
        s(&mut v, "tokenizer.ggml.token_type");
        v.extend(9u32.to_le_bytes());
        v.extend(5u32.to_le_bytes());
        v.extend(3u64.to_le_bytes());
        v.extend([0u8; 12]);
        for (k, x) in ints {
            s(&mut v, k);
            v.extend(4u32.to_le_bytes());
            v.extend(x.to_le_bytes());
        }
        let p =
            std::env::temp_dir().join(format!("talus-ggufmeta-{}-{name}.gguf", std::process::id()));
        std::fs::write(&p, v).unwrap();
        p
    }

    #[test]
    fn reads_integer_keys_past_strings_and_arrays() {
        let p = gguf(
            "read",
            &[("clip.vision.projection_dim", 2560), ("x.block_count", 48)],
        );
        let m = int_metadata(&p).unwrap();
        assert_eq!(m.get("clip.vision.projection_dim"), Some(&2560));
        assert_eq!(m.get("x.block_count"), Some(&48));
        assert!(!m.contains_key("general.architecture"));
        std::fs::write(&p, b"nope").unwrap();
        assert!(int_metadata(&p).is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn projector_width_must_equal_the_model_width() {
        let fn_proj = gguf(
            "p2560",
            &[
                ("clip.vision.projection_dim", 2560),
                ("clip.vision.embedding_length", 1152),
            ],
        );
        let q27_proj = gguf(
            "p5120",
            &[
                ("clip.vision.projection_dim", 5120),
                ("clip.vision.embedding_length", 1152),
            ],
        );
        let fn_model = gguf("m2560", &[("qwen4exp.embedding_length", 2560)]);
        assert_eq!(projector_mismatch(&fn_proj, &fn_model), None);
        let msg = projector_mismatch(&q27_proj, &fn_model).unwrap();
        assert!(
            msg.contains("width 5120") && msg.contains("embedding width of 2560"),
            "{msg}"
        );
        // unreadable or keyless files are not this check's business
        assert_eq!(
            projector_mismatch(Path::new("/nonexistent.gguf"), &fn_model),
            None
        );
        assert_eq!(
            projector_mismatch(&q27_proj, Path::new("/nonexistent.gguf")),
            None
        );
        let bare = gguf("bare", &[]);
        assert_eq!(projector_mismatch(&bare, &fn_model), None);
        assert_eq!(projector_mismatch(&q27_proj, &bare), None);
        for p in [fn_proj, q27_proj, fn_model, bare] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn model_gguf_comes_from_the_engine_arguments() {
        let a = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            model_gguf(&a(&["--pack", "/p", "--native", "/m/s1.gguf"]), ""),
            Some("/m/s1.gguf".into())
        );
        assert_eq!(
            model_gguf(&a(&["--model", "/m/a.gguf", "--mtp", "5"]), "/other.gguf"),
            Some("/m/a.gguf".into())
        );
        assert_eq!(
            model_gguf(&a(&["--spec", "3"]), "/m/b.gguf"),
            Some("/m/b.gguf".into())
        );
        assert_eq!(model_gguf(&a(&["--spec", "3"]), "/m/dir"), None);
        assert_eq!(model_gguf(&a(&[]), ""), None);
    }
}

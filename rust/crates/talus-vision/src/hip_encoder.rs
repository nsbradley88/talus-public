//! Native HIP [`ImageEncoder`] backed by `talus_vit_{create,info,encode,destroy}` in `libtalus_kernels.so`.
//!
//! Resident weights, work buffer, and I/O slots (`d_rgb` + `d_out`) are allocated once at load and
//! reused across requests with zero per-request GPU allocations.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use talus_model::qwen4exp::vision::{EncodedImage, ImageEncoder, PixelImage, RawEvent, RawStream};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

/// Mirrors `talus_vit_info_t` in `include/talus_vit.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TalusVitInfo {
    pub n_embd_out: i32,
    pub max_tokens: i32,
    pub patch_size: i32,
    pub spatial_merge: i32,
    pub weight_bytes: u64,
    pub work_bytes: u64,
}

type FnVitCreate = unsafe extern "C" fn(
    mmproj_path: *const c_char,
    max_tokens: i32,
    stream: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut c_void;

type FnVitInfo = unsafe extern "C" fn(ctx: *const c_void, out_info: *mut TalusVitInfo) -> c_int;

type FnVitEncode = unsafe extern "C" fn(
    ctx: *mut c_void,
    rgb_dev: *const u8,
    gx: i32,
    gy: i32,
    out_dev: *mut f32,
    stream: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int;

type FnVitDestroy = unsafe extern "C" fn(ctx: *mut c_void);

#[derive(Clone, Copy)]
struct VitFns {
    create: FnVitCreate,
    info: FnVitInfo,
    encode: FnVitEncode,
    destroy: FnVitDestroy,
}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let _ = dlerror();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        let err = dlerror();
        let msg = if err.is_null() {
            "symbol not found".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(format!("libtalus_kernels.so missing {name}: {msg}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn candidate_kernel_libs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("TALUS_KERNELS_LIB") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("libtalus_kernels.so"));
            out.push(dir.join("../lib/libtalus_kernels.so"));
            out.push(dir.join("../../../build/libtalus_kernels.so"));
        }
    }
    out.push(PathBuf::from("libtalus_kernels.so"));
    out
}

impl VitFns {
    fn load(lib_handle: *mut c_void) -> Result<Self, String> {
        unsafe {
            // Try the supplied handle (or RTLD_DEFAULT if libtalus_kernels.so is already loaded globally).
            if let Ok(fns) = Self::from_handle(lib_handle) {
                return Ok(fns);
            }
            if !lib_handle.is_null() {
                if let Ok(fns) = Self::from_handle(std::ptr::null_mut()) {
                    return Ok(fns);
                }
            }
            let mut last_err = String::from("libtalus_kernels.so not found");
            for cand in candidate_kernel_libs() {
                let Ok(cpath) = CString::new(cand.to_string_lossy().as_bytes()) else {
                    continue;
                };
                let _ = dlerror();
                let h = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL);
                if h.is_null() {
                    let e = dlerror();
                    if !e.is_null() {
                        last_err = CStr::from_ptr(e).to_string_lossy().into_owned();
                    }
                    continue;
                }
                match Self::from_handle(h) {
                    Ok(fns) => return Ok(fns),
                    Err(e) => last_err = e,
                }
            }
            Err(last_err)
        }
    }

    unsafe fn from_handle(handle: *mut c_void) -> Result<Self, String> {
        Ok(Self {
            create: load_sym(handle, "talus_vit_create")?,
            info: load_sym(handle, "talus_vit_info")?,
            encode: load_sym(handle, "talus_vit_encode")?,
            destroy: load_sym(handle, "talus_vit_destroy")?,
        })
    }
}

fn c_err_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValidatedImage {
    pub gx: i32,
    pub gy: i32,
    pub rows: i64,
    pub nx: i64,
    pub ny: i64,
    pub rgb_len: usize,
}

/// Validates a batch of resized pixel images against encoder limits before touching the GPU.
pub(crate) fn validate_batch(
    imgs: &[PixelImage],
    max_img_tokens: i64,
    max_total_rows: i64,
    d_rgb_bytes: usize,
) -> Result<Vec<ValidatedImage>, String> {
    let mut plan = Vec::with_capacity(imgs.len());
    let mut total_rows = 0i64;
    for (idx, im) in imgs.iter().enumerate() {
        let n = idx + 1;
        if im.w == 0 || im.h == 0 || im.w % 32 != 0 || im.h % 32 != 0 {
            return Err(format!(
                "vision: image {n} size {}x{} must be a positive multiple of 32",
                im.w, im.h
            ));
        }
        let expected = (im.w as usize)
            .checked_mul(im.h as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| format!("vision: image {n} size overflow"))?;
        if im.rgb.len() != expected {
            return Err(format!(
                "vision: image {n} pixel bytes ({}) do not match {}x{}x3 ({expected})",
                im.rgb.len(),
                im.w,
                im.h
            ));
        }
        if expected > d_rgb_bytes {
            return Err(format!(
                "vision: image {n} requires {expected} RGB bytes; resident staging buffer is {d_rgb_bytes} bytes"
            ));
        }
        let gx = (im.w / 16) as i32;
        let gy = (im.h / 16) as i32;
        let nx = (gx / 2) as i64;
        let ny = (gy / 2) as i64;
        let rows = nx * ny;
        if rows > max_img_tokens {
            return Err(format!(
                "vision: image {n} needs {rows} tokens; encoder max_tokens is {max_img_tokens}"
            ));
        }
        total_rows += rows;
        if total_rows > max_total_rows {
            return Err(format!(
                "vision: request needs {total_rows} rows; encoder max_rows is {max_total_rows}"
            ));
        }
        plan.push(ValidatedImage {
            gx,
            gy,
            rows,
            nx,
            ny,
            rgb_len: expected,
        });
    }
    Ok(plan)
}

/// Resident native HIP Vision Encoder implementing `talus_model::qwen4exp::vision::ImageEncoder`.
pub struct HipVisionEncoder {
    fns: VitFns,
    ctx: *mut c_void,
    info: TalusVitInfo,
    max_rows: i64,
    d_rgb: *mut u8,
    d_rgb_bytes: usize,
    d_out: *mut f32,
    d_out_bytes: usize,
    host_rgb: Vec<u8>,
}

// SAFETY: The encoder handle and resident device buffers are only driven from the serve loop thread.
unsafe impl Send for HipVisionEncoder {}

impl HipVisionEncoder {
    /// Load `mmproj` onto the active HIP device using the process-global `libtalus_kernels.so`
    /// and the default stream, allocating resident weights, work buffer, and I/O slots.
    pub fn new(mmproj: &Path, max_img_tokens: i32, max_total_rows: i64) -> Result<Self, String> {
        // SAFETY: null `lib_handle` resolves globally/via search path; null `stream` is the default HIP stream.
        unsafe {
            Self::new_with_handle(
                mmproj,
                max_img_tokens,
                max_total_rows,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        }
    }

    /// Load `mmproj` onto the active HIP device and allocate resident work + I/O buffers.
    ///
    /// # Safety
    /// `lib_handle` must be null or a valid `dlopen` handle; `stream` must be null or a valid `hipStream_t`.
    pub unsafe fn new_with_handle(
        mmproj: &Path,
        max_img_tokens: i32,
        max_total_rows: i64,
        lib_handle: *mut c_void,
        stream: RawStream,
    ) -> Result<Self, String> {
        if max_img_tokens <= 0 {
            return Err(format!(
                "vision: max_img_tokens must be positive (got {max_img_tokens})"
            ));
        }
        let max_rows = max_total_rows.max(i64::from(max_img_tokens));
        let fns = VitFns::load(lib_handle)?;
        let c_mmproj = CString::new(mmproj.to_string_lossy().as_bytes())
            .map_err(|_| "vision: mmproj path contains NUL byte".to_string())?;
        let mut err_buf = [0u8; 512];
        let ctx = unsafe {
            (fns.create)(
                c_mmproj.as_ptr(),
                max_img_tokens,
                stream,
                err_buf.as_mut_ptr().cast(),
                err_buf.len(),
            )
        };
        if ctx.is_null() {
            let detail = c_err_string(&err_buf);
            return Err(if detail.is_empty() {
                format!("vision: talus_vit_create failed for {}", mmproj.display())
            } else {
                detail
            });
        }
        let mut info = TalusVitInfo::default();
        let rc = unsafe { (fns.info)(ctx, &mut info) };
        if rc != 0 || info.n_embd_out <= 0 || info.max_tokens <= 0 {
            unsafe { (fns.destroy)(ctx) };
            return Err("vision: talus_vit_info returned invalid dimensions".to_string());
        }

        // Resident staging buffer for one image's u8 RGB pixels: 4 * max_tokens * 16 * 16 * 3 bytes.
        let d_rgb_bytes = (info.max_tokens as usize)
            .checked_mul(4 * 16 * 16 * 3)
            .ok_or_else(|| {
                unsafe { (fns.destroy)(ctx) };
                "vision: RGB staging buffer size overflow".to_string()
            })?;
        // Resident output embedding buffer for all images in a request: max_rows * n_embd_out * 4 bytes.
        let d_out_bytes = (max_rows as usize)
            .checked_mul(info.n_embd_out as usize)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                unsafe { (fns.destroy)(ctx) };
                "vision: output buffer size overflow".to_string()
            })?;

        let mut d_rgb_raw: *mut c_void = std::ptr::null_mut();
        let mut d_out_raw: *mut c_void = std::ptr::null_mut();
        unsafe {
            if hip_sys::hipMalloc(&mut d_rgb_raw, d_rgb_bytes) != hip_sys::hipSuccess {
                (fns.destroy)(ctx);
                return Err(format!(
                    "vision: hipMalloc failed for {d_rgb_bytes}-byte RGB staging buffer"
                ));
            }
            if hip_sys::hipMalloc(&mut d_out_raw, d_out_bytes) != hip_sys::hipSuccess {
                hip_sys::hipFree(d_rgb_raw);
                (fns.destroy)(ctx);
                return Err(format!(
                    "vision: hipMalloc failed for {d_out_bytes}-byte output embedding buffer"
                ));
            }
        }

        let io_bytes = (d_rgb_bytes + d_out_bytes) as u64;
        eprintln!(
            "talus-vision: resident HIP encoder loaded (mmproj={}, n_embd={}, max_tokens={}, max_rows={}, weights={:.1} MiB, work={:.1} MiB, io={:.1} MiB, total={:.1} MiB)",
            mmproj.display(),
            info.n_embd_out,
            info.max_tokens,
            max_rows,
            info.weight_bytes as f64 / 1048576.0,
            info.work_bytes as f64 / 1048576.0,
            io_bytes as f64 / 1048576.0,
            (info.weight_bytes + info.work_bytes + io_bytes) as f64 / 1048576.0,
        );

        Ok(Self {
            fns,
            ctx,
            info,
            max_rows,
            d_rgb: d_rgb_raw.cast(),
            d_rgb_bytes,
            d_out: d_out_raw.cast(),
            d_out_bytes,
            host_rgb: Vec::new(),
        })
    }

    pub fn info(&self) -> TalusVitInfo {
        self.info
    }

    pub fn weight_bytes(&self) -> u64 {
        self.info.weight_bytes
    }

    pub fn work_bytes(&self) -> u64 {
        self.info.work_bytes
    }

    pub fn io_bytes(&self) -> u64 {
        (self.d_rgb_bytes + self.d_out_bytes) as u64
    }

    pub fn total_bytes(&self) -> u64 {
        self.weight_bytes() + self.work_bytes() + self.io_bytes()
    }
}

impl ImageEncoder for HipVisionEncoder {
    fn n_embd(&self) -> i64 {
        i64::from(self.info.n_embd_out)
    }

    fn max_rows(&self) -> i64 {
        self.max_rows
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn encode(
        &mut self,
        imgs: &[PixelImage],
        stream: RawStream,
        done: RawEvent,
    ) -> Result<Vec<EncodedImage>, String> {
        let plan = validate_batch(
            imgs,
            i64::from(self.info.max_tokens),
            self.max_rows,
            self.d_rgb_bytes,
        )?;
        let total_rgb: usize = plan.iter().map(|p| p.rgb_len).sum();
        self.host_rgb.clear();
        if self.host_rgb.capacity() < total_rgb {
            self.host_rgb.reserve(total_rgb - self.host_rgb.len());
        }
        for im in imgs {
            self.host_rgb.extend_from_slice(im.rgb);
        }

        let n_embd = i64::from(self.info.n_embd_out);
        let mut out = Vec::with_capacity(imgs.len());
        let mut row_off = 0i64;
        let mut byte_off = 0usize;
        let mut err_buf = [0u8; 512];

        for &ValidatedImage {
            gx,
            gy,
            rows,
            nx,
            ny,
            rgb_len,
        } in &plan
        {
            let src = &self.host_rgb[byte_off..byte_off + rgb_len];
            // SAFETY: self.host_rgb stays alive until the next encode()/drop; stream orders H2D -> ViT encode -> next H2D.
            unsafe {
                if hip_sys::hipMemcpyAsync(
                    self.d_rgb.cast(),
                    src.as_ptr().cast(),
                    rgb_len,
                    hip_sys::hipMemcpyHostToDevice,
                    stream as _,
                ) != hip_sys::hipSuccess
                {
                    return Err("vision: hipMemcpyAsync H2D failed".to_string());
                }
                let out_ptr = self.d_out.add((row_off * n_embd) as usize);
                err_buf[0] = 0;
                let rc = (self.fns.encode)(
                    self.ctx,
                    self.d_rgb,
                    gx,
                    gy,
                    out_ptr,
                    stream,
                    err_buf.as_mut_ptr().cast(),
                    err_buf.len(),
                );
                if rc != 0 {
                    let detail = c_err_string(&err_buf);
                    return Err(if detail.is_empty() {
                        format!("vision: talus_vit_encode failed (rc={rc})")
                    } else {
                        detail
                    });
                }
                out.push(EncodedImage {
                    rows: out_ptr as *const f32,
                    n: rows,
                    nx,
                    ny,
                });
            }
            row_off += rows;
            byte_off += rgb_len;
        }

        // SAFETY: done event is owned by the caller and valid for this request.
        if unsafe { hip_sys::hipEventRecord(done as _, stream as _) } != hip_sys::hipSuccess {
            return Err("vision: hipEventRecord failed".to_string());
        }
        Ok(out)
    }

    fn release(&mut self) {
        // Resident buffers (d_rgb, d_out, weights, work) remain allocated across requests (Gate M).
    }
}

impl Drop for HipVisionEncoder {
    fn drop(&mut self) {
        unsafe {
            let _ = hip_sys::hipDeviceSynchronize();
            if !self.d_rgb.is_null() {
                let _ = hip_sys::hipFree(self.d_rgb.cast());
            }
            if !self.d_out.is_null() {
                let _ = hip_sys::hipFree(self.d_out.cast());
            }
            if !self.ctx.is_null() {
                (self.fns.destroy)(self.ctx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_batch_accepts_multi_image_and_checks_bounds() {
        let a = vec![0u8; 64 * 64 * 3]; // 2x2 = 4 rows
        let b = vec![0u8; 96 * 64 * 3]; // 3x2 = 6 rows
        let imgs = [
            PixelImage {
                w: 64,
                h: 64,
                rgb: &a,
                key: 1,
            },
            PixelImage {
                w: 96,
                h: 64,
                rgb: &b,
                key: 2,
            },
        ];
        let plan = validate_batch(&imgs, 1024, 16, 12 << 20).unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(
            plan[0],
            ValidatedImage {
                gx: 4,
                gy: 4,
                rows: 4,
                nx: 2,
                ny: 2,
                rgb_len: 64 * 64 * 3
            }
        );
        assert_eq!(
            plan[1],
            ValidatedImage {
                gx: 6,
                gy: 4,
                rows: 6,
                nx: 3,
                ny: 2,
                rgb_len: 96 * 64 * 3
            }
        );

        // Exceeds total rows
        assert!(validate_batch(&imgs, 1024, 9, 12 << 20)
            .unwrap_err()
            .contains("max_rows"));
        // Exceeds per-image cap
        assert!(validate_batch(&imgs, 5, 16, 12 << 20)
            .unwrap_err()
            .contains("max_tokens"));
        // Non-multiple-of-32 rejected
        let bad = vec![0u8; 30 * 32 * 3];
        assert!(validate_batch(
            &[PixelImage {
                w: 30,
                h: 32,
                rgb: &bad,
                key: 3,
            }],
            1024,
            16,
            12 << 20,
        )
        .unwrap_err()
        .contains("multiple of 32"));
        // Wrong byte length rejected
        assert!(validate_batch(
            &[PixelImage {
                w: 32,
                h: 32,
                rgb: &bad,
                key: 4,
            }],
            1024,
            16,
            12 << 20,
        )
        .unwrap_err()
        .contains("pixel bytes"));
    }
}

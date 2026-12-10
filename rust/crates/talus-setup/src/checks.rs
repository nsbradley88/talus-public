//! Health checks: one verdict per check, a plain-language detail, and the fix (if any) as data.
//!
//! `talus doctor` prints them and applies fixes; `talus setup` shows the hardware ones as its first step; talus-tui
//! can show the same list as a health panel. Nothing here changes the system: `run` only reads (and, for the server,
//! sends one local GET /health).

use crate::boot;
use crate::config;
use crate::download;
use crate::manifest::{self, Prep};
use crate::paths::Paths;
use crate::plan::{self, Fit};
use crate::power;
use crate::probe::SysInfo;
use crate::state::SetupState;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    Pass,
    Info,
    Skip,
    Warn,
    Fail,
}

/// A fix, as data. `safe()` fixes are applied by `talus doctor --fix`; the others need the user (sudo, boot).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fix {
    /// Download a model file again (missing, partial or corrupt).
    Redownload {
        model: String,
        file: String,
    },
    /// Build Flash-Next's pack / MTP draft layer.
    Prepare {
        model: String,
    },
    /// Write the model's run config again from setup.json.
    RegenerateConfig {
        model: String,
    },
    /// Write the systemd user unit again.
    InstallService,
    StartService,
    RestartService,
    /// chmod 600.
    ChmodPrivate(PathBuf),
    /// Kernel parameters: the confirm-and-diff flow, never automatic.
    BootParams,
    /// The ACPI platform profile `performance`, now and at every boot (sudo; asked, default yes).
    PowerProfile,
    /// A command that needs sudo; shown and asked for.
    Sudo {
        argv: Vec<String>,
        after: String,
    },
    /// Rebuild Talus (`talus update --rebuild`).
    Rebuild,
}

impl Fix {
    pub fn safe(&self) -> bool {
        matches!(
            self,
            Fix::Redownload { .. }
                | Fix::Prepare { .. }
                | Fix::RegenerateConfig { .. }
                | Fix::InstallService
                | Fix::StartService
                | Fix::RestartService
                | Fix::ChmodPrivate(_)
        )
    }

    pub fn describe(&self) -> String {
        match self {
            Fix::Redownload { model, file } => format!("download {file} for {model}"),
            Fix::Prepare { model } => format!("prepare {model} (pack and draft layer)"),
            Fix::RegenerateConfig { model } => format!("write the run config of {model} again"),
            Fix::InstallService => "write the systemd user service again".into(),
            Fix::StartService => "start the talus service".into(),
            Fix::RestartService => "restart the talus service".into(),
            Fix::ChmodPrivate(p) => format!("make {} readable by you only", p.display()),
            Fix::BootParams => "set the kernel parameters".into(),
            Fix::PowerProfile => {
                "set the ACPI platform profile to performance (now and at every boot)".into()
            }
            Fix::Sudo { argv, .. } => format!("sudo {}", boot::shell_join(argv)),
            Fix::Rebuild => "rebuild Talus (talus update --rebuild)".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub id: String,
    pub title: String,
    pub verdict: Verdict,
    /// One line: what was found.
    pub detail: String,
    /// One line: what to do, in plain words (also when there is nothing to apply).
    pub advice: Option<String>,
    pub fixes: Vec<Fix>,
}

impl Check {
    fn new(id: &str, title: &str, verdict: Verdict, detail: impl Into<String>) -> Check {
        Check {
            id: id.to_string(),
            title: title.to_string(),
            verdict,
            detail: detail.into(),
            advice: None,
            fixes: vec![],
        }
    }
    fn advice(mut self, a: impl Into<String>) -> Check {
        self.advice = Some(a.into());
        self
    }
    fn fix(mut self, f: Fix) -> Check {
        self.fixes.push(f);
        self
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Opts {
    /// Hash every model file that has no verification stamp (slow: minutes per 100 GB).
    pub deep: bool,
    /// Ask GitHub whether a newer Talus exists.
    pub network: bool,
}

pub struct Ctx<'a> {
    pub sys: &'a SysInfo,
    pub paths: &'a Paths,
    pub state: Option<&'a SetupState>,
    /// The models whose needs count (installed ones, or the ones being chosen in setup).
    pub models: Vec<&'static manifest::ModelInstall>,
    pub opts: Opts,
}

impl<'a> Ctx<'a> {
    pub fn new(
        sys: &'a SysInfo,
        paths: &'a Paths,
        state: Option<&'a SetupState>,
        opts: Opts,
    ) -> Ctx<'a> {
        let models = state
            .map(|s| s.models.keys().filter_map(|k| manifest::get(k)).collect())
            .unwrap_or_default();
        Ctx {
            sys,
            paths,
            state,
            models,
            opts,
        }
    }
}

// ------------------------------------------------------------------------------------------------- hardware

pub fn check_os(sys: &SysInfo) -> Check {
    let name = if sys.os_pretty.is_empty() {
        "unknown Linux".to_string()
    } else {
        sys.os_pretty.clone()
    };
    if sys.arch != "x86_64" {
        return Check::new(
            "os",
            "Operating system",
            Verdict::Fail,
            format!("{name} on {}", sys.arch),
        )
        .advice("Talus needs x86-64 Linux (Strix Halo).");
    }
    let kmaj: u32 = sys
        .kernel
        .split('.')
        .next()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let known = crate::support::distro(sys);
    let detail = format!(
        "{name}, kernel {}",
        if sys.kernel.is_empty() {
            "?"
        } else {
            &sys.kernel
        }
    );
    if kmaj < 6 {
        return Check::new("os", "Operating system", Verdict::Fail, detail)
            .advice("This kernel is too old for the Radeon 8060S; use a current distribution (we test Ubuntu 26.04, kernel 7.0).");
    }
    match known {
        crate::support::Support::Tested => {
            if kmaj >= 7 {
                Check::new("os", "Operating system", Verdict::Pass, detail)
            } else {
                Check::new("os", "Operating system", Verdict::Warn, detail)
                    .advice("Kernels before 7.0 are untested with Talus; the release was measured on 7.0.")
            }
        }
        crate::support::Support::Handled => Check::new("os", "Operating system", Verdict::Pass, detail)
            .advice("The installer handles this distribution; Talus is measured on Ubuntu 26.04."),
        crate::support::Support::Unknown => Check::new("os", "Operating system", Verdict::Warn, detail)
            .advice("Not a distribution the installer knows: install a C/C++ compiler, git, curl and Python 3 with venv yourself."),
    }
}

pub fn check_gpu(sys: &SysInfo) -> Check {
    let cpu = if sys.cpu_model.is_empty() {
        "unknown CPU".to_string()
    } else {
        sys.cpu_model.clone()
    };
    if sys.has_gfx1151() {
        return Check::new(
            "gpu",
            "GPU",
            Verdict::Pass,
            format!("gfx1151 (Radeon 8060S) in {cpu}"),
        );
    }
    if sys.gpus.is_empty() {
        return Check::new(
            "gpu",
            "GPU",
            Verdict::Fail,
            format!("no AMD GPU compute device found ({cpu})"),
        )
        .advice(
            "Talus needs a Strix Halo GPU (gfx1151) with the amdgpu driver loaded (/dev/kfd).",
        );
    }
    Check::new("gpu", "GPU", Verdict::Fail, format!("found {} ({cpu})", sys.gpus.join(", ")))
        .advice("Only gfx1151 (Ryzen AI Max / Radeon 8060S) is supported; other GPUs have no tuning tables yet.")
}

/// `talus serve` skips its GPU check when this is "1" (named in the refusal).
pub const SERVE_SKIP_GPU_CHECK: &str = "TALUS_SERVE_SKIP_GPU_CHECK";

/// `talus serve` without a gfx1151 GPU: talus-server would read the weights for a minute or more and then fail on the first
/// GPU allocation, so serve refuses at once. The decision is doctor's own GPU check (`check_gpu`). None: go ahead.
pub fn serve_gpu_refusal(sys: &SysInfo, skip: bool) -> Option<String> {
    let c = check_gpu(sys);
    if skip || c.verdict == Verdict::Pass {
        return None;
    }
    Some(format!(
        "not starting the server: {}. talus-server needs a Strix Halo GPU (gfx1151) with the amdgpu driver; `talus doctor` \
         explains. {SERVE_SKIP_GPU_CHECK}=1 skips this check.",
        c.detail
    ))
}

pub fn check_groups(sys: &SysInfo) -> Check {
    let mut need: Vec<String> = Vec::new();
    for g in [sys.kfd_group.as_deref(), sys.render_group.as_deref()]
        .into_iter()
        .flatten()
    {
        if g != "root" && !sys.in_group(g) && !need.iter().any(|x| x == g) {
            need.push(g.to_string());
        }
    }
    if sys.groups.is_empty() {
        return Check::new(
            "groups",
            "GPU access",
            Verdict::Skip,
            "could not read your groups",
        );
    }
    if need.is_empty() {
        let mut via: Vec<&str> = [sys.kfd_group.as_deref(), sys.render_group.as_deref()]
            .into_iter()
            .flatten()
            .collect();
        via.dedup();
        let d = if via.is_empty() {
            "no GPU device nodes".to_string()
        } else {
            format!("you are in {}", via.join(", "))
        };
        return Check::new(
            "groups",
            "GPU access",
            if via.is_empty() {
                Verdict::Skip
            } else {
                Verdict::Pass
            },
            d,
        );
    }
    let user = std::env::var("USER").unwrap_or_else(|_| "$USER".into());
    Check::new(
        "groups",
        "GPU access",
        Verdict::Fail,
        format!(
            "you are not in the {} group(s) that own /dev/kfd and /dev/dri",
            need.join(", ")
        ),
    )
    .advice("Add yourself to the group(s), then log out and back in.")
    .fix(Fix::Sudo {
        argv: vec!["usermod".into(), "-aG".into(), need.join(","), user],
        after: "Log out and back in (or reboot) for the new group to apply.".into(),
    })
}

pub fn check_ram(sys: &SysInfo) -> Check {
    let t = sys.mem_total_gib();
    let d = format!("{t:.0} GiB total, {:.0} GiB free now", sys.mem_avail_gib());
    if t >= 120.0 {
        Check::new("ram", "Memory", Verdict::Pass, d)
    } else if t >= 60.0 {
        Check::new("ram", "Memory", Verdict::Warn, d)
            .advice("Talus is built for 128 GB machines; with less, only Qwen3.8-27B can fit.")
    } else {
        Check::new("ram", "Memory", Verdict::Fail, d)
            .advice("Every Talus model needs a 128 GB Strix Halo.")
    }
}

/// The kernel-parameter checks. `need_pool`: a model that needs the raised pool is installed or chosen.
/// Without a gfx1151 GPU they do not apply (the GPU check already fails): reported as skipped, with no fix to apply.
pub fn check_boot(sys: &SysInfo, need_pool: bool) -> Vec<Check> {
    if !sys.has_gfx1151() {
        return [
            ("gpu_pool", "GPU memory pool"),
            ("kho", "Kexec-handover reserve"),
            ("lockup", "GPU timeout"),
        ]
        .iter()
        .map(|(id, t)| Check::new(id, t, Verdict::Skip, "not checked: no gfx1151 GPU"))
        .collect();
    }
    let st = boot::status(sys);
    let get = |k: &str| {
        st.iter()
            .find(|s| s.param.key == k)
            .cloned()
            .expect("documented")
    };
    let pool = get("ttm.pages_limit");
    let kho = get("kho");
    let lock = get("amdgpu.lockup_timeout");
    let mut out = Vec::new();
    let pool_c = if pool.ok {
        Check::new(
            "gpu_pool",
            "GPU memory pool",
            Verdict::Pass,
            format!("{} (120 GiB needed by GLM and MiMo)", pool.current),
        )
    } else if need_pool {
        Check::new("gpu_pool", "GPU memory pool", Verdict::Fail, format!("{}; GLM-5.3-Flash and MiMo-V2.6-Flash need 120 GiB", pool.current))
            .advice("Raise it with the ttm kernel parameters (talus doctor --fix shows the exact change, asks, and never reboots for you).")
            .fix(Fix::BootParams)
    } else {
        Check::new(
            "gpu_pool",
            "GPU memory pool",
            Verdict::Info,
            format!(
                "{}: fine for your models (GLM and MiMo would need 120 GiB)",
                pool.current
            ),
        )
    };
    out.push(pool_c);
    let kho_c = if kho.ok {
        Check::new("kho", "Kexec-handover reserve", Verdict::Pass, kho.current)
    } else if need_pool {
        Check::new(
            "kho",
            "Kexec-handover reserve",
            Verdict::Warn,
            format!("{}: about 9 GiB held back", kho.current),
        )
        .advice("Add kho=off to the kernel parameters (part of the same change as the GPU pool).")
        .fix(Fix::BootParams)
    } else {
        Check::new(
            "kho",
            "Kexec-handover reserve",
            Verdict::Info,
            format!("{}: about 9 GiB held back; kho=off frees it", kho.current),
        )
    };
    out.push(kho_c);
    out.push(if lock.ok {
        Check::new("lockup", "GPU timeout", Verdict::Pass, lock.current)
    } else {
        Check::new("lockup", "GPU timeout", Verdict::Warn, lock.current)
            .advice("Very long prompts can hit the driver's timeout; amdgpu.lockup_timeout=10000,60000,10000,10000 gives them 60 s.")
            .fix(Fix::BootParams)
    });
    out
}

/// The ACPI platform profile (talus#54): Talus is measured in `performance`.
pub fn check_power_profile(sys: &SysInfo) -> Check {
    use crate::power::Status;
    let t = "Platform profile";
    match power::status(sys) {
        Status::NotHalo => Check::new(
            "power_profile",
            t,
            Verdict::Skip,
            format!("{} (checked on Strix Halo only)", power::describe(sys)),
        ),
        Status::Absent => Check::new(
            "power_profile",
            t,
            Verdict::Info,
            "no ACPI platform profile: the power mode is a firmware (BIOS) setting here; pick its highest sustained mode",
        ),
        Status::Performance => {
            Check::new("power_profile", t, Verdict::Pass, power::describe(sys))
        }
        Status::NoPerformance { current, .. } => Check::new(
            "power_profile",
            t,
            Verdict::Info,
            format!(
                "{}: the firmware offers no \"performance\" profile",
                power::describe(sys)
            ),
        )
        .advice(format!("Talus is measured in performance; {current} may be slower.")),
        Status::Other { current } => Check::new(
            "power_profile",
            t,
            Verdict::Warn,
            format!(
                "{}: Talus is measured in performance (GLM-5.3-Flash 11.2 tok/s with balanced instead of about 24)",
                power::describe(sys)
            ),
        )
        .advice(format!(
            "Set it to performance (talus doctor --fix asks, and keeps it across reboots); now {current}."
        ))
        .fix(Fix::PowerProfile),
    }
}

pub fn hardware(sys: &SysInfo, need_pool: bool) -> Vec<Check> {
    let mut v = vec![
        check_os(sys),
        check_gpu(sys),
        check_groups(sys),
        check_ram(sys),
    ];
    v.extend(check_boot(sys, need_pool));
    v.push(check_power_profile(sys));
    v
}

// ------------------------------------------------------------------------------------------------- install

/// The ROCm version of an SDK root: TheRock wheels keep it in the `rocm_sdk_devel-<v>.dist-info` next to
/// `_rocm_sdk_devel`; tarballs and system installs in `.info/version`.
pub fn rocm_version(root: &Path) -> Option<String> {
    if let Some(parent) = root.parent() {
        if let Ok(rd) = std::fs::read_dir(parent) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if let Some(v) = n
                    .strip_prefix("rocm_sdk_devel-")
                    .and_then(|r| r.strip_suffix(".dist-info"))
                {
                    return Some(v.to_string());
                }
            }
        }
    }
    std::fs::read_to_string(root.join(".info/version"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// The HIP version of an SDK root (`share/hip/version`: `HIP_VERSION_MAJOR/MINOR/PATCH`), as `major.minor.patch`.
pub fn hip_version(root: &Path) -> Option<String> {
    let text = std::fs::read_to_string(root.join("share/hip/version")).ok()?;
    let field = |k: &str| {
        text.lines()
            .find_map(|l| l.trim().strip_prefix(k)?.strip_prefix('='))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    Some(format!(
        "{}.{}.{}",
        field("HIP_VERSION_MAJOR")?,
        field("HIP_VERSION_MINOR")?,
        field("HIP_VERSION_PATCH")?
    ))
}

/// The ROCm verdict for an SDK reporting `v` (and HIP `hip`) against the pin `pin` (HIP `pin_hip`).
/// An SDK copy given through ROCM_SDK has `.info/version` = the base release ("10.2.0") without the nightly date
/// ("a20261014"), so a bare base version is the release's only when its HIP version matches the pin's; a different
/// HIP version, another base or another nightly is still a warning.
pub fn rocm_verdict(
    v: &str,
    hip: Option<&str>,
    pin: &str,
    pin_hip: Option<&str>,
) -> (Verdict, String) {
    if v == pin {
        return (Verdict::Pass, format!("{v} (the release's)"));
    }
    let pin_base = pin
        .split_once('a')
        .map(|(b, _)| b)
        .filter(|b| !b.is_empty());
    if pin_base == Some(v) {
        return match (hip, pin_hip) {
            (Some(h), Some(ph)) if h == ph => (
                Verdict::Pass,
                format!("{v}, HIP {h}: the release's {pin} (this SDK's version file omits the nightly date)"),
            ),
            (Some(h), Some(ph)) => (
                Verdict::Warn,
                format!("{v}, HIP {h}: another nightly than the release's {pin} (HIP {ph})"),
            ),
            _ => (
                Verdict::Warn,
                format!("{v}; cannot confirm it is the release's nightly {pin} (no HIP version to compare)"),
            ),
        };
    }
    (
        Verdict::Warn,
        format!("{v}; the release was built and measured with {pin}"),
    )
}

pub fn check_rocm(st: Option<&SetupState>, paths: &Paths) -> Check {
    // the prebuilt programs find ROCm through install.sh's link: a dangling link breaks them
    let link = paths.rocm_link();
    if link.symlink_metadata().is_ok() && !link.join("lib/libamdhip64.so").exists() {
        return Check::new(
            "rocm",
            "ROCm SDK",
            Verdict::Fail,
            format!("{} points at a missing SDK", paths.tilde(&link)),
        )
        .advice("Run the installer again (it re-creates the link), or: ln -sfn <your ROCm root> ~/.local/share/talus/rocm-sdk")
        .fix(Fix::Rebuild);
    }
    let recorded = st.and_then(|s| s.rocm_sdk.clone());
    let Some(root) = recorded.or_else(|| std::fs::canonicalize(&link).ok()) else {
        return Check::new("rocm", "ROCm SDK", Verdict::Fail, "no ROCm SDK recorded")
            .advice("Run the installer (install.sh) again; it installs the ROCm SDK in your home directory.");
    };
    let hip = root.join("lib/libamdhip64.so");
    if !hip.exists() {
        return Check::new(
            "rocm",
            "ROCm SDK",
            Verdict::Fail,
            format!("{} has no lib/libamdhip64.so", root.display()),
        )
        .advice("The SDK is missing or incomplete: run the installer again.");
    }
    match rocm_version(&root) {
        Some(v) => {
            let hip = hip_version(&root);
            match rocm_verdict(&v, hip.as_deref(), manifest::rocm_version(), manifest::rocm_hip_version()) {
                (Verdict::Pass, d) => Check::new("rocm", "ROCm SDK", Verdict::Pass, d),
                (verdict, d) => Check::new("rocm", "ROCm SDK", verdict, d)
                    .advice("Other ROCm versions should work but are untested; report problems with `talus doctor --report`."),
            }
        }
        None => Check::new(
            "rocm",
            "ROCm SDK",
            Verdict::Warn,
            format!("version unknown at {}", root.display()),
        ),
    }
}

/// A distribution's ROCm next to the SDK (talus-public#2): Fedora's rocm-hip-devel puts older HIP headers in
/// /usr/include/hip, which clang searched before the SDK's in source builds up to v0.1.3 (build.sh now passes
/// `-isystem <SDK>/include`). Present on its own that is information; a path variable that holds ROCm files from
/// outside the SDK still comes first (CPATH & co. in a build, LD_LIBRARY_PATH before the programs' RUNPATH) and warns.
/// `fs_root` is `/` (tests: a temporary tree); `env` the variables' values.
pub fn check_system_rocm(
    fs_root: &Path,
    env: &[(&str, Option<String>)],
    sdk: Option<&Path>,
) -> Check {
    const ID: &str = "system_rocm";
    const TITLE: &str = "System ROCm";
    let has_rocm = |d: &Path| {
        d.join("hip/hip_runtime.h").is_file()
            || std::fs::read_dir(d).is_ok_and(|rd| {
                rd.flatten().any(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("libamdhip64.so")
                })
            })
    };
    let sdk_real = sdk.and_then(|p| std::fs::canonicalize(p).ok());
    let mut shadow = vec![];
    for (var, val) in env {
        for d in val
            .as_deref()
            .unwrap_or("")
            .split(':')
            .filter(|d| !d.is_empty())
        {
            let dp = Path::new(d);
            if !has_rocm(dp) {
                continue;
            }
            let real = std::fs::canonicalize(dp).unwrap_or_else(|_| dp.to_path_buf());
            if sdk_real.as_ref().is_some_and(|s| real.starts_with(s)) {
                continue;
            }
            shadow.push(format!("{var} has {d}"));
        }
    }
    if !shadow.is_empty() {
        let vars: Vec<&str> = env
            .iter()
            .map(|(v, _)| *v)
            .filter(|v| shadow.iter().any(|s| s.starts_with(&format!("{v} "))))
            .collect();
        return Check::new(
            ID,
            TITLE,
            Verdict::Warn,
            format!("{} (ROCm files outside the SDK come first)", shadow.join("; ")),
        )
        .advice(format!(
            "Unset {} for Talus (its programs and builds use the SDK in ~/.local/share/talus/rocm-sdk).",
            vars.join(", ")
        ));
    }
    let mut found = vec![];
    for d in ["usr/include/hip", "usr/local/include/hip"] {
        if fs_root.join(d).join("hip_runtime.h").is_file() {
            found.push(format!("/{d}"));
        }
    }
    for d in [
        "usr/lib64",
        "usr/lib/x86_64-linux-gnu",
        "usr/lib",
        "usr/local/lib",
        "opt/rocm/lib",
    ] {
        let dp = fs_root.join(d);
        let real = std::fs::canonicalize(&dp).ok();
        if has_rocm(&dp)
            && !(real.is_some()
                && real.as_ref() == sdk_real.as_ref().map(|s| s.join("lib")).as_ref())
        {
            found.push(format!("/{d}/libamdhip64.so"));
        }
    }
    if found.is_empty() {
        return Check::new(ID, TITLE, Verdict::Pass, "none outside the SDK");
    }
    Check::new(
        ID,
        TITLE,
        Verdict::Info,
        format!("{} (distribution packages); Talus uses its SDK ahead of them", found.join(", ")),
    )
    .advice("A source build of Talus v0.1.3 or older can fail on these headers (talus-public#2): use a newer release, or the prebuilt one.")
}

pub fn check_binaries(paths: &Paths) -> Check {
    let bin = paths.bin();
    let need = [
        "libtalus_kernels.so",
        "talus-cli",
        "talus-server",
        "talus-tui",
    ];
    let missing: Vec<&str> = need
        .iter()
        .copied()
        .filter(|n| !bin.join(n).exists())
        .collect();
    if missing.is_empty() {
        Check::new(
            "binaries",
            "Talus programs",
            Verdict::Pass,
            format!("kernel library and programs in {}", paths.tilde(&bin)),
        )
    } else {
        Check::new(
            "binaries",
            "Talus programs",
            Verdict::Fail,
            format!("missing in {}: {}", paths.tilde(&bin), missing.join(", ")),
        )
        .advice("Build them again.")
        .fix(Fix::Rebuild)
    }
}

/// Talus 2.0: the second-geometry programs (`bin/<dir>/`, [`manifest::GEOMETRY_DIRS`]) of the models that need them.
/// None when no such model is installed, so other installs see no new check.
pub fn check_geometry_binaries(
    paths: &Paths,
    models: &[&'static manifest::ModelInstall],
) -> Option<Check> {
    let dirs: Vec<(&str, &str)> = models
        .iter()
        .filter_map(|m| manifest::geometry_dir(m.id).map(|d| (m.id, d)))
        .collect();
    if dirs.is_empty() {
        return None;
    }
    let bin = paths.bin();
    let mut missing = Vec::new();
    for (_, d) in &dirs {
        for f in ["talus-cli", "libtalus_kernels.so", "hip"] {
            if !bin.join(d).join(f).exists() {
                missing.push(format!("{d}/{f}"));
            }
        }
    }
    let ids: Vec<&str> = dirs.iter().map(|(m, _)| *m).collect();
    Some(if missing.is_empty() {
        Check::new(
            "binaries-geometry",
            "Model-specific engine builds",
            Verdict::Pass,
            format!("{} in {}", ids.join(", "), paths.tilde(&bin)),
        )
    } else {
        Check::new(
            "binaries-geometry",
            "Model-specific engine builds",
            Verdict::Fail,
            format!("{} needs, missing in {}: {}", ids.join(", "), paths.tilde(&bin), missing.join(", ")),
        )
        .advice("Install the prebuilt release again, or build from source without TALUS_QWEN4_GEOMETRY=0.")
        .fix(Fix::Rebuild)
    })
}

/// hipBLASLt's version number as `hipblasLtGetVersion` reports it (major * 100000 + minor * 100 + patch, e.g. 1.5.0
/// -> 100500), read from the SDK's `include/hipblaslt/hipblaslt-version.h`, else from `lib/libhipblaslt.so.X.Y.Z`.
pub fn hipblaslt_version(root: &Path) -> Option<u32> {
    let num = |major: u32, minor: u32, patch: u32| major * 100_000 + minor * 100 + patch;
    if let Ok(h) = std::fs::read_to_string(root.join("include/hipblaslt/hipblaslt-version.h")) {
        let get = |k: &str| -> Option<u32> {
            h.lines().find_map(|l| {
                let mut w = l.split_whitespace();
                (w.next() == Some("#define") && w.next() == Some(k))
                    .then(|| w.next()?.parse().ok())
                    .flatten()
            })
        };
        if let (Some(a), Some(b), Some(c)) = (
            get("HIPBLASLT_VERSION_MAJOR"),
            get("HIPBLASLT_VERSION_MINOR"),
            get("HIPBLASLT_VERSION_PATCH"),
        ) {
            return Some(num(a, b, c));
        }
    }
    let rd = std::fs::read_dir(root.join("lib")).ok()?;
    rd.flatten().find_map(|e| {
        let n = e.file_name().to_string_lossy().into_owned();
        let v: Vec<u32> = n
            .strip_prefix("libhipblaslt.so.")?
            .split('.')
            .map(|x| x.parse().ok())
            .collect::<Option<_>>()?;
        (v.len() == 3).then(|| num(v[0], v[1], v[2]))
    })
}

/// Architectures with calibrated tables in tools/hip (mirrors `arch_has_upstream_tables` in
/// src/prefill/hipblaslt_tuning.hpp).
pub const TUNED_ARCHES: [&str; 5] = ["gfx1100", "gfx1150", "gfx1151", "gfx1200", "gfx1201"];

/// Where libtalus_kernels.so looks for its table when STRATA_HIPBLASLT_TUNING is unset, in order (mirrors
/// `default_tuning_dirs` in src/prefill/hipblaslt_tuning.hpp): `<libdir>/hip`, `<libdir>/../share/talus/hip`,
/// `<libdir>/../tools/hip`.
pub fn tuning_dirs(libdir: &Path) -> Vec<PathBuf> {
    vec![
        libdir.join("hip"),
        libdir.join("../share/talus/hip"),
        libdir.join("../tools/hip"),
    ]
}

/// The `STRATA_HIPBLASLT_TUNING_V1 <arch> <version>` header of a table file.
fn table_header(p: &Path) -> Option<(String, u32)> {
    let t = std::fs::read_to_string(p).ok()?;
    let l = t
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))?;
    let mut w = l.split_whitespace();
    (w.next()? == "STRATA_HIPBLASLT_TUNING_V1").then_some(())?;
    let arch = w.next()?.to_string();
    let v = w.next()?.parse().ok()?;
    Some((arch, v))
}

/// The table the kernel library would load for (`arch`, `version`) from `libdir` (the auto-discovery rule), and the
/// hipBLASLt versions it has tables for (any directory).
pub fn find_tuning_table(
    libdir: &Path,
    arch: &str,
    version: Option<u32>,
) -> (Option<PathBuf>, Vec<u32>) {
    let mut have: Vec<u32> = Vec::new();
    let mut found = None;
    for d in tuning_dirs(libdir) {
        if let (Some(v), None) = (version, &found) {
            let f = d.join(format!("{arch}-hipblaslt-{v}.txt"));
            if table_header(&f) == Some((arch.to_string(), v)) {
                found = Some(f);
            }
        }
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if let Some(v) = n
                    .strip_prefix(&format!("{arch}-hipblaslt-"))
                    .and_then(|r| r.strip_suffix(".txt"))
                    .and_then(|r| r.parse().ok())
                {
                    if !have.contains(&v) {
                        have.push(v);
                    }
                }
            }
        }
    }
    have.sort_unstable();
    (found, have)
}

/// The hipBLASLt prefill tuning table libtalus_kernels.so would use on this GPU and ROCm (talus#50): without one the
/// prompt runs untuned (hipBLASEx: slower prefill, different numerics).
pub fn check_tuning(sys: &SysInfo, st: Option<&SetupState>, paths: &Paths) -> Check {
    const T: &str = "Prefill tuning table";
    let arch = if sys.has_gfx1151() {
        "gfx1151".to_string()
    } else if let Some(g) = sys.gpus.first() {
        g.clone()
    } else {
        return Check::new("tuning", T, Verdict::Skip, "no GPU found");
    };
    let root = st
        .and_then(|s| s.rocm_sdk.clone())
        .or_else(|| std::fs::canonicalize(paths.rocm_link()).ok());
    let version = root.as_deref().and_then(hipblaslt_version);
    let libdir = paths.bin();
    let (found, have) = find_tuning_table(&libdir, &arch, version);
    let list = |h: &[u32]| {
        h.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let advice = "Reinstall the programs (`talus update --rebuild`; they bring the tables to bin/hip), or set \
                  STRATA_HIPBLASLT_TUNING in the run config to a table file or its directory.";
    match (version, found) {
        (Some(v), Some(f)) => Check::new(
            "tuning",
            T,
            Verdict::Pass,
            format!("{arch} / hipBLASLt {v}: {}", paths.tilde(&normal(&f))),
        ),
        (Some(v), None) if TUNED_ARCHES.contains(&arch.as_str()) => Check::new(
            "tuning",
            T,
            Verdict::Warn,
            if have.is_empty() {
                format!("no table for {arch} next to the kernel library ({}): the prompt runs untuned", paths.tilde(&libdir.join("hip")))
            } else {
                format!("no table for {arch} / hipBLASLt {v} (have {}): the prompt runs untuned", list(&have))
            },
        )
        .advice(advice)
        .fix(Fix::Rebuild),
        (Some(v), None) => Check::new(
            "tuning",
            T,
            Verdict::Info,
            format!("no table for {arch} / hipBLASLt {v}: untuned prefill (tools/hip/tune_hipblaslt makes one)"),
        ),
        (None, _) if !have.is_empty() => Check::new(
            "tuning",
            T,
            Verdict::Info,
            format!(
                "hipBLASLt version unknown; tables for {arch}: {} in {}",
                list(&have),
                paths.tilde(&libdir.join("hip"))
            ),
        ),
        (None, _) if TUNED_ARCHES.contains(&arch.as_str()) => Check::new(
            "tuning",
            T,
            Verdict::Warn,
            format!("no table for {arch} next to the kernel library: the prompt runs untuned"),
        )
        .advice(advice)
        .fix(Fix::Rebuild),
        (None, _) => Check::new("tuning", T, Verdict::Info, format!("no tables for {arch}")),
    }
}

/// `a/b/../c` -> `a/c` (display only; no file system access).
fn normal(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::ParentDir if out.file_name().is_some() => {
                out.pop();
            }
            c => out.push(c.as_os_str()),
        }
    }
    out
}

/// Files of one installed model.
pub fn check_model_files(m: &manifest::ModelInstall, st: &SetupState, deep: bool) -> Check {
    let name = m.spec().name;
    let id = format!("files:{}", m.id);
    let choices = st.models.get(m.id).copied().unwrap_or_default();
    let dir = st.model_dir(m.id);
    let mut bad: Vec<String> = Vec::new();
    let mut unverified = 0;
    let mut fixes = Vec::new();
    let mut total = 0u64;
    for f in m.selected_files(&choices) {
        total += f.size;
        // where setup keeps it: prep moves the verified Qwen4 DFlash2 files into <model>/dflash2/
        let p = crate::prepare::installed_path(&dir, f);
        let size = std::fs::metadata(&p).map(|m| m.len()).ok();
        let problem = match size {
            None => Some(if dir.join(plan::part_name(f)).exists() {
                "partly downloaded"
            } else {
                "missing"
            }),
            Some(s) if s != f.size => Some("wrong size"),
            Some(_) if download::stamped_ok(&dir, f) => None,
            // small files are cheap to hash, so they are always checked when their stamp is stale
            Some(_) if deep || f.size < 4 << 30 => match download::sha256_file(&p, None) {
                Ok(h) if h == f.sha256 => {
                    let _ = download::write_stamp(&dir, f.local_name(), &h);
                    None
                }
                Ok(_) => Some("checksum mismatch"),
                Err(_) => Some("unreadable"),
            },
            Some(_) => {
                unverified += 1;
                None
            }
        };
        if let Some(why) = problem {
            bad.push(format!("{} {why}", f.local_name()));
            fixes.push(Fix::Redownload {
                model: m.id.to_string(),
                file: f.local_name().to_string(),
            });
        }
    }
    let title = format!("{name} files");
    if !bad.is_empty() {
        let mut c = Check::new(&id, &title, Verdict::Fail, bad.join("; "))
            .advice("Download them (a stopped download resumes; a corrupt file is replaced).");
        c.fixes = fixes;
        return c;
    }
    if unverified > 0 {
        return Check::new(
            &id,
            &title,
            Verdict::Warn,
            format!(
                "{} present, {unverified} not checksum-verified yet",
                plan::gb(total)
            ),
        )
        .advice("`talus doctor --deep` hashes them (a few minutes per 100 GB).");
    }
    Check::new(
        &id,
        &title,
        Verdict::Pass,
        format!("{} present and verified", plan::gb(total)),
    )
}

pub fn check_prep(m: &manifest::ModelInstall, st: &SetupState) -> Option<Check> {
    if m.prep == Prep::None {
        return None;
    }
    let dir = st.model_dir(m.id);
    let c = st.models.get(m.id).copied().unwrap_or_default();
    let pack = config::flash_next_pack(&dir);
    let mut missing = Vec::new();
    if !pack.join("native_experts.txt").exists() || !pack.join("tokenizer/vocab.json").exists() {
        missing.push("pack");
    }
    if c.drafters && !config::flash_next_mtp(&dir).join("rt/experts.bin").exists() {
        missing.push("MTP draft layer");
    }
    if m.prep == Prep::Qwen4Pack
        && c.drafters
        && !crate::prepare::qwen4_head_state(&config::flash_next_mtp(&dir).join("rt")).native
    {
        missing.push("native drafter experts (experts.native.*)");
    }
    if m.prep == Prep::Qwen4Pack
        && pack.join("tokenizer/token_type.json").exists()
        && !crate::prepare::qwen4_markers_ok(&pack)
    {
        missing
            .push("pack tokenizer with the reasoning / tool-call markers (built before the fix)");
    }
    let stale_markers = m.prep == Prep::Qwen4Pack
        && pack.join("tokenizer/token_type.json").exists()
        && !crate::prepare::qwen4_markers_ok(&pack);
    let title = format!("{} preparation", m.spec().name);
    Some(if missing.is_empty() {
        {
            let q4_untrained = m.prep == Prep::Qwen4Pack
                && c.drafters
                && !crate::prepare::qwen4_head_state(&config::flash_next_mtp(&dir).join("rt"))
                    .trained;
            if q4_untrained {
                let why = if m.files.iter().any(|f| {
                    f.role == manifest::Role::Drafter && f.revision() == manifest::UNPUBLISHED
                }) {
                    "not published yet"
                } else {
                    "not downloaded or not verified"
                };
                Check::new(
                    &format!("prep:{}", m.id),
                    &title,
                    Verdict::Info,
                    format!("pack and draft layer ready; trained drafter not installed ({why}): untrained head, exact output, slower chat and code"),
                )
            } else {
                Check::new(
                    &format!("prep:{}", m.id),
                    &title,
                    Verdict::Pass,
                    "pack and draft layer ready",
                )
            }
        }
    } else {
        Check::new(
            &format!("prep:{}", m.id),
            &title,
            Verdict::Fail,
            format!("not built: {}", missing.join(", ")),
        )
        .advice(if stale_markers {
            crate::prepare::QWEN4_REEXPORT_HINT
        } else {
            "Run `talus doctor --fix` to prepare it."
        })
        .fix(Fix::Prepare {
            model: m.id.to_string(),
        })
    })
}

/// The Qwen4 defaults the engine reported at its last start (`log`). Matches only the stable phrases of the banners
/// (apply_qwen4_prefill_defaults, prefill.cpp), never the switch count or list (RC 79ee1e092 prints "10 switches" and
/// repeats the numerics names in the C3 line; the next lib prints 8): "Qwen4 prompt path C3 on by default",
/// "Qwen4 prompt path: the reference path", "Qwen4 numerics on by default", and after the first prompt
/// "PLE prompt block:". None when the log has no prompt-path banner.
pub fn qwen4_banners(log: &str) -> Option<String> {
    let path = log
        .lines()
        .rev()
        .find(|l| l.contains("Qwen4 prompt path"))?;
    let mut out = if path.contains("Qwen4 prompt path C3 on by default") {
        "C3, the engine's default (engine banner)".to_string()
    } else if path.contains("Qwen4 prompt path: the reference path") {
        "reference (engine banner)".to_string()
    } else {
        format!("engine banner: {}", path.trim())
    };
    if log
        .lines()
        .any(|l| l.contains("Qwen4 numerics on by default"))
    {
        out += "; Qwen4 numerics on by default";
    }
    if let Some(l) = log.lines().rev().find(|l| l.contains("PLE prompt block:")) {
        let mode = if l.contains("STRATA_PLE_BATCH_EXACT=1") {
            "batched, gated arithmetic"
        } else if l.contains("not the gated numerics") {
            "batched, NOT the gated numerics"
        } else if l.contains("token by token") {
            "token by token"
        } else {
            "unrecognised"
        };
        out += &format!("; PLE prompt block: {mode}");
    }
    Some(out)
}

/// Qwen4-35B-A3B: which prompt path its run config selects (C3, the shipped default, or the reference path). Info
/// only; None for other models or without a readable run config.
pub fn check_qwen4_prefill(m: &manifest::ModelInstall, paths: &Paths) -> Option<Check> {
    if m.id != "qwen4-35b-a3b" {
        return None;
    }
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(paths.run_config(m.id)).ok()?).ok()?;
    let env = v.get("env")?.as_object()?;
    let on = |k: &str| env.get(k).and_then(|x| x.as_str()) == Some("1");
    // C3 and the PLE / HC numerics are the engine's in-code Qwen4 defaults; explicit switches only override them
    let explicit: Vec<&str> = [
        "STRATA_PF_FUSED",
        "STRATA_PF_FUSED_KQ",
        "STRATA_PF_GEMM",
        "STRATA_PF_HCDOWN",
        "STRATA_HC_UPMIX",
        "STRATA_Q4P_TILE_ATTN",
        "STRATA_SELECT_WMMA",
        "STRATA_PREFILL_STREAM_MIN",
        "STRATA_PLE_BATCH_EXACT",
        "STRATA_HC_Q8",
    ]
    .into_iter()
    .filter(|k| env.contains_key(*k))
    .collect();
    // The engine's own start-up banners (apply_qwen4_prefill_defaults, qwen4_35b build on gfx1151), from the last start's
    // log when there is one; otherwise what the run config asks for.
    let banner = v
        .get("log")
        .and_then(|l| l.as_str())
        .and_then(|l| std::fs::read_to_string(l).ok())
        .and_then(|t| qwen4_banners(&t));
    let mut what = match banner {
        Some(b) => b,
        None if on("STRATA_Q4_PREFILL_REFERENCE") => {
            "reference (STRATA_Q4_PREFILL_REFERENCE=1; no engine log yet)".to_string()
        }
        None => "C3, the engine's default (no engine log yet)".to_string(),
    };
    if !explicit.is_empty() {
        what += &format!("; overridden in the run config: {}", explicit.join(", "));
    }
    let ungated: Vec<String> = ["STRATA_PLE_BATCH_EXACT", "STRATA_HC_Q8"]
        .iter()
        .filter(|k| env.get(**k).and_then(|x| x.as_str()) == Some("0"))
        .map(|k| format!("{}=0", k.trim_start_matches("STRATA_")))
        .collect();
    let verdict = if ungated.is_empty() {
        Verdict::Info
    } else {
        Verdict::Warn
    };
    if !ungated.is_empty() {
        what = format!("ungated numerics: {}; {what}", ungated.join(" "));
    }
    let c = Check::new(
        &format!("prefill:{}", m.id),
        "Qwen4-35B-A3B prompt path",
        verdict,
        what,
    );
    Some(if ungated.is_empty() {
        c
    } else {
        c.advice("The quality gates ran with these numerics on; remove the =0 from the run config (talus setup writes none).")
    })
}

/// The run config: present, the one this setup would write, and everything it names on disk. Missing model files
/// are the files check's business: here they only mean "waiting for the downloads".
pub fn check_config(m: &manifest::ModelInstall, paths: &Paths, st: &SetupState) -> Check {
    let p = paths.run_config(m.id);
    let title = format!("{} run config", m.spec().name);
    let id = format!("config:{}", m.id);
    let regen = Fix::RegenerateConfig {
        model: m.id.to_string(),
    };
    let text = match std::fs::read_to_string(&p) {
        Err(_) => {
            return Check::new(
                &id,
                &title,
                Verdict::Fail,
                format!("{} is missing", paths.tilde(&p)),
            )
            .fix(regen)
        }
        Ok(t) => t,
    };
    let bad = config::validate(&text, m.id);
    let expected = config::expected_text(paths, st, m.id);
    if expected.as_deref() != Some(text.as_str()) {
        let why = if bad.iter().any(|b| b.starts_with("not valid JSON")) {
            "not valid JSON".to_string()
        } else {
            "differs from your setup (edited by hand, or written by an older version)".to_string()
        };
        return Check::new(
            &id,
            &title,
            Verdict::Fail,
            format!("{}: {why}", paths.tilde(&p)),
        )
        .advice("Write it again from your setup; the old file is kept as a backup next to it.")
        .fix(regen);
    }
    let model_dir = st.model_dir(m.id);
    let (waiting, other): (Vec<&String>, Vec<&String>) = bad
        .iter()
        .partition(|b| b.contains(&*model_dir.to_string_lossy()));
    if !other.is_empty() {
        let names: Vec<&str> = other.iter().map(|s| s.as_str()).collect();
        return Check::new(&id, &title, Verdict::Fail, names.join("; "))
            .advice("Something it needs outside the model folder is missing: run `talus update --rebuild` or the installer again.")
            .fix(Fix::Rebuild);
    }
    if !waiting.is_empty() {
        return Check::new(
            &id,
            &title,
            Verdict::Warn,
            "ready, waiting for the model files (see the files check)",
        );
    }
    Check::new(&id, &title, Verdict::Pass, paths.tilde(&p))
}

/// The memory a model has now, unless the server is already serving (then the numbers include it).
pub fn check_memory(ctx: &Ctx, serving: bool) -> Vec<Check> {
    let pool_ok = boot::status(ctx.sys)
        .iter()
        .find(|s| s.param.key == "ttm.pages_limit")
        .map(|s| s.ok)
        .unwrap_or(false);
    let free = format!("{:.0} GiB free now", ctx.sys.mem_avail_gib());
    if serving {
        return vec![Check::new(
            "memory",
            "Free memory",
            Verdict::Info,
            format!("{free} while serving"),
        )];
    }
    let mut out = Vec::new();
    for m in &ctx.models {
        let fit = plan::live_fit(m, ctx.sys, pool_ok);
        let title = format!("Memory for {}", m.spec().name);
        let id = format!("memory:{}", m.id);
        out.push(match fit {
            Fit::Fits => Check::new(&id, &title, Verdict::Pass, format!("fits ({free})")),
            Fit::Tight => Check::new(&id, &title, Verdict::Warn, format!("tight ({free})")).advice(
                "It runs close to the free-memory floor: close large programs before starting it.",
            ),
            Fit::NotNow(why) => Check::new(&id, &title, Verdict::Warn, why),
        });
    }
    if ctx
        .models
        .iter()
        .any(|m| m.desktop_fit == manifest::DesktopFit::HeadlessOnly)
        && ctx.sys.desktop_active
    {
        out.push(
            Check::new("headless", "Desktop session", Verdict::Warn, "a desktop is running; GLM-5.3-Flash needs the machine without one")
                .advice("Boot to the console: sudo systemctl set-default multi-user.target, then reboot (graphical.target undoes it)."),
        );
    }
    out
}

/// One local HTTP GET. Returns the status code and body, or the connection error.
pub fn http_get_local(port: u16, path: &str, timeout: Duration) -> std::io::Result<(u16, String)> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut s = TcpStream::connect_timeout(&addr, timeout)?;
    s.set_read_timeout(Some(timeout))?;
    s.set_write_timeout(Some(timeout))?;
    // one write: a server that reads the request once must see all of it
    s.write_all(
        format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes(),
    )?;
    let mut buf = Vec::new();
    s.take(1 << 20).read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    let code = text
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((code, body))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerState {
    Up(String),
    Down,
    /// Something else listens on the port.
    Conflict(String),
}

pub fn server_state(port: u16) -> ServerState {
    match http_get_local(port, "/health", Duration::from_secs(3)) {
        Err(_) => ServerState::Down,
        Ok((200, body)) if body.contains("status") || body.contains("ok") => {
            ServerState::Up(body.trim().chars().take(120).collect())
        }
        Ok((code, body)) => ServerState::Conflict(format!(
            "HTTP {code} {}",
            body.trim().chars().take(60).collect::<String>()
        )),
    }
}

pub fn check_server(st: &SetupState, state: &ServerState) -> Check {
    let at = format!("{}:{}", st.host, st.port);
    match state {
        ServerState::Up(_) => Check::new(
            "server",
            "Server",
            Verdict::Pass,
            format!("answering on {at}"),
        ),
        ServerState::Down => {
            let c = Check::new(
                "server",
                "Server",
                Verdict::Info,
                format!("not running on {at}"),
            );
            if st.service {
                c.advice("Start it: systemctl --user start talus")
                    .fix(Fix::StartService)
            } else {
                c.advice("Start it with `talus serve` (or install the service with `talus setup`).")
            }
        }
        ServerState::Conflict(what) => Check::new(
            "server",
            "Server",
            Verdict::Fail,
            format!("port {} is used by another program ({what})", st.port),
        )
        .advice("Stop that program, or pick another port with `talus setup --port N`."),
    }
}

pub fn check_api_key(paths: &Paths, st: &SetupState) -> Check {
    use std::os::unix::fs::PermissionsExt;
    let p = paths.api_key();
    let lan = st.host != "127.0.0.1" && st.host != "localhost";
    match std::fs::metadata(&p) {
        Err(_) if lan => Check::new("api_key", "API key", Verdict::Warn, format!("the server listens on {} without an API key file", st.host))
            .advice("Anyone on your network can use it: set a key in talus-tui (Server > API key) or rerun `talus setup --advanced`."),
        Err(_) => Check::new("api_key", "API key", Verdict::Info, "none (the server answers this computer only)"),
        Ok(md) if md.permissions().mode() & 0o077 != 0 => {
            Check::new("api_key", "API key", Verdict::Warn, format!("{} is readable by other users", paths.tilde(&p)))
                .fix(Fix::ChmodPrivate(p))
        }
        Ok(_) => Check::new("api_key", "API key", Verdict::Pass, format!("{} (readable by you only)", paths.tilde(&p))),
    }
}

pub fn check_service(paths: &Paths, st: &SetupState, sys: &SysInfo) -> Check {
    if !st.service {
        return Check::new(
            "service",
            "Service",
            Verdict::Info,
            "not installed (start the server with `talus serve`)",
        );
    }
    if !paths.unit_file().exists() {
        return Check::new(
            "service",
            "Service",
            Verdict::Fail,
            format!("{} is missing", paths.tilde(&paths.unit_file())),
        )
        .fix(Fix::InstallService);
    }
    if !sys.user_systemd {
        return Check::new(
            "service",
            "Service",
            Verdict::Skip,
            "systemctl --user is not reachable from here",
        );
    }
    let q = |what: &str| -> String {
        std::process::Command::new("systemctl")
            .args(["--user", what, crate::service::UNIT])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    };
    let (enabled, active) = (q("is-enabled"), q("is-active"));
    let sub = std::process::Command::new("systemctl")
        .args([
            "--user",
            "show",
            "-p",
            "SubState",
            "--value",
            crate::service::UNIT,
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    if sub == "auto-restart" || (active == "activating" && sub != "start") {
        return Check::new("service", "Service", Verdict::Fail, "the server keeps failing to start and the service restarts it")
            .advice("See why: journalctl --user -u talus -n 50 (and the other checks above); stop it with systemctl --user stop talus.");
    }
    match (enabled.as_str(), active.as_str()) {
        ("enabled", "active") => {
            Check::new("service", "Service", Verdict::Pass, "enabled and running")
        }
        (_, "failed") => Check::new("service", "Service", Verdict::Fail, "the service failed")
            .advice("See why: journalctl --user -u talus -n 50")
            .fix(Fix::RestartService),
        (e, a) => Check::new("service", "Service", Verdict::Warn, format!("{e}, {a}"))
            .fix(Fix::StartService),
    }
}

pub fn check_disk(st: &SetupState) -> Check {
    match crate::probe::free_bytes(&st.models_dir) {
        None => Check::new(
            "disk",
            "Disk space",
            Verdict::Skip,
            "cannot read the models folder's filesystem",
        ),
        Some(b) if b < 2 << 30 => Check::new(
            "disk",
            "Disk space",
            Verdict::Fail,
            format!("{} free for models", plan::gb(b)),
        )
        .advice("Free some space: prompt caches and logs need room too."),
        Some(b) if b < 20 << 30 => Check::new(
            "disk",
            "Disk space",
            Verdict::Warn,
            format!("{} free for models", plan::gb(b)),
        ),
        Some(b) => Check::new(
            "disk",
            "Disk space",
            Verdict::Pass,
            format!("{} free for models", plan::gb(b)),
        ),
    }
}

/// Is there a newer Talus? Compares the checkout's commit with its upstream branch (network).
pub fn check_update(st: &SetupState) -> Check {
    let git = |args: &[&str]| -> Option<String> {
        let o = std::process::Command::new("git")
            .arg("-C")
            .arg(&st.src)
            .args(args)
            .output()
            .ok()?;
        o.status
            .success()
            .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let Some(head) = git(&["rev-parse", "HEAD"]) else {
        return Check::new(
            "update",
            "Talus version",
            Verdict::Skip,
            "the source is not a git checkout",
        );
    };
    let Some(remote) = git(&["ls-remote", "origin", "HEAD"])
        .and_then(|s| s.split_whitespace().next().map(str::to_string))
    else {
        return Check::new(
            "update",
            "Talus version",
            Verdict::Skip,
            format!("{} (could not reach GitHub)", &head[..12.min(head.len())]),
        );
    };
    if remote == head {
        Check::new(
            "update",
            "Talus version",
            Verdict::Pass,
            format!("{} (up to date)", &head[..12]),
        )
    } else {
        Check::new(
            "update",
            "Talus version",
            Verdict::Info,
            format!(
                "{} installed, {} available",
                &head[..12],
                &remote[..12.min(remote.len())]
            ),
        )
        .advice("Update with `talus update`.")
    }
}

/// Every check, in order.
pub fn run(ctx: &Ctx) -> Vec<Check> {
    let need_pool = ctx.models.iter().any(|m| m.needs_big_gtt);
    let mut out = hardware(ctx.sys, need_pool);
    out.push(check_rocm(ctx.state, ctx.paths));
    let sdk = ctx
        .state
        .and_then(|s| s.rocm_sdk.clone())
        .or_else(|| std::fs::canonicalize(ctx.paths.rocm_link()).ok());
    let env: Vec<(&str, Option<String>)> = [
        "LD_LIBRARY_PATH",
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
    ]
    .into_iter()
    .map(|v| (v, std::env::var(v).ok()))
    .collect();
    out.push(check_system_rocm(Path::new("/"), &env, sdk.as_deref()));
    out.push(check_binaries(ctx.paths));
    if let Some(c) = check_geometry_binaries(ctx.paths, &ctx.models) {
        out.push(c);
    }
    out.push(check_tuning(ctx.sys, ctx.state, ctx.paths));
    let Some(st) = ctx.state else {
        out.push(
            Check::new(
                "setup",
                "Installed models",
                Verdict::Warn,
                "no setup found (~/.config/talus/setup.json)",
            )
            .advice("Run `talus setup` to choose and download models."),
        );
        return out;
    };
    if st.models.is_empty() {
        out.push(
            Check::new("setup", "Installed models", Verdict::Warn, "none")
                .advice("Add one with `talus setup`."),
        );
    }
    for m in &ctx.models {
        out.push(check_model_files(m, st, ctx.opts.deep));
        if let Some(c) = check_prep(m, st) {
            out.push(c);
        }
        out.push(check_config(m, ctx.paths, st));
        if let Some(c) = check_qwen4_prefill(m, ctx.paths) {
            out.push(c);
        }
    }
    let server = server_state(st.port);
    out.extend(check_memory(ctx, matches!(server, ServerState::Up(_))));
    out.push(check_server(st, &server));
    out.push(check_api_key(ctx.paths, st));
    out.push(check_service(ctx.paths, st, ctx.sys));
    out.push(check_disk(st));
    if ctx.opts.network {
        out.push(check_update(st));
    }
    out
}

/// The worst verdict (for the exit code).
pub fn worst(checks: &[Check]) -> Verdict {
    checks
        .iter()
        .map(|c| c.verdict)
        .max()
        .unwrap_or(Verdict::Pass)
}

#[cfg(test)]
mod tests {
    #[test]
    fn doctor_finds_a_prepared_dflash2_drafter() {
        // a Qwen4 install with the default DFlash2 drafter after prep: its three files live in <model>/dflash2/ (DFLASH2 marker).
        // The files check must not call them missing (before: "model.safetensors missing; config.json missing; LICENSE missing").
        let home = crate::testutil::tempdir("doc-dfl2");
        let paths = crate::paths::Paths::under(&home);
        let mut st = crate::state::SetupState::new(&paths, home.join("src"), None);
        st.models_dir = home.join("models");
        let id = "qwen4-35b-a3b";
        let c: crate::manifest::Choices = serde_json::from_str("{\"drafters\": true}").unwrap();
        st.models.insert(id.into(), c);
        let m = crate::manifest::get(id).unwrap();
        let dir = st.model_dir(id);
        let d2 = crate::prepare::qwen4_dflash2_dir(&dir);
        std::fs::create_dir_all(&d2).unwrap();
        for f in m.selected_files(&c) {
            let p = if f.repo == crate::manifest::QWEN4_DFLASH2_REPO {
                d2.join(f.local_name())
            } else {
                dir.join(f.local_name())
            };
            std::fs::File::create(&p).unwrap().set_len(f.size).unwrap();
        }
        std::fs::write(
            d2.join("DFLASH2"),
            format!("dflash2 {}\n", crate::prepare::QWEN4_DFLASH2_FILES[0].2),
        )
        .unwrap();
        let ck = check_model_files(m, &st, false);
        for n in [
            "model.safetensors missing",
            "config.json missing",
            "LICENSE missing",
        ] {
            assert!(!ck.detail.contains(n), "{}", ck.detail);
        }
        std::fs::remove_dir_all(home).ok();
    }

    use super::*;
    use crate::manifest::Choices;

    fn halo_box() -> SysInfo {
        let root = crate::testutil::fake_halo_root("checks", true);
        let mut s = crate::probe::probe(&root);
        std::fs::remove_dir_all(root).ok();
        s.groups = vec!["user1".into(), "video".into(), "render".into()];
        s.kfd_group = Some("render".into());
        s.render_group = Some("render".into());
        s.arch = "x86_64".into();
        s
    }

    #[test]
    fn hardware_on_a_tuned_halo_passes() {
        let s = halo_box();
        let v = hardware(&s, true);
        for c in &v {
            assert_eq!(c.verdict, Verdict::Pass, "{c:?}");
        }
    }

    #[test]
    fn hardware_problems_have_fixes() {
        let mut s = halo_box();
        s.groups = vec!["user1".into()];
        let g = check_groups(&s);
        assert_eq!(g.verdict, Verdict::Fail);
        assert!(
            matches!(&g.fixes[0], Fix::Sudo { argv, .. } if argv[0] == "usermod" && argv[2] == "render")
        );
        assert!(!g.fixes[0].safe());
        s.cmdline = "ro quiet".into();
        s.ttm_pages_limit = None;
        s.ttm_page_pool_size = None;
        let b = check_boot(&s, true);
        assert_eq!(b[0].verdict, Verdict::Fail);
        assert_eq!(b[0].fixes, vec![Fix::BootParams]);
        assert!(!Fix::BootParams.safe());
        // without GLM or MiMo the default pool is fine
        let b = check_boot(&s, false);
        assert_eq!(b[0].verdict, Verdict::Info);
        // serve: a gfx1151 machine goes ahead
        assert_eq!(serve_gpu_refusal(&s, false), None);
        s.gpus = vec!["gfx1100".into()];
        assert_eq!(check_gpu(&s).verdict, Verdict::Fail);
        s.gpus.clear();
        assert_eq!(check_gpu(&s).verdict, Verdict::Fail);
        // no GPU: serve refuses with doctor's own finding and names the escape hatch; the hatch lets it through
        let m = serve_gpu_refusal(&s, false).expect("refused");
        assert!(
            m.contains("no AMD GPU compute device found") && m.contains(SERVE_SKIP_GPU_CHECK),
            "{m}"
        );
        assert_eq!(serve_gpu_refusal(&s, true), None);
        // no GPU: the kernel parameters are not checked and no boot fix is offered (still unset here)
        let b = check_boot(&s, true);
        assert_eq!(b.len(), 3);
        assert!(
            b.iter()
                .all(|c| c.verdict == Verdict::Skip && c.fixes.is_empty()),
            "{b:?}"
        );
        assert!(!b
            .iter()
            .any(|c| c.advice.as_deref().unwrap_or("").contains("lockup_timeout")));
        s.arch = "aarch64".into();
        assert_eq!(check_os(&s).verdict, Verdict::Fail);
    }

    #[test]
    fn platform_profile_check() {
        let mut s = halo_box();
        let c = check_power_profile(&s);
        assert_eq!(c.verdict, Verdict::Pass, "{c:?}");
        assert!(c.detail.starts_with("performance"));
        s.platform_profile = Some("balanced".into());
        let c = check_power_profile(&s);
        assert_eq!(c.verdict, Verdict::Warn);
        assert!(c.detail.starts_with("balanced"));
        assert_eq!(c.fixes, vec![Fix::PowerProfile]);
        assert!(!Fix::PowerProfile.safe(), "sudo: asked first");
        s.platform_profile = None;
        assert_eq!(check_power_profile(&s).verdict, Verdict::Info);
        s.platform_profile = Some("quiet".into());
        s.platform_profile_choices = vec!["quiet".into(), "balanced".into()];
        let c = check_power_profile(&s);
        assert_eq!(c.verdict, Verdict::Info);
        assert!(c.fixes.is_empty());
        s.gpus = vec!["gfx1100".into()];
        assert_eq!(check_power_profile(&s).verdict, Verdict::Skip);
        // a fresh (untuned) fake root reads balanced from its sysfs
        let root = crate::testutil::fake_halo_root("pp", false);
        let mut f = crate::probe::probe(&root);
        std::fs::remove_dir_all(root).ok();
        f.groups = vec!["video".into(), "render".into()];
        let hw = hardware(&f, false);
        let pp = hw.iter().find(|c| c.id == "power_profile").unwrap();
        assert_eq!(pp.verdict, Verdict::Warn);
    }

    #[test]
    fn qwen4_pack_exported_before_the_marker_fix_fails_with_a_reexport_hint() {
        let home = crate::testutil::tempdir("doctor-q4tok");
        let paths = Paths::under(&home);
        let mut st = SetupState::new(&paths, home.join("src"), None);
        let m = manifest::get("qwen4-35b-a3b").unwrap();
        st.models.insert(
            m.id.into(),
            Choices {
                drafters: false,
                ..Default::default()
            },
        );
        let tok = config::flash_next_pack(&st.model_dir(m.id)).join("tokenizer");
        std::fs::create_dir_all(&tok).unwrap();
        std::fs::write(tok.parent().unwrap().join("native_experts.txt"), "x").unwrap();
        std::fs::write(tok.join("vocab.json"), "{}").unwrap();
        // pre-fix export: the GGUF's own types, the markers CONTROL (3)
        let mut ty = vec![1i64; 248_320];
        for i in crate::prepare::QWEN4_MARKER_IDS {
            ty[i] = 3;
        }
        std::fs::write(
            tok.join("token_type.json"),
            serde_json::to_string(&ty).unwrap(),
        )
        .unwrap();
        let c = check_prep(m, &st).unwrap();
        assert_eq!(c.verdict, Verdict::Fail);
        assert!(
            c.detail.contains("reasoning / tool-call markers"),
            "{}",
            c.detail
        );
        assert!(
            c.advice
                .as_deref()
                .unwrap_or("")
                .contains("Re-export the pack"),
            "{:?}",
            c.advice
        );
        assert_eq!(c.fixes, vec![Fix::Prepare { model: m.id.into() }]);
        // the fixed export passes
        for i in crate::prepare::QWEN4_MARKER_IDS {
            ty[i] = 4;
        }
        std::fs::write(
            tok.join("token_type.json"),
            serde_json::to_string(&ty).unwrap(),
        )
        .unwrap();
        assert_eq!(check_prep(m, &st).unwrap().verdict, Verdict::Pass);
    }

    #[test]
    fn qwen4_banners_from_the_engine_log() {
        // RC 79ee1e092 today: "10 switches", the numerics names repeated in the C3 line
        let today = "x\ntalus: Qwen4 numerics on by default (2 switches, as gated; =0 turns one off; a switch you set is kept): PLE_BATCH_EXACT HC_Q8\ntalus: Qwen4 prompt path C3 on by default (10 switches; STRATA_Q4_PREFILL_REFERENCE=1 for the reference path; a switch you set is kept): PLE_BATCH_EXACT HC_Q8 PF_FUSED PF_FUSED_KQ PREFILL_STREAM_MIN PF_GEMM PF_HCDOWN HC_UPMIX Q4P_TILE_ATTN SELECT_WMMA\ntalus: PLE prompt block: batched, the per-token arithmetic (STRATA_PLE_BATCH_EXACT=1)\n";
        // the corrected lib: 8 switches, no numerics names in the C3 line
        let fixed = "talus: Qwen4 numerics on by default (2 switches, as gated; =0 turns one off; a switch you set is kept): PLE_BATCH_EXACT HC_Q8\ntalus: Qwen4 prompt path C3 on by default (8 switches; STRATA_Q4_PREFILL_REFERENCE=1 for the reference path; a switch you set is kept): PF_FUSED PF_FUSED_KQ PREFILL_STREAM_MIN PF_GEMM PF_HCDOWN HC_UPMIX Q4P_TILE_ATTN SELECT_WMMA\n";
        for log in [today, fixed] {
            let r = qwen4_banners(log).unwrap();
            assert!(r.starts_with("C3, the engine's default"), "{r}");
            assert!(r.contains("Qwen4 numerics on by default"), "{r}");
        }
        assert!(qwen4_banners(today)
            .unwrap()
            .ends_with("PLE prompt block: batched, gated arithmetic"));
        let rf = "talus: Qwen4 prompt path: the reference path (STRATA_Q4_PREFILL_REFERENCE=1)\ntalus: PLE prompt block: batched GEMMs over FP16/BF16-rounded rows (STRATA_PLE_BATCH_EXACT unset or 0; not the gated numerics)\n";
        let r = qwen4_banners(rf).unwrap();
        assert!(r.starts_with("reference"), "{r}");
        assert!(r.contains("NOT the gated numerics"), "{r}");
        assert!(qwen4_banners("no banners here").is_none());
    }

    #[test]
    fn qwen4_ungated_numerics_are_said_plainly() {
        let home = crate::testutil::tempdir("doctor-q4num");
        let paths = Paths::under(&home);
        let m = manifest::get("qwen4-35b-a3b").unwrap();
        let p = paths.run_config(m.id);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(
            &p,
            r#"{"env": {"STRATA_PLE_BATCH_EXACT": "0"}, "args": []}"#,
        )
        .unwrap();
        let c = check_qwen4_prefill(m, &paths).unwrap();
        assert_eq!(c.verdict, Verdict::Warn);
        assert!(
            c.detail.starts_with("ungated numerics: PLE_BATCH_EXACT=0"),
            "{}",
            c.detail
        );
        std::fs::write(&p, r#"{"env": {}, "args": []}"#).unwrap();
        assert_eq!(
            check_qwen4_prefill(m, &paths).unwrap().verdict,
            Verdict::Info
        );
    }

    #[test]
    fn geometry_check_only_for_models_that_need_it() {
        let home = crate::testutil::tempdir("doctor-geom");
        let paths = Paths::under(&home);
        let five: Vec<&'static manifest::ModelInstall> = [
            "qwen3.8-27b",
            "qwen3.8-flash-next",
            "glm-5.3-flash",
            "mimo-v2.6-flash",
            "laguna-s-2.1",
            "deepseek-v4.1-flash",
        ]
        .iter()
        .map(|id| manifest::get(id).unwrap())
        .collect();
        assert!(
            check_geometry_binaries(&paths, &five).is_none(),
            "no new check for the shipped models"
        );
        assert_eq!(manifest::geometry_dir("qwen4-35b-a3b"), Some("qwen4"));
        assert_eq!(manifest::geometry_dir("qwen3.8-flash-next"), None);
    }

    #[test]
    fn install_checks_find_missing_and_corrupt_files() {
        let home = crate::testutil::tempdir("doctor");
        let paths = Paths::under(&home);
        let mut st = SetupState::new(&paths, home.join("src"), None);
        let m = manifest::get("laguna-s-2.1").unwrap();
        st.models.insert(
            m.id.into(),
            Choices {
                drafters: false,
                ..Default::default()
            },
        );
        let c = check_model_files(m, &st, false);
        assert_eq!(c.verdict, Verdict::Fail);
        assert_eq!(c.fixes.len(), 3, "the three shards");
        assert!(c.fixes.iter().all(Fix::safe));
        let cfg = check_config(m, &paths, &st);
        assert_eq!(cfg.verdict, Verdict::Fail);
        assert_eq!(
            cfg.fixes,
            vec![Fix::RegenerateConfig { model: m.id.into() }]
        );
        assert_eq!(check_rocm(Some(&st), &paths).verdict, Verdict::Fail);
        // a dangling rocm-sdk link (prebuilt install whose SDK moved) is reported
        std::fs::create_dir_all(&paths.data).unwrap();
        std::os::unix::fs::symlink(home.join("gone"), paths.rocm_link()).unwrap();
        assert!(check_rocm(None, &paths)
            .detail
            .contains("points at a missing SDK"));
        assert_eq!(check_binaries(&paths).fixes, vec![Fix::Rebuild]);
        assert_eq!(check_server(&st, &ServerState::Down).verdict, Verdict::Info);
        assert_eq!(
            check_server(&st, &ServerState::Conflict("x".into())).verdict,
            Verdict::Fail
        );
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn run_config_states() {
        let home = crate::testutil::tempdir("cfgstate");
        let paths = Paths::under(&home);
        let mut st = SetupState::new(&paths, home.join("src"), Some(home.join("rocm")));
        let m = manifest::get("qwen3.8-27b").unwrap();
        st.models.insert(m.id.into(), Choices::default());
        let x = crate::exec::Exec::new(false);
        crate::wizard::write_configs(&x, &paths, &st, "s").unwrap();
        // the engine is outside the model folder: without it the check asks for a rebuild
        let c = check_config(m, &paths, &st);
        assert_eq!(c.fixes, vec![Fix::Rebuild], "{c:?}");
        std::fs::create_dir_all(paths.bin()).unwrap();
        std::fs::write(paths.bin().join("talus-cli"), b"").unwrap();
        let c = check_config(m, &paths, &st);
        assert_eq!(
            c.verdict,
            Verdict::Warn,
            "waiting for the model files: {c:?}"
        );
        assert!(c.fixes.is_empty());
        // hand-edited: regenerate
        let p = paths.run_config(m.id);
        let t = std::fs::read_to_string(&p)
            .unwrap()
            .replace("65536", "32768");
        std::fs::write(&p, t).unwrap();
        let c = check_config(m, &paths, &st);
        assert_eq!(c.fixes, vec![Fix::RegenerateConfig { model: m.id.into() }]);
        // the setup moved its models folder: the old config is out of date
        crate::wizard::write_configs(&x, &paths, &st, "s2").unwrap();
        st.models_dir = home.join("elsewhere");
        assert_eq!(check_config(m, &paths, &st).verdict, Verdict::Fail);
        std::fs::remove_file(&p).unwrap();
        assert!(check_config(m, &paths, &st).detail.contains("is missing"));
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn rocm_version_from_wheels_and_tarballs() {
        let d = crate::testutil::tempdir("rocmv");
        let root = d.join("site-packages/_rocm_sdk_devel");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(d.join("site-packages/rocm_sdk_devel-10.2.0a20261014.dist-info"))
            .unwrap();
        assert_eq!(rocm_version(&root).as_deref(), Some("10.2.0a20261014"));
        let t = d.join("tar/rocm");
        std::fs::create_dir_all(t.join(".info")).unwrap();
        std::fs::write(t.join(".info/version"), "7.14.1\n").unwrap();
        assert_eq!(rocm_version(&t).as_deref(), Some("7.14.1"));
        std::fs::remove_dir_all(d).ok();
    }

    /// itest18: an SDK copy given through ROCM_SDK reports plain "10.2.0" (.info/version); with the pin's HIP version it
    /// is the release's SDK, while another nightly, another HIP or another release still warns.
    #[test]
    fn system_rocm_check() {
        let d = crate::testutil::tempdir("sysrocm");
        let sdk = d.join("sdk");
        std::fs::create_dir_all(sdk.join("include/hip")).unwrap();
        std::fs::create_dir_all(sdk.join("lib")).unwrap();
        std::fs::write(sdk.join("include/hip/hip_runtime.h"), "").unwrap();
        std::fs::write(sdk.join("lib/libamdhip64.so"), "").unwrap();
        let root = d.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let none: Vec<(&str, Option<String>)> = vec![("LD_LIBRARY_PATH", None), ("CPATH", None)];
        // nothing outside the SDK
        assert_eq!(
            check_system_rocm(&root, &none, Some(&sdk)).verdict,
            Verdict::Pass
        );
        // the SDK's own dirs in the variables: fine
        let own = vec![
            (
                "LD_LIBRARY_PATH",
                Some(format!("{}:/nonexistent", sdk.join("lib").display())),
            ),
            ("CPATH", Some(sdk.join("include").display().to_string())),
        ];
        assert_eq!(
            check_system_rocm(&root, &own, Some(&sdk)).verdict,
            Verdict::Pass
        );
        // Fedora's rocm-hip-devel / rocm-hip: information
        std::fs::create_dir_all(root.join("usr/include/hip")).unwrap();
        std::fs::write(root.join("usr/include/hip/hip_runtime.h"), "").unwrap();
        std::fs::create_dir_all(root.join("usr/lib64")).unwrap();
        std::fs::write(root.join("usr/lib64/libamdhip64.so.7"), "").unwrap();
        let c = check_system_rocm(&root, &none, Some(&sdk));
        assert_eq!(c.verdict, Verdict::Info, "{c:?}");
        assert!(
            c.detail.contains("/usr/include/hip") && c.detail.contains("/usr/lib64/libamdhip64.so"),
            "{}",
            c.detail
        );
        // a system ROCm in LD_LIBRARY_PATH / CPATH comes first: warn and name the variables
        let bad = vec![
            (
                "LD_LIBRARY_PATH",
                Some(root.join("usr/lib64").display().to_string()),
            ),
            (
                "CPATH",
                Some(root.join("usr/include").display().to_string()),
            ),
        ];
        let c = check_system_rocm(&root, &bad, Some(&sdk));
        assert_eq!(c.verdict, Verdict::Warn, "{c:?}");
        assert!(
            c.advice
                .as_deref()
                .unwrap()
                .contains("LD_LIBRARY_PATH, CPATH"),
            "{c:?}"
        );
        std::fs::remove_dir_all(d).ok();
    }

    #[test]
    fn rocm_check_accepts_release_sdk_copy() {
        let pin = "10.2.0a20261014";
        let ph = Some("7.17.26411");
        assert_eq!(rocm_verdict(pin, ph, pin, ph).0, Verdict::Pass);
        let (v, d) = rocm_verdict("10.2.0", Some("7.17.26411"), pin, ph);
        assert_eq!(v, Verdict::Pass, "{d}");
        assert!(d.contains("10.2.0a20261014"), "{d}");
        // a 10.2.0 copy of another nightly (2026-09-30: HIP 7.17.26391)
        assert_eq!(
            rocm_verdict("10.2.0", Some("7.17.26391"), pin, ph).0,
            Verdict::Warn
        );
        // no HIP version to compare: not hidden
        let (v, d) = rocm_verdict("10.2.0", None, pin, ph);
        assert_eq!(v, Verdict::Warn);
        assert!(d.contains("cannot confirm"), "{d}");
        assert_eq!(
            rocm_verdict("10.2.0", Some("7.17.26411"), pin, None).0,
            Verdict::Warn
        );
        assert_eq!(
            rocm_verdict("10.2.0a20260930", Some("7.17.26391"), pin, ph).0,
            Verdict::Warn
        );
        assert_eq!(
            rocm_verdict("10.1.0", Some("7.16.26385"), pin, ph).0,
            Verdict::Warn
        );
        assert_eq!(
            rocm_verdict("10.2", Some("7.17.26411"), pin, ph).0,
            Verdict::Warn
        );
        // the shipped pin names its HIP version
        assert_eq!(manifest::rocm_hip_version(), Some("7.17.26411"));
        assert_eq!(manifest::rocm_version(), pin);
        // hip_version reads share/hip/version
        let d = crate::testutil::tempdir("hipv");
        std::fs::create_dir_all(d.join("share/hip")).unwrap();
        std::fs::write(
            d.join("share/hip/version"),
            "# Auto-generated by cmake\nHIP_PACKAGING_VERSION_PATCH=26411-0000000\nHIP_VERSION_MAJOR=7\nHIP_VERSION_MINOR=17\nHIP_VERSION_PATCH=26411\nHIP_VERSION_GITHASH=0000000\n",
        )
        .unwrap();
        assert_eq!(hip_version(&d).as_deref(), Some("7.17.26411"));
        assert_eq!(hip_version(&d.join("nothing")), None);
        std::fs::remove_dir_all(d).ok();
    }

    #[test]
    fn hipblaslt_version_from_header_or_soname() {
        let d = crate::testutil::tempdir("hipltv");
        std::fs::create_dir_all(d.join("include/hipblaslt")).unwrap();
        std::fs::write(
            d.join("include/hipblaslt/hipblaslt-version.h"),
            "#define _HIPBLASLT_VERSION_H_\n#define HIPBLASLT_VERSION_MAJOR     1\n#define HIPBLASLT_VERSION_MINOR     5\n#define HIPBLASLT_VERSION_PATCH     0\n#define HIPBLASLT_VERSION_TWEAK     24bdd073\n",
        )
        .unwrap();
        assert_eq!(hipblaslt_version(&d), Some(100500));
        let e = crate::testutil::tempdir("hipltv2");
        std::fs::create_dir_all(e.join("lib")).unwrap();
        for n in [
            "libhipblaslt.so",
            "libhipblaslt.so.1",
            "libhipblaslt.so.1.4.1",
        ] {
            std::fs::write(e.join("lib").join(n), b"").unwrap();
        }
        assert_eq!(hipblaslt_version(&e), Some(100401));
        assert_eq!(hipblaslt_version(&e.join("nothing")), None);
        std::fs::remove_dir_all(d).ok();
        std::fs::remove_dir_all(e).ok();
    }

    #[test]
    fn tuning_table_check() {
        let home = crate::testutil::tempdir("tuning");
        let paths = Paths::under(&home);
        let rocm = home.join("rocm");
        std::fs::create_dir_all(rocm.join("include/hipblaslt")).unwrap();
        std::fs::write(
            rocm.join("include/hipblaslt/hipblaslt-version.h"),
            "#define HIPBLASLT_VERSION_MAJOR 1\n#define HIPBLASLT_VERSION_MINOR 5\n#define HIPBLASLT_VERSION_PATCH 0\n",
        )
        .unwrap();
        let st = SetupState::new(&paths, home.join("src"), Some(rocm.clone()));
        let sys = halo_box();
        // nothing installed: a warning with the rebuild fix
        let c = check_tuning(&sys, Some(&st), &paths);
        assert_eq!(c.verdict, Verdict::Warn, "{c:?}");
        assert_eq!(c.fixes, vec![Fix::Rebuild]);
        // another version's table only: still a warning, naming what is there
        let table = |dir: &Path, v: u32| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join(format!("gfx1151-hipblaslt-{v}.txt")),
                format!("# t\nSTRATA_HIPBLASLT_TUNING_V1 gfx1151 {v}\nbf16 1 2 1 4 5\n"),
            )
            .unwrap();
        };
        table(&paths.tuning_dir(), 100401);
        let c = check_tuning(&sys, Some(&st), &paths);
        assert_eq!(c.verdict, Verdict::Warn);
        assert!(c.detail.contains("have 100401"), "{}", c.detail);
        // a source-tree style ../tools/hip is found; bin/hip wins over it
        table(&paths.data.join("tools/hip"), 100500);
        let c = check_tuning(&sys, Some(&st), &paths);
        assert_eq!(c.verdict, Verdict::Pass);
        assert!(
            c.detail.ends_with("tools/hip/gfx1151-hipblaslt-100500.txt"),
            "{}",
            c.detail
        );
        assert!(!c.detail.contains(".."), "{}", c.detail);
        table(&paths.tuning_dir(), 100500);
        let c = check_tuning(&sys, Some(&st), &paths);
        assert_eq!(c.verdict, Verdict::Pass);
        assert!(
            c.detail.contains("gfx1151 / hipBLASLt 100500"),
            "{}",
            c.detail
        );
        assert!(
            c.detail.ends_with("bin/hip/gfx1151-hipblaslt-100500.txt"),
            "{}",
            c.detail
        );
        // a file with the right name but another header does not count
        std::fs::write(
            paths.tuning_dir().join("gfx1151-hipblaslt-100500.txt"),
            "STRATA_HIPBLASLT_TUNING_V1 gfx1151 100401\n",
        )
        .unwrap();
        std::fs::remove_dir_all(paths.data.join("tools")).unwrap();
        assert_eq!(check_tuning(&sys, Some(&st), &paths).verdict, Verdict::Warn);
        // version unknown: report what is there
        let st2 = SetupState::new(&paths, home.join("src"), Some(home.join("no-rocm")));
        assert_eq!(
            check_tuning(&sys, Some(&st2), &paths).verdict,
            Verdict::Info
        );
        // no GPU: skip
        let mut nogpu = halo_box();
        nogpu.gpus.clear();
        assert_eq!(
            check_tuning(&nogpu, Some(&st), &paths).verdict,
            Verdict::Skip
        );
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn tuning_rules_match_the_shipped_tables() {
        // the repository's tools/hip: every arch is in TUNED_ARCHES, and a directory in the source tree finds gfx1151 100500 in ../tools/hip
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let hip = src.join("tools/hip");
        let mut arches = std::collections::BTreeSet::new();
        for e in std::fs::read_dir(&hip).unwrap().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if let Some((a, _)) = n.split_once("-hipblaslt-") {
                if n.ends_with(".txt") {
                    arches.insert(a.to_string());
                }
            }
        }
        assert!(!arches.is_empty());
        for a in &arches {
            assert!(
                TUNED_ARCHES.contains(&a.as_str()),
                "{a} missing from TUNED_ARCHES"
            );
        }
        let (f, have) = find_tuning_table(&src.join("rust"), "gfx1151", Some(100500));
        assert_eq!(
            f.unwrap().file_name().unwrap(),
            "gfx1151-hipblaslt-100500.txt"
        );
        assert!(have.contains(&100401) && have.contains(&100500));
    }

    #[test]
    fn api_key_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let home = crate::testutil::tempdir("key");
        let paths = Paths::under(&home);
        let mut st = SetupState::new(&paths, home.join("src"), None);
        assert_eq!(check_api_key(&paths, &st).verdict, Verdict::Info);
        st.host = "0.0.0.0".into();
        assert_eq!(check_api_key(&paths, &st).verdict, Verdict::Warn);
        std::fs::create_dir_all(&paths.config).unwrap();
        std::fs::write(paths.api_key(), "k").unwrap();
        std::fs::set_permissions(paths.api_key(), std::fs::Permissions::from_mode(0o644)).unwrap();
        let c = check_api_key(&paths, &st);
        assert_eq!(c.fixes, vec![Fix::ChmodPrivate(paths.api_key())]);
        std::fs::set_permissions(paths.api_key(), std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(check_api_key(&paths, &st).verdict, Verdict::Pass);
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn local_http_probe() {
        use std::net::TcpListener;
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut req = Vec::new();
            let mut b = [0u8; 512];
            while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = s.read(&mut b).unwrap();
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&b[..n]);
            }
            s.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\"}",
            )
            .unwrap();
        });
        assert!(matches!(server_state(port), ServerState::Up(_)));
        t.join().unwrap();
        // nothing listening now
        assert_eq!(server_state(port), ServerState::Down);
    }
}

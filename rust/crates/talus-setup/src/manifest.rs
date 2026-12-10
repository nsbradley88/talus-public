//! What the installer downloads for each model, and what it tells the user before they choose.
//!
//! Names, licenses, memory floors and the trade-off text of each option come from `talus_presets::MODELS` (the
//! catalog the TUI and the server use). This file adds only what the catalog does not have: the files to download
//! (Hugging Face repository, path, size, SHA-256, exactly as docs/MODELS.md lists them), how well each model fits
//! next to a desktop session (docs/MODELS.md "System setup") and a one-line speed headline (`SpeedSource`: which run each row comes from;
//! memory figures: docs/RESULTS.md, release `RELEASE`).
//!
//! The SHA-256 values are the ones Hugging Face publishes for each file (the LFS object id), and for our own
//! repositories (j2ipper/*) also the repositories' SHA256SUMS files; `download::published_sha256` checks them again
//! online before each download. Files are read at a pinned commit of each repository (`HF_REVISIONS`), not at `main`.

use talus_presets::ModelSpec;

/// The release the memory figures come from.
pub const RELEASE: &str = "43c94474";
/// Where a row's speed headline (`chat_tps`, `prompt_tps`) comes from. Each run is measured through the shipped
/// talus-server; the table marks each row with its run's letter and prints the runs under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeedSource {
    /// v0.1.3 on rc1, 2K prompt.
    V013Desktop,
    /// Talus 2.0 on the laptop: prompt speed from a 60K needle (edit profile), not a 2K prompt.
    V20Laptop60K,
    /// Talus 2.0 release build on the Framework Desktop, 2K prompt.
    V20FrameworkDesktop,
}

impl SpeedSource {
    pub const ALL: [SpeedSource; 3] = [
        SpeedSource::V013Desktop,
        SpeedSource::V20Laptop60K,
        SpeedSource::V20FrameworkDesktop,
    ];

    /// The letter after the row's speeds.
    pub fn mark(self) -> &'static str {
        match self {
            SpeedSource::V013Desktop => "a",
            SpeedSource::V20Laptop60K => "b",
            SpeedSource::V20FrameworkDesktop => "c",
        }
    }

    pub fn text(self) -> &'static str {
        match self {
            SpeedSource::V013Desktop => {
                "v0.1.3, GMKtec EVO-X2 desktop (Ryzen AI Max+ 395, 128 GB, about 120 W), 2K prompt"
            }
            SpeedSource::V20Laptop60K => {
                "2.0, 70 W laptop (Ryzen AI Max+ 395, 128 GB), prompt speed at a 60K prompt"
            }
            SpeedSource::V20FrameworkDesktop => {
                "2.0, Framework Desktop (Ryzen AI Max+ 395, 128 GB), 2K prompt"
            }
        }
    }
}
/// The ROCm SDK the release was built and measured with: the repository's `rocm.version` file, which install.sh
/// reads too (one place to re-pin).
pub const ROCM_VERSION_FILE: &str = include_str!("../../../../rocm.version");

/// The pinned version: the first line of `rocm.version` that is not a `#` comment.
pub fn rocm_version() -> &'static str {
    parse_rocm_version(ROCM_VERSION_FILE).expect("rocm.version names a version")
}

pub fn parse_rocm_version(text: &str) -> Option<&str> {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
}

/// The pinned SDK's HIP version (`# hip: <major.minor.patch>` in `rocm.version`), if the file names one.
pub fn rocm_hip_version() -> Option<&'static str> {
    parse_rocm_hip_version(ROCM_VERSION_FILE)
}

pub fn parse_rocm_hip_version(text: &str) -> Option<&str> {
    text.lines()
        .filter_map(|l| l.trim().strip_prefix('#'))
        .filter_map(|l| l.trim().strip_prefix("hip:"))
        .map(str::trim)
        .find(|v| !v.is_empty())
}
/// The model a first install recommends: the smallest, and it fits next to a desktop.
pub const DEFAULT_MODEL: &str = "qwen3.8-27b";

/// What a file is for. Everything but `Weights` can be left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The model itself.
    Weights,
    /// A drafter or draft head (speculative decoding). On by default.
    Drafter,
    /// A 64K draft vocabulary (makes the drafter cheaper). On with the drafters.
    DraftVocab,
    /// A drafter we do not download by default (its license is unclear). Opt-in, needs the drafters on.
    DrafterOptIn,
    /// Qwen3.8-27B's 4-bit prompt weights (format v3, used by default when present; `TALUS_Q27_W4I=0` off).
    /// Offered opt-in until the j2ipper/Qwen3.8-27B-W4A4-prompt-v3 upload is live (then `Choices::default().w4i`).
    W4i,
    /// Qwen3.8-27B's Fast-tier prompt weights (`TALUS_Q27_W4I=fast`). Opt-in; failed the quality gate.
    W4iFast,
    /// The vision projector (mmproj) for image input (Talus 2.0: Qwen3.8-Flash-Next). On by default; the run config gets
    /// a `vision` block naming it (talus-server `vision.mmproj`).
    Vision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileSpec {
    pub repo: &'static str,
    /// Path inside the repository.
    pub path: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub role: Role,
}

impl FileSpec {
    /// The file's name in the model's directory (the repository path without its folders).
    pub fn local_name(&self) -> &'static str {
        self.path.rsplit('/').next().unwrap_or(self.path)
    }

    /// The commit this file is read at (`HF_REVISIONS`; a test keeps every repository in `MODELS` pinned).
    pub fn revision(&self) -> &'static str {
        HF_REVISIONS
            .iter()
            .find(|(r, _)| *r == self.repo)
            .map(|(_, c)| *c)
            .unwrap_or("main")
    }

    /// Our own repositories publish a SHA256SUMS file next to the files.
    pub fn has_sha256sums(&self) -> bool {
        self.repo.starts_with("j2ipper/")
    }
}

/// How well a model fits next to a desktop session (docs/MODELS.md "System setup").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DesktopFit {
    Yes,
    Tight,
    HeadlessOnly,
}

impl DesktopFit {
    pub fn label(self) -> &'static str {
        match self {
            DesktopFit::Yes => "yes",
            DesktopFit::Tight => "tight",
            DesktopFit::HeadlessOnly => "headless only",
        }
    }
}

/// Extra preparation after the download.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prep {
    None,
    /// Qwen3.8-Flash-Next: a Strata pack from the GGUF (`tools/iq_pack.py`) and, with the drafters, the MTP draft
    /// layer built from the original checkpoint's MTP tensors (`tools/mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py`).
    FlashNextPack,
    /// Qwen4-35B-A3B (Talus 2.0): the same Strata pack (`tools/iq_pack.py`) and, with the drafters, the MTP runtime
    /// files built from the GGUF's own MTP block (`tools/mtp_rt_gguf.py`; no second download).
    Qwen4Pack,
}

#[derive(Clone, Copy, Debug)]
pub struct ModelInstall {
    /// A `talus_presets` model id.
    pub id: &'static str,
    pub files: &'static [FileSpec],
    pub prep: Prep,
    /// Disk the preparation writes besides the downloads (bytes), without and with the drafters.
    pub prep_bytes: (u64, u64),
    pub desktop_fit: DesktopFit,
    /// Needs the GPU memory pool raised (`ttm.pages_limit`) and the kexec-handover reserve freed (`kho=off`).
    pub needs_big_gtt: bool,
    /// The engine refuses to start below this `MemAvailable` (GiB).
    pub min_start_gib: Option<u32>,
    /// Lowest `MemAvailable` (GiB) in the release run (headless).
    pub release_free_gib: u32,
    /// GiB the engine gives back on a smaller machine by sizing its context to the memory (the 27B's auto context
    /// steps 256K -> 64K: 12 GiB of KV cache); 0 for a fixed context.
    pub auto_context_gib: u32,
    /// GiB of optional speed copies the engine places only when they fit (the 27B's wide verify tile-plane copies,
    /// 13 GiB: dropped first, before the context shrinks, when memory is short or other programs use it); 0: none.
    pub auto_pack_gib: u32,
    /// `speed_source` run: answer speed in chat (tok/s) and prompt speed (tok/s; the prompt size the source names).
    pub chat_tps: f32,
    pub prompt_tps: f32,
    pub speed_source: SpeedSource,
    /// Shipped context, for the table.
    pub context: &'static str,
}

impl ModelInstall {
    pub fn spec(&self) -> &'static ModelSpec {
        talus_presets::model(self.id).expect("manifest ids are catalog ids")
    }

    pub fn weights(&self) -> impl Iterator<Item = &'static FileSpec> {
        self.files.iter().filter(|f| f.role == Role::Weights)
    }

    /// The first weights file (shard 1): what `--model` / `--native` and the tokenizer point at.
    pub fn main_file(&self) -> &'static FileSpec {
        self.weights().next().expect("every model has weights")
    }

    pub fn has_role(&self, role: Role) -> bool {
        self.files.iter().any(|f| f.role == role)
    }

    pub fn file(&self, role: Role) -> Option<&'static FileSpec> {
        self.files.iter().find(|f| f.role == role)
    }

    /// The files an install with these choices downloads.
    pub fn selected_files(&self, c: &Choices) -> Vec<&'static FileSpec> {
        // a file whose repository is not published yet (UNPUBLISHED revision) is never fetched nor counted as missing
        self.files
            .iter()
            .filter(|f| c.wants(f.role) && f.revision() != UNPUBLISHED)
            // Qwen4 with the MTP drafter selected (q4_mtp): the DFlash2 drafter is not downloaded
            .filter(|f| !(c.q4_mtp && f.repo == QWEN4_DFLASH2_REPO))
            .collect()
    }

    /// Bytes of the files these choices download (before subtracting what is already there).
    pub fn download_bytes(&self, c: &Choices) -> u64 {
        self.selected_files(c).iter().map(|f| f.size).sum()
    }

    pub fn prep_bytes_for(&self, c: &Choices) -> u64 {
        if c.drafters {
            self.prep_bytes.1
        } else {
            self.prep_bytes.0
        }
    }
}

/// The per-model choices of an install.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Choices {
    /// Drafters and draft vocabularies (speculative decoding). On by default.
    pub drafters: bool,
    /// Qwen3.8-27B's 4-bit prompt weights (`.w4i` v3, 2.2 GB). On by default (the v3 upload is live).
    #[serde(default)]
    pub w4i: bool,
    /// Qwen3.8-27B's Fast-tier prompt weights (`.fast.w4i`, 8 GiB). Opt-in, failed the quality gate.
    #[serde(default)]
    pub w4i_fast: bool,
    /// Opt-in drafters (`Role::DrafterOptIn`; no model has one since Laguna's DFlash drafter became a default
    /// drafter in v0.1.2). Off by default.
    #[serde(default)]
    pub opt_drafter: bool,
    /// Image input: the model's vision projector (`Role::Vision`) and the run config's `vision` block. On by default,
    /// also for installs saved before 2.0 (serde default), so `talus update` / `doctor --fix` fetch the projector.
    #[serde(default = "yes")]
    pub vision: bool,
    /// Qwen4-35B-A3B: the MTP drafter instead of the DFlash2 block drafter (DsV, the default since merge13). Off by
    /// default; installs saved before merge13 get DsV once the DFlash2 drafter is downloaded (serde default).
    #[serde(default)]
    pub q4_mtp: bool,
}

fn yes() -> bool {
    true
}

impl Default for Choices {
    fn default() -> Self {
        Choices {
            drafters: true,
            w4i: true,
            w4i_fast: false,
            opt_drafter: false,
            vision: true,
            q4_mtp: false,
        }
    }
}

impl Choices {
    pub fn wants(&self, role: Role) -> bool {
        match role {
            Role::Weights => true,
            Role::Drafter | Role::DraftVocab => self.drafters,
            Role::W4i => self.w4i,
            Role::W4iFast => self.w4i_fast,
            Role::DrafterOptIn => self.drafters && self.opt_drafter,
            Role::Vision => self.vision,
        }
    }
}

const GB: u64 = 1_000_000_000;

const DRAFT_VOCAB: &str = "j2ipper/draft-vocab";

/// The commit each repository is read at. A repository's `main` can change under a release: Unsloth replaced every
/// Qwen3.8-Flash-Next UD quant in place on 2026-11-04 (new weights, new shard layout), and ggml-org replaced the MiMo
/// drafter on 2026-11-01. Every number Talus publishes applies to the files below, whose sizes and LFS hashes at these
/// commits equal `MODELS` (`scripts/release/check-hf-pins.py` checks them against Hugging Face).
/// The revision of a repository the operator has not published yet. Its files are skipped (never downloaded, never
/// "missing"); the model then runs without them (Qwen4-35B-A3B: the untrained drafter head, exact output, slower).
/// Replace it with the real commit once the upload exists; scripts/release/check-hf-pins.py fails on it at the cut.
pub const UNPUBLISHED: &str = "UNPUBLISHED-operator-upload-pending";

/// The commit of `j2ipper/Qwen4-35B-A3B-MTP-draft-head` that holds the trained MTP draft head (run sd2u, sha256
/// e041722b..., operator 2026-12-09: publish). PIN: replace the placeholder with the 40-hex commit id the upload printed.
/// While it is a placeholder, `download::tests::every_repository_in_the_manifest_is_pinned` fails, so no build that runs
/// the talus-setup tests can ship it.
pub const QWEN4_MTP_HEAD_COMMIT: &str = "96aa7efe8968f681051b0d4bfde7ce96c196b651";

/// The DFlash2 block drafter's repository (Qwen4-35B-A3B; downloaded only when DsV is selected, `!q4_mtp`).
pub const QWEN4_DFLASH2_REPO: &str = "RadixArk/Qwen4-35B-A3B-Dflash2";

pub const HF_REVISIONS: &[(&str, &str)] = &[
    (
        "unsloth/Qwen3.8-27B-GGUF",
        "4ca720788d1e01f1bff70c033e0d0028fd02e502",
    ),
    (
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "766911a6b7369840a91dbcd95f9f997acaab6cd6",
    ),
    (
        "z-lab/Qwen3.8-27B-DFlash2-GGUF",
        "2d9571f8ce46e151f61c6499c99dee6079e1d610",
    ),
    (
        "ggml-org/MiMo-V2.6-Flash-MOPD-GGUF",
        "0522c706471508d8b7e36ae7040922563c477358",
    ),
    (
        "j2ipper/draft-vocab",
        "71cda5503006214ce63c8d8b1674f8b1b63dc1e9",
    ),
    (
        "j2ipper/GLM-5.3-Flash-a4e3s",
        "5716e4835f5063722d031a5b5c3323b6a9283307",
    ),
    (
        "j2ipper/MiMo-V2.6-Flash-MOPD-a4-x",
        "7c9ba384e973d410c2f9ca6c873b15a888dee9f0",
    ),
    (
        "j2ipper/Laguna-S-2.1-Q4-lean",
        "23609f26ee4de121aae6bc59764052a56ccd097e",
    ),
    (
        "j2ipper/Laguna-S-2.1-DFlash-GGUF",
        "0db718bf50dc2659a9e1df8e944f3ab5d374324c",
    ),
    (
        "j2ipper/Qwen3.8-27B-W4A4-prompt",
        "ea39c6b1b19fca772d3a2e42324b654371c13656",
    ),
    (
        "j2ipper/Qwen3.8-27B-W4A4-prompt-v3",
        "63e641fff6fc004fe90ad8edddf53662150766d7",
    ),
    (
        "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
        "be03911694231d5b37715002beaadfc4327a9a62",
    ),
    (
        "j2ipper/DeepSeek-V4.1-Flash-DSpark",
        "978cc946f15689b5740af0714acbd3304fd74e68",
    ),
    (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "85a51187d937d87d799be9a10fa30732ee31432c",
    ),
    // the trained MTP draft head (operator 12-05 16:39Z: pinned download; 17:01Z: retrained without Dolly = run sd2u,
    // lead 18:29Z); operator 2026-12-09: publish. Pinned by QWEN4_MTP_HEAD_COMMIT (one-line edit when the upload exists)
    (
        "j2ipper/Qwen4-35B-A3B-MTP-draft-head",
        QWEN4_MTP_HEAD_COMMIT,
    ),
    // the DFlash2 block drafter for Qwen4-35B-A3B (operator 2026-12-08: DFlash2 the Qwen4 default), Apache-2.0,
    // public, sha-pinned file list below
    (
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    ),
];

pub const MODELS: &[ModelInstall] = &[
    ModelInstall {
        id: "qwen3.8-27b",
        files: &[
            FileSpec {
                repo: "unsloth/Qwen3.8-27B-GGUF",
                path: "Qwen3.8-27B-UD-IQ4_XS.gguf",
                size: 14_252_845_984,
                sha256: "40fac4050e940397dbf13087afd50f4734a11805bf9d65ef8ddd7483470e6199",
                role: Role::Weights,
            },
            FileSpec {
                repo: "unsloth/Qwen3.8-27B-GGUF",
                path: "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
                size: 1_369_590_656,
                sha256: "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e",
                role: Role::Drafter,
            },
            FileSpec {
                repo: "z-lab/Qwen3.8-27B-DFlash2-GGUF",
                path: "Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
                size: 1_143_006_816,
                sha256: "1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd",
                role: Role::Drafter,
            },
            FileSpec {
                repo: DRAFT_VOCAB,
                path: "qwen-dv-65536.bin",
                size: 262_144,
                sha256: "a1a7c29a4262fa8658c91f2855c99d2feef443dd01f04a56aca6d8b484167457",
                role: Role::DraftVocab,
            },
            // rd-q4quant v3 (c48): the default-on 4-bit prompt sidecar (layers 48-63, format v3). The v2 file of
            // j2ipper/Qwen3.8-27B-W4A4-prompt stays published for older Talus versions.
            FileSpec {
                repo: "j2ipper/Qwen3.8-27B-W4A4-prompt-v3",
                path: "Qwen3.8-27B-UD-IQ4_XS.w4i",
                size: 2_208_309_248,
                sha256: "2a4f69c3918218d3f1b6fbdf3a3278c65077ee042c4cee51e5b99e455862935d",
                role: Role::W4i,
            },
            FileSpec {
                repo: "j2ipper/Qwen3.8-27B-W4A4-prompt",
                path: "Qwen3.8-27B-UD-IQ4_XS.fast.w4i",
                size: 8_568_983_552,
                sha256: "d293452b9031fa58d3fe6e70fd8f6534575bfe548d0abfc2208346d6f9887cc3",
                role: Role::W4iFast,
            },
            // Talus 2.0: native HIP vision for the 27B (BF16 projector, same pinned revision as the weights)
            FileSpec {
                repo: "unsloth/Qwen3.8-27B-GGUF",
                path: "mmproj-BF16.gguf",
                size: 931_146_432,
                sha256: "83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53",
                role: Role::Vision,
            },
        ],
        prep: Prep::None,
        prep_bytes: (0, 0),
        desktop_fit: DesktopFit::Yes,
        needs_big_gtt: false,
        min_start_gib: None,
        // 66 at the old 64K default minus 11.9 GiB measured for 256K (same session);
        // minus the wide verify tile-plane copies (12.0 GiB, on by default when they fit; served 256K min
        // MemAvailable 46.1 GiB with them vs 58.5 GiB without them (TALUS_MMVQ_WIDE=0))
        release_free_gib: 41,
        auto_context_gib: 12,
        auto_pack_gib: 13,
        chat_tps: 49.8,
        prompt_tps: 595.0,
        speed_source: SpeedSource::V013Desktop,
        context: "256K",
    },
    ModelInstall {
        id: "qwen3.8-flash-next",
        files: &[
            FileSpec {
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
                size: 10_946_624,
                sha256: "5ce89370720f8bf90890f439361282104c1aa1482d4013bb9a50923e758e71a4",
                role: Role::Weights,
            },
            FileSpec {
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf",
                size: 49_835_229_856,
                sha256: "577a38a2392b40ca2193cea502e1d92f60b8cd370675d308e0ec21885d9daaa7",
                role: Role::Weights,
            },
            FileSpec {
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf",
                size: 43_836_407_744,
                sha256: "d4634e6d84f0ebb0940be15c90d3790bf6464e3dea3a1cddc567dc0e83ad8833",
                role: Role::Weights,
            },
            // Talus 2.0: native HIP vision (GH #3). The file every vision gate ran (BF16 projector, same revision).
            FileSpec {
                repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
                path: "mmproj-BF16.gguf",
                size: 907_542_944,
                sha256: "2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355",
                role: Role::Vision,
            },
        ],
        prep: Prep::FlashNextPack,
        // the pack (~1.5 GB); with the drafters also the MTP tensors, their Q2_0 GGUF and the runtime files
        prep_bytes: (2 * GB, 9 * GB),
        desktop_fit: DesktopFit::Yes,
        needs_big_gtt: false,
        min_start_gib: None,
        // fix 1: the prompt path keeps its own 16K-chunk buffers (+6.8 GiB) when every expert is resident
        // (51 -> 45 GiB served MemAvailable at 256K, the desktop ; the engine keeps the loan when it does not fit)
        release_free_gib: 45,
        auto_context_gib: 0,
        auto_pack_gib: 0,
        chat_tps: 63.9,
        prompt_tps: 1102.0,
        speed_source: SpeedSource::V013Desktop,
        context: "256K",
    },
    ModelInstall {
        id: "glm-5.3-flash",
        files: &[
            FileSpec {
                repo: "j2ipper/GLM-5.3-Flash-a4e3s",
                path: "GLM-5.3-Flash-a4e3s-00001-of-00004.gguf",
                size: 9_430_361,
                sha256: "55ee18988a0f016b6a4d7ee4d30daf137931542eae8d9ecedc782a80800aee2d",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/GLM-5.3-Flash-a4e3s",
                path: "GLM-5.3-Flash-a4e3s-00002-of-00004.gguf",
                size: 47_618_687_904,
                sha256: "8501ae69de47a410964bd32a9b1e0d1cad440691868cdbaaae77b84d573fc92b",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/GLM-5.3-Flash-a4e3s",
                path: "GLM-5.3-Flash-a4e3s-00003-of-00004.gguf",
                size: 48_374_531_744,
                sha256: "5eb5a47445f3dcca7a9a8ed6e756815e77e4e46330ef4d1bacf596a77198a744",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/GLM-5.3-Flash-a4e3s",
                path: "GLM-5.3-Flash-a4e3s-00004-of-00004.gguf",
                size: 21_527_344_480,
                sha256: "dc52cfc611ee12928e054934702df5062ed2f705c91666a164e87b1ed35fb1cc",
                role: Role::Weights,
            },
            FileSpec {
                repo: DRAFT_VOCAB,
                path: "glm-dv-65536.bin",
                size: 262_144,
                sha256: "55d63bbd101508ba4a4ec6ded0736c151dd538b52345420bd33260e45699c4df",
                role: Role::DraftVocab,
            },
        ],
        prep: Prep::None,
        prep_bytes: (0, 0),
        desktop_fit: DesktopFit::HeadlessOnly,
        needs_big_gtt: true,
        min_start_gib: Some(112),
        release_free_gib: 9,
        auto_context_gib: 0,
        auto_pack_gib: 0,
        chat_tps: 34.1,
        prompt_tps: 561.0,
        speed_source: SpeedSource::V013Desktop,
        context: "64K",
    },
    ModelInstall {
        id: "mimo-v2.6-flash",
        files: &[
            FileSpec {
                repo: "j2ipper/MiMo-V2.6-Flash-MOPD-a4-x",
                path: "MiMo-V2.6-Flash-a4-x-00001-of-00003.gguf",
                size: 5_949_240,
                sha256: "b31e4530e9d0735bcd98b1f6f647fbec406594e0e4ab77134589d8fb9afd0f49",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/MiMo-V2.6-Flash-MOPD-a4-x",
                path: "MiMo-V2.6-Flash-a4-x-00002-of-00003.gguf",
                size: 48_728_061_760,
                sha256: "8c02693229bde8c7266ac2d06727ca55387024f50c0bb1eb002d044d886d31f1",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/MiMo-V2.6-Flash-MOPD-a4-x",
                path: "MiMo-V2.6-Flash-a4-x-00003-of-00003.gguf",
                size: 46_625_828_096,
                sha256: "9b0243a7901eff27006a8dcb49487d4d5984034e7332048bcbb5a48e0ad4fbe9",
                role: Role::Weights,
            },
            FileSpec {
                repo: "ggml-org/MiMo-V2.6-Flash-MOPD-GGUF",
                path: "dflash-MiMo-V2.6-Flash-MOPD-Q8_0.gguf",
                size: 2_893_932_768,
                sha256: "cfd70fef40bc4ef2f6c186516bdfa8c861ebd7b8e5f44ed4703a41dde1492a67",
                role: Role::Drafter,
            },
            FileSpec {
                repo: DRAFT_VOCAB,
                path: "mimo-dv-65536.bin",
                size: 262_144,
                sha256: "9eead88fb62cc1a95be16abcd33b90e61840f188df850be6f777731a018d34a3",
                role: Role::DraftVocab,
            },
        ],
        prep: Prep::None,
        prep_bytes: (0, 0),
        desktop_fit: DesktopFit::Tight,
        needs_big_gtt: true,
        min_start_gib: None,
        release_free_gib: 16,
        auto_context_gib: 0,
        auto_pack_gib: 0,
        chat_tps: 40.0,
        prompt_tps: 734.0,
        speed_source: SpeedSource::V013Desktop,
        context: "256K",
    },
    ModelInstall {
        id: "laguna-s-2.1",
        files: &[
            FileSpec {
                repo: "j2ipper/Laguna-S-2.1-Q4-lean",
                path: "Laguna-S-2.1-Q4-lean-00001-of-00003.gguf",
                size: 3_683_770,
                sha256: "777fe1c031ceb7e424420e86c72c9e2b964054c3bd3ad1285ca96d4fc1dac0e7",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/Laguna-S-2.1-Q4-lean",
                path: "Laguna-S-2.1-Q4-lean-00002-of-00003.gguf",
                size: 49_125_350_144,
                sha256: "e2f86845e65cd9c184a4069bcd282513aa4cc5f6dac2a1236f78ceeae15bbde2",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/Laguna-S-2.1-Q4-lean",
                path: "Laguna-S-2.1-Q4-lean-00003-of-00003.gguf",
                size: 23_076_635_232,
                sha256: "1856e320077070f3fda08035872aa8d88bbd18c92a98bbc718b078d5d5c243b4",
                role: Role::Weights,
            },
            FileSpec {
                // the DFlash drafter, on by default since v0.1.2 (talus#53): our Q8_0 of poolside's BF16 GGUF
                // (poolside/Laguna-S-2.1-GGUF laguna-s-2.1-DFlash-BF16.gguf, sha256 2ee8aa30..., OpenMDW-1.1),
                // llama-quantize b12032 Q8_0. All 76 tensors byte-identical to the release runs' file (below); the
                // GGUF adds 4 metadata keys of poolside's newer conversion that Talus does not read.
                // Fallback until j2ipper/Laguna-S-2.1-DFlash-GGUF is live: the community file of the release runs,
                //   repo: "wimmmm/poolside-Laguna-S-2.1-DFlash-GGUF", size: 1_188_531_360,
                //   sha256: "d4e698ad542a66a961a7194f858193708db32546c5786de2bc5ed6addabc9075",
                repo: "j2ipper/Laguna-S-2.1-DFlash-GGUF",
                path: "laguna-s-2.1-dflash-Q8_0.gguf",
                size: 1_188_531_584,
                sha256: "b8dd55dddf48a32442c100493b4bdd7e2b2ec25bafcef46d1c977405abdcebf7",
                role: Role::Drafter,
            },
        ],
        prep: Prep::None,
        prep_bytes: (0, 0),
        desktop_fit: DesktopFit::Yes,
        needs_big_gtt: false,
        min_start_gib: None,
        release_free_gib: 38,
        auto_context_gib: 0,
        auto_pack_gib: 0,
        chat_tps: 44.2,
        prompt_tps: 1154.0,
        speed_source: SpeedSource::V013Desktop,
        context: "256K",
    },
    ModelInstall {
        id: "deepseek-v4.1-flash",
        files: &[
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
                path: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00006.gguf",
                size: 5_783_552,
                sha256: "b6cb1c842a7d4827f713f2115210c74853a5f011776824f5ed044044b2701248",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
                path: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00002-of-00006.gguf",
                size: 49_707_881_984,
                sha256: "e481ee319decc45ce430869233827ebb089c17213cb91626693aa654d921a6a2",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
                path: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00003-of-00006.gguf",
                size: 49_293_205_504,
                sha256: "61be5ffcd87e17446d5f95b166eeb4cc06e4967b6ee3c1cfb9cbce2390773dc6",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
                path: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00004-of-00006.gguf",
                size: 40_803_504_140,
                sha256: "de1e11d60259155c8f065b8a2074f569409a602761d06c39d85de82350b0a7ed",
                role: Role::Weights,
            },
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
                path: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00005-of-00006.gguf",
                size: 106,
                sha256: "e93d8c7a65d1e8973e0c3a714dc7a9bb93ab1214a57cffed4b57da58b7a4eabf",
                role: Role::Weights,
            },
            FileSpec {
                // the Engram table (IQ4_NL), read with O_DIRECT: keep it on a local NVMe
                repo: "j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096",
                path: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00006-of-00006.gguf",
                size: 110_595_290_816,
                sha256: "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3",
                role: Role::Weights,
            },
            FileSpec {
                // the DSpark drafter (P3), optional: without it the engine drafts by prompt lookup only
                repo: "j2ipper/DeepSeek-V4.1-Flash-DSpark",
                path: "DeepSeek-V4.1-Flash-DSpark.gguf",
                size: 7_972_959_936,
                sha256: "9438de8accbc27d7a2e089ace18bb515cb5cfdee491c21ff3d17f36d9c0a7648",
                role: Role::Drafter,
            },
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-DSpark",
                path: "DeepSeek-V4.1-Flash-DSpark-experts.IQ3_XXS.bin",
                size: 5_202_247_680,
                sha256: "57349453739912d19c63cb8a62e4cb492d5c93e52c9870fc937593acf8f8fb2b",
                role: Role::Drafter,
            },
            FileSpec {
                // the experts' offset map (dspark.rs reads `<experts>.json`); the profile needs it to load the pack
                repo: "j2ipper/DeepSeek-V4.1-Flash-DSpark",
                path: "DeepSeek-V4.1-Flash-DSpark-experts.IQ3_XXS.bin.json",
                size: 58_689,
                sha256: "c443c6aaba64c126aebfd2b2cd6ab0c8ebed370bf6b16b295a8db9eb42580e08",
                role: Role::Drafter,
            },
            FileSpec {
                repo: "j2ipper/DeepSeek-V4.1-Flash-DSpark",
                path: "DeepSeek-V4.1-Flash-DSpark-dense.Q4_K.gguf",
                size: 317_621_984,
                sha256: "1a6afffb6c06f4168f1d3b9908d5fc95baa9601f6b69bdee10e2c85a14bd882f",
                role: Role::Drafter,
            },
        ],
        prep: Prep::None,
        prep_bytes: (0, 0),
        desktop_fit: DesktopFit::HeadlessOnly,
        needs_big_gtt: true,
        min_start_gib: Some(100),
        // P* serve gates (the laptop): lowest MemAvailable 20.6 GiB (chat, cut 30) / 28.4 GiB (edit, cut 28)
        release_free_gib: 20,
        auto_context_gib: 0,
        auto_pack_gib: 0,
        // P* (Talus 2.0): the chat and edit profiles' measured speeds are in docs/RESULTS.md. Prompt: a 60K needle
        // through talus-server (edit profile, PC 1408), measured over 3 seeds (not the 2K cell other models report)
        chat_tps: 22.5,
        prompt_tps: 374.0,
        speed_source: SpeedSource::V20Laptop60K,
        context: "64K",
    },
    // Talus 2.0: Qwen4-35B-A3B. Its engine runs from bin/qwen4/ (GEOMETRY_DIRS). Values marked TUNE come from the
    // release run after tuning (rd/v2.0-prep/release/QWEN4-INCLUSION.md R3); everything else is final.
    ModelInstall {
        id: "qwen4-35b-a3b",
        files: &[
            FileSpec {
                repo: "unsloth/Qwen4-35B-A3B-GGUF",
                path: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                size: 23_664_328_800,
                sha256: "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76",
                role: Role::Weights,
            },
            // the per-layer-embedding n-gram table only
            FileSpec {
                repo: "unsloth/Qwen4-35B-A3B-GGUF",
                path: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                size: 11_520_258_240,
                sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                role: Role::Weights,
            },
            // the trained MTP draft head (run sd2u; the only non-derivable drafter file; prep builds the rest from the
            // GGUF and lays this over the untrained head after the sha256 check). Pinned at QWEN4_MTP_HEAD_COMMIT.
            FileSpec {
                repo: "j2ipper/Qwen4-35B-A3B-MTP-draft-head",
                path: "qwen4-35b-a3b-mtp-draft-head.bin",
                size: 69_106_688,
                sha256: "e041722ba57bf77e2022b2cd784a32be3e70a913e7bcb56c3110a48783186c04",
                role: Role::Drafter,
            },
            // the DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55, Apache-2.0;
            // LICENSE kept next to the weights for the notice). Prep moves the three files into <model>/dflash2/ after the
            // sha256 check and writes the DFLASH2 marker; the run config uses DFlash2 only when that marker is valid,
            // else the MTP configuration above (the fallback when the weights are absent).
            FileSpec {
                repo: "RadixArk/Qwen4-35B-A3B-Dflash2",
                path: "model.safetensors",
                size: 790_326_352,
                sha256: "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
                role: Role::Drafter,
            },
            FileSpec {
                repo: "RadixArk/Qwen4-35B-A3B-Dflash2",
                path: "config.json",
                size: 2_072,
                sha256: "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
                role: Role::Drafter,
            },
            FileSpec {
                repo: "RadixArk/Qwen4-35B-A3B-Dflash2",
                path: "LICENSE",
                size: 11_539,
                sha256: "233865af62bb52d7674c43c1478f1744c9022aee9561085296fdfbc7d1b384ea",
                role: Role::Drafter,
            },
            // Qwen4 images: Qwen4's own BF16 projector at the pinned revision. Same
            // qwen3vl_merger architecture as Flash-Next's, its own trained weights, merger output 2048 (= the text width).
            FileSpec {
                repo: "unsloth/Qwen4-35B-A3B-GGUF",
                path: "mmproj-BF16.gguf",
                size: 902_822_144,
                sha256: "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
                role: Role::Vision,
            },
        ],
        prep: Prep::Qwen4Pack,
        // the pack (about 0.77 GB: index + dense; the experts stay in the GGUF), with the drafters also the MTP runtime
        // files (0.30 GB)
        prep_bytes: (GB, 2 * GB),
        desktop_fit: DesktopFit::Yes,
        needs_big_gtt: false,
        min_start_gib: None,
        // lowest MemAvailable at the shipped 256K window with the drafter: 85.4 GiB (the laptop, ship config
        // q4ps-5454303e). TUNE: re-measured with the final drafter (sd2 head) in the ship bundle
        release_free_gib: 85,
        auto_context_gib: 0,
        auto_pack_gib: 0,
        // the 2.0 release build on the Framework Desktop through talus-server: chat 104.3 tok/s (the merge14/15 rows of
        // record); 2K prompt: median of 12 fresh server starts
        chat_tps: 104.3,
        prompt_tps: 1838.8,
        speed_source: SpeedSource::V20FrameworkDesktop,
        // the largest window that validated (operator 12-05 11:21Z)
        context: "256K",
    },
];

/// What setup says about an opt-in drafter before offering it.
pub const OPT_DRAFTER_NOTE: &str =
    "This drafter is not downloaded by default: check its license first.";

/// Talus 2.0: models whose `qwen4exp` engine is compiled for their own shape (CMake `STRATA_GEOMETRY`, cargo feature
/// `qwen4_35b`) run a second `talus-cli` + `libtalus_kernels.so` pair from this subdirectory of `bin/` (release tarball
/// and install.sh put it there). Every other model runs the programs in `bin/` itself.
pub const GEOMETRY_DIRS: &[(&str, &str)] = &[("qwen4-35b-a3b", "qwen4")];

/// The `bin/` subdirectory of a model's engine programs (see [`GEOMETRY_DIRS`]), or None for `bin/` itself.
pub fn geometry_dir(id: &str) -> Option<&'static str> {
    GEOMETRY_DIRS
        .iter()
        .find(|(m, _)| *m == id)
        .map(|(_, d)| *d)
}

pub fn get(id: &str) -> Option<&'static ModelInstall> {
    MODELS.iter().find(|m| m.id == id)
}

/// Accepts a model id, a 1-based index into `MODELS`, or a short name ("27b", "glm", "mimo", "laguna", "next").
pub fn resolve(token: &str) -> Option<&'static ModelInstall> {
    let t = token.trim().to_ascii_lowercase();
    if t.is_empty() {
        return None;
    }
    if let Ok(i) = t.parse::<usize>() {
        return MODELS.get(i.checked_sub(1)?);
    }
    if let Some(m) = get(&t) {
        return Some(m);
    }
    let short = |m: &ModelInstall| -> &'static [&'static str] {
        match m.id {
            "qwen3.8-27b" => &["27b", "qwen27b", "q27"],
            "qwen3.8-flash-next" => &["next", "flash-next", "flashnext", "fn"],
            "glm-5.3-flash" => &["glm"],
            "mimo-v2.6-flash" => &["mimo"],
            "laguna-s-2.1" => &["laguna"],
            "deepseek-v4.1-flash" => &["ds", "ds41", "deepseek", "dsv4"],
            "qwen4-35b-a3b" => &["qwen4", "q4", "35b", "qwen4-35b"],
            _ => &[],
        }
    };
    MODELS.iter().find(|m| short(m).contains(&t.as_str()))
}

/// Parse "1,3", "glm mimo" or "all".
pub fn parse_list(s: &str) -> Result<Vec<&'static ModelInstall>, String> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("all") {
        return Ok(MODELS.iter().collect());
    }
    let mut out: Vec<&'static ModelInstall> = Vec::new();
    for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        let m = resolve(tok).ok_or_else(|| format!("unknown model: {tok}"))?;
        if !out.iter().any(|o| o.id == m.id) {
            out.push(m);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_manifest_model_is_in_the_catalog_and_back() {
        for m in MODELS {
            assert_eq!(m.spec().id, m.id);
            assert_eq!(m.main_file().role, Role::Weights);
            for f in m.files {
                assert_eq!(f.sha256.len(), 64, "{}", f.path);
                assert!(f
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
                assert!(f.size > 0);
            }
        }
        for s in talus_presets::MODELS {
            assert!(
                get(s.id).is_some(),
                "catalog model {} has no download manifest",
                s.id
            );
        }
    }

    #[test]
    fn shards_are_complete_and_in_order() {
        for m in MODELS {
            let w: Vec<_> = m.weights().map(|f| f.local_name()).collect();
            if w.len() > 1 {
                for (i, name) in w.iter().enumerate() {
                    let tag = format!("-{:05}-of-{:05}.gguf", i + 1, w.len());
                    assert!(name.ends_with(&tag), "{name} should end with {tag}");
                }
            }
        }
    }

    #[test]
    fn choices_pick_files() {
        let q = get("qwen3.8-27b").unwrap();
        let d = Choices::default();
        let names: Vec<_> = q
            .selected_files(&d)
            .iter()
            .map(|f| f.local_name())
            .collect();
        assert!(names.contains(&"mtp-Qwen3.8-27B-Q4_0.gguf"));
        // v0.1.2: the v3 4-bit prompt sidecar is a default download; the Fast tier stays opt-in
        assert!(names.contains(&"Qwen3.8-27B-UD-IQ4_XS.w4i"));
        assert!(!names.iter().any(|n| n.ends_with(".fast.w4i")));
        let no_w4 = Choices { w4i: false, ..d };
        assert!(!q
            .selected_files(&no_w4)
            .iter()
            .any(|f| f.local_name().ends_with(".w4i")));
        let no_draft = Choices {
            drafters: false,
            w4i: false,
            vision: false,
            ..d
        };
        assert_eq!(q.selected_files(&no_draft).len(), 1);
        // Talus 2.0: the vision projector is a default download (931,146,432 bytes) on top of the text files
        assert_eq!(
            q.selected_files(&Choices {
                vision: true,
                ..no_draft
            })
            .len(),
            2
        );
        let tv = Choices { vision: false, ..d };
        assert_eq!(q.download_bytes(&d) - q.download_bytes(&tv), 931_146_432);
        // without the projector: about 17 GB with drafters plus the 2.2 GB sidecar (unchanged since v0.1.2)
        let gb = q.download_bytes(&Choices {
            vision: false,
            ..no_w4
        }) as f64
            / 1e9;
        assert!((16.0..18.0).contains(&gb), "{gb}");
        let gb = q.download_bytes(&tv) as f64 / 1e9;
        assert!((18.0..20.5).contains(&gb), "{gb}");
    }

    #[test]
    fn laguna_dflash_is_default() {
        // talus#53 (v0.1.2): the DFlash drafter comes with the drafters (on by default); drafters off leaves it out
        let l = get("laguna-s-2.1").unwrap();
        let d = Choices::default();
        assert!(l
            .selected_files(&d)
            .iter()
            .any(|f| f.local_name() == "laguna-s-2.1-dflash-Q8_0.gguf"));
        assert!(!MODELS.iter().any(|m| m.has_role(Role::DrafterOptIn)));
        let off = Choices {
            drafters: false,
            ..d
        };
        assert_eq!(
            l.selected_files(&off).len(),
            3,
            "drafters off: the weights only"
        );
        assert_eq!(rocm_version(), "10.2.0a20261014");
        assert_eq!(
            parse_rocm_version("# c\n\n  10.1.0 \n# x\n"),
            Some("10.1.0")
        );
        assert_eq!(parse_rocm_version("# only comments\n"), None);
    }

    #[test]
    fn resolve_names() {
        assert_eq!(resolve("1").unwrap().id, "qwen3.8-27b");
        assert_eq!(resolve("glm").unwrap().id, "glm-5.3-flash");
        assert_eq!(resolve("MiMo-V2.6-Flash").unwrap().id, "mimo-v2.6-flash");
        assert_eq!(resolve("6").unwrap().id, "deepseek-v4.1-flash");
        assert_eq!(resolve("ds").unwrap().id, "deepseek-v4.1-flash");
        assert_eq!(resolve("7").unwrap().id, "qwen4-35b-a3b");
        assert_eq!(resolve("qwen4").unwrap().id, "qwen4-35b-a3b");
        assert!(resolve("8").is_none());
        assert!(resolve("0").is_none());
        let l = parse_list("1, laguna 1").unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(parse_list("all").unwrap().len(), 7);
        assert!(parse_list("llama").is_err());
    }

    #[test]
    fn flash_next_vision_projector_is_pinned_and_default() {
        let m = get("qwen3.8-flash-next").unwrap();
        let v = m
            .file(Role::Vision)
            .expect("Flash-Next has a vision projector");
        assert_eq!(v.local_name(), "mmproj-BF16.gguf");
        assert_eq!(v.size, 907_542_944);
        assert_eq!(
            v.sha256,
            "2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355"
        );
        assert_eq!(v.revision(), "766911a6b7369840a91dbcd95f9f997acaab6cd6");
        let d = Choices::default();
        assert!(m.selected_files(&d).iter().any(|f| f.role == Role::Vision));
        let off = Choices { vision: false, ..d };
        assert!(!m
            .selected_files(&off)
            .iter()
            .any(|f| f.role == Role::Vision));
        assert_eq!(m.download_bytes(&d) - m.download_bytes(&off), 907_542_944);
        // Flash-Next, the 27B and Qwen4-35B-A3B have one
        let with: Vec<&str> = MODELS
            .iter()
            .filter(|m| m.has_role(Role::Vision))
            .map(|m| m.id)
            .collect();
        assert_eq!(
            with,
            vec!["qwen3.8-27b", "qwen3.8-flash-next", "qwen4-35b-a3b"]
        );
        let q4 = get("qwen4-35b-a3b").unwrap().file(Role::Vision).unwrap();
        assert_eq!(
            (q4.size, q4.sha256),
            (
                902_822_144,
                "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"
            )
        );
        assert_eq!(q4.revision(), "85a51187d937d87d799be9a10fa30732ee31432c");
        let q = get("qwen3.8-27b").unwrap().file(Role::Vision).unwrap();
        assert_eq!(
            (q.size, q.sha256),
            (
                931_146_432,
                "83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53"
            )
        );
        assert_eq!(q.revision(), "4ca720788d1e01f1bff70c033e0d0028fd02e502");
        // an install saved before 2.0 (no `vision` key) reads as vision on
        let old: Choices = serde_json::from_str(
            r#"{"drafters":true,"w4i":true,"w4i_fast":false,"opt_drafter":false}"#,
        )
        .unwrap();
        assert!(old.vision);
    }
}

//! Tiered expert store, host side.
//!
//! Routed MoE experts live in a fixed slot pool; the rest stay on NVMe and are read on demand with O_DIRECT.
//! The device remaps router ids to slot ids (`slot_of`) and only waits when a layer misses. This crate holds
//! everything that runs on the CPU:
//!
//! * [`layout`]: the model's expert tensors (per layer, per part) and the slot classes: layers whose
//!   gate/up/down part sizes are identical share one class, so the unchanged expert kernels see an ordinary
//!   `[n_slots × expert]` tensor per class and part.
//! * [`arc`]: one global ARC over (layer, expert) items, with class-constrained eviction and pins.
//! * [`store`]: the slot pool, the `slot_of` remap table (the device mirror), demand admission, the prefill
//!   bypass (no admission, no recency), staging for prefill streaming and spare-slot prefetch.
//! * [`ring`]: the device↔host miss-ring protocol (host service + a mock device that mirrors the HIP side).
//! * [`reader`]: io_uring O_DIRECT reads (raw syscalls) with a pread fallback behind one trait, aligned bounce
//!   buffers for the unaligned head/tail of GGUF tensors.
//! * [`warm`]: warm-start persistence of the ARC lists.
//! * [`plan`]: resident prefix + pool budget under a free-memory floor.
//! * [`trace`] / [`sim`]: replay of the recorded NVX1 routing traces (GLM, DeepSeek) through the real store.
//!
//! Exact by construction: the store only changes *where* an expert's bytes live, never the bytes or the ids'
//! order, so outputs stay bitwise identical to the resident engine.

pub mod arc;
pub mod layout;
pub mod plan;
pub mod reader;
pub mod ring;
pub mod sim;
pub mod store;
pub mod trace;
pub mod warm;

pub use arc::{ArcError, ArcPolicy, ArcSnapshot};
pub use layout::{ClassGrouping, ClassSpec, LayerSpec, Layout, PartSpec};
pub use plan::{plan_memory, MemPlan, MemPlanIn};
pub use store::{ExpertStore, LayerOut, Load, LoadKind, StoreConfig, StoreStats};

/// Sentinel for "no slot / no key".
pub const NIL: u32 = u32::MAX;

/// Errors of the store and its I/O.
#[derive(Debug)]
pub enum StoreError {
    /// Every candidate victim of the class is pinned (in-flight layer or loading): the pool is too small.
    AllPinned { class: u16 },
    /// No staging/spare slot left in the class (prefill chunk touches more cold experts than staging holds).
    StagingFull { class: u16 },
    /// Unknown layer index or expert id.
    BadId { layer: u16, expert: u16 },
    /// Inconsistent layout or configuration.
    Config(String),
    /// Warm-start file does not belong to this layout or is corrupt.
    Warm(String),
    /// A read failed (the store fails closed: the request must be aborted).
    Io(std::io::Error),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::AllPinned { class } => {
                write!(f, "xstore: every victim in class {class} is pinned")
            }
            StoreError::StagingFull { class } => {
                write!(f, "xstore: staging exhausted in class {class}")
            }
            StoreError::BadId { layer, expert } => {
                write!(f, "xstore: bad id layer {layer} expert {expert}")
            }
            StoreError::Config(s) => write!(f, "xstore: config: {s}"),
            StoreError::Warm(s) => write!(f, "xstore: warm start: {s}"),
            StoreError::Io(e) => write!(f, "xstore: read failed: {e}"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        StoreError::Io(e)
    }
}

impl From<ArcError> for StoreError {
    fn from(e: ArcError) -> Self {
        match e {
            ArcError::AllPinned { class } => StoreError::AllPinned { class },
        }
    }
}

pub type Result<T> = std::result::Result<T, StoreError>;

/// Small deterministic PRNG (xorshift64*) for tests, property checks and the benchmark (no external crates).
#[derive(Clone, Debug)]
pub struct XorShift(pub u64);

impl XorShift {
    pub fn new(seed: u64) -> Self {
        XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `0..n` (n > 0).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

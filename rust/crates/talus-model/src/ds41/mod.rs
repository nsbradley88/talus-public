//! DeepSeek V4.1 Flash (`deepseek41`) model adapter, phase 1 (UD-IQ1_M) / phase 2 (IQ2_XS). Extends the GLM engine
//! family (mHC, latent MQA + sparse FA, indexer, routed experts with ids); see
//! M1 (this module so far): hyper-parameters, the 6-part a4096 weights map,
//! chat encoding through `deepseek-recipe`, and CPU single-op references for the M2 parity harness.

pub mod attn_ref;
pub mod cli;
pub mod deq;
pub mod dspark;
pub mod encoding;
pub mod engine;
pub mod engram;
pub mod ffi;
pub mod hparams;
pub mod moe;
pub mod pld;
pub mod profile;
pub mod refops;
pub mod serve;
pub mod upload;
pub mod weights;
pub mod xs;

#[cfg(test)]
mod parity;
#[cfg(test)]
mod tests;

pub use hparams::{AttnKind, Ds41Hparams, ARCH_NAME};
pub use upload::{expert_layout, ids_ver, upload_experts, DevExperts, ExpLayout};
pub use weights::{is_ds41_gguf, Ds41Catalog, LayerMap, Role, TensorLoc};

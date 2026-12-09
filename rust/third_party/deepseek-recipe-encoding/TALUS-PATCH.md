# deepseek-recipe-encoding 0.2.0, vendored for Talus

Source: crates.io `deepseek-recipe-encoding` 0.2.0 (repository https://github.com/deepseek-ai/deepseek-recipe),
licence MIT (`LICENSE`, Copyright (c) 2026 DeepSeek). `.crate` sha256
`136e9554e91dc94beeb9dfa60e9955db1d1b0a4661429c626a2c6ff2c0f74d45`. Its dependency `deepseek-recipe-core` 0.2.0 (MIT) is
used unmodified from crates.io.

Why vendored: upstream depends on `tokenizers` 0.23 with the `http` feature always on, which pulls hf-hub, ureq/rustls,
onig (C) and esaxx (C++) and licences outside Talus's cargo-deny allow list (MPL-2.0, CDLA-Permissive-2.0). Talus
tokenizes with its own byte-level BPE (`talus-text`, token-identical to llama.cpp on the DeepSeek V4.1 vocabulary).

Changes (nothing else is modified; prompt rendering is byte-for-byte upstream):
1. `src/tokenizer.rs`: `PromptTokenizer` (the `tokenizers`-crate implementation of `TokenizerEncoder`) removed; the
   `TokenizerEncoder` trait and its `Arc<T>` impl are kept. `src/lib.rs` re-exports only the trait.
2. `src/v4/mod.rs`: the one `tracing::warn!` (invalid tool-call arguments JSON) dropped; the test that loads the
   upstream `static/tokenizers/v41/tokenizer.json` (not shipped in the .crate) removed with its helper.
3. `Cargo.toml` written for the Talus workspace (no `tokenizers`, no `tracing`).

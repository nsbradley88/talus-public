//! Every file under the install prefix that setup's run configs and preparation steps read, for every model in the
//! manifest and both drafter choices: the binaries and libraries (`bin/...`), the data files (`data/...`) and the
//! preparation tools (`tools/...`). The release verify step lists them from the shipped talus-setup
//! (`talus-setup release-refs <unpacked tarball>`) and fails when one is missing, so a side file left out of
//! `scripts/release/side-files.txt` fails the build, not a user's install (lead 2026-12-05: R17, the Qwen4 files).

use crate::config::{run_config, Ctx};
use crate::exec::Exec;
use crate::manifest::{Choices, Prep, MODELS};
use crate::paths::Paths;
use crate::state::SetupState;
use std::collections::BTreeSet;
use std::path::Path;

/// The paths (relative to `prefix`) the run configs and a dry-run preparation of every manifest model reference.
/// `prefix` doubles as the source tree, so a file is listed whether or not it is present.
pub fn release_refs(prefix: &Path) -> Result<Vec<String>, String> {
    let home = std::env::temp_dir().join(format!(
        "talus-refs-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let mut paths = Paths::under(&home);
    paths.data = prefix.to_path_buf();
    let mut st = SetupState::new(&paths, prefix.to_path_buf(), None);
    st.models_dir = home.join("models");
    let pre = format!("{}/", prefix.display());
    let mut out = BTreeSet::new();
    let mut scan = |s: &str| {
        for tok in s.split(|c: char| c.is_whitespace() || "\"'=,:;()[]{}".contains(c)) {
            if let Some(r) = tok.strip_prefix(&pre) {
                let r = r.trim_end_matches('/');
                // only what the release ships: setup's own pyenv/ and the models directory are made at install time
                let shipped = r == "bin"
                    || r.starts_with("bin/")
                    || r.starts_with("data/")
                    || r.starts_with("tools/");
                if shipped {
                    out.insert(r.to_string());
                }
            }
        }
    };
    let mut err = None;
    for m in MODELS {
        for drafters in [true, false] {
            let ch = Choices {
                drafters,
                ..Choices::default()
            };
            let c = Ctx::new(&st, &paths, m.id, None);
            scan(&run_config(m, &ch, &c).to_string());
            let x = Exec::new(true);
            let r = match m.prep {
                Prep::None => Ok(()),
                Prep::FlashNextPack => crate::prepare::prepare_flash_next(&x, &paths, &st, m, &ch),
                Prep::Qwen4Pack => crate::prepare::prepare_qwen4(&x, &paths, &st, m, &ch),
            };
            if let Err(e) = r {
                err.get_or_insert(format!(
                    "{} (drafters {drafters}): dry-run preparation: {e}",
                    m.id
                ));
            }
            for a in x.actions() {
                scan(&a);
            }
        }
    }
    std::fs::remove_dir_all(&home).ok();
    match err {
        Some(e) => Err(e),
        None => Ok(out.into_iter().collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refs() -> Vec<String> {
        let p = crate::testutil::tempdir("refs");
        let r = release_refs(&p).unwrap();
        std::fs::remove_dir_all(p).ok();
        r
    }

    #[test]
    fn release_refs_cover_the_engines_data_files_and_tools() {
        let r = refs();
        for want in [
            "bin/talus-cli",
            "bin/qwen4/talus-cli",
            "bin/qwen4",
            "data/expert-profile.bin",
            "data/expert-profile-qwen4-35b.bin",
            "data/dv-encode-51068.bin",
            "tools/iq_pack.py",
            "tools/mtp_rt_gguf.py",
            "tools/mtp_native_experts.py",
        ] {
            assert!(r.iter().any(|x| x == want), "{want} not listed: {r:#?}");
        }
        // nothing outside the shipped layout (a model file or a temp dir would be a scan bug)
        for x in &r {
            assert!(
                x.starts_with("bin") || x.starts_with("data/") || x.starts_with("tools/"),
                "unexpected ref {x}"
            );
        }
    }

    /// Every data file and tool setup references is in scripts/release/side-files.txt, which the release build copies
    /// into the tarball (and verify-tarball.sh checks again from the shipped binary).
    #[test]
    fn every_referenced_side_file_is_in_side_files_txt() {
        let sf =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts/release/side-files.txt");
        let listed: BTreeSet<String> = std::fs::read_to_string(&sf)
            .unwrap()
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(String::from)
            .collect();
        let missing: Vec<String> = refs()
            .into_iter()
            .filter(|x| (x.starts_with("data/") || x.starts_with("tools/")) && !listed.contains(x))
            .collect();
        assert!(
            missing.is_empty(),
            "referenced by setup but not in side-files.txt: {missing:?}"
        );
    }
}

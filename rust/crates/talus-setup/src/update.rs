//! `talus update`: fetch the new release, rebuild, migrate the run configs, restart the service, run the doctor.
//!
//! The build itself is install.sh's (`install.sh --build-only`), so there is one build recipe. When the operator
//! publishes prebuilt binaries, install.sh takes them instead of compiling (`TALUS_PREBUILT_URL`).

use crate::exec::Exec;
use crate::paths::Paths;
use crate::state::{SetupState, STATE_VERSION};
use crate::ui::{self, Prompter};
use std::process::Command;

#[derive(Clone, Debug, Default)]
pub struct Args {
    pub yes: bool,
    pub dry_run: bool,
    /// Only say whether an update exists.
    pub check: bool,
    /// Rebuild even without new commits.
    pub rebuild: bool,
}

fn git(src: &std::path::Path, args: &[&str]) -> Result<String, String> {
    let o = Command::new("git")
        .arg("-C")
        .arg(src)
        .args(args)
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if o.status.success() {
        Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&o.stderr).trim().to_string())
    }
}

/// The newest `vX.Y.Z` tag in `git ls-remote --tags --refs` output (release candidates and other tags left out).
pub fn newest_release_tag(ls_remote: &str) -> Option<String> {
    ls_remote
        .lines()
        .filter_map(|l| l.split("refs/tags/").nth(1))
        .filter_map(|t| {
            let v: Vec<u32> = t
                .strip_prefix('v')?
                .split('.')
                .map(|x| x.parse().ok())
                .collect::<Option<_>>()?;
            (v.len() == 3).then(|| ((v[0], v[1], v[2]), t.to_string()))
        })
        .max()
        .map(|(_, t)| t)
}

/// A source installed from a release tag (install.sh clones the tag of the binaries, talus#50 A3): move it to the
/// newest release tag. Returns Ok(false) when it is already there.
fn update_tag_checkout(
    x: &Exec,
    p: &mut Prompter,
    src: &std::path::Path,
    check: bool,
) -> Result<bool, String> {
    let current = git(src, &["describe", "--tags", "--exact-match", "HEAD"]).unwrap_or_default();
    let tags = git(src, &["ls-remote", "--tags", "--refs", "origin", "v*"])?;
    let Some(latest) = newest_release_tag(&tags) else {
        ui::say("No release tag found upstream; Talus stays as it is.");
        return Ok(false);
    };
    if latest == current {
        ui::say(&format!("Talus is up to date ({current})."));
        return Ok(false);
    }
    ui::say(&format!(
        "New release: {} -> {latest}",
        if current.is_empty() {
            "this checkout"
        } else {
            &current
        }
    ));
    if check {
        ui::say("Update with `talus update`.");
        return Ok(false);
    }
    if !p.confirm(
        "Update now (fetch the release, rebuild, migrate configs)?",
        true,
    ) {
        return Ok(false);
    }
    let dirty = git(src, &["status", "--porcelain", "--untracked-files=no"]).unwrap_or_default();
    if !dirty.is_empty() {
        return Err(format!(
            "{} has local changes; nothing was updated. Commit or stash them (git -C {} stash), then run again.",
            src.display(),
            src.display()
        ));
    }
    let s = src.display().to_string();
    x.run(
        &[
            "git".into(),
            "-C".into(),
            s.clone(),
            "fetch".into(),
            "--quiet".into(),
            "--depth".into(),
            "1".into(),
            "origin".into(),
            "tag".into(),
            latest.clone(),
        ],
        "get the new release",
    )?;
    x.run(
        &[
            "git".into(),
            "-C".into(),
            s,
            "checkout".into(),
            "--quiet".into(),
            latest.clone(),
        ],
        "switch the source to it",
    )?;
    Ok(true)
}

/// Build and install the binaries from `st.src` with install.sh.
pub fn rebuild(x: &Exec, paths: &Paths, st: &SetupState) -> Result<(), String> {
    let script = st.src.join("install.sh");
    let mut a = vec!["env".to_string()];
    if let Some(r) = &st.rocm_sdk {
        a.push(format!("ROCM_SDK={}", r.display()));
    }
    a.push(format!("TALUS_HOME={}", paths.data.display()));
    a.extend([
        "sh".to_string(),
        script.display().to_string(),
        "--build-only".to_string(),
        "--src".to_string(),
        st.src.display().to_string(),
    ]);
    x.run(
        &a,
        "build the kernel library and the Rust programs, install them",
    )
}

/// Bring setup.json and the run configs up to this version (configs are regenerated; changed ones are backed up).
pub fn migrate(x: &Exec, paths: &Paths, st: &mut SetupState) -> Result<(), String> {
    if st.version < STATE_VERSION {
        st.version = STATE_VERSION;
    }
    let (_, stamp) = crate::wizard::now_stamp();
    crate::wizard::write_configs(x, paths, st, &stamp)?;
    if st.service && paths.unit_file().exists() {
        x.write(
            &paths.unit_file(),
            &crate::service::unit_text(paths),
            0o644,
            "systemd user service",
        )
        .map_err(|e| e.to_string())?;
    }
    if !x.dry_run {
        st.save(paths).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// What `talus update` says when there is no setup state: after `install.sh --no-setup` the programs are installed but
/// nothing is set up yet, so the next step is `talus setup`, not the one-liner.
pub fn no_setup_message(paths: &Paths) -> &'static str {
    if paths.bin().join("talus-setup").exists() {
        "Talus is installed but not set up yet: run `talus setup` (then `talus update` works)"
    } else {
        "no setup found: install with the one-liner first (see README, Easy install)"
    }
}

pub fn run(a: Args) -> i32 {
    let paths = Paths::from_env();
    ui::header(if a.dry_run {
        "update (dry run)"
    } else {
        "update"
    });
    let mut st = match SetupState::load(&paths) {
        Ok(Some(s)) => s,
        Ok(None) => {
            ui::error(no_setup_message(&paths));
            return 1;
        }
        Err(e) => {
            ui::error(&e);
            return 1;
        }
    };
    let x = Exec::new(a.dry_run);
    let mut p = Prompter::new(a.yes);
    let src = st.src.clone();
    let head = match git(&src, &["rev-parse", "HEAD"]) {
        Ok(h) => h,
        Err(_) => {
            ui::error(&format!(
                "{} is not a git checkout: run the install one-liner again to get a fresh copy",
                src.display()
            ));
            return 1;
        }
    };
    ui::say("Checking for a new release ...");
    // a release-tag checkout (detached HEAD, install.sh's default): follow the release tags, not a branch
    if git(&src, &["symbolic-ref", "-q", "HEAD"]).is_err() {
        match update_tag_checkout(&x, &mut p, &src, a.check) {
            Ok(true) => {}
            Ok(false) if !a.rebuild || a.check => return 0,
            Ok(false) => {}
            Err(e) => {
                ui::error(&e);
                return 1;
            }
        }
        ui::say(&ui::bold("Building"));
        if let Err(e) = rebuild(&x, &paths, &st) {
            ui::error(&e);
            return 1;
        }
        return finish_update(&x, &mut p, &paths, &mut st, &a);
    }
    if let Err(e) = git(&src, &["fetch", "--quiet", "origin"]) {
        ui::error(&format!("git fetch failed: {e}"));
        return 1;
    }
    let upstream = git(&src, &["rev-parse", "@{u}"]).unwrap_or_else(|_| head.clone());
    let behind: Vec<String> = git(&src, &["log", "--oneline", "HEAD..@{u}"])
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect();
    if behind.is_empty() {
        ui::say(&format!(
            "Talus is up to date ({}).",
            &head[..12.min(head.len())]
        ));
        if a.check || !a.rebuild {
            return 0;
        }
    } else {
        ui::say(&format!(
            "{} new commit(s): {} -> {}",
            behind.len(),
            &head[..12.min(head.len())],
            &upstream[..12.min(upstream.len())]
        ));
        for l in behind.iter().take(10) {
            ui::note(l);
        }
        if a.check {
            ui::say("Update with `talus update`.");
            return 0;
        }
        if !p.confirm("Update now (pull, rebuild, migrate configs)?", true) {
            return 0;
        }
        let dirty =
            git(&src, &["status", "--porcelain", "--untracked-files=no"]).unwrap_or_default();
        if !dirty.is_empty() {
            ui::error(&format!(
                "{} has local changes; nothing was updated. Commit or stash them (git -C {} stash), then run again.",
                src.display(),
                src.display()
            ));
            return 1;
        }
        if let Err(e) = x.run(
            &[
                "git".into(),
                "-C".into(),
                src.display().to_string(),
                "pull".into(),
                "--ff-only".into(),
                "--quiet".into(),
            ],
            "get the new release",
        ) {
            ui::error(&e);
            return 1;
        }
    }
    ui::say(&ui::bold("Building"));
    if let Err(e) = rebuild(&x, &paths, &st) {
        ui::error(&e);
        return 1;
    }
    finish_update(&x, &mut p, &paths, &mut st, &a)
}

/// After the build: the NEW version does the rest (migrating configs and checking the result are its business).
fn finish_update(x: &Exec, p: &mut Prompter, paths: &Paths, st: &mut SetupState, a: &Args) -> i32 {
    let new = paths.bin().join("talus-setup");
    if a.dry_run || !new.exists() {
        return post_update(x, p, paths, st, a.dry_run);
    }
    let mut cmd = Command::new(&new);
    cmd.arg("migrate");
    if a.yes {
        cmd.arg("--yes");
    }
    match cmd.status() {
        Ok(s) if s.success() => 0,
        Ok(_) => 1,
        Err(e) => {
            ui::error(&format!(
                "cannot run the new version ({e}); run `talus doctor --fix`"
            ));
            1
        }
    }
}

/// `talus migrate` (run by `talus update` with the freshly built binary): configs and unit to this version, a
/// restart of a running server (asked), then the doctor. The doctor's verdict is shown, not the exit code: the update
/// itself succeeded.
/// The selected files of every installed model that are not on disk at all: what a new release added to a model the user already
/// has (2.0: each Qwen3.8 model's vision projector, `mmproj-BF16.gguf`). Files that exist are left alone here (no re-hash of the
/// weights during an update); a damaged file is still `talus doctor`'s job.
pub fn missing_selected_files(
    st: &SetupState,
) -> Vec<(String, &'static crate::manifest::FileSpec)> {
    let mut out = Vec::new();
    for (id, choices) in &st.models {
        let Some(m) = crate::manifest::get(id) else {
            continue;
        };
        let dir = st.model_dir(id);
        for f in m.selected_files(choices) {
            if !crate::prepare::installed_path(&dir, f).exists() {
                out.push((id.clone(), f));
            }
        }
    }
    out
}

/// After the configs are migrated: download what the new release needs for the installed models (the run configs written by
/// `migrate` already refer to these files, so without them a server on the new version would not start). Before the service
/// restart. A failed download is reported and left to `talus doctor`, which names the file and how to fix it.
fn fetch_new_files(x: &Exec, st: &SetupState) {
    let todo = missing_selected_files(st);
    if todo.is_empty() {
        return;
    }
    ui::say(&ui::bold(
        "Downloading files this version needs for your models",
    ));
    let mut cache = Default::default();
    for (id, f) in todo {
        let dir = st.model_dir(&id);
        if x.dry_run {
            ui::dry(&format!(
                "download {} for {} into {}",
                f.local_name(),
                id,
                dir.display()
            ));
            continue;
        }
        let r = crate::download::fetch(
            f,
            &dir,
            &crate::download::FetchOpts {
                quiet: false,
                check_published: true,
            },
            &mut cache,
        );
        if let Err(e) = r {
            ui::error(&format!(
                "{id}: {} not downloaded: {e} (`talus doctor --fix` retries)",
                f.local_name()
            ));
        }
    }
}

pub fn post_update(
    x: &Exec,
    p: &mut Prompter,
    paths: &Paths,
    st: &mut SetupState,
    dry_run: bool,
) -> i32 {
    ui::say(&ui::bold("Migrating configs"));
    if let Err(e) = migrate(x, paths, st) {
        ui::error(&e);
        return 1;
    }
    fetch_new_files(x, st);
    if st.service {
        let active = Command::new("systemctl")
            .args(["--user", "is-active", crate::service::UNIT])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "active")
            .unwrap_or(false);
        let _ = x.run(
            &["systemctl".into(), "--user".into(), "daemon-reload".into()],
            "load the updated service",
        );
        if active
            && p.confirm(
                "Restart the server on the new version (serving pauses while it reloads)?",
                true,
            )
        {
            let _ = x.run(
                &[
                    "systemctl".into(),
                    "--user".into(),
                    "restart".into(),
                    crate::service::UNIT.into(),
                ],
                "restart the server",
            );
        }
    }
    if dry_run {
        return 0;
    }
    ui::say(&ui::good("Updated."));
    println!();
    crate::doctor::run(crate::doctor::Args {
        offline: true,
        ..Default::default()
    });
    0
}

/// Entry point of `talus migrate`.
pub fn run_migrate(yes: bool) -> i32 {
    let paths = Paths::from_env();
    let mut st = match SetupState::load(&paths) {
        Ok(Some(s)) => s,
        Ok(None) => return 0,
        Err(e) => {
            ui::error(&e);
            return 1;
        }
    };
    let x = Exec::new(false);
    let mut p = Prompter::new(yes);
    post_update(&x, &mut p, &paths, &mut st, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_setup_message_points_to_talus_setup_after_a_no_setup_install() {
        let home = crate::testutil::tempdir("upd-nosetup");
        let paths = Paths::under(&home);
        // nothing installed: the one-liner
        assert!(no_setup_message(&paths).contains("one-liner"));
        // `install.sh --no-setup`: the programs are there, setup.json is not
        std::fs::create_dir_all(paths.bin()).unwrap();
        std::fs::write(paths.bin().join("talus-setup"), b"").unwrap();
        let m = no_setup_message(&paths);
        assert!(
            m.contains("run `talus setup`") && !m.contains("one-liner"),
            "{m}"
        );
    }

    #[test]
    fn update_fetches_only_files_new_to_an_installed_model() {
        // an install saved by v0.1.9: Flash-Next with its weights, pack inputs and drafter files on disk, no vision projector
        let home = crate::testutil::tempdir("upd-missing");
        let paths = Paths::under(&home);
        let mut st = SetupState::new(&paths, home.join("src"), None);
        st.models_dir = home.join("models");
        let id = "qwen3.8-flash-next";
        let mut c: crate::manifest::Choices = serde_json::from_str("{\"drafters\": true}").unwrap();
        st.models.insert(id.into(), c);
        let m = crate::manifest::get(id).unwrap();
        let dir = st.model_dir(id);
        std::fs::create_dir_all(&dir).unwrap();
        for f in m.selected_files(&c) {
            if f.role != crate::manifest::Role::Vision {
                std::fs::write(dir.join(f.local_name()), b"x").unwrap();
            }
        }
        // a pre-2.0 state has no "vision" key: it defaults to on, so the projector is now selected and missing
        assert!(c.vision);
        let miss = missing_selected_files(&st);
        assert_eq!(
            miss.len(),
            1,
            "{:?}",
            miss.iter().map(|(_, f)| f.local_name()).collect::<Vec<_>>()
        );
        assert_eq!(miss[0].0, id);
        assert_eq!(miss[0].1.local_name(), "mmproj-BF16.gguf");
        // once it is there, nothing is fetched (existing files are never re-hashed by an update)
        std::fs::write(dir.join("mmproj-BF16.gguf"), b"x").unwrap();
        assert!(missing_selected_files(&st).is_empty());
        // vision turned off: the projector is not wanted
        std::fs::remove_file(dir.join("mmproj-BF16.gguf")).unwrap();
        c.vision = false;
        st.models.insert(id.into(), c);
        assert!(missing_selected_files(&st).is_empty());
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn update_does_not_refetch_a_prepared_dflash2_drafter() {
        // Qwen4 with the default DFlash2 drafter: prep moved its three files into <model>/dflash2/ and wrote the DFLASH2 marker
        let home = crate::testutil::tempdir("upd-dfl2");
        let paths = Paths::under(&home);
        let mut st = SetupState::new(&paths, home.join("src"), None);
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
        // without the marker the moved files count as missing (prep never verified them) ...
        assert_eq!(missing_selected_files(&st).len(), 3);
        // ... with it, nothing is fetched
        std::fs::write(
            d2.join("DFLASH2"),
            format!("dflash2 {}\n", crate::prepare::QWEN4_DFLASH2_FILES[0].2),
        )
        .unwrap();
        assert!(
            missing_selected_files(&st).is_empty(),
            "{:?}",
            missing_selected_files(&st)
                .iter()
                .map(|(_, f)| f.local_name())
                .collect::<Vec<_>>()
        );
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn newest_release_tag_skips_candidates() {
        let out = "a1\trefs/tags/v0.1.0\nb2\trefs/tags/v0.1.10\nc3\trefs/tags/v0.1.2\nd4\trefs/tags/v0.2.0-rc1\ne5\trefs/tags/talus-x\n";
        assert_eq!(newest_release_tag(out).as_deref(), Some("v0.1.10"));
        assert_eq!(newest_release_tag("x\trefs/tags/v1.0-rc\n"), None);
        assert_eq!(newest_release_tag(""), None);
    }

    #[test]
    fn rebuild_goes_through_install_sh() {
        let home = crate::testutil::tempdir("upd");
        let paths = Paths::under(&home);
        let st = SetupState::new(&paths, home.join("src"), Some(home.join("rocm")));
        let x = Exec::new(true);
        rebuild(&x, &paths, &st).unwrap();
        let a = x.actions().join("\n");
        assert!(a.contains("install.sh --build-only --src"), "{a}");
        assert!(a.contains("ROCM_SDK="), "{a}");
        std::fs::remove_dir_all(home).ok();
    }
}

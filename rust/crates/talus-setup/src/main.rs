//! `talus` (installed as a link to this binary): setup, doctor, update, serve.

use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use talus_setup::{doctor, paths::Paths, service, state::SetupState, ui, update, wizard};

const HELP: &str = "\
talus: install, check and update Talus

USAGE
  talus setup   [--advanced] [--yes] [--dry-run] [--allow-system-changes]
                [--models LIST | --add LIST | --remove LIST] [--models-dir DIR]
                [--port N] [--lan] [--no-start] [--service | --no-service] [--force]
                [--opt-in-drafters]  (opt-in drafters; none today: Laguna's DFlash drafter is a default since 0.1.2)
                [--no-power-profile] (leave the ACPI platform profile alone)
  talus doctor  [--fix] [--yes] [--report] [--deep] [--offline] [--dry-run] [--allow-system-changes]
                [--no-power-profile]
  talus hw      the hardware report only (read-only)
  talus update  [--check] [--rebuild] [--yes] [--dry-run]
  talus serve   run the server on the installed models in this terminal (what the service runs)
  talus start   [--no-wait]  start the server: the user service if installed, else in the background
                (log: ~/.local/state/talus/server.log); waits until it answers
  talus stop    stop it (the service, or the background server setup or `talus start` started; waits up to 90 s)
  talus status  running or not, how it was started, pid, port, model and health (exit 3 when not running)
  talus tui     open the dashboard (talus-tui)
  talus fetch   MODEL FILE... [--dir DIR]   download single model files (resumable, verified)

LIST is model numbers, ids or short names, comma-separated: 1,5  or  27b,laguna  or  all.
  1 qwen3.8-27b   2 qwen3.8-flash-next   3 glm-5.3-flash   4 mimo-v2.6-flash   5 laguna-s-2.1

--yes takes every default without asking, except the user service (the server starting at every login):
without a person at the terminal it is installed only with --service. Boot settings (kernel parameters) change only after you type
\"yes\", or with --yes --allow-system-changes. Nothing ever reboots by itself.
On Strix Halo, setup offers the \"performance\" ACPI platform profile Talus is measured with (default yes, so
--yes takes it; it needs sudo and is kept across reboots). --no-power-profile skips it.
--dry-run prints every action instead of doing it.
HF_TOKEN (optional) raises Hugging Face rate limits; it is never printed or stored.
";

fn need_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("{flag} needs a value"))
}

fn parse_setup(args: Vec<String>) -> Result<wizard::Args, String> {
    let mut a = wizard::Args::default();
    let mut it = args.into_iter();
    while let Some(f) = it.next() {
        match f.as_str() {
            "--advanced" => a.advanced = true,
            "--yes" | "-y" => a.yes = true,
            "--dry-run" | "-n" => a.dry_run = true,
            "--allow-system-changes" => a.allow_system_changes = true,
            "--models" => a.models = Some(need_value(&mut it, &f)?),
            "--add" => a.add = Some(need_value(&mut it, &f)?),
            "--remove" => a.remove = Some(need_value(&mut it, &f)?),
            "--models-dir" => a.models_dir = Some(PathBuf::from(need_value(&mut it, &f)?)),
            "--src" => a.src = Some(PathBuf::from(need_value(&mut it, &f)?)),
            "--rocm-sdk" => a.rocm_sdk = Some(PathBuf::from(need_value(&mut it, &f)?)),
            "--port" => {
                a.port = Some(
                    need_value(&mut it, &f)?
                        .parse()
                        .map_err(|_| "--port takes a number")?,
                )
            }
            "--lan" => a.bind_lan = true,
            "--no-start" => a.no_start = true,
            "--no-service" => a.no_service = true,
            "--service" => a.service = true,
            "--no-download" => a.no_download = true,
            "--opt-in-drafters" => a.opt_in_drafters = true,
            "--no-power-profile" => a.no_power_profile = true,
            "--force" => a.force = true,
            other => return Err(format!("unknown option for setup: {other}")),
        }
    }
    Ok(a)
}

fn parse_doctor(args: Vec<String>) -> Result<doctor::Args, String> {
    let mut a = doctor::Args::default();
    for f in args {
        match f.as_str() {
            "--fix" => a.fix = true,
            "--yes" | "-y" => a.yes = true,
            "--report" => a.report = true,
            "--deep" => a.deep = true,
            "--offline" => a.offline = true,
            "--dry-run" | "-n" => a.dry_run = true,
            "--allow-system-changes" => a.allow_system_changes = true,
            "--hw" => a.hw_only = true,
            "--no-power-profile" => a.no_power_profile = true,
            other => return Err(format!("unknown option for doctor: {other}")),
        }
    }
    Ok(a)
}

fn parse_update(args: Vec<String>) -> Result<update::Args, String> {
    let mut a = update::Args::default();
    for f in args {
        match f.as_str() {
            "--yes" | "-y" => a.yes = true,
            "--dry-run" | "-n" => a.dry_run = true,
            "--check" => a.check = true,
            "--rebuild" => a.rebuild = true,
            other => return Err(format!("unknown option for update: {other}")),
        }
    }
    Ok(a)
}

/// `talus fetch MODEL FILE... [--dir DIR]`: single files through the verified downloader.
fn fetch(args: Vec<String>) -> Result<i32, String> {
    use talus_setup::{download, manifest};
    let mut dir: Option<PathBuf> = None;
    let mut rest = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if a == "--dir" {
            dir = Some(PathBuf::from(need_value(&mut it, "--dir")?));
        } else {
            rest.push(a);
        }
    }
    let model = rest
        .first()
        .ok_or("usage: talus fetch MODEL FILE... [--dir DIR]")?;
    let m = manifest::resolve(model).ok_or_else(|| format!("unknown model: {model}"))?;
    let dir = match dir {
        Some(d) => d,
        None => {
            let paths = Paths::from_env();
            SetupState::load(&paths)?
                .map(|s| s.model_dir(m.id))
                .unwrap_or_else(|| paths.default_models().join(m.id))
        }
    };
    let mut cache = Default::default();
    for name in &rest[1..] {
        let f = m
            .files
            .iter()
            .find(|f| f.local_name() == name.as_str())
            .ok_or_else(|| format!("{} has no file {name}", m.id))?;
        let opts = download::FetchOpts {
            quiet: false,
            check_published: true,
        };
        let out = download::fetch(f, &dir, &opts, &mut cache)?;
        ui::say(&format!("{name}: {out:?}, sha256 {}", f.sha256));
    }
    Ok(0)
}

fn serve() -> i32 {
    let paths = Paths::from_env();
    let st = match SetupState::load(&paths) {
        Ok(Some(s)) => s,
        Ok(None) => {
            ui::error("nothing installed yet: run `talus setup`");
            return 1;
        }
        Err(e) => {
            ui::error(&e);
            return 1;
        }
    };
    // F4: without a gfx1151 GPU the server would read the weights for a minute or more and then fail; refuse now
    let sys = talus_setup::probe::probe(std::path::Path::new("/"));
    let skip = std::env::var(talus_setup::checks::SERVE_SKIP_GPU_CHECK).is_ok_and(|v| v == "1");
    if let Some(m) = talus_setup::checks::serve_gpu_refusal(&sys, skip) {
        ui::error(&m);
        return 1;
    }
    let args = match service::server_args(&paths, &st) {
        Ok(a) => a,
        Err(e) => {
            ui::error(&e);
            return 1;
        }
    };
    let _ = std::fs::create_dir_all(&paths.state);
    // v0.1.7 `talus stop`/`status`: the pid survives exec, so it is the server's. The service has systemd's own record.
    let under_systemd = std::env::var_os("INVOCATION_ID").is_some();
    if !under_systemd {
        let _ = std::fs::write(
            talus_setup::lifecycle::pidfile(&paths),
            format!("{}\n", std::process::id()),
        );
    }
    let err = std::process::Command::new(service::server_exe(&paths))
        .args(&args)
        .exec();
    ui::error(&format!(
        "cannot start {}: {err}",
        service::server_exe(&paths).display()
    ));
    1
}

/// v0.1.7 `talus start` / `stop` / `status` (public #11).
fn lifecycle_cmd(cmd: &str, argv: Vec<String>) -> Result<i32, String> {
    use talus_setup::lifecycle as lc;
    let mut wait = true;
    for a in argv {
        match a.as_str() {
            "--no-wait" if cmd == "start" => wait = false,
            other => return Err(format!("unknown option for {cmd}: {other}")),
        }
    }
    let paths = Paths::from_env();
    let st = SetupState::load(&paths)?.ok_or("nothing installed yet: run `talus setup`")?;
    let h = lc::Sys;
    match cmd {
        "status" => {
            println!("{}", lc::status(&h, &paths, &st));
            Ok(if lc::running(&h, &paths, &st) == lc::Running::No {
                3
            } else {
                0
            })
        }
        "stop" => {
            ui::say(&lc::stop(&h, &paths, &st)?);
            Ok(0)
        }
        _ => {
            if wait {
                ui::say("Starting; loading the model takes a few minutes the first time ...");
            }
            ui::say(&ui::good(&lc::start(&h, &paths, &st, wait)?));
            Ok(0)
        }
    }
}

fn main() {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = if argv.is_empty() {
        String::from("help")
    } else {
        argv.remove(0)
    };
    let code = match cmd.as_str() {
        "setup" | "install" => parse_setup(argv).map(wizard::run),
        "doctor" | "check" => parse_doctor(argv).map(doctor::run),
        "hw" | "hardware" => parse_doctor(argv).map(|mut a| {
            a.hw_only = true;
            doctor::run(a)
        }),
        "update" | "upgrade" => parse_update(argv).map(update::run),
        "serve" => Ok(serve()),
        "start" | "stop" | "status" => lifecycle_cmd(&cmd, argv),
        // run by `talus update` with the new binary
        "migrate" => Ok(update::run_migrate(
            argv.iter().any(|a| a == "--yes" || a == "-y"),
        )),
        "fetch" => fetch(argv),
        // release verify (scripts/release/verify-tarball.sh): every file the run configs and preparation read, relative
        // to PREFIX (the unpacked tarball), one "REF <path>" line each; not in the help
        "release-refs" => match argv.first() {
            Some(p) => talus_setup::refs::release_refs(std::path::Path::new(p)).map(|r| {
                for x in r {
                    println!("REF {x}");
                }
                0
            }),
            None => Err("release-refs PREFIX".into()),
        },
        "tui" => {
            let paths = Paths::from_env();
            let err = std::process::Command::new(paths.bin().join("talus-tui"))
                .args(argv)
                .exec();
            Err(format!("cannot start talus-tui: {err}"))
        }
        "help" | "--help" | "-h" => {
            print!("{HELP}");
            Ok(0)
        }
        "version" | "--version" | "-V" => {
            println!("talus-setup {}", env!("CARGO_PKG_VERSION"));
            Ok(0)
        }
        other => Err(format!("unknown command: {other} (try `talus help`)")),
    };
    match code {
        Ok(c) => std::process::exit(c),
        Err(e) => {
            ui::error(&e);
            std::process::exit(2);
        }
    }
}

//! `talus start`, `talus stop`, `talus status` (v0.1.7, public #11).
//!
//! Two ways a server runs after setup: the systemd --user service (`talus.service`, when setup installed it), or a
//! background `talus serve` started by setup (no service). The background start writes a pidfile at
//! `<state>/server.pid` (`talus serve` writes its own pid there, then execs talus-server, so the pid is the server's).
//! Before signalling a pid from that file we check that it still runs our talus-server (`/proc/<pid>/exe`): a stale
//! file, or a pid the kernel has since given to another program, is never signalled. Nothing is killed by name.

use crate::paths::Paths;
use crate::state::SetupState;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long `stop` waits for a background server to exit after SIGTERM (as scripts/talus-serve.sh).
pub const STOP_WAIT_SECS: u64 = 90;

pub fn pidfile(paths: &Paths) -> PathBuf {
    paths.state.join("server.pid")
}

/// The world as `start`/`stop`/`status` see it; tests replace it.
pub trait Host {
    /// `systemctl --user is-active talus.service` (trimmed stdout: active, inactive, failed, activating, ...).
    fn service_active(&self) -> String;
    /// `systemctl --user start|stop talus.service`.
    fn service(&self, verb: &str) -> Result<(), String>;
    /// The executable of a live pid (`/proc/<pid>/exe`), None if no such process.
    fn exe_of(&self, pid: u32) -> Option<PathBuf>;
    /// SIGTERM.
    fn terminate(&self, pid: u32) -> Result<(), String>;
    /// Start `talus serve` in the background (nohup, log appended to `log`); returns its pid (`talus serve` execs
    /// talus-server, so it is the server's pid).
    fn spawn_background(&self, setup_exe: &Path, log: &Path) -> Result<u32, String>;
    /// GET /health on 127.0.0.1:port: Some(body) if it answers 200.
    fn health(&self, port: u16) -> Option<String>;
    fn sleep(&self, d: Duration);
}

/// Who runs the server now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Running {
    Service,
    Background(u32),
    No,
}

/// Read the pidfile and keep the pid only if it is our talus-server.
/// Returns (pid, why-not) so status can say what it found.
pub fn background_pid(h: &dyn Host, paths: &Paths) -> (Option<u32>, Option<String>) {
    let f = pidfile(paths);
    let Ok(s) = std::fs::read_to_string(&f) else {
        return (None, None);
    };
    let Ok(pid) = s.trim().parse::<u32>() else {
        return (None, Some(format!("{} is not a pid", f.display())));
    };
    match h.exe_of(pid) {
        None => (
            None,
            Some(format!("stale pidfile: pid {pid} is not running")),
        ),
        Some(exe) if is_our_server(&exe, paths) => (Some(pid), None),
        Some(exe) => (
            None,
            Some(format!(
                "pid {pid} is now {} (not our talus-server): left alone",
                exe.display()
            )),
        ),
    }
}

/// `/proc/<pid>/exe` of our server: bin/talus-server under the install (a replaced binary reads "... (deleted)").
fn is_our_server(exe: &Path, paths: &Paths) -> bool {
    let want = crate::service::server_exe(paths);
    let s = exe.to_string_lossy();
    let s = s.strip_suffix(" (deleted)").unwrap_or(&s);
    Path::new(s) == want
        || std::fs::canonicalize(&want)
            .map(|w| Path::new(s) == w)
            .unwrap_or(false)
}

pub fn running(h: &dyn Host, paths: &Paths, st: &SetupState) -> Running {
    if st.service
        && matches!(
            h.service_active().as_str(),
            "active" | "activating" | "reloading"
        )
    {
        return Running::Service;
    }
    match background_pid(h, paths).0 {
        Some(p) => Running::Background(p),
        None => Running::No,
    }
}

pub fn stop(h: &dyn Host, paths: &Paths, st: &SetupState) -> Result<String, String> {
    match running(h, paths, st) {
        Running::Service => {
            h.service("stop")?;
            Ok("stopped the talus service".into())
        }
        Running::Background(pid) => {
            h.terminate(pid)?;
            for _ in 0..STOP_WAIT_SECS {
                if h.exe_of(pid).is_none() {
                    let _ = std::fs::remove_file(pidfile(paths));
                    return Ok(format!("stopped the background server (pid {pid})"));
                }
                h.sleep(Duration::from_secs(1));
            }
            Err(format!(
                "the server (pid {pid}) is still running after {STOP_WAIT_SECS} s; it may be finishing a request"
            ))
        }
        Running::No => {
            // a stale file only misleads the next status
            if let (None, Some(_)) = background_pid(h, paths) {
                let _ = std::fs::remove_file(pidfile(paths));
            }
            Ok("not running".into())
        }
    }
}

/// Start the server and wait until /health answers (as setup does: up to 15 minutes, 5 s steps).
pub fn start(h: &dyn Host, paths: &Paths, st: &SetupState, wait: bool) -> Result<String, String> {
    match running(h, paths, st) {
        Running::Service => {
            return Err("already running (talus service); `talus stop` first".into())
        }
        Running::Background(p) => {
            return Err(format!(
                "already running (background, pid {p}); `talus stop` first"
            ))
        }
        Running::No => {}
    }
    if h.health(st.port).is_some() {
        return Err(format!(
            "something already answers on port {}: not started (see `talus status`)",
            st.port
        ));
    }
    let log = paths.state.join("server.log");
    let (how, child) = if st.service {
        h.service("start")?;
        ("service", None)
    } else {
        std::fs::create_dir_all(&paths.state).map_err(|e| e.to_string())?;
        rotate_server_log(paths)?;
        let pid = h.spawn_background(&paths.bin().join("talus-setup"), &log)?;
        ("background", Some(pid))
    };
    if !wait {
        return Ok(format!("started ({how})"));
    }
    for _ in 0..180 {
        if h.health(st.port).is_some() {
            return Ok(format!(
                "started ({how}); the server answers on http://{}:{}/v1",
                st.host, st.port
            ));
        }
        // a server that exited during start will never answer: say so now instead of after 15 minutes
        let gone = match child {
            Some(pid) => h.exe_of(pid).is_none(),
            None => matches!(h.service_active().as_str(), "failed" | "inactive"),
        };
        if gone {
            return Err(match child {
                Some(pid) => format!(
                    "the server (pid {pid}) exited during start; last lines of {}:\n{}",
                    paths.tilde(&log),
                    log_tail(&log, 12)
                ),
                None => "the talus service stopped during start; see `journalctl --user -u talus` and `talus doctor`"
                    .into(),
            });
        }
        h.sleep(Duration::from_secs(5));
    }
    Err(format!(
        "started ({how}) but the server did not answer within 15 minutes; see {} and `talus doctor`",
        paths.tilde(&paths.state)
    ))
}

/// One log per background start: the previous run's server.log moves to server.log.prev (replacing an older one), so what a
/// failed start shows from the log is that start's own output. Used by `talus start` and by setup's own first start.
pub fn rotate_server_log(paths: &Paths) -> Result<(), String> {
    let log = paths.state.join("server.log");
    if log.exists() {
        std::fs::rename(&log, paths.state.join("server.log.prev")).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The last `n` lines of a log file ("(empty)" if there is none).
fn log_tail(p: &Path, n: usize) -> String {
    let s = std::fs::read_to_string(p).unwrap_or_default();
    let lines: Vec<&str> = s.lines().collect();
    let t = lines[lines.len().saturating_sub(n)..].join("\n");
    if t.is_empty() {
        "(empty)".into()
    } else {
        t
    }
}

pub fn status(h: &dyn Host, paths: &Paths, st: &SetupState) -> String {
    let mut out = vec![];
    let health = h.health(st.port);
    match running(h, paths, st) {
        Running::Service => out.push("running: yes (talus service)".to_string()),
        Running::Background(p) => out.push(format!("running: yes (background, pid {p})")),
        Running::No if health.is_some() => out.push(
            "running: something answers on the port, but not a server this install started".into(),
        ),
        Running::No => out.push("running: no".into()),
    }
    if let (None, Some(why)) = background_pid(h, paths) {
        out.push(format!("note: {why}"));
    }
    out.push(format!("port: {} ({})", st.port, st.host));
    match health {
        Some(body) => {
            let v: Option<serde_json::Value> = serde_json::from_str(&body).ok();
            let g = |k: &str| {
                v.as_ref()
                    .and_then(|v| v.get(k))
                    .and_then(|x| x.as_str())
                    .unwrap_or("?")
                    .to_string()
            };
            out.push(format!("model: {}", g("model")));
            out.push(format!("health: {}", g("status")));
        }
        None => out.push("health: no answer".into()),
    }
    out.join("\n")
}

/// The real host.
pub struct Sys;

impl Host for Sys {
    fn service_active(&self) -> String {
        std::process::Command::new("systemctl")
            .args(["--user", "is-active", crate::service::UNIT])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    }
    fn service(&self, verb: &str) -> Result<(), String> {
        let s = std::process::Command::new("systemctl")
            .args(["--user", verb, crate::service::UNIT])
            .status()
            .map_err(|e| format!("systemctl: {e}"))?;
        if s.success() {
            Ok(())
        } else {
            Err(format!(
                "systemctl --user {verb} {} failed",
                crate::service::UNIT
            ))
        }
    }
    fn exe_of(&self, pid: u32) -> Option<PathBuf> {
        std::fs::read_link(format!("/proc/{pid}/exe")).ok()
    }
    fn terminate(&self, pid: u32) -> Result<(), String> {
        // SAFETY: plain kill(2) on a pid verified above to be our talus-server.
        let r = unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
        if r == 0 {
            Ok(())
        } else {
            Err(format!(
                "cannot signal pid {pid}: {}",
                std::io::Error::last_os_error()
            ))
        }
    }
    fn spawn_background(&self, setup_exe: &Path, log: &Path) -> Result<u32, String> {
        let o = std::process::Command::new("sh")
            .args([
                "-c",
                &format!(
                    "nohup '{}' serve >>'{}' 2>&1 </dev/null & echo $!",
                    setup_exe.display(),
                    log.display()
                ),
            ])
            .output()
            .map_err(|e| e.to_string())?;
        let pid = String::from_utf8_lossy(&o.stdout)
            .trim()
            .parse::<u32>()
            .ok();
        match (o.status.success(), pid) {
            (true, Some(p)) => Ok(p),
            _ => Err("could not start the server in the background".into()),
        }
    }
    fn health(&self, port: u16) -> Option<String> {
        match crate::checks::http_get_local(port, "/health", Duration::from_secs(3)) {
            Ok((200, b)) => Some(b),
            _ => None,
        }
    }
    fn sleep(&self, d: Duration) {
        std::thread::sleep(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    struct Fake {
        active: String,
        procs: RefCell<HashMap<u32, PathBuf>>,
        /// pids that exit after SIGTERM (others ignore it)
        obey: bool,
        health: RefCell<Option<String>>,
        calls: RefCell<Vec<String>>,
        /// the spawned server exits at once (no process, no health)
        spawn_dies: bool,
        /// sleeps before a started server answers /health
        slow: std::cell::Cell<u32>,
        /// what service_active says after `systemctl start` (None: keep `active`)
        after_start: Option<String>,
        active_now: RefCell<Option<String>>,
    }
    impl Fake {
        fn new(active: &str) -> Fake {
            Fake {
                active: active.into(),
                procs: RefCell::new(HashMap::new()),
                obey: true,
                health: RefCell::new(None),
                calls: RefCell::new(vec![]),
                spawn_dies: false,
                slow: std::cell::Cell::new(0),
                after_start: None,
                active_now: RefCell::new(None),
            }
        }
    }
    impl Host for Fake {
        fn service_active(&self) -> String {
            self.active_now
                .borrow()
                .clone()
                .unwrap_or_else(|| self.active.clone())
        }
        fn service(&self, verb: &str) -> Result<(), String> {
            self.calls.borrow_mut().push(format!("systemctl {verb}"));
            if verb == "start" {
                match &self.after_start {
                    Some(a) => *self.active_now.borrow_mut() = Some(a.clone()),
                    None => {
                        *self.health.borrow_mut() = Some(r#"{"status":"ok","model":"m"}"#.into())
                    }
                }
            }
            Ok(())
        }
        fn exe_of(&self, pid: u32) -> Option<PathBuf> {
            self.procs.borrow().get(&pid).cloned()
        }
        fn terminate(&self, pid: u32) -> Result<(), String> {
            self.calls.borrow_mut().push(format!("kill {pid}"));
            if self.obey {
                self.procs.borrow_mut().remove(&pid);
            }
            Ok(())
        }
        fn spawn_background(&self, _: &Path, log: &Path) -> Result<u32, String> {
            self.calls.borrow_mut().push("spawn".into());
            if self.spawn_dies {
                // `talus serve` appends to the log, as the real nohup redirection does
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(log)
                    .unwrap();
                f.write_all(b"loading\nhipMalloc: no ROCm-capable device\n")
                    .unwrap();
                return Ok(901);
            }
            self.procs
                .borrow_mut()
                .insert(900, PathBuf::from("/x/talus-server"));
            if self.slow.get() == 0 {
                *self.health.borrow_mut() = Some(r#"{"status":"ok","model":"qwen3.8-27b"}"#.into());
            }
            Ok(900)
        }
        fn health(&self, _: u16) -> Option<String> {
            self.health.borrow().clone()
        }
        fn sleep(&self, _: Duration) {
            self.calls.borrow_mut().push("sleep".into());
            if self.slow.get() > 0 {
                self.slow.set(self.slow.get() - 1);
                if self.slow.get() == 0 {
                    *self.health.borrow_mut() = Some(r#"{"status":"ok","model":"m"}"#.into());
                }
            }
        }
    }

    fn setup(tag: &str, service: bool) -> (Paths, SetupState) {
        let d = crate::testutil::tempdir(tag);
        let p = Paths::under(&d);
        std::fs::create_dir_all(&p.state).unwrap();
        let mut st = SetupState::new(&p, d.join("src"), None);
        st.service = service;
        (p, st)
    }

    #[test]
    fn stale_pidfile_is_not_signalled_and_is_removed() {
        let (p, st) = setup("lc-stale", false);
        std::fs::write(pidfile(&p), "4242\n").unwrap();
        let h = Fake::new("inactive");
        assert_eq!(running(&h, &p, &st), Running::No);
        assert!(status(&h, &p, &st).contains("stale pidfile"));
        assert_eq!(stop(&h, &p, &st).unwrap(), "not running");
        assert!(h.calls.borrow().is_empty());
        assert!(!pidfile(&p).exists());
    }

    #[test]
    fn reused_pid_of_another_program_is_left_alone() {
        let (p, st) = setup("lc-reuse", false);
        std::fs::write(pidfile(&p), "777").unwrap();
        let h = Fake::new("inactive");
        h.procs
            .borrow_mut()
            .insert(777, PathBuf::from("/usr/bin/firefox"));
        assert_eq!(running(&h, &p, &st), Running::No);
        assert!(status(&h, &p, &st).contains("not our talus-server"));
        assert_eq!(stop(&h, &p, &st).unwrap(), "not running");
        assert!(h.calls.borrow().is_empty(), "never signal another program");
        // the file no longer names our server: dropped so the next status is clean; the other program runs on
        assert!(!pidfile(&p).exists());
        assert!(h.exe_of(777).is_some());
    }

    #[test]
    fn background_server_is_stopped_by_pid() {
        let (p, st) = setup("lc-bg", false);
        std::fs::write(pidfile(&p), "555").unwrap();
        let h = Fake::new("inactive");
        h.procs
            .borrow_mut()
            .insert(555, crate::service::server_exe(&p));
        assert_eq!(running(&h, &p, &st), Running::Background(555));
        assert!(stop(&h, &p, &st).unwrap().contains("pid 555"));
        assert_eq!(*h.calls.borrow(), vec!["kill 555"]);
        assert!(!pidfile(&p).exists());
    }

    #[test]
    fn replaced_binary_still_counts_as_ours() {
        let (p, st) = setup("lc-deleted", false);
        std::fs::write(pidfile(&p), "556").unwrap();
        let h = Fake::new("inactive");
        let exe = format!("{} (deleted)", crate::service::server_exe(&p).display());
        h.procs.borrow_mut().insert(556, PathBuf::from(exe));
        assert_eq!(running(&h, &p, &st), Running::Background(556));
    }

    #[test]
    fn stop_reports_a_server_that_ignores_sigterm() {
        let (p, st) = setup("lc-stuck", false);
        std::fs::write(pidfile(&p), "558").unwrap();
        let mut h = Fake::new("inactive");
        h.obey = false;
        h.procs
            .borrow_mut()
            .insert(558, crate::service::server_exe(&p));
        let e = stop(&h, &p, &st).unwrap_err();
        assert!(e.contains("still running after 90 s"));
        assert!(pidfile(&p).exists());
    }

    #[test]
    fn service_path_uses_systemctl_and_never_signals() {
        let (p, st) = setup("lc-svc", true);
        // even with a pidfile of a live server, an active service wins
        std::fs::write(pidfile(&p), "559").unwrap();
        let h = Fake::new("active");
        h.procs
            .borrow_mut()
            .insert(559, crate::service::server_exe(&p));
        assert_eq!(running(&h, &p, &st), Running::Service);
        assert_eq!(stop(&h, &p, &st).unwrap(), "stopped the talus service");
        assert_eq!(*h.calls.borrow(), vec!["systemctl stop"]);
    }

    #[test]
    fn start_uses_the_service_when_installed_else_background() {
        let (p, st) = setup("lc-start-svc", true);
        let h = Fake::new("inactive");
        assert!(start(&h, &p, &st, true).unwrap().contains("(service)"));
        assert_eq!(*h.calls.borrow(), vec!["systemctl start"]);

        let (p, st) = setup("lc-start-bg", false);
        let h = Fake::new("inactive");
        assert!(start(&h, &p, &st, true).unwrap().contains("(background)"));
        assert_eq!(*h.calls.borrow(), vec!["spawn"]);
        assert!(status(&h, &p, &st).contains("model: qwen3.8-27b"));
    }

    #[test]
    fn start_reports_a_server_that_exits_during_start_at_once() {
        // background: the spawned process is gone at the first check -> error with the log tail, no 15-minute wait
        let (p, st) = setup("lc-start-dies", false);
        let mut h = Fake::new("inactive");
        h.spawn_dies = true;
        let e = start(&h, &p, &st, true).unwrap_err();
        assert!(
            e.contains("exited during start") && e.contains("no ROCm-capable device"),
            "{e}"
        );
        assert!(
            !h.calls.borrow().iter().any(|c| c == "sleep"),
            "{:?}",
            h.calls.borrow()
        );
        // service: systemd reports failed -> error at once
        let (p, st) = setup("lc-start-svc-fails", true);
        let mut h = Fake::new("inactive");
        h.after_start = Some("failed".into());
        let e = start(&h, &p, &st, true).unwrap_err();
        assert!(e.contains("service stopped during start"), "{e}");
        // a slow but alive server is still waited for
        let (p, st) = setup("lc-start-slow", false);
        let h = Fake::new("inactive");
        h.slow.set(3);
        assert!(start(&h, &p, &st, true).unwrap().contains("(background)"));
        assert_eq!(h.calls.borrow().iter().filter(|c| *c == "sleep").count(), 3);
        // a slow service that is still activating is waited for too
        let (p, st) = setup("lc-start-svc-slow", true);
        let mut h = Fake::new("inactive");
        h.after_start = Some("activating".into());
        h.slow.set(2);
        assert!(start(&h, &p, &st, true).unwrap().contains("(service)"));
    }

    #[test]
    fn start_shows_only_this_starts_log_and_keeps_the_previous_one() {
        let (p, st) = setup("lc-start-log", false);
        let log = p.state.join("server.log");
        std::fs::write(&log, "OLD RUN: something from yesterday\n").unwrap();
        let mut h = Fake::new("inactive");
        h.spawn_dies = true;
        let e = start(&h, &p, &st, true).unwrap_err();
        assert!(
            e.contains("no ROCm-capable device") && !e.contains("OLD RUN"),
            "{e}"
        );
        assert!(std::fs::read_to_string(p.state.join("server.log.prev"))
            .unwrap()
            .contains("OLD RUN"));
        assert!(!std::fs::read_to_string(&log).unwrap().contains("OLD RUN"));
        // a second start replaces the older .prev with the log of the start before it
        let e2 = start(&h, &p, &st, true).unwrap_err();
        assert!(!e2.contains("OLD RUN"), "{e2}");
        assert!(!std::fs::read_to_string(p.state.join("server.log.prev"))
            .unwrap()
            .contains("OLD RUN"));
    }

    #[test]
    fn start_refuses_when_already_running_or_port_taken() {
        let (p, st) = setup("lc-start-busy", false);
        std::fs::write(pidfile(&p), "560").unwrap();
        let h = Fake::new("inactive");
        h.procs
            .borrow_mut()
            .insert(560, crate::service::server_exe(&p));
        assert!(start(&h, &p, &st, true)
            .unwrap_err()
            .contains("already running"));

        let (p, st) = setup("lc-start-port", false);
        let h = Fake::new("inactive");
        *h.health.borrow_mut() = Some("{}".into());
        assert!(start(&h, &p, &st, true)
            .unwrap_err()
            .contains("already answers"));
        assert!(h.calls.borrow().is_empty());

        let (p, st) = setup("lc-start-svc-up", true);
        let h = Fake::new("active");
        assert!(start(&h, &p, &st, true)
            .unwrap_err()
            .contains("talus service"));
    }
}

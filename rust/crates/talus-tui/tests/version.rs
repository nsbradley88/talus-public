//! `talus-tui --version` prints the release version and exits before contacting a server or drawing anything.

#[test]
fn version_flag_prints_the_version() {
    for flag in ["--version", "-V"] {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_talus-tui"))
            .args(["--server", "http://127.0.0.1:9", flag])
            .output()
            .unwrap();
        assert!(o.status.success(), "{flag}: {o:?}");
        assert_eq!(
            String::from_utf8_lossy(&o.stdout).trim(),
            format!("talus-tui {}", env!("CARGO_PKG_VERSION"))
        );
    }
}

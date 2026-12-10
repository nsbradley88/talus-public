//! `talus-server --version` prints the release version and exits before reading any config or starting an engine.

#[test]
fn version_flag_prints_the_version_and_starts_nothing() {
    for flag in ["--version", "-V"] {
        // a config path that does not exist: --version must not read it
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_talus-server"))
            .args([flag, "--config", "/nonexistent/talus-version-test.json"])
            .output()
            .unwrap();
        assert!(o.status.success(), "{flag}: {o:?}");
        assert_eq!(
            String::from_utf8_lossy(&o.stdout).trim(),
            format!("talus-server {}", env!("CARGO_PKG_VERSION"))
        );
    }
}

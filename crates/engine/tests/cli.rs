use std::process::Command;

#[test]
fn help_and_missing_prompt_work_without_weights() {
    let cli = env!("CARGO_BIN_EXE_run");
    let help = Command::new(cli).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--prompt"));
    let missing = Command::new(cli).output().unwrap();
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("--prompt"));
}

#[test]
fn invalid_worker_mode_fails_before_loading_cuda() {
    let result = Command::new(env!("CARGO_BIN_EXE_worker"))
        .args(["missing", "--mtp", "missing", "16"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("invalid draft depth"));
}

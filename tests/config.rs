//! End-to-end checks of config resolution and secret redaction.
//!
//! No test mutates the process environment: the binary is spawned with
//! `Command::env` / `env_remove`, so tests can run in parallel.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

const SENTINEL: &str = "sk-test-DO-NOT-PRINT-0123456789";

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

fn kennel(dir: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .arg("config")
        .arg("check")
        .current_dir(dir.path())
        .env_remove("KENNEL_API_KEY")
        .env_remove("KENNEL_BASE_URL")
        .env_remove("KENNEL_MODEL")
        .env_remove("KENNEL_CONTEXT_MODEL")
        .env_remove("KENNEL_CONTEXT_THRESHOLD");
    command
}

fn run(command: &mut Command) -> Output {
    command.output().expect("failed to run the kennel binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

fn write_config(dir: &Path, body: &str) {
    fs::write(dir.join("kennel.toml"), body).expect("failed to write kennel.toml");
}

#[test]
fn defaults_apply_when_nothing_is_configured() {
    let dir = workspace();

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_MODEL", "env-model"));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("base_url  https://api.openai.com/v1\n"),
        "default base_url missing: {stdout:?}"
    );
    assert!(
        stdout.contains("model     env-model\n"),
        "env model missing: {stdout:?}"
    );
    assert!(
        stdout.contains("embedding text-embedding-3-small\n"),
        "default embedding model missing: {stdout:?}"
    );
    assert!(
        stdout.contains("source    KENNEL_API_KEY\n"),
        "env source missing: {stdout:?}"
    );
}

#[test]
fn file_overrides_the_defaults() {
    let dir = workspace();
    write_config(
        dir.path(),
        "[provider]\napi_key = \"sk-file-key\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file-model\"\nembedding_model = \"file-embedding\"\n",
    );

    let output = run(&mut kennel(&dir));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("base_url  https://file.example/v1\n"),
        "file base_url missing: {stdout:?}"
    );
    assert!(
        stdout.contains("model     file-model\n"),
        "file model missing: {stdout:?}"
    );
    assert!(
        stdout.contains("embedding file-embedding\n"),
        "file embedding model missing: {stdout:?}"
    );
    assert!(
        stdout.contains("source    kennel.toml\n"),
        "file source missing: {stdout:?}"
    );
}

#[test]
fn environment_overrides_the_file() {
    let dir = workspace();
    write_config(
        dir.path(),
        "[provider]\napi_key = \"sk-file-key\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file-model\"\n",
    );

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_BASE_URL", "https://env.example/v1")
        .env("KENNEL_MODEL", "env-model"));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("base_url  https://env.example/v1\n"),
        "env base_url missing: {stdout:?}"
    );
    assert!(
        stdout.contains("model     env-model\n"),
        "env model missing: {stdout:?}"
    );
    assert!(
        stdout.contains("source    KENNEL_API_KEY\n"),
        "env source missing: {stdout:?}"
    );
    assert!(
        !stdout.contains("file.example") && !stdout.contains("file-model"),
        "file values survived an env override: {stdout:?}"
    );
}

#[test]
fn flags_override_the_environment() {
    let dir = workspace();
    write_config(
        dir.path(),
        "[provider]\napi_key = \"sk-file-key\"\nbase_url = \"https://file.example/v1\"\nmodel = \"file-model\"\n",
    );

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_BASE_URL", "https://env.example/v1")
        .env("KENNEL_MODEL", "env-model")
        .arg("--api-key")
        .arg("sk-flag-key")
        .arg("--base-url")
        .arg("https://flag.example/v1")
        .arg("--model")
        .arg("flag-model"));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("base_url  https://flag.example/v1\n"),
        "flag base_url missing: {stdout:?}"
    );
    assert!(
        stdout.contains("model     flag-model\n"),
        "flag model missing: {stdout:?}"
    );
    assert!(
        stdout.contains("source    flag\n"),
        "flag source missing: {stdout:?}"
    );
}

#[test]
fn each_field_resolves_independently() {
    let dir = workspace();
    write_config(
        dir.path(),
        "[provider]\nbase_url = \"https://file.example/v1\"\n",
    );

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_MODEL", "env-model"));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("base_url  https://file.example/v1\n"),
        "file base_url should survive: {stdout:?}"
    );
    assert!(
        stdout.contains("model     env-model\n"),
        "env model should win: {stdout:?}"
    );
    assert!(
        stdout.contains("source    KENNEL_API_KEY\n"),
        "key source should be the environment: {stdout:?}"
    );
}

#[test]
fn the_context_defaults_follow_the_chat_model_and_the_built_in_threshold() {
    let dir = workspace();

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_MODEL", "env-model"));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("context   env-model\n"),
        "the context model did not follow the chat model: {stdout:?}"
    );
    assert!(
        stdout.contains("threshold 50000\n"),
        "the default threshold is missing: {stdout:?}"
    );
}

#[test]
fn the_context_threshold_reads_the_environment() {
    let dir = workspace();

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_MODEL", "env-model")
        .env("KENNEL_CONTEXT_THRESHOLD", "1234"));

    assert!(output.status.success(), "exit: {}", output.status);
    assert!(
        stdout(&output).contains("threshold 1234\n"),
        "the env threshold is missing: {:?}",
        stdout(&output)
    );
}

#[test]
fn the_file_context_table_supplies_the_model_and_the_threshold() {
    let dir = workspace();
    write_config(
        dir.path(),
        "[provider]\napi_key = \"sk-file-key\"\nmodel = \"file-model\"\n\n[context]\nmodel = \"ctx-model\"\nthreshold = 777\n",
    );

    let output = run(&mut kennel(&dir));

    assert!(output.status.success(), "exit: {}", output.status);
    let stdout = stdout(&output);
    assert!(
        stdout.contains("context   ctx-model\n"),
        "the file context model is missing: {stdout:?}"
    );
    assert!(
        stdout.contains("threshold 777\n"),
        "the file threshold is missing: {stdout:?}"
    );
}

#[test]
fn an_invalid_context_threshold_names_the_variable_and_the_value() {
    let dir = workspace();

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-env-key")
        .env("KENNEL_MODEL", "env-model")
        .env("KENNEL_CONTEXT_THRESHOLD", "lots"));

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(output.stdout.is_empty(), "stdout is not empty");

    let stderr = stderr(&output);
    assert!(
        stderr.contains("KENNEL_CONTEXT_THRESHOLD"),
        "the message does not name the variable: {stderr:?}"
    );
    assert!(
        stderr.contains("lots"),
        "the message does not name the value: {stderr:?}"
    );
}

#[test]
fn a_sentinel_key_is_never_printed() {
    let dir = workspace();

    let output = run(kennel(&dir)
        .env("KENNEL_API_KEY", SENTINEL)
        .env("KENNEL_MODEL", "gpt-4.1-mini")
        .env("RUST_LOG", "trace"));

    assert!(output.status.success(), "exit: {}", output.status);

    let stdout = stdout(&output);
    let stderr = stderr(&output);

    assert!(
        !stdout.contains(SENTINEL),
        "stdout printed the key: {stdout:?}"
    );
    assert!(
        !stderr.contains(SENTINEL),
        "stderr printed the key: {stderr:?}"
    );
    assert!(
        stdout.contains("api_key   set (redacted)\n"),
        "redaction line missing: {stdout:?}"
    );
}

#[test]
fn a_missing_key_exits_2_before_anything_else() {
    let dir = workspace();

    let output = run(&mut kennel(&dir));

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(output.stdout.is_empty(), "stdout is not empty");
    assert_eq!(stderr(&output), "error: KENNEL_API_KEY is not set\n");
}

#[test]
fn a_missing_model_exits_2() {
    let dir = workspace();

    let output = run(kennel(&dir).env("KENNEL_API_KEY", "sk-env-key"));

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(output.stdout.is_empty(), "stdout is not empty");
    assert_eq!(stderr(&output), "error: KENNEL_MODEL is not set\n");
}

#[test]
fn a_malformed_config_file_names_the_file() {
    let dir = workspace();
    write_config(dir.path(), "[provider\napi_key = \"sk-file-key\"\n");

    let output = run(&mut kennel(&dir));

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(output.stdout.is_empty(), "stdout is not empty");

    let stderr = stderr(&output);
    assert!(
        stderr.starts_with("error: kennel.toml: "),
        "message does not name the file: {stderr:?}"
    );
    assert!(
        stderr.trim_end().len() > "error: kennel.toml:".len(),
        "message carries no parse detail: {stderr:?}"
    );
}

#[test]
fn the_dotenv_file_supplies_values_but_never_overrides_the_environment() {
    let dir = workspace();
    fs::write(
        dir.path().join(".env"),
        "KENNEL_API_KEY=sk-dotenv-key\nKENNEL_MODEL=dotenv-model\n",
    )
    .expect("failed to write .env");

    let from_dotenv = run(&mut kennel(&dir));
    assert!(from_dotenv.status.success(), "exit: {}", from_dotenv.status);
    let dotenv_stdout = stdout(&from_dotenv);
    assert!(
        dotenv_stdout.contains("model     dotenv-model\n"),
        ".env did not supply the model: {dotenv_stdout:?}"
    );
    assert!(
        dotenv_stdout.contains("source    KENNEL_API_KEY\n"),
        ".env did not supply the key: {dotenv_stdout:?}"
    );

    let real_env = run(kennel(&dir)
        .env("KENNEL_API_KEY", "sk-real-key")
        .env("KENNEL_MODEL", "real-model"));
    assert!(real_env.status.success(), "exit: {}", real_env.status);
    let env_stdout = stdout(&real_env);
    assert!(
        env_stdout.contains("model     real-model\n"),
        "the environment lost to .env: {env_stdout:?}"
    );
    assert!(
        !env_stdout.contains("dotenv-model"),
        "the .env value survived the override: {env_stdout:?}"
    );
}

#[test]
fn config_without_check_prints_usage_and_exits_2() {
    let dir = workspace();

    let output = Command::new(env!("CARGO_BIN_EXE_kennel"))
        .arg("config")
        .current_dir(dir.path())
        .output()
        .expect("failed to run kennel config");

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(output.stdout.is_empty(), "stdout is not empty");
    assert!(
        stderr(&output).contains("Usage"),
        "stderr does not mention `Usage`"
    );
}

#[test]
fn config_check_with_an_unknown_flag_prints_usage_and_exits_2() {
    let dir = workspace();

    let output = run(kennel(&dir).arg("--unknown"));

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(output.stdout.is_empty(), "stdout is not empty");
    assert!(
        stderr(&output).contains("Usage"),
        "stderr does not mention `Usage`"
    );
}

//! Checks of the two network/time tools through the binary.
//!
//! Everything here runs offline: the blocked cases fail before a socket is
//! opened, and the loopback case is proven to fail that way by asserting the
//! test listener never accepted a connection. The `current_time` checks read
//! the clock, but the zone and the shape are fixed.

use std::io::ErrorKind;
use std::net::TcpListener;
use std::process::{Command, Output};

fn kennel(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_kennel"))
        .args(args)
        .output()
        .expect("failed to run the kennel binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

#[test]
fn the_blocked_metadata_url_is_the_proof_line() {
    let output = kennel(&[
        "tool",
        "run",
        "http_fetch",
        "--args",
        r#"{"url":"http://169.254.169.254/latest/meta-data"}"#,
    ]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: blocked address 169.254.169.254 (link-local)\n"
    );
}

#[test]
fn a_loopback_url_is_blocked_before_any_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test binds a local port");
    listener
        .set_nonblocking(true)
        .expect("the listener can be non-blocking");

    let address = listener.local_addr().expect("a local address");
    let args = format!(r#"{{"url":"http://{address}/"}}"#);
    let output = kennel(&["tool", "run", "http_fetch", "--args", &args]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: blocked address 127.0.0.1 (loopback)\n"
    );

    match listener.accept() {
        Err(error) => assert_eq!(error.kind(), ErrorKind::WouldBlock, "accept error: {error}"),
        Ok(_) => panic!("the blocked url opened a connection"),
    }
}

#[test]
fn a_malformed_url_is_a_typed_error() {
    let output = kennel(&[
        "tool",
        "run",
        "http_fetch",
        "--args",
        r#"{"url":"not a url"}"#,
    ]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert!(
        stderr(&output).starts_with("error: invalid url: "),
        "stderr: {:?}",
        stderr(&output)
    );
}

#[test]
fn a_missing_url_is_invalid_arguments() {
    let output = kennel(&["tool", "run", "http_fetch", "--args", "{}"]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert!(
        stderr(&output).starts_with("error: invalid arguments: "),
        "stderr: {:?}",
        stderr(&output)
    );
}

#[test]
fn the_current_time_command_prints_one_offset_line() {
    let output = kennel(&[
        "tool",
        "run",
        "current_time",
        "--args",
        r#"{"timezone":"Europe/Paris"}"#,
    ]);

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stderr(&output), "");

    let line = stdout(&output);
    let line = line.strip_suffix('\n').expect("one trailing newline");
    assert!(!line.contains('\n'), "line: {line:?}");

    let (timestamp, zone) = line.split_once(' ').expect("a timestamp and a zone");
    assert_eq!(zone, "Europe/Paris");
    assert_eq!(timestamp.len(), 25, "timestamp: {timestamp:?}");

    let parsed = chrono::DateTime::parse_from_rfc3339(timestamp).expect("an RFC 3339 timestamp");
    assert!(
        matches!(parsed.offset().local_minus_utc(), 3600 | 7200),
        "offset: {parsed:?}"
    );
}

#[test]
fn an_unknown_timezone_exits_1_with_the_typed_message() {
    let output = kennel(&[
        "tool",
        "run",
        "current_time",
        "--args",
        r#"{"timezone":"Mars/Base"}"#,
    ]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(stderr(&output), "error: unknown timezone 'Mars/Base'\n");
}

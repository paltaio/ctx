//! The helper CLI's help contract: a bare `ctx`, `ctx --help`, and
//! `ctx <op> --help` print the usage summary on stdout and exit 0;
//! every other malformed invocation keeps usage-on-stderr exit 2.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ctx-shim"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn bare_and_help_invocations_print_usage_on_stdout() {
    let cases: &[&[&str]] = &[
        &[],
        &["--help"],
        &["ask", "--help"],
        &["spawn", "--help"],
        &["wait", "--help"],
        &["client", "--help"],
    ];
    for args in cases {
        let out = run(args);
        assert_eq!(out.status.code(), Some(0), "exit 0 for {args:?}");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("usage: ctx"),
            "usage on stdout for {args:?}"
        );
        assert!(out.stderr.is_empty(), "empty stderr for {args:?}");
    }
}

#[test]
fn an_unknown_op_is_a_usage_error_with_or_without_help() {
    for args in [&["frob"][..], &["frob", "--help"][..]] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "exit 2 for {args:?}");
        assert!(out.stdout.is_empty(), "empty stdout for {args:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("usage: ctx"),
            "usage on stderr for {args:?}"
        );
    }
}

#[test]
fn other_malformed_invocations_keep_the_error_signal() {
    let out = run(&["spawn"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage: ctx"));
}

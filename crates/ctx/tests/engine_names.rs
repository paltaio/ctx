//! The core, the wire layer and the harness serve every engine alike:
//! outside their tests, no source line names an engine or its vendor.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ctx::Ctx;
use ctx::config::Config;
use ctx::sandbox::SandboxDriver;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only the constructor")]
mod common_driver;
use common_driver::FakeDriver;

/// The crates that name no engine.
const CRATES: [&str; 3] = ["ctx-core", "ctx-wire", "ctx-harness"];

/// Who makes the engines and serves their models. The engine ids come from
/// the registered adapters.
const VENDORS: [&str; 10] = [
    "agy",
    "anthropic",
    "gemini",
    "google",
    "googleapis",
    "openai",
    "openrouter",
    "sst",
    "x.ai",
    "xai",
];

const TEST_ONLY: &str = "#[cfg(test)]";

/// The byte length of the text up to and including the closing `quote`,
/// past the opening one and any escapes.
fn quoted_len(text: &str, quote: char) -> usize {
    let mut escaped = false;
    for (at, c) in text.char_indices().skip(1) {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == quote {
            return at + 1;
        }
    }
    text.len()
}

/// The byte length of the comment, string or character literal `text`
/// starts with; `None` when it starts with anything else.
fn opaque_len(text: &str) -> Option<usize> {
    if text.starts_with("//") {
        return Some(text.find('\n').unwrap_or(text.len()));
    }
    if text.starts_with("/*") {
        let (mut depth, mut at) = (0, 0);
        loop {
            let rest = &text[at..];
            if rest.starts_with("/*") {
                depth += 1;
                at += 2;
            } else if rest.starts_with("*/") {
                depth -= 1;
                at += 2;
            } else {
                at += rest.chars().next()?.len_utf8();
            }
            if depth == 0 {
                return Some(at);
            }
        }
    }
    if text.starts_with('"') {
        return Some(quoted_len(text, '"'));
    }
    if let Some(raw) = text.strip_prefix('r') {
        let body = raw.trim_start_matches('#');
        let hashes = raw.len() - body.len();
        let body = body.strip_prefix('"')?;
        let end = format!("\"{}", "#".repeat(hashes));
        let close = body.find(&end)? + end.len();
        return Some(text.len() - body.len() + close);
    }
    // A quote that closes nothing one character on starts a lifetime.
    let mut chars = text.strip_prefix('\'')?.chars();
    let first = chars.next()?;
    (first == '\\' || chars.next() == Some('\'')).then(|| quoted_len(text, '\''))
}

/// `source` with every comment and literal blanked, at the same length.
fn code_only(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    while let Some(c) = source[code.len()..].chars().next() {
        match opaque_len(&source[code.len()..]) {
            Some(len) => code.extend(std::iter::repeat_n(' ', len)),
            None => code.push(c),
        }
    }
    code
}

/// `source` without its test-only modules: each inline one is reduced to
/// its line breaks, and the names of those in files of their own are
/// returned beside it.
fn without_test_modules(source: &str) -> (String, Vec<String>) {
    let code = code_only(source);
    let mut kept = String::new();
    let mut files = Vec::new();
    let mut from = 0;
    while let Some(found) = code[from..].find(TEST_ONLY) {
        let start = from + found;
        let header = start + TEST_ONLY.len();
        kept.push_str(&source[from..start]);
        from = header;
        let Some(open) = code[header..].find(['{', ';']).map(|at| header + at) else {
            continue;
        };
        let words: Vec<&str> = code[header..open].split_whitespace().collect();
        let [.., "mod", name] = words[..] else {
            continue;
        };
        from = if code[open..].starts_with(';') {
            files.push(name.to_owned());
            open + 1
        } else {
            let mut depth = 0;
            let close = code[open..].bytes().position(|b| {
                match b {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                depth == 0
            });
            open + close.unwrap() + 1
        };
        kept.extend(source[start..from].matches('\n'));
    }
    kept.push_str(&source[from..]);
    (kept, files)
}

/// Whether `line[start..end]` is a word of its own: between non-letters,
/// or a part of a camel-case name. In all capitals it only has to start a
/// word, since nothing marks where it ends in a name like `FOOBAR`.
fn is_word(line: &[u8], start: usize, end: usize) -> bool {
    let upper = |at: usize| line.get(at).is_some_and(u8::is_ascii_uppercase);
    let lower = |at: usize| line.get(at).is_some_and(u8::is_ascii_lowercase);
    let letter = |at: usize| upper(at) || lower(at);
    let opens = start == 0 || !letter(start - 1) || (lower(start - 1) && upper(start));
    let closes = !letter(end) || (upper(end) && (lower(end - 1) || lower(end + 1)));
    let capitals = !line[start..end].iter().any(u8::is_ascii_lowercase);
    opens && (closes || capitals)
}

/// Every line of `source` that holds one of the lowercase `names`, as the
/// line number and the name.
fn mentions<'a>(source: &str, names: &[&'a str]) -> Vec<(usize, &'a str)> {
    let mut found = Vec::new();
    for (index, line) in source.lines().enumerate() {
        let folded = line.to_ascii_lowercase();
        for name in names {
            let mut hits = folded.match_indices(name);
            if hits.any(|(at, _)| is_word(line.as_bytes(), at, at + name.len())) {
                found.push((index + 1, *name));
            }
        }
    }
    found
}

/// The contents of every file under `dir`.
fn read_tree(dir: &Path, into: &mut BTreeMap<PathBuf, String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            read_tree(&path, into);
        } else {
            let text = fs::read_to_string(&path).unwrap();
            into.insert(path, text);
        }
    }
}

/// Where the modules `file` declares live.
fn module_dir(file: &Path) -> PathBuf {
    let root = ["lib.rs", "main.rs", "mod.rs"]
        .iter()
        .any(|name| file.ends_with(name));
    if root {
        file.parent().unwrap().to_owned()
    } else {
        file.with_extension("")
    }
}

#[tokio::test]
async fn the_engine_neutral_crates_name_no_engine() {
    let state = tempfile::tempdir().unwrap();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state.path().to_owned(),
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    let engines = ctx.manager().registered_engines();
    assert!(!engines.is_empty());
    let names: Vec<&str> = engines.iter().map(String::as_str).chain(VENDORS).collect();

    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut found = Vec::new();
    for name in CRATES {
        let mut sources = BTreeMap::new();
        read_tree(&crates.join(name).join("src"), &mut sources);
        let mut test_modules = Vec::new();
        for (path, source) in &mut sources {
            let (kept, files) = without_test_modules(source);
            *source = kept;
            test_modules.extend(files.iter().map(|file| module_dir(path).join(file)));
        }
        sources.retain(|path, _| {
            !test_modules
                .iter()
                .any(|module| path.with_extension("") == *module || path.starts_with(module))
        });
        for (path, source) in &sources {
            let path = path.strip_prefix(crates).unwrap().display();
            for (line, name) in mentions(source, &names) {
                found.push(format!("{path}:{line}: {name}"));
            }
        }
    }
    assert!(
        found.is_empty(),
        "engine names found:\n{}",
        found.join("\n")
    );
}

#[test]
fn a_name_counts_as_a_word_in_any_case() {
    let names = ["claude", "codex", "openai", "x.ai", "agy", "googleapis"];
    for line in [
        "\"codex\"",
        "// Codex's home",
        "const CODEX_HOME: u8 = 0;",
        "CLAUDECODE",
        "struct CodexEngine;",
        "fn is_codex2() {}",
        "let myCodex = 1;",
        "OpenAIClient",
        "https://api.x.ai/v1",
        "const AGY_CLI_PATH: u8 = 0;",
        "https://oauth2.googleapis.com",
    ] {
        assert_eq!(mentions(line, &names).len(), 1, "{line}");
    }
    for line in ["codexes", "precodex", "max.ai", "x.aim", "stagy"] {
        assert_eq!(mentions(line, &names), [], "{line}");
    }
}

#[test]
fn only_test_modules_are_skipped() {
    let source = r##"
//! codex 2
fn a<'a>(x: &'a str) -> &'a str { "codex 3 #[cfg(test)] mod x {" }
#[cfg(test)]
#[expect(clippy::panic, reason = "a { in codex")]
mod tests {
    // codex }
    /* codex } /* } */ } */
    const RAW: &str = r#"
}
codex "}"#;
    fn b<'b>(x: &'b str) -> [char; 3] { ['}', '\'', '"'] }
    mod nested { const C: &str = "codex \" }"; }
}
fn c() {} // codex 15
#[cfg(test)]
const D: &str = "codex 17";
#[cfg(test)]
pub(crate) mod in_a_file;
#[cfg(not(test))]
mod live { /* codex 21 */ }
"##;
    let (kept, files) = without_test_modules(source);
    let lines: Vec<usize> = mentions(&kept, &["codex"])
        .iter()
        .map(|hit| hit.0)
        .collect();
    assert_eq!(lines, [2, 3, 15, 17, 21]);
    assert_eq!(files, ["in_a_file"]);
}

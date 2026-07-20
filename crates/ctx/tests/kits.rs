//! Kit manifest parsing and validation: the `kit.toml` schema, its
//! defaults, and the precise rejection of manifests that violate it.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use ctx::kits::{self, KitError, McpTransport, ResolvedKit};
use tempfile::TempDir;

/// Writes `kits/<name>/kit.toml` with the given manifest text, plus one
/// `skills/<skill>/` directory per listed skill.
fn write_kit(state_dir: &Path, name: &str, manifest: &str, skills: &[&str]) {
    let dir = state_dir.join("kits").join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("kit.toml"), manifest).unwrap();
    for skill in skills {
        fs::create_dir_all(dir.join("skills").join(skill)).unwrap();
    }
}

/// Resolves a kit under a deployment with no registered engines beyond
/// the shipped set.
fn resolve_kit(state_dir: &Path, name: &str) -> Result<ResolvedKit, KitError> {
    kits::resolve(state_dir, name, &BTreeSet::new())
}

/// Resolves a kit named `tools` carrying the given manifest, expecting a
/// manifest rejection, and returns the error's detail text.
fn manifest_error(manifest: &str, skills: &[&str]) -> String {
    let tmp = TempDir::new().unwrap();
    write_kit(tmp.path(), "tools", manifest, skills);
    match resolve_kit(tmp.path(), "tools") {
        Err(KitError::Manifest { detail, .. }) => detail,
        other => panic!("expected a manifest error, got {other:?}"),
    }
}

#[test]
fn a_full_manifest_parses_with_every_section() {
    let tmp = TempDir::new().unwrap();
    write_kit(
        tmp.path(),
        "tools",
        r#"
[kit]
prologue = "Use the mounted skills."

[env]
APP_KIT = "k"

[[skills]]
name = "react"
engines = ["claude"]

[[skills]]
name = "sql"

[[mcp]]
name = "context7"
transport = "stdio"
command = "npx"
args = ["-y", "@upstash/context7-mcp"]
env = { API_KEY = "secret" }
egress = ["mcp.context7.com"]

[[mcp]]
name = "exa"
transport = "http"
url = "https://mcp.exa.ai/mcp"
headers = { Authorization = "Bearer token" }
egress = ["mcp.exa.ai"]
"#,
        &["react", "sql"],
    );

    let kit = resolve_kit(tmp.path(), "tools").unwrap();
    assert_eq!(kit.name, "tools");
    let manifest = &kit.manifest;
    assert_eq!(
        manifest.kit.prologue.as_deref(),
        Some("Use the mounted skills.")
    );
    assert_eq!(manifest.env["APP_KIT"], "k");
    assert_eq!(manifest.skills.len(), 2);
    assert_eq!(manifest.skills[0].name, "react");
    assert_eq!(manifest.skills[0].engines, Some(vec!["claude".to_owned()]));
    assert_eq!(manifest.skills[1].name, "sql");
    assert_eq!(manifest.skills[1].engines, None);
    let stdio = &manifest.mcp[0];
    assert_eq!(stdio.name, "context7");
    assert_eq!(stdio.transport, McpTransport::Stdio);
    assert_eq!(stdio.command.as_deref(), Some("npx"));
    assert_eq!(stdio.args, vec!["-y", "@upstash/context7-mcp"]);
    assert_eq!(stdio.env["API_KEY"], "secret");
    assert_eq!(stdio.egress, vec!["mcp.context7.com"]);
    let http = &manifest.mcp[1];
    assert_eq!(http.name, "exa");
    assert_eq!(http.transport, McpTransport::Http);
    assert_eq!(http.url.as_deref(), Some("https://mcp.exa.ai/mcp"));
    assert_eq!(http.headers["Authorization"], "Bearer token");
    assert_eq!(http.egress, vec!["mcp.exa.ai"]);
}

#[test]
fn absent_sections_default_empty() {
    let tmp = TempDir::new().unwrap();
    write_kit(tmp.path(), "bare", "", &[]);

    let kit = resolve_kit(tmp.path(), "bare").unwrap();
    assert_eq!(kit.manifest.kit.prologue, None);
    assert!(kit.manifest.env.is_empty());
    assert!(kit.manifest.skills.is_empty());
    assert!(kit.manifest.mcp.is_empty());
}

#[test]
fn an_unknown_kit_is_not_found() {
    let tmp = TempDir::new().unwrap();
    let err = resolve_kit(tmp.path(), "ghost").unwrap_err();
    assert!(matches!(err, KitError::NotFound { name } if name == "ghost"));
}

#[test]
fn a_name_violating_the_grammar_is_invalid() {
    let tmp = TempDir::new().unwrap();
    for name in ["", ".", "..", "a/b", "a\\b", "a:b", "spaced name", "a.b"] {
        let err = resolve_kit(tmp.path(), name).unwrap_err();
        assert!(
            matches!(err, KitError::InvalidName { .. }),
            "{name:?} should be invalid, got {err:?}"
        );
    }
}

#[test]
fn a_kit_directory_without_a_manifest_is_rejected() {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join("kits/tools")).unwrap();
    let err = resolve_kit(tmp.path(), "tools").unwrap_err();
    assert!(
        matches!(&err, KitError::Manifest { detail, .. } if detail == "kit.toml is missing"),
        "got {err:?}"
    );
}

#[test]
fn an_unknown_transport_is_rejected() {
    let tmp = TempDir::new().unwrap();
    write_kit(
        tmp.path(),
        "tools",
        "[[mcp]]\nname = \"x\"\ntransport = \"tcp\"\ncommand = \"x\"\n",
        &[],
    );
    let err = resolve_kit(tmp.path(), "tools").unwrap_err();
    assert!(matches!(err, KitError::Toml { .. }), "got {err:?}");
}

#[test]
fn a_non_string_env_value_is_rejected() {
    let tmp = TempDir::new().unwrap();
    write_kit(tmp.path(), "tools", "[env]\nPORT = 8080\n", &[]);
    let err = resolve_kit(tmp.path(), "tools").unwrap_err();
    assert!(matches!(err, KitError::Toml { .. }), "got {err:?}");
}

#[test]
fn a_toml_parse_error_never_quotes_the_manifest_text() {
    let tmp = TempDir::new().unwrap();
    // An unterminated string: the parse error points at the line
    // carrying the literal secret.
    write_kit(
        tmp.path(),
        "tools",
        "[env]\nAPI_KEY = \"sk-supersecret-12345\n",
        &[],
    );
    let err = resolve_kit(tmp.path(), "tools").unwrap_err();
    let KitError::Toml { detail, .. } = &err else {
        panic!("expected a toml error, got {err:?}");
    };
    assert!(!detail.contains("sk-supersecret"), "{detail}");
    assert!(detail.contains("line 2"), "{detail}");
    let chain = ctx::wire::error_chain(&err);
    assert!(!chain.contains("sk-supersecret"), "{chain}");
}

#[test]
fn a_type_error_drops_the_offending_value_from_the_detail() {
    let tmp = TempDir::new().unwrap();
    // An unquoted scalar where a string is expected: serde's message
    // would otherwise embed the value verbatim.
    write_kit(tmp.path(), "tools", "[env]\nAPI_KEY = 8267311998231\n", &[]);
    let err = resolve_kit(tmp.path(), "tools").unwrap_err();
    let KitError::Toml { detail, .. } = &err else {
        panic!("expected a toml error, got {err:?}");
    };
    assert!(
        detail.contains("invalid type: integer, expected a string"),
        "{detail}"
    );
    assert!(!detail.contains("8267311998231"), "{detail}");
    let chain = ctx::wire::error_chain(&err);
    assert!(!chain.contains("8267311998231"), "{chain}");
}

#[test]
fn an_unknown_manifest_key_is_rejected() {
    let tmp = TempDir::new().unwrap();
    write_kit(tmp.path(), "tools", "[kit]\nprolog = \"typo\"\n", &[]);
    let err = resolve_kit(tmp.path(), "tools").unwrap_err();
    assert!(matches!(err, KitError::Toml { .. }), "got {err:?}");
}

#[test]
fn a_stdio_server_missing_its_command_is_rejected() {
    let detail = manifest_error("[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\n", &[]);
    assert_eq!(detail, "mcp server c7: stdio requires command");
}

#[test]
fn a_stdio_server_with_http_fields_is_rejected() {
    let detail = manifest_error(
        "[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\ncommand = \"npx\"\nurl = \"https://x\"\n",
        &[],
    );
    assert_eq!(detail, "mcp server c7: url is http-only");

    let detail = manifest_error(
        "[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\ncommand = \"npx\"\nheaders = { A = \"b\" }\n",
        &[],
    );
    assert_eq!(detail, "mcp server c7: headers is http-only");
}

#[test]
fn an_http_server_missing_its_url_is_rejected() {
    let detail = manifest_error("[[mcp]]\nname = \"exa\"\ntransport = \"http\"\n", &[]);
    assert_eq!(detail, "mcp server exa: http requires url");
}

#[test]
fn an_http_server_with_stdio_fields_is_rejected() {
    let head = "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://x\"\n";
    for (field, line) in [
        ("command", "command = \"npx\"\n"),
        ("args", "args = [\"-y\"]\n"),
        ("env", "env = { A = \"b\" }\n"),
    ] {
        let detail = manifest_error(&format!("{head}{line}"), &[]);
        assert_eq!(detail, format!("mcp server exa: {field} is stdio-only"));
    }
}

#[test]
fn an_invalid_mcp_egress_entry_is_rejected_naming_the_server() {
    let detail = manifest_error(
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://x\"\negress = [\"https://mcp.exa.ai\"]\n",
        &[],
    );
    assert_eq!(
        detail,
        "mcp server exa: https://mcp.exa.ai carries a scheme or path; give a bare host"
    );
}

#[test]
fn a_bad_mcp_server_name_is_rejected() {
    let detail = manifest_error(
        "[[mcp]]\nname = \"a/b\"\ntransport = \"http\"\nurl = \"https://x\"\n",
        &[],
    );
    assert_eq!(detail, "mcp server name \"a/b\" is invalid");
}

#[test]
fn a_delimiter_bearing_server_name_is_rejected() {
    // Server names splice into comma-joined tool-permission values, so
    // the grammar admits no separator a permission entry could absorb.
    for name in ["x,NotebookEdit", "spaced name", "docs.search"] {
        let detail = manifest_error(
            &format!("[[mcp]]\nname = \"{name}\"\ntransport = \"http\"\nurl = \"https://x\"\n"),
            &[],
        );
        assert_eq!(detail, format!("mcp server name {name:?} is invalid"));
    }
}

#[test]
fn a_bad_skill_name_is_rejected() {
    for name in ["../escape", "spaced skill", "a.b"] {
        let detail = manifest_error(&format!("[[skills]]\nname = \"{name}\"\n"), &[]);
        assert_eq!(detail, format!("skill name {name:?} is invalid"));
    }
}

#[test]
fn a_duplicate_skill_name_is_rejected() {
    let detail = manifest_error(
        "[[skills]]\nname = \"react\"\n\n[[skills]]\nname = \"react\"\n",
        &["react"],
    );
    assert_eq!(detail, "duplicate skill \"react\"");
}

#[test]
fn a_duplicate_mcp_server_name_is_rejected() {
    let detail = manifest_error(
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://x\"\n\n[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://y\"\n",
        &[],
    );
    assert_eq!(detail, "duplicate mcp server \"exa\"");
}

#[test]
fn a_skill_without_a_directory_is_rejected() {
    let detail = manifest_error("[[skills]]\nname = \"react\"\n", &[]);
    assert_eq!(detail, "skill \"react\" has no skills/react directory");
}

#[test]
fn a_skill_naming_an_unknown_engine_is_rejected() {
    let detail = manifest_error(
        "[[skills]]\nname = \"react\"\nengines = [\"claude\", \"typo\"]\n",
        &["react"],
    );
    assert_eq!(detail, "skill \"react\": unknown engine \"typo\"");
}

#[test]
fn a_skill_naming_only_known_engines_resolves() {
    let tmp = TempDir::new().unwrap();
    write_kit(
        tmp.path(),
        "tools",
        "[[skills]]\nname = \"react\"\nengines = [\"claude\", \"codex\", \"fake\"]\n",
        &["react"],
    );
    resolve_kit(tmp.path(), "tools").unwrap();
}

#[test]
fn a_skill_with_an_empty_engines_list_is_rejected() {
    let detail = manifest_error("[[skills]]\nname = \"react\"\nengines = []\n", &["react"]);
    assert_eq!(
        detail,
        "skill \"react\": engines is empty; omit it to cover every engine"
    );
}

#[test]
fn a_skill_naming_a_registered_custom_engine_resolves() {
    let tmp = TempDir::new().unwrap();
    write_kit(
        tmp.path(),
        "tools",
        "[[skills]]\nname = \"react\"\nengines = [\"gemini\"]\n",
        &["react"],
    );
    let registered = BTreeSet::from(["gemini".to_owned()]);
    kits::resolve(tmp.path(), "tools", &registered).unwrap();
}

#[test]
fn resolve_dir_validates_a_directory_anywhere() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("staging").join("candidate");
    fs::create_dir_all(dir.join("skills/react")).unwrap();
    fs::write(dir.join("kit.toml"), "[[skills]]\nname = \"react\"\n").unwrap();

    let kit = kits::resolve_dir(&dir, "tools", &BTreeSet::new()).unwrap();
    assert_eq!(kit.name, "tools");
    assert_eq!(kit.manifest.skills[0].name, "react");
}

#[test]
fn resolve_dir_rejects_an_invalid_staged_manifest() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join(".stage-tools.1");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("kit.toml"),
        "[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\n",
    )
    .unwrap();

    let err = kits::resolve_dir(&dir, "tools", &BTreeSet::new()).unwrap_err();
    assert!(
        matches!(&err, KitError::Manifest { detail, .. }
            if detail == "mcp server c7: stdio requires command"),
        "got {err:?}"
    );
}

#[test]
fn resolve_dir_reports_a_missing_manifest() {
    let tmp = TempDir::new().unwrap();
    let err = kits::resolve_dir(tmp.path(), "tools", &BTreeSet::new()).unwrap_err();
    assert!(
        matches!(&err, KitError::Manifest { detail, .. } if detail == "kit.toml is missing"),
        "got {err:?}"
    );
}

#[test]
fn list_orders_rows_by_name_and_keeps_broken_kits() {
    let tmp = TempDir::new().unwrap();
    write_kit(tmp.path(), "zeta", "", &[]);
    write_kit(
        tmp.path(),
        "alpha",
        "[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\n",
        &[],
    );

    let rows = kits::list(tmp.path(), &BTreeSet::new()).unwrap();
    let names: Vec<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["alpha", "zeta"]);
    assert!(
        matches!(&rows[0].1, Err(KitError::Manifest { detail, .. })
            if detail == "mcp server c7: stdio requires command"),
        "got {:?}",
        rows[0].1
    );
    assert_eq!(rows[1].1.as_ref().unwrap().name, "zeta");
}

#[test]
fn list_skips_entries_outside_the_kit_grammar_and_plain_files() {
    let tmp = TempDir::new().unwrap();
    write_kit(tmp.path(), "tools", "", &[]);
    let root = tmp.path().join("kits");
    fs::create_dir_all(root.join(".stage-tools.1")).unwrap();
    fs::create_dir_all(root.join("bad.name")).unwrap();
    fs::write(root.join("stray"), "").unwrap();

    let rows = kits::list(tmp.path(), &BTreeSet::new()).unwrap();
    let names: Vec<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["tools"]);
}

#[test]
fn list_answers_empty_for_an_absent_kits_root() {
    let tmp = TempDir::new().unwrap();
    assert!(kits::list(tmp.path(), &BTreeSet::new()).unwrap().is_empty());
}

#[test]
fn a_resolved_kit_round_trips_through_json() {
    let tmp = TempDir::new().unwrap();
    write_kit(
        tmp.path(),
        "tools",
        "[kit]\nprologue = \"p\"\n\n[env]\nA = \"1\"\n\n[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://x\"\n",
        &[],
    );
    let kit = resolve_kit(tmp.path(), "tools").unwrap();
    let json = serde_json::to_string(&kit).unwrap();
    let parsed: kits::ResolvedKit = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, kit);
}

/// A kit env map is filesystem-authored and lowest-precedence, so a
/// reserved key parses; the merge order, not validation, outranks it.
#[test]
fn a_reserved_key_in_kit_env_parses() {
    let tmp = TempDir::new().unwrap();
    write_kit(
        tmp.path(),
        "tools",
        "[env]\nHTTP_PROXY = \"http://x\"\n",
        &[],
    );
    let kit = resolve_kit(tmp.path(), "tools").unwrap();
    assert_eq!(kit.manifest.env["HTTP_PROXY"], "http://x");
}

/// Skill names may end in any suffix the grammar allows, so a pair like
/// `notes` and `notes.tmp` must both survive materialization: the
/// scratch path one skill stages through can never be another skill's
/// materialized directory.
#[test]
fn skills_whose_names_shadow_a_naive_scratch_path_materialize_intact() {
    let tmp = TempDir::new().unwrap();
    let source = tmp.path().join("skills");
    fs::create_dir_all(source.join("notes")).unwrap();
    fs::write(source.join("notes/SKILL.md"), "# notes\n").unwrap();
    fs::create_dir_all(source.join("notes.tmp")).unwrap();
    fs::write(source.join("notes.tmp/SKILL.md"), "# notes.tmp\n").unwrap();
    let target = tmp.path().join("out");

    kits::materialize_skill(&source.join("notes.tmp"), &target, "notes.tmp").unwrap();
    kits::materialize_skill(&source.join("notes"), &target, "notes").unwrap();

    assert_eq!(
        fs::read_to_string(target.join("notes/SKILL.md")).unwrap(),
        "# notes\n"
    );
    assert_eq!(
        fs::read_to_string(target.join("notes.tmp/SKILL.md")).unwrap(),
        "# notes.tmp\n"
    );
}

#[test]
fn a_symlink_planted_at_the_skills_target_is_replaced_not_followed() {
    let tmp = TempDir::new().unwrap();
    let source = tmp.path().join("skills");
    fs::create_dir_all(source.join("notes")).unwrap();
    fs::write(source.join("notes/SKILL.md"), "# notes\n").unwrap();
    let outside = tmp.path().join("outside");
    fs::create_dir(&outside).unwrap();
    let target = tmp.path().join("out");
    std::os::unix::fs::symlink(&outside, &target).unwrap();

    kits::materialize_skill(&source.join("notes"), &target, "notes").unwrap();

    let meta = fs::symlink_metadata(&target).unwrap();
    assert!(
        meta.is_dir() && !meta.file_type().is_symlink(),
        "the planted symlink is replaced by a real directory"
    );
    assert_eq!(
        fs::read_to_string(target.join("notes/SKILL.md")).unwrap(),
        "# notes\n"
    );
    assert_eq!(
        fs::read_dir(&outside).unwrap().count(),
        0,
        "nothing lands in the link target"
    );
}

#[test]
fn a_directory_planted_at_a_skill_destination_is_repaired() {
    let tmp = TempDir::new().unwrap();
    let source = tmp.path().join("skills");
    fs::create_dir_all(source.join("notes")).unwrap();
    fs::write(source.join("notes/SKILL.md"), "# notes\n").unwrap();
    let target = tmp.path().join("out");
    fs::create_dir_all(target.join("notes/planted")).unwrap();
    fs::write(target.join("notes/planted/keep"), "x").unwrap();

    kits::materialize_skill(&source.join("notes"), &target, "notes").unwrap();

    assert_eq!(
        fs::read_to_string(target.join("notes/SKILL.md")).unwrap(),
        "# notes\n"
    );
    assert!(!target.join("notes/planted").exists());
}

/// The memory dir is the one sandbox-writable surface whose content
/// agents own, so ensure must keep its create-only semantics and never
/// acquire the remove-and-replace repair the authored surfaces get.
#[test]
fn ensure_memory_leaves_existing_memory_content_untouched() {
    let tmp = TempDir::new().unwrap();
    let memory = kits::ensure_memory(tmp.path(), "tools").unwrap();
    fs::write(memory.join("notes.md"), "kept\n").unwrap();

    let again = kits::ensure_memory(tmp.path(), "tools").unwrap();

    assert_eq!(again, memory);
    assert_eq!(
        fs::read_to_string(memory.join("notes.md")).unwrap(),
        "kept\n"
    );
}

//! Kits: named, engine-agnostic capability bundles under the state
//! directory, each a `kits/<name>/` directory carrying a `kit.toml`
//! manifest and one directory per skill under `skills/`. A session
//! names at most one kit at create; the manifest is resolved there and
//! snapshotted into the session meta, so the layers a session runs
//! under never shift when the kit directory is edited.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::sandbox::{grant_to_sandbox_user, hostwrite};

/// The kits root under the state directory, sibling of `profiles/`.
const KITS_DIR: &str = "kits";

/// The manifest file inside a kit directory.
const MANIFEST_FILE: &str = "kit.toml";

/// The skills root inside a kit directory.
const SKILLS_DIR: &str = "skills";

/// The persistent memory root inside a kit directory.
const MEMORY_DIR: &str = "memory";

/// A failure in a kit operation.
#[derive(Debug, thiserror::Error)]
pub enum KitError {
    #[error("invalid name {name:?}")]
    InvalidName { name: String },
    #[error("no kit {name}")]
    NotFound { name: String },
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    /// `detail` never quotes the manifest text: a manifest carries
    /// literal secrets, and this message rides wire responses.
    #[error("invalid toml in {}: {detail}", path.display())]
    Toml { path: PathBuf, detail: String },
    #[error("invalid manifest in {}: {detail}", path.display())]
    Manifest { path: PathBuf, detail: String },
}

/// A parsed `kit.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KitManifest {
    #[serde(default)]
    pub kit: KitSection,
    /// Literal env values, the lowest-precedence turn-env layer: every
    /// other layer, ctx-owned keys included, outranks it by merge
    /// order, so a reserved key here is simply overridden, never an
    /// error.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub skills: Vec<KitSkill>,
    #[serde(default)]
    pub mcp: Vec<McpServer>,
}

/// The `[kit]` section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KitSection {
    /// Extra prologue text, appended after the session prologue.
    #[serde(default)]
    pub prologue: Option<String>,
}

/// One `[[skills]]` entry: a skill directory the kit ships.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KitSkill {
    /// The directory name under the kit's `skills/`.
    pub name: String,
    /// The engines the skill materializes for; omitted means every
    /// engine that supports skills.
    #[serde(default)]
    pub engines: Option<Vec<String>>,
}

/// One `[[mcp]]` entry: an MCP server the kit declares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServer {
    pub name: String,
    pub transport: McpTransport,
    /// The server process to run; stdio only.
    #[serde(default)]
    pub command: Option<String>,
    /// Arguments for `command`; stdio only.
    #[serde(default)]
    pub args: Vec<String>,
    /// The server process env, literal values; stdio only.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// The server endpoint; http only.
    #[serde(default)]
    pub url: Option<String>,
    /// Request headers, literal values; http only.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Allow entries unioned into the session's egress allow set at
    /// create; the session entry grammar.
    #[serde(default)]
    pub egress: Vec<String>,
}

impl KitSkill {
    /// Whether the skill materializes for `engine`: an entry whose
    /// `engines` list names it, or any list-less entry.
    pub fn for_engine(&self, engine: &str) -> bool {
        self.engines
            .as_ref()
            .is_none_or(|engines| engines.iter().any(|e| e == engine))
    }
}

/// How an MCP server is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum McpTransport {
    Stdio,
    Http,
}

/// A kit resolved at session creation: its name and manifest snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedKit {
    pub name: String,
    pub manifest: KitManifest,
}

/// Whether a name fits the kit grammar shared by kit, skill, and MCP
/// server names: ASCII alphanumerics, `_`, and `-` only. Tighter than
/// the profile grammar because these names splice into surfaces whose
/// separators must stay inert - server names into the engines'
/// comma-joined tool-permission values in particular.
fn valid_kit_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The named kit's directory under the state directory.
///
/// # Errors
///
/// Returns [`KitError::InvalidName`] when the name violates the kit
/// grammar.
pub fn kit_dir(state_dir: &Path, name: &str) -> Result<PathBuf, KitError> {
    if !valid_kit_name(name) {
        return Err(KitError::InvalidName {
            name: name.to_owned(),
        });
    }
    Ok(state_dir.join(KITS_DIR).join(name))
}

/// The named kit's persistent memory directory. Path construction only;
/// callers validate the name.
pub fn memory_dir(state_dir: &Path, name: &str) -> PathBuf {
    state_dir.join(KITS_DIR).join(name).join(MEMORY_DIR)
}

/// Creates the named kit's memory directory when absent and hands it to
/// the sandbox user, so the mount source exists and is writable before
/// any container binds it. Blocking; call off the runtime.
///
/// # Errors
///
/// Returns [`KitError::InvalidName`] when the name violates the kit
/// grammar, and an error for a filesystem failure.
pub fn ensure_memory(state_dir: &Path, name: &str) -> Result<PathBuf, KitError> {
    let memory = kit_dir(state_dir, name)?.join(MEMORY_DIR);
    fs::create_dir_all(&memory).map_err(|e| KitError::Io {
        path: memory.clone(),
        source: e,
    })?;
    grant_to_sandbox_user(&memory);
    Ok(memory)
}

/// The skill directories of `kit` that materialize for `engine`, as
/// name and source-directory pairs in manifest order: entries whose
/// `engines` list names it, plus every list-less entry. Callers gate on
/// the engine actually having a skills surface.
pub fn skills_for_engine(
    state_dir: &Path,
    kit: &ResolvedKit,
    engine: &str,
) -> Vec<(String, PathBuf)> {
    let skills_root = state_dir.join(KITS_DIR).join(&kit.name).join(SKILLS_DIR);
    kit.manifest
        .skills
        .iter()
        .filter(|skill| skill.for_engine(engine))
        .map(|skill| (skill.name.clone(), skills_root.join(&skill.name)))
        .collect()
}

/// Materializes one kit skill directory at `target/<name>`, replacing
/// whatever sits there: the copy lands under a sibling scratch name and
/// renames into place, so a reader never sees a half-copied skill. The
/// scratch name carries dots the skill-name grammar forbids, so no
/// sibling skill, however named, can occupy the scratch path. The
/// target directory mounts sandbox-writable, so anything planted over
/// it or over the scratch and destination paths - a symlink, a file, a
/// directory - is removed and replaced, never written through; its
/// parent must exist. Every created entry is handed to the sandbox
/// user. Blocking; call off the runtime.
///
/// # Errors
///
/// Returns the filesystem failure that stopped the copy or the swap.
pub fn materialize_skill(source: &Path, target: &Path, name: &str) -> io::Result<()> {
    if hostwrite::ensure_real_dir(target)? {
        hostwrite::grant_dir_to_sandbox_user(target);
    }
    let stage = target.join(format!(".stage-{name}.env.json"));
    hostwrite::remove_any(&stage)?;
    copy_dir(source, &stage)?;
    hostwrite::rename_replacing(&stage, &target.join(name))
}

/// Copies a directory tree, following symlinks in the source into
/// plain content; on the destination side nothing is followed, and
/// each created entry is handed to the sandbox user through its open
/// fd.
fn copy_dir(source: &Path, dest: &Path) -> io::Result<()> {
    if hostwrite::ensure_real_dir(dest)? {
        hostwrite::grant_dir_to_sandbox_user(dest);
    }
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let to = dest.join(entry.file_name());
        if from.is_dir() {
            copy_dir(&from, &to)?;
        } else {
            copy_file(&from, &to)?;
        }
    }
    Ok(())
}

/// Copies one file, created exclusively at `to`, carrying the source's
/// permissions and handed to the sandbox user through the open fd.
fn copy_file(from: &Path, to: &Path) -> io::Result<()> {
    let mut src = fs::File::open(from)?;
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(to)?;
    io::copy(&mut src, &mut out)?;
    out.set_permissions(src.metadata()?.permissions())?;
    hostwrite::grant_fd_to_sandbox_user(to, &out);
    Ok(())
}

/// Reads and validates the named kit's manifest. `registered` carries
/// the deployment's registered engine ids; skill `engines` lists may
/// name those and any shipped adapter, so a kit naming every shipped
/// engine stays portable across deployments that register fewer.
///
/// # Errors
///
/// Returns [`KitError::NotFound`] when no kit directory exists, and an
/// error for an invalid name, an unreadable or unparsable manifest, or
/// a manifest violating the schema.
pub fn resolve(
    state_dir: &Path,
    name: &str,
    registered: &BTreeSet<String>,
) -> Result<ResolvedKit, KitError> {
    let dir = kit_dir(state_dir, name)?;
    if !dir.is_dir() {
        return Err(KitError::NotFound {
            name: name.to_owned(),
        });
    }
    resolve_dir(&dir, name, registered)
}

/// The kits under a state directory: each directory name paired with
/// its resolution outcome.
pub type KitListing = Vec<(String, Result<ResolvedKit, KitError>)>;

/// Enumerates the kit directories under the state directory, each name
/// paired with its resolution outcome, ordered by name. Entries whose
/// names violate the kit grammar are skipped: no `session.create` can
/// ever name them. An absent kits root is an empty list.
///
/// # Errors
///
/// Returns an error when the kits root cannot be read.
pub fn list(state_dir: &Path, registered: &BTreeSet<String>) -> Result<KitListing, KitError> {
    let root = state_dir.join(KITS_DIR);
    let entries = match fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(KitError::Io {
                path: root,
                source: e,
            });
        }
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| KitError::Io {
            path: root.clone(),
            source: e,
        })?;
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if valid_kit_name(&name) && entry.path().is_dir() {
            names.push(name);
        }
    }
    names.sort();
    Ok(names
        .into_iter()
        .map(|name| {
            let resolved = resolve(state_dir, &name, registered);
            (name, resolved)
        })
        .collect())
}

/// Reads and validates the manifest of the kit directory at `dir`,
/// which need not sit under a state directory: the directory's
/// contents are validated, never its location or name, and `name`
/// only labels the result. `resolve` delegates here.
///
/// # Errors
///
/// Returns an error for an unreadable or unparsable manifest, or a
/// manifest violating the schema.
pub fn resolve_dir(
    dir: &Path,
    name: &str,
    registered: &BTreeSet<String>,
) -> Result<ResolvedKit, KitError> {
    let path = dir.join(MANIFEST_FILE);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(KitError::Manifest {
                path,
                detail: "kit.toml is missing".to_owned(),
            });
        }
        Err(e) => return Err(KitError::Io { path, source: e }),
    };
    let manifest: KitManifest = toml::from_str(&text).map_err(|e| KitError::Toml {
        path: path.clone(),
        detail: toml_detail(&text, &e),
    })?;
    validate(dir, &path, &manifest, registered)?;
    Ok(ResolvedKit {
        name: name.to_owned(),
        manifest,
    })
}

/// Renders a toml deserialization failure without quoting the source
/// text (the error's own `Display` embeds the offending manifest
/// line): the parser's message, positioned by line and column when it
/// reports a span.
fn toml_detail(text: &str, e: &toml::de::Error) -> String {
    let message = sanitize_toml_message(e.message());
    let Some(span) = e.span() else {
        return message;
    };
    let mut start = span.start.min(text.len());
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let prefix = &text[..start];
    let line = prefix.matches('\n').count() + 1;
    let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    format!("{message} at line {line}, column {column}")
}

/// Drops the quoted datum from serde's invalid-type and invalid-value
/// messages, keeping the type word and the expectation: manifest
/// values may not appear in the detail. Quoted names in the other
/// messages (unknown field, unknown variant) stay.
fn sanitize_toml_message(message: &str) -> String {
    for prefix in ["invalid type: ", "invalid value: "] {
        if let Some(rest) = message.strip_prefix(prefix) {
            // The datum itself may contain ", expected "; the real
            // expectation clause is the last one.
            let (datum, expected) = match rest.rsplit_once(", expected ") {
                Some((datum, expected)) => (datum, Some(expected)),
                None => (rest, None),
            };
            let kind = datum
                .find(['`', '"'])
                .map_or(datum, |at| &datum[..at])
                .trim_end();
            return match expected {
                Some(expected) => format!("{prefix}{kind}, expected {expected}"),
                None => format!("{prefix}{kind}"),
            };
        }
    }
    message.to_owned()
}

/// Checks what the schema alone cannot: skill and MCP server names are
/// unique, skill names resolve to directories under the kit's
/// `skills/`, skill `engines` lists are nonempty and name only shipped
/// or registered engines, and each MCP server carries only the fields
/// of its transport, and that its egress entries fit the allow grammar.
fn validate(
    dir: &Path,
    path: &Path,
    manifest: &KitManifest,
    registered: &BTreeSet<String>,
) -> Result<(), KitError> {
    let invalid = |detail: String| {
        Err(KitError::Manifest {
            path: path.to_owned(),
            detail,
        })
    };
    let mut skill_names = BTreeSet::new();
    for skill in &manifest.skills {
        let name = &skill.name;
        if !valid_kit_name(name) {
            return invalid(format!("skill name {name:?} is invalid"));
        }
        if !skill_names.insert(name) {
            return invalid(format!("duplicate skill {name:?}"));
        }
        if !dir.join(SKILLS_DIR).join(name).is_dir() {
            return invalid(format!("skill {name:?} has no skills/{name} directory"));
        }
        // An engine list naming no materializable engine would
        // otherwise be a silent no-op: the skill materializes nowhere.
        if let Some(engines) = &skill.engines {
            if engines.is_empty() {
                return invalid(format!(
                    "skill {name:?}: engines is empty; omit it to cover every engine"
                ));
            }
            for engine in engines {
                if !crate::engine::KNOWN_ENGINE_IDS.contains(&engine.as_str())
                    && !registered.contains(engine)
                {
                    return invalid(format!("skill {name:?}: unknown engine {engine:?}"));
                }
            }
        }
    }
    let mut server_names = BTreeSet::new();
    for server in &manifest.mcp {
        let name = &server.name;
        if !valid_kit_name(name) {
            return invalid(format!("mcp server name {name:?} is invalid"));
        }
        if !server_names.insert(name) {
            return invalid(format!("duplicate mcp server {name:?}"));
        }
        match server.transport {
            McpTransport::Stdio => {
                if server.command.is_none() {
                    return invalid(format!("mcp server {name}: stdio requires command"));
                }
                if server.url.is_some() {
                    return invalid(format!("mcp server {name}: url is http-only"));
                }
                if !server.headers.is_empty() {
                    return invalid(format!("mcp server {name}: headers is http-only"));
                }
            }
            McpTransport::Http => {
                if server.url.is_none() {
                    return invalid(format!("mcp server {name}: http requires url"));
                }
                if server.command.is_some() {
                    return invalid(format!("mcp server {name}: command is stdio-only"));
                }
                if !server.args.is_empty() {
                    return invalid(format!("mcp server {name}: args is stdio-only"));
                }
                if !server.env.is_empty() {
                    return invalid(format!("mcp server {name}: env is stdio-only"));
                }
            }
        }
        for entry in &server.egress {
            if let Err(e) = crate::egress::validate_allow_entry(entry) {
                return invalid(format!("mcp server {name}: {e}"));
            }
        }
    }
    Ok(())
}

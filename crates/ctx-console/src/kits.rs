//! Kit authoring: `POST /api/kits` builds a kit directory from a JSON
//! manifest body. The tree is staged under a dot-prefixed sibling the
//! kit grammar can never name, validated with the ctx kit resolver, and
//! published into `kits/<name>/` with one rename, so a readable kit
//! directory is always a complete one.
//!
//! Header and env values from the body are written to disk and never
//! logged or echoed; error messages carry names and paths only.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::response::{IntoResponse, Response};
use ctx::kits::{self, KitError, KitManifest, KitSection, KitSkill, McpServer};
use ctx::wire::error_chain;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::AppState;

/// The kits root under the state directory.
const KITS_DIR: &str = "kits";

/// The stage-directory prefix inside the kits root. Dot-prefixed names
/// are outside the kit grammar, so no kit directory and no `kit.list`
/// row can ever collide with a stage.
const STAGE_PREFIX: &str = ".stage-";

/// Most bytes accepted for one kit creation body.
pub(crate) const KIT_BODY_LIMIT: usize = 10 * 1024 * 1024;

/// Most path components in one skill file path.
const MAX_FILE_DEPTH: usize = 8;

/// Most files in one skill.
const MAX_SKILL_FILES: usize = 64;

/// Where kits are authored: the state directory owning `kits/` and the
/// engine ids skill `engines` lists may name beyond the shipped ones.
#[derive(Clone)]
pub struct Kits {
    state_dir: PathBuf,
    registered: BTreeSet<String>,
}

/// The `POST /api/kits` body: the kit manifest plus the skill file
/// contents to write under `skills/<name>/`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreateKit {
    name: String,
    #[serde(default)]
    prologue: Option<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    skills: Vec<SkillEntry>,
    #[serde(default)]
    mcp: Vec<McpServer>,
}

/// One skill: its manifest entry and the files it ships.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillEntry {
    name: String,
    #[serde(default)]
    engines: Option<Vec<String>>,
    #[serde(default)]
    files: Vec<SkillFile>,
}

/// One UTF-8 text file inside a skill directory.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillFile {
    path: String,
    content: String,
}

#[derive(Debug, thiserror::Error)]
enum KitCreateError {
    #[error("kit {name:?} already exists")]
    Exists { name: String },
    #[error("skill name {name:?} is invalid")]
    SkillName { name: String },
    #[error("skill {skill:?}: invalid file path {path:?}")]
    FilePath { skill: String, path: String },
    #[error("skill {skill:?}: more than {MAX_SKILL_FILES} files")]
    FileCount { skill: String },
    #[error("could not render kit.toml")]
    Render(#[source] toml::ser::Error),
    #[error(transparent)]
    Kit(#[from] KitError),
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

fn io_at(path: &Path) -> impl FnOnce(io::Error) -> KitCreateError {
    let path = path.to_owned();
    move |source| KitCreateError::Io { path, source }
}

impl Kits {
    pub fn new(state_dir: PathBuf, registered: BTreeSet<String>) -> Self {
        Self {
            state_dir,
            registered,
        }
    }

    /// Removes stage directories a crashed create left behind; they are
    /// invisible to `kit.list` but accumulate. Returns how many went;
    /// entries that fail to remove are skipped. Blocking; call off the
    /// runtime.
    pub fn sweep_stages(&self) -> usize {
        let root = self.state_dir.join(KITS_DIR);
        let Ok(entries) = fs::read_dir(root) else {
            return 0;
        };
        let mut removed = 0;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with(STAGE_PREFIX) && fs::remove_dir_all(entry.path()).is_ok() {
                removed += 1;
            }
        }
        removed
    }

    /// Creates the kit the body describes. Blocking; call off the
    /// runtime.
    fn create(&self, body: &CreateKit) -> Result<(), KitCreateError> {
        // The kit grammar gates every name that becomes a path component
        // before any path is built from it.
        let target = kits::kit_dir(&self.state_dir, &body.name)?;
        for skill in &body.skills {
            // Skill names share the kit grammar; `kit_dir` is its one
            // implementation.
            if kits::kit_dir(&self.state_dir, &skill.name).is_err() {
                return Err(KitCreateError::SkillName {
                    name: skill.name.clone(),
                });
            }
            validate_files(skill)?;
        }
        // rename(2) silently replaces an empty target directory, so an
        // explicit existence check is the conflict gate; any entry at
        // the target counts, and it is never touched.
        if target.symlink_metadata().is_ok() {
            return Err(KitCreateError::Exists {
                name: body.name.clone(),
            });
        }
        let root = self.state_dir.join(KITS_DIR);
        fs::create_dir_all(&root).map_err(io_at(&root))?;
        // A per-request nonce keeps concurrent creates of one name from
        // interleaving writes into a shared stage.
        let stage = root.join(format!("{STAGE_PREFIX}{}.{}", body.name, nonce()));
        let published = self.publish(&stage, &target, body);
        if published.is_err() {
            let _ = fs::remove_dir_all(&stage);
        }
        published
    }

    /// Writes the staged tree, validates it, and renames it into place.
    fn publish(&self, stage: &Path, target: &Path, body: &CreateKit) -> Result<(), KitCreateError> {
        let manifest = manifest_of(body);
        let text = toml::to_string_pretty(&manifest).map_err(KitCreateError::Render)?;
        fs::create_dir(stage).map_err(io_at(stage))?;
        let manifest_path = stage.join("kit.toml");
        fs::write(&manifest_path, text).map_err(io_at(&manifest_path))?;
        for skill in &body.skills {
            let dir = stage.join("skills").join(&skill.name);
            fs::create_dir_all(&dir).map_err(io_at(&dir))?;
            for file in &skill.files {
                let path = dir.join(&file.path);
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(io_at(parent))?;
                }
                write_new(&path, &file.content).map_err(io_at(&path))?;
            }
        }
        let memory = stage.join("memory");
        fs::create_dir(&memory).map_err(io_at(&memory))?;
        kits::resolve_dir(stage, &body.name, &self.registered)?;
        fs::rename(stage, target).map_err(io_at(target))?;
        Ok(())
    }
}

/// Writes one file created exclusively, so a duplicate path in the body
/// is an error instead of a silent overwrite.
fn write_new(path: &Path, content: &str) -> io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(content.as_bytes())
}

/// Rejects skill file paths that could land outside the skill
/// directory, and bounds their depth and count.
fn validate_files(skill: &SkillEntry) -> Result<(), KitCreateError> {
    if skill.files.len() > MAX_SKILL_FILES {
        return Err(KitCreateError::FileCount {
            skill: skill.name.clone(),
        });
    }
    for file in &skill.files {
        let path = Path::new(&file.path);
        let mut depth = 0usize;
        let plain = !file.path.is_empty()
            && path.components().all(|part| {
                depth += 1;
                matches!(part, Component::Normal(_))
            })
            && depth <= MAX_FILE_DEPTH;
        if !plain {
            return Err(KitCreateError::FilePath {
                skill: skill.name.clone(),
                path: file.path.clone(),
            });
        }
    }
    Ok(())
}

/// The manifest the body describes, rendered through the same types the
/// daemon parses, so the authored file can never drift from the schema.
fn manifest_of(body: &CreateKit) -> KitManifest {
    KitManifest {
        kit: KitSection {
            prologue: body.prologue.clone(),
        },
        env: body.env.clone(),
        skills: body
            .skills
            .iter()
            .map(|skill| KitSkill {
                name: skill.name.clone(),
                engines: skill.engines.clone(),
            })
            .collect(),
        mcp: body.mcp.clone(),
    }
}

fn nonce() -> String {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    let mut out = String::with_capacity(16);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub(crate) async fn create(
    State(state): State<AppState>,
    body: Result<Json<CreateKit>, JsonRejection>,
) -> Response {
    // The rejection's serde message can quote body values; answer with a
    // value-free message in the usual JSON shape instead.
    let Ok(Json(body)) = body else {
        return Json(json!({"ok": false, "error": "invalid request body"})).into_response();
    };
    let kits = Arc::clone(&state.kits);
    let joined = tokio::task::spawn_blocking(move || kits.create(&body)).await;
    let body: Value = match joined {
        Ok(Ok(())) => json!({"ok": true}),
        Ok(Err(e)) => json!({"ok": false, "error": error_chain(&e)}),
        Err(_) => json!({"ok": false, "error": "kit task failed"}),
    };
    Json(body).into_response()
}

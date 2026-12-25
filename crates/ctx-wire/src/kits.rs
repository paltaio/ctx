//! Kit manifest types: the parsed `kit.toml` shape and the resolved
//! snapshot a session carries.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A parsed `kit.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KitManifest {
    #[serde(default)]
    pub kit: KitSection,
    /// Literal env values, the lowest-precedence turn-env layer: every
    /// other layer, ctx-owned keys included, outranks it by merge
    /// order, so a reserved key here is overridden or dropped, never an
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

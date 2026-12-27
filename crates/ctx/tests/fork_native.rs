//! Native truncate-copy fork staging over the fake engine: an
//! unoverridden fork at a native-extended boundary plants the verified
//! transcript prefix and resumes it carry-free on its first turn, a
//! transcript that diverged from the anchored digest degrades to the
//! carry replay with a warn on the fork's opening, and an effective
//! engine or model override rides carry without touching the native
//! path.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::Engine;
use ctx::sandbox::SandboxDriver;
use ctx::store::{ForkAnchor, FsStore, Store, UsageBaseline};
use ctx::wire::{Event, ForkMechanism, ForkWorkspace, Log, SessionCreate, SessionLineage};
use ctx::{Ctx, ForkSpec};
use tempfile::TempDir;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_driver::FakeDriver;
use common_events::completions;
use common_fake::{
    ALPHA_WINDOW, BETA_WINDOW, EXIT_OK, ScriptEngine, create_spec, final_line, lines, session_line,
    sleep_line, text_line, two_engine_spec, usage_line, usage_totals, wait_until,
};

const REPLAY_BEGIN: &str = "=== begin inherited context ===";
const BRIDGE_BEGIN: &str = "=== begin interim context ===";
const BRIDGE_END: &str = "=== end interim context ===";

/// The transcript bytes armed as the parent's native prefix.
const PREFIX: &[u8] = b"{\"input\":\"start the task\"}\n{\"text\":\"phase one\"}\n";

struct ForkRig {
    ctx: Ctx,
    store: FsStore,
    state_dir: PathBuf,
    _dir: TempDir,
}

async fn rig(engine: &Arc<ScriptEngine>) -> ForkRig {
    rig_of(&[engine]).await
}

async fn rig_of(engines: &[&Arc<ScriptEngine>]) -> ForkRig {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().to_owned();
    let mut builder = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>);
    for engine in engines {
        builder = builder.engine(Arc::clone(engine) as Arc<dyn Engine>);
    }
    let ctx = builder.build().await.unwrap();
    let store = FsStore::open(&state_dir).unwrap();
    ForkRig {
        ctx,
        store,
        state_dir,
        _dir: dir,
    }
}

fn fork_spec(session: &str) -> ForkSpec {
    ForkSpec {
        session: session.to_owned(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    }
}

fn sha256_hex(content: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, content);
    let mut hex = String::with_capacity(64);
    for b in digest.as_ref() {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Polls the meta projection until the root agent's newest anchor
/// carries the native extension, returning the anchors.
async fn wait_native_anchor(store: &FsStore, sid: &str, n: usize) -> Vec<ForkAnchor> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let anchors = store.read_meta(sid).unwrap().agents["a1"].anchors.clone();
        if anchors.len() >= n && anchors.last().unwrap().native_session.is_some() {
            return anchors;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for a native anchor; got {anchors:#?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A completed two-turn parent whose newest boundary carries the native
/// extension over [`PREFIX`]: the transcript is written between the
/// turns, so the second settle resolves and digests it.
async fn native_parent(r: &ForkRig) -> (String, Vec<ForkAnchor>) {
    native_parent_of(r, create_spec("start the task")).await
}

async fn native_parent_of(r: &ForkRig, spec: SessionCreate) -> (String, Vec<ForkAnchor>) {
    let engine = spec.engine.clone();
    let parent = r.ctx.create_session(spec).await.unwrap();
    let sid = parent.id().to_owned();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    let dir = r
        .store
        .engine_state_dir(&sid, &engine)
        .unwrap()
        .join("transcripts");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("es1.jsonl"), PREFIX).unwrap();
    parent.send("again").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 2).await;
    let anchors = wait_native_anchor(&r.store, &sid, 2).await;
    (sid, anchors)
}

/// One clean fake turn on engine session `es1`.
fn turn(text: &str) -> String {
    lines(&[session_line("es1"), final_line(text), EXIT_OK.to_owned()])
}

fn lineage(events: &[Event]) -> SessionLineage {
    events
        .iter()
        .find_map(|e| match e {
            Event::SessionLineage(l) => Some(l.clone()),
            _ => None,
        })
        .expect("a fork's log opens with session.lineage")
}

fn parent_transcript(r: &ForkRig, sid: &str) -> PathBuf {
    r.state_dir
        .join("sessions")
        .join(sid)
        .join("engine")
        .join("fake")
        .join("transcripts")
        .join("es1.jsonl")
}

#[tokio::test]
async fn a_native_fork_plants_the_prefix_and_stamps_its_first_anchor_with_the_extension() {
    let engine = ScriptEngine::new(&[turn("one"), turn("two")]);
    let r = rig(&engine).await;
    let (parent, anchors) = native_parent(&r).await;
    std::fs::write(
        r.state_dir
            .join("sessions")
            .join(&parent)
            .join("workspace")
            .join("kept.txt"),
        "kept",
    )
    .unwrap();

    let fork = r
        .ctx
        .fork_session(ForkSpec {
            workspace: ForkWorkspace::Copy,
            ..fork_spec(&parent)
        })
        .await
        .unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Native);
    assert_eq!(fork.seq, anchors[1].seq);
    let sid = fork.session.id().to_owned();

    // The verified prefix landed at the same relative path under the
    // fork's engine-state dir.
    let planted = parent_transcript(&r, &sid);
    assert_eq!(std::fs::read(&planted).unwrap(), PREFIX);

    // The lineage event records the native mechanism, and no warn rides
    // the opening.
    let events = common_fake::decode(&r.store.events_after(&sid, 0).unwrap());
    assert_eq!(lineage(&events).mechanism, ForkMechanism::Native);
    assert!(
        !events.iter().any(|e| matches!(e, Event::Log(_))),
        "a clean native staging logs nothing: {events:#?}"
    );

    // The root row resumes the preserved id, and its first anchor
    // carries the planted transcript's extension at the lineage seq.
    let meta = r.store.read_meta(&sid).unwrap();
    let root = &meta.agents["a1"];
    assert_eq!(
        root.engine_sessions.get("fake").map(String::as_str),
        Some("es1")
    );
    let lineage_seq = r.store.events_after(&sid, 0).unwrap()[1].seq;
    assert_eq!(
        root.anchors,
        vec![ForkAnchor {
            seq: lineage_seq,
            engine: "fake".to_owned(),
            model: "fake-1".to_owned(),
            native_session: Some("es1".to_owned()),
            path: Some(PathBuf::from("transcripts/es1.jsonl")),
            bytes: Some(u64::try_from(PREFIX.len()).unwrap()),
            sha256: Some(sha256_hex(PREFIX)),
            usage_baseline: None,
        }]
    );

    // Under a chown-capable daemon the planted transcript and the
    // cloned workspace belong to the sandbox uid; a daemon already
    // running as it leaves ownership as is.
    if nix::unistd::Uid::effective().is_root() {
        let ws = r.state_dir.join("sessions").join(&sid).join("workspace");
        for path in [
            planted.clone(),
            planted.parent().unwrap().to_owned(),
            ws.join("kept.txt"),
            ws,
        ] {
            assert_eq!(
                std::fs::metadata(&path).unwrap().uid(),
                1000,
                "{} is not owned by the sandbox uid",
                path.display()
            );
        }
    }
}

#[tokio::test]
async fn a_native_forks_first_turn_resumes_carry_free() {
    let engine = ScriptEngine::new(&[turn("one"), turn("two"), turn("fork answered")]);
    let r = rig(&engine).await;
    let (parent, _) = native_parent(&r).await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Native);
    fork.session.send("what did we do").await.unwrap();
    let sid = fork.session.id().to_owned();
    let events = wait_until(&r.store, &sid, |events| completions(events) == 1).await;

    // The first turn execs the ordinary resume of the planted id, and
    // the prompt is the send alone: no replay markers, no carry record.
    let specs = engine.specs();
    let first = specs.last().unwrap();
    assert_eq!(first.engine_session.as_deref(), Some("es1"));
    assert_eq!(first.prompt, "what did we do");
    assert!(
        !events.iter().any(|e| matches!(e, Event::AgentCarry(_))),
        "a native fork's resume carries nothing: {events:#?}"
    );
}

#[tokio::test]
async fn a_native_fork_that_starts_on_another_engine_bridges_its_work_back() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[turn("one"), turn("two"), turn("three")],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            session_line("beta-1"),
            text_line("beta interim work"),
            EXIT_OK.to_owned(),
        ])],
    );
    let r = rig_of(&[&alpha, &beta]).await;
    let spec = two_engine_spec("start the task", "beta");
    let (parent, _) = native_parent_of(&r, spec).await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Native);
    let sid = fork.session.id().to_owned();
    fork.session
        .send_with_engine("over to beta", "beta", Some("fake-2"), None)
        .await
        .unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    fork.session
        .send_with_engine("back to alpha", "alpha", Some("fake-1"), None)
        .await
        .unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 2).await;

    // The planted conversation already holds the parent's history, so the
    // bridge covers only what came after the fork.
    let specs = alpha.specs();
    let last = specs.last().unwrap();
    assert_eq!(last.engine_session.as_deref(), Some("es1"));
    let (bridge, rest) = last
        .prompt
        .split_once(BRIDGE_END)
        .unwrap_or_else(|| panic!("no bridge in {:?}", last.prompt));
    assert!(bridge.contains(BRIDGE_BEGIN), "got {bridge}");
    assert!(bridge.contains("over to beta"), "got {bridge}");
    assert!(bridge.contains("beta interim work"), "got {bridge}");
    assert!(!bridge.contains("start the task"), "got {bridge}");
    assert!(!bridge.contains("again"), "got {bridge}");
    assert!(rest.ends_with("back to alpha"), "got {rest}");
}

#[tokio::test]
async fn a_diverged_transcript_degrades_to_carry_with_a_warn_on_the_opening() {
    let engine = ScriptEngine::new(&[turn("one"), turn("two"), turn("fork answered")]);
    let r = rig(&engine).await;
    let (parent, _) = native_parent(&r).await;
    // A length-preserving rewrite: the read comes up whole and only the
    // digest catches the divergence.
    std::fs::write(parent_transcript(&r, &parent), vec![b'x'; PREFIX.len()]).unwrap();

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Carry);
    let sid = fork.session.id().to_owned();

    // The response, the lineage record, and the opening warn agree; no
    // prefix is planted and the root row holds no resumable id.
    let events = common_fake::decode(&r.store.events_after(&sid, 0).unwrap());
    assert_eq!(lineage(&events).mechanism, ForkMechanism::Carry);
    let warned = events.iter().any(|e| {
        matches!(e, Event::Log(Log { level, message })
            if level == "warn"
                && message.contains("does not match the anchored digest")
                && message.contains("the fork falls back to the carry replay"))
    });
    assert!(warned, "expected the divergence warn: {events:#?}");
    assert!(!parent_transcript(&r, &sid).exists());
    let meta = r.store.read_meta(&sid).unwrap();
    let root = &meta.agents["a1"];
    assert!(root.engine_sessions.is_empty());
    assert_eq!(root.anchors[0].native_session, None);

    // The first turn rides the carry replay, fresh native session.
    fork.session.send("what did we do").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    let specs = engine.specs();
    let first = specs.last().unwrap();
    assert_eq!(first.engine_session, None);
    assert!(
        first.prompt.contains(REPLAY_BEGIN) && first.prompt.contains("start the task"),
        "got {}",
        first.prompt
    );
}

#[tokio::test]
async fn an_effective_override_rides_carry_and_naming_the_anchor_binding_stays_native() {
    let engine = ScriptEngine::new(&[turn("one"), turn("two")]);
    let r = rig(&engine).await;
    let (parent, _) = native_parent(&r).await;

    let overridden = r
        .ctx
        .fork_session(ForkSpec {
            model: Some("fake-2".to_owned()),
            ..fork_spec(&parent)
        })
        .await
        .unwrap();
    assert_eq!(overridden.mechanism, ForkMechanism::Carry);
    let sid = overridden.session.id().to_owned();
    assert!(!parent_transcript(&r, &sid).exists());
    let meta = r.store.read_meta(&sid).unwrap();
    assert!(meta.agents["a1"].engine_sessions.is_empty());
    let events = common_fake::decode(&r.store.events_after(&sid, 0).unwrap());
    assert_eq!(lineage(&events).mechanism, ForkMechanism::Carry);

    // Naming the anchor's own binding is no override.
    let named = r
        .ctx
        .fork_session(ForkSpec {
            engine: Some("fake".to_owned()),
            model: Some("fake-1".to_owned()),
            ..fork_spec(&parent)
        })
        .await
        .unwrap();
    assert_eq!(named.mechanism, ForkMechanism::Native);
}

#[tokio::test]
async fn a_fork_at_a_turn_rebound_mid_flight_inherits_the_model_that_turn_ran_on() {
    let engine = ScriptEngine::new(&[
        lines(&[
            session_line("es1"),
            sleep_line(800),
            final_line("one"),
            EXIT_OK.to_owned(),
        ]),
        turn("two"),
        turn("fork answered"),
    ]);
    let r = rig(&engine).await;
    let parent = r
        .ctx
        .create_session(create_spec("start the task"))
        .await
        .unwrap();
    let sid = parent.id().to_owned();
    wait_until(&r.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::TurnStarted(_)))
    })
    .await;
    // The transcript is on disk before the first turn settles, so its
    // clean settle stamps the native extension.
    let dir = r
        .store
        .engine_state_dir(&sid, "fake")
        .unwrap()
        .join("transcripts");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("es1.jsonl"), PREFIX).unwrap();
    parent
        .send_with_model("rebound", "fake-2", None)
        .await
        .unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    let anchors = wait_native_anchor(&r.store, &sid, 2).await;
    assert!(anchors[0].native_session.is_some());
    assert_eq!(engine.specs()[0].model, "fake-1");

    let inherited = r
        .ctx
        .fork_session(ForkSpec {
            seq: Some(anchors[0].seq),
            ..fork_spec(&sid)
        })
        .await
        .unwrap();
    let named = r
        .ctx
        .fork_session(ForkSpec {
            seq: Some(anchors[0].seq),
            model: Some("fake-1".to_owned()),
            ..fork_spec(&sid)
        })
        .await
        .unwrap();
    inherited.session.send("what did we do").await.unwrap();
    let fork_sid = inherited.session.id().to_owned();
    wait_until(&r.store, &fork_sid, |events| completions(events) == 1).await;
    let first = engine.specs().last().unwrap().clone();

    // An unoverridden fork resumes the anchored transcript on the model
    // that wrote it, and naming that model is no override.
    assert_eq!(
        (
            inherited.mechanism,
            inherited.model.as_str(),
            first.model.as_str(),
            first.engine_session.as_deref(),
            named.mechanism,
        ),
        (
            ForkMechanism::Native,
            "fake-1",
            "fake-1",
            Some("es1"),
            ForkMechanism::Native,
        )
    );
}

/// One clean fake turn on engine session `es1` reporting `cost`.
fn costed_turn(text: &str, cost: f64) -> String {
    lines(&[
        session_line("es1"),
        usage_line(cost),
        final_line(text),
        EXIT_OK.to_owned(),
    ])
}

#[tokio::test]
async fn a_native_fork_inherits_the_anchors_usage_baseline_and_a_carry_fork_starts_bare() {
    let engine = ScriptEngine::new(&[
        costed_turn("one", 0.01),
        costed_turn("two", 0.03),
        costed_turn("fork answered", 0.04),
    ])
    .with_reported_totals();
    let r = rig(&engine).await;
    let (parent, anchors) = native_parent(&r).await;
    // Only the boundary carrying the native extension carries the
    // totals, as of its own native session.
    assert_eq!(anchors[0].native_session, None);
    assert_eq!(anchors[0].usage_baseline, None);
    assert_eq!(anchors[1].usage_baseline, Some(usage_totals(0.03)));

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Native);
    let sid = fork.session.id().to_owned();
    let inherited = BTreeMap::from([(
        "fake".to_owned(),
        UsageBaseline {
            session: "es1".to_owned(),
            totals: usage_totals(0.03),
        },
    )]);
    let root = r.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert_eq!(root.usage_baselines, inherited);
    assert_eq!(root.anchors[0].usage_baseline, Some(usage_totals(0.03)));

    // Forking the fork before its own first turn inherits the same
    // totals through the fork's first anchor.
    let grandchild = r.ctx.fork_session(fork_spec(&sid)).await.unwrap();
    assert_eq!(grandchild.mechanism, ForkMechanism::Native);
    let grandchild_root = r.store.read_meta(grandchild.session.id()).unwrap().agents["a1"].clone();
    assert_eq!(grandchild_root.usage_baselines, inherited);

    // The fork's first turn resumes the planted id against them.
    fork.session.send("what did we do").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    let specs = engine.specs();
    let first = specs.last().unwrap();
    assert_eq!(first.engine_session.as_deref(), Some("es1"));
    assert_eq!(first.usage_baseline, Some(usage_totals(0.03)));

    // A carry fork starts a fresh conversation with no baseline.
    let carry = r
        .ctx
        .fork_session(ForkSpec {
            model: Some("fake-2".to_owned()),
            ..fork_spec(&parent)
        })
        .await
        .unwrap();
    assert_eq!(carry.mechanism, ForkMechanism::Carry);
    let carry_root = r.store.read_meta(carry.session.id()).unwrap().agents["a1"].clone();
    assert!(carry_root.usage_baselines.is_empty());
    assert_eq!(carry_root.anchors[0].usage_baseline, None);
}

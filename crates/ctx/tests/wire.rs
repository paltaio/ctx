#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::assert_matches;
use std::collections::BTreeMap;

use ctx::carry::{CarryFraming, CarryOutput};
use ctx::egress::EgressMode;
use ctx::kits::{KitManifest, ResolvedKit};
use ctx::wire::{
    AgentCarry, AgentCompacted, AgentDefinition, AgentEngine, AgentFinished, AgentInput,
    AgentModel, AgentSource, AgentStarted, AgentStatus, AgentSteered, AgentText, ApprovalMode,
    ApprovalPolicy, ApprovalTimeout, Caps, CarryDelivery, CarryElision, ContextBudget,
    ContextBudgetPolicy, ContextStep, DecodeError, Delivery, DenialKind, EgressSpec,
    EngineBinaryStatus, EngineDeathPolicy, ErrorCode, Event, EventFrame, ForkInitiator,
    ForkMechanism, ForkWorkspace, Frame, FrameCodec, FrameReader, FrameWriter, Hello, ImageReport,
    ImageStatusOk, KitList, KitListOk, KitRow, KitSurface, Lineage, Policies, ProfileAuth,
    ProfileAuthState, QuestionAsked, QuestionExpired, QuestionOption, QuestionPolicy, QuestionSpec,
    RateLimitAction, RateLimitPolicy, RateLimited, RateLimitedAction, ReqFrame, Request, ResFrame,
    SessionAttachOk, SessionBroken, SessionCreate, SessionCreateOk, SessionFork, SessionForkOk,
    SessionForked, SessionInterrupt, SessionKit, SessionLineage, SessionListOk, SessionRun,
    SessionSend, SessionState, SessionStateChange, SessionSteer, SessionSteerOk, SteerCapability,
    StopCause, TaskPhase, TaskUpdate, TaskUsage, ToolDenied, ToolRegister, ToolSpec, ToolStarted,
    TurnInterrupted, TurnStarted, TurnUsage, Usage,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_util::bytes::BytesMut;
use tokio_util::codec::Decoder;

fn as_value(frame: &Frame) -> Value {
    serde_json::to_value(frame).unwrap()
}

#[test]
fn hello_req_frame_shape() {
    let req = Request::Hello(Hello {
        proto: vec![3],
        ..Hello::default()
    });
    let frame = Frame::Req(ReqFrame::new("c1", &req).unwrap());
    assert_eq!(
        as_value(&frame),
        json!({"v":3,"kind":"req","id":"c1","type":"hello","data":{"proto":[3]}})
    );
}

#[test]
fn res_ok_frame_shape() {
    let frame = Frame::Res(ResFrame::ok("c1", json!({"session":"s1"})));
    assert_eq!(
        as_value(&frame),
        json!({"v":3,"kind":"res","id":"c1","ok":true,"data":{"session":"s1"}})
    );
}

#[test]
fn res_error_frame_matches_wire_line() {
    let line = r#"{"v":3,"kind":"res","id":"c2","ok":false,"error":{"code":"not_found","message":"no such session"}}"#;
    let built = Frame::Res(ResFrame::error(
        "c2",
        ErrorCode::NotFound,
        "no such session",
    ));
    assert_eq!(
        as_value(&built),
        serde_json::from_str::<Value>(line).unwrap()
    );
    assert_eq!(serde_json::from_str::<Frame>(line).unwrap(), built);
}

#[test]
fn event_frame_shape() {
    let event = Event::ToolStarted(ToolStarted {
        agent_id: "a1".into(),
        call_id: "t1".into(),
        tool: "bash".into(),
        args: json!({"command":"ls"}),
        display_name: None,
    });
    let frame = Frame::Event(EventFrame::new("s1", 42, &event).unwrap());
    assert_eq!(
        as_value(&frame),
        json!({
            "v":3,"kind":"event","sid":"s1","seq":42,"type":"tool.started",
            "data":{"agent_id":"a1","call_id":"t1","tool":"bash","args":{"command":"ls"}}
        })
    );
}

#[test]
fn tool_started_display_name_is_optional_and_omitted_when_absent() {
    // A line written before the field existed still decodes.
    let old = json!({"agent_id": "a1", "call_id": "t1", "tool": "bash", "args": {}});
    let absent = serde_json::from_value::<ToolStarted>(old.clone()).unwrap();
    assert_eq!(absent.display_name, None);
    assert_eq!(serde_json::to_value(&absent).unwrap(), old);

    let present = ToolStarted {
        tool: "mcp__docs__resolve-library-id".into(),
        display_name: Some("Resolve Library ID".into()),
        ..absent
    };
    let value = serde_json::to_value(&present).unwrap();
    assert_eq!(
        value,
        json!({
            "agent_id": "a1",
            "call_id": "t1",
            "tool": "mcp__docs__resolve-library-id",
            "args": {},
            "display_name": "Resolve Library ID",
        })
    );
    assert_eq!(
        serde_json::from_value::<ToolStarted>(value).unwrap(),
        present
    );
}

fn full_session_create() -> Request {
    let mut profiles = BTreeMap::new();
    profiles.insert("claude".to_owned(), "default".to_owned());
    profiles.insert("codex".to_owned(), "work".to_owned());
    let mut rate_limit = BTreeMap::new();
    rate_limit.insert(
        "claude".to_owned(),
        RateLimitAction::Failover("backup".into()),
    );
    rate_limit.insert("codex".to_owned(), RateLimitAction::Wait);
    Request::SessionCreate(Box::new(SessionCreate {
        engine: "claude".into(),
        model: Some("haiku".into()),
        effort: Some("high".into()),
        prompt: "do the thing".into(),
        profiles,
        env: BTreeMap::new(),
        workspace: None,
        caps: Some(Caps {
            max_budget_usd: Some(2.5),
            ..Caps::default()
        }),
        policies: Some(Policies {
            question: Some(QuestionPolicy {
                block_s: 120,
                ttl_s: None,
            }),
            approval: Some(ApprovalPolicy {
                block_s: 60,
                on_timeout: ApprovalTimeout::Deny,
                deny_after_s: None,
                ops: BTreeMap::from([("spawn".to_owned(), ApprovalMode::Ask)]),
            }),
            rate_limit: Some(RateLimitPolicy::PerEngine(rate_limit)),
            engine_death: Some(EngineDeathPolicy { resume_attempts: 2 }),
            context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
                ceiling: 0.6,
                steps: vec![ContextStep {
                    at: 0.9,
                    message: "wrap up".into(),
                }],
                kill_at: 1.05,
            })),
            carry_budget: 0.3,
            carry_output: Some(CarryOutput::AllTail),
            turn_max_s: 1800,
            rate_limit_wait_max_s: 86_400,
            tool_timeout_s: 90,
            callback_grace_s: 30,
            bridge: None,
        }),
        agents: Some(BTreeMap::from([
            (
                "reviewer".to_owned(),
                AgentDefinition {
                    engine: Some("claude".into()),
                    model: Some("haiku".into()),
                    effort: None,
                    max_turns: Some(4),
                    system_prompt_extra: Some("review only".into()),
                    tools: Some(vec!["Read".into(), "Grep".into()]),
                },
            ),
            (
                "scout".to_owned(),
                AgentDefinition {
                    engine: None,
                    model: None,
                    effort: Some("low".into()),
                    max_turns: None,
                    system_prompt_extra: None,
                    tools: None,
                },
            ),
        ])),
        deltas: Some(true),
        result_schema: Some(json!({"type":"object"})),
        egress_extra: None,
        egress: None,
        system_prompt_extra: None,
        context: None,
        kit: Some("tools".into()),
    }))
}

#[test]
fn session_create_frame_shape() {
    let frame = Frame::Req(ReqFrame::new("c1", &full_session_create()).unwrap());
    assert_eq!(
        as_value(&frame),
        json!({
            "v":3,"kind":"req","id":"c1","type":"session.create",
            "data":{
                "engine":"claude",
                "model":"haiku",
                "effort":"high",
                "prompt":"do the thing",
                "profiles":{"claude":"default","codex":"work"},
                "kit":"tools",
                "caps":{
                    "max_depth":3,
                    "max_live_agents":5,
                    "max_total_spawns":20,
                    "max_budget_usd":2.5,
                    "max_result_retries":3
                },
                "policies":{
                    "question":{"block_s":120},
                    "approval":{"block_s":60,"on_timeout":"deny","ops":{"spawn":"ask"}},
                    "rate_limit":{"claude":"failover:backup","codex":"wait"},
                    "engine_death":{"resume_attempts":2},
                    "context_budget":{
                        "ceiling":0.6,
                        "steps":[{"at":0.9,"message":"wrap up"}],
                        "kill_at":1.05
                    },
                    "carry_budget":0.3,
                    "carry_output":"all-tail",
                    "turn_max_s":1800,
                    "rate_limit_wait_max_s":86400,
                    "tool_timeout_s":90,
                    "callback_grace_s":30
                },
                "agents":{
                    "reviewer":{
                        "engine":"claude",
                        "model":"haiku",
                        "max_turns":4,
                        "system_prompt_extra":"review only",
                        "tools":["Read","Grep"]
                    },
                    "scout":{"effort":"low"}
                },
                "deltas":true,
                "result_schema":{"type":"object"}
            }
        })
    );
}

#[test]
fn session_create_round_trip() {
    let req = full_session_create();
    let frame = ReqFrame::new("c1", &req).unwrap();
    let text = serde_json::to_string(&Frame::Req(frame)).unwrap();
    let Frame::Req(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected a req frame");
    };
    assert_eq!(Request::decode(&parsed.r#type, &parsed.data).unwrap(), req);
}

#[test]
fn session_create_egress_decodes_from_raw_json() {
    let data = json!({
        "engine": "fake",
        "prompt": "p",
        "profiles": {},
        "egress": {
            "mode": "open",
            "allow": ["*.example.com", "host.example:8443"],
            "deny": ["evil.example"]
        },
        "egress_extra": ["legacy.example"]
    });
    let Request::SessionCreate(create) = Request::decode("session.create", &data).unwrap() else {
        panic!("expected session.create");
    };
    assert_eq!(
        create.egress,
        Some(EgressSpec {
            mode: Some(EgressMode::Open),
            allow: vec!["*.example.com".to_owned(), "host.example:8443".to_owned()],
            deny: vec!["evil.example".to_owned()],
        })
    );
    assert_eq!(create.egress_extra, Some(vec!["legacy.example".to_owned()]));

    let bogus = json!({"engine":"fake","prompt":"p","profiles":{},"egress":{"mode":"bogus"}});
    assert!(matches!(
        Request::decode("session.create", &bogus),
        Err(DecodeError::Payload(_))
    ));
}

#[test]
fn session_create_env_defaults_empty_and_decodes_when_given() {
    let absent = json!({"engine":"fake","prompt":"p","profiles":{}});
    let Request::SessionCreate(create) = Request::decode("session.create", &absent).unwrap() else {
        panic!("expected session.create");
    };
    assert!(create.env.is_empty());

    let given = json!({"engine":"fake","prompt":"p","profiles":{},"env":{"APP_FLAG":"on"}});
    let Request::SessionCreate(create) = Request::decode("session.create", &given).unwrap() else {
        panic!("expected session.create");
    };
    assert_eq!(create.env["APP_FLAG"], "on");
}

#[test]
fn carry_output_takes_three_values_and_reads_absent_as_unset() {
    for (wire, value) in [
        ("none", CarryOutput::None),
        ("failed-tail", CarryOutput::FailedTail),
        ("all-tail", CarryOutput::AllTail),
    ] {
        let policies: Policies = serde_json::from_value(json!({"carry_output": wire})).unwrap();
        assert_eq!(policies.carry_output, Some(value));
        assert_eq!(
            serde_json::to_value(&policies).unwrap()["carry_output"],
            wire
        );
    }

    // A request or stored config written before the field decodes unset,
    // and an unset field stays off the wire.
    let absent: Policies = serde_json::from_value(json!({"carry_budget": 0.3})).unwrap();
    assert_eq!(absent.carry_output, None);
    assert!(
        serde_json::to_value(&absent)
            .unwrap()
            .get("carry_output")
            .is_none()
    );
    assert_eq!(Policies::default().carry_output, None);

    let bogus =
        json!({"engine":"fake","prompt":"p","profiles":{},"policies":{"carry_output":"some-tail"}});
    assert!(matches!(
        Request::decode("session.create", &bogus),
        Err(DecodeError::Payload(_))
    ));
}

#[test]
fn caps_defaults_fill_missing_fields() {
    assert_eq!(
        serde_json::from_value::<Caps>(json!({})).unwrap(),
        Caps::default()
    );
    let partial: Caps = serde_json::from_value(json!({"max_depth":1})).unwrap();
    assert_eq!(
        partial,
        Caps {
            max_depth: 1,
            ..Caps::default()
        }
    );
    let death: EngineDeathPolicy = serde_json::from_value(json!({})).unwrap();
    assert_eq!(death.resume_attempts, 2);
    let question: QuestionPolicy = serde_json::from_value(json!({})).unwrap();
    assert_eq!(question.block_s, 120);
    assert_eq!(question.ttl_s, None);
    let approval: ApprovalPolicy = serde_json::from_value(json!({})).unwrap();
    assert_eq!(approval.block_s, 120);
    assert_eq!(approval.on_timeout, ApprovalTimeout::Deny);
    assert_eq!(ApprovalPolicy::default().on_timeout, ApprovalTimeout::Deny);
}

#[test]
fn question_ttl_s_is_optional_and_omitted_when_absent() {
    // Absent: the field never reaches the wire, so the shape is byte for
    // byte today's shape.
    let absent = QuestionPolicy {
        block_s: 120,
        ttl_s: None,
    };
    assert_eq!(
        serde_json::to_value(&absent).unwrap(),
        json!({"block_s": 120})
    );

    // Present: it round-trips both directions.
    let present = QuestionPolicy {
        block_s: 120,
        ttl_s: Some(900),
    };
    let value = serde_json::to_value(&present).unwrap();
    assert_eq!(value, json!({"block_s": 120, "ttl_s": 900}));
    assert_eq!(
        serde_json::from_value::<QuestionPolicy>(value).unwrap(),
        present
    );
}

#[test]
fn profile_auth_identity_fields_are_optional_and_omitted_when_absent() {
    // Absent: no identity field reaches the wire, so the shape is byte
    // for byte today's shape.
    let absent = ProfileAuth {
        name: "default".into(),
        status: ProfileAuthState::Authenticated,
        email: None,
        plan: None,
        paid_until: None,
        subscribed_since: None,
    };
    let value = serde_json::to_value(&absent).unwrap();
    assert_eq!(value, json!({"name": "default", "status": "authenticated"}));
    assert_eq!(
        serde_json::from_value::<ProfileAuth>(value).unwrap(),
        absent
    );

    // Present: each field rides the wire and round-trips both
    // directions.
    let present = ProfileAuth {
        email: Some("dev@example.com".into()),
        plan: Some("max".into()),
        paid_until: Some("2027-01-01T00:00:00Z".into()),
        subscribed_since: Some("2026-01-01T00:00:00Z".into()),
        ..absent
    };
    let value = serde_json::to_value(&present).unwrap();
    assert_eq!(
        value,
        json!({
            "name": "default",
            "status": "authenticated",
            "email": "dev@example.com",
            "plan": "max",
            "paid_until": "2027-01-01T00:00:00Z",
            "subscribed_since": "2026-01-01T00:00:00Z",
        })
    );
    assert_eq!(
        serde_json::from_value::<ProfileAuth>(value).unwrap(),
        present
    );
}

#[test]
fn approval_deny_after_s_is_optional_and_omitted_when_absent() {
    // Absent: the field never reaches the wire, so the shape is byte for
    // byte today's shape.
    let absent = ApprovalPolicy::default();
    assert_eq!(
        serde_json::to_value(&absent).unwrap(),
        json!({"block_s": 120, "on_timeout": "deny"})
    );

    // Present: it round-trips both directions under wait.
    let present = ApprovalPolicy {
        block_s: 120,
        on_timeout: ApprovalTimeout::Wait,
        deny_after_s: Some(300),
        ops: BTreeMap::new(),
    };
    let value = serde_json::to_value(&present).unwrap();
    assert_eq!(
        value,
        json!({"block_s": 120, "on_timeout": "wait", "deny_after_s": 300})
    );
    assert_eq!(
        serde_json::from_value::<ApprovalPolicy>(value).unwrap(),
        present
    );
}

#[test]
fn rate_limit_wait_max_s_defaults_and_always_serializes() {
    let absent: Policies = serde_json::from_value(json!({})).unwrap();
    assert_eq!(absent.rate_limit_wait_max_s, 691_200);
    assert_eq!(Policies::default().rate_limit_wait_max_s, 691_200);
    assert_eq!(
        serde_json::to_value(&absent).unwrap()["rate_limit_wait_max_s"],
        json!(691_200)
    );
}

#[test]
fn a_rate_limited_event_without_agent_retry_or_detail_decodes() {
    let event = Event::decode(
        "rate.limited",
        &json!({"engine": "claude", "profile": "default", "action": "failing"}),
    )
    .unwrap();
    let Event::RateLimited(limited) = event else {
        panic!("expected rate.limited");
    };
    assert_eq!(limited.agent_id, "");
    assert_eq!(limited.retry_at, None);
    assert_eq!(limited.detail, "");
    assert_eq!(limited.action, RateLimitedAction::Failing);
}

#[test]
fn rate_limited_event_shape_and_round_trip() {
    let waiting = Event::RateLimited(RateLimited {
        agent_id: "a1".into(),
        engine: "codex".into(),
        profile: "default".into(),
        reset_at: None,
        retry_at: Some("2026-10-05T12:01:00Z".into()),
        detail: "usage limit reached".into(),
        action: RateLimitedAction::Waiting,
    });
    assert_eq!(
        waiting.to_data().unwrap(),
        json!({
            "agent_id": "a1",
            "engine": "codex",
            "profile": "default",
            "retry_at": "2026-10-05T12:01:00Z",
            "detail": "usage limit reached",
            "action": "waiting"
        })
    );
    let data = waiting.to_data().unwrap();
    assert_eq!(Event::decode("rate.limited", &data).unwrap(), waiting);
}

#[test]
fn engine_retrying_round_trips_with_and_without_retry_at() {
    let relayed = json!({"agent_id": "a1", "attempt": 2, "detail": "overloaded"});
    let event = Event::decode("engine.retrying", &relayed).unwrap();
    let Event::EngineRetrying(attempt) = &event else {
        panic!("expected engine.retrying");
    };
    assert_eq!(attempt.retry_at, None);
    assert_eq!(event.to_data().unwrap(), relayed);

    let scheduled = json!({
        "agent_id": "a1",
        "attempt": 1,
        "detail": "Selected model is at capacity",
        "retry_at": "2026-10-05T12:00:30Z"
    });
    let event = Event::decode("engine.retrying", &scheduled).unwrap();
    assert_eq!(event.to_data().unwrap(), scheduled);
}

#[test]
fn carry_budget_defaults_and_honors_an_explicit_value() {
    let absent: Policies = serde_json::from_value(json!({})).unwrap();
    assert!((absent.carry_budget - 0.25).abs() < 1e-9);
    assert!((Policies::default().carry_budget - 0.25).abs() < 1e-9);

    let explicit: Policies = serde_json::from_value(json!({"carry_budget": 0.4})).unwrap();
    assert!((explicit.carry_budget - 0.4).abs() < 1e-9);
}

#[test]
fn context_budget_policy_forms() {
    let off: ContextBudgetPolicy = serde_json::from_value(json!("off")).unwrap();
    assert_eq!(off, ContextBudgetPolicy::Off);
    assert_eq!(serde_json::to_value(&off).unwrap(), json!("off"));

    let defaults: ContextBudgetPolicy = serde_json::from_value(json!({})).unwrap();
    let ContextBudgetPolicy::On(budget) = defaults else {
        panic!("a map form arms the ladder");
    };
    assert_eq!(budget, ContextBudget::default());
    assert!((budget.ceiling - 0.5).abs() < 1e-9);
    assert!((budget.kill_at - 1.02).abs() < 1e-9);
    let ats: Vec<f64> = budget.steps.iter().map(|s| s.at).collect();
    assert_eq!(ats, vec![0.85, 0.925, 0.975]);

    let partial: ContextBudgetPolicy = serde_json::from_value(json!({"ceiling":0.3})).unwrap();
    let ContextBudgetPolicy::On(budget) = partial else {
        panic!("a partial map keeps the ladder armed");
    };
    assert!((budget.ceiling - 0.3).abs() < 1e-9);
    assert_eq!(budget.steps.len(), 3, "unset steps default");

    assert!(serde_json::from_value::<ContextBudgetPolicy>(json!("on")).is_err());
}

#[test]
fn context_budget_validation() {
    let valid = ContextBudget::default();
    assert!(valid.validate().is_ok());

    let ceiling_zero = ContextBudget {
        ceiling: 0.0,
        ..ContextBudget::default()
    };
    assert!(ceiling_zero.validate().is_err());

    let ceiling_high = ContextBudget {
        ceiling: 1.5,
        ..ContextBudget::default()
    };
    assert!(ceiling_high.validate().is_err());

    let mut unordered = ContextBudget::default();
    unordered.steps.swap(0, 1);
    assert!(unordered.validate().is_err());

    let above_kill = ContextBudget {
        kill_at: 0.9,
        ..ContextBudget::default()
    };
    assert!(above_kill.validate().is_err(), "a step at or past kill_at");

    let kill_zero = ContextBudget {
        steps: Vec::new(),
        kill_at: 0.0,
        ..ContextBudget::default()
    };
    assert!(kill_zero.validate().is_err());

    let no_steps = ContextBudget {
        steps: Vec::new(),
        ..ContextBudget::default()
    };
    assert!(no_steps.validate().is_ok(), "a backstop-only ladder");
}

#[test]
fn context_budget_validation_rejects_nan() {
    let nan_ceiling = ContextBudget {
        ceiling: f64::NAN,
        ..ContextBudget::default()
    };
    assert!(nan_ceiling.validate().is_err());

    let nan_kill = ContextBudget {
        kill_at: f64::NAN,
        ..ContextBudget::default()
    };
    assert!(nan_kill.validate().is_err());

    let mut nan_step = ContextBudget::default();
    nan_step.steps[1].at = f64::NAN;
    assert!(nan_step.validate().is_err());
}

#[test]
fn rate_limit_policy_forms() {
    let scalar: RateLimitPolicy = serde_json::from_value(json!("wait")).unwrap();
    assert_eq!(scalar, RateLimitPolicy::All(RateLimitAction::Wait));
    let failover: RateLimitPolicy = serde_json::from_value(json!("failover:backup")).unwrap();
    assert_eq!(
        failover,
        RateLimitPolicy::All(RateLimitAction::Failover("backup".into()))
    );
    assert_eq!(
        serde_json::to_value(&failover).unwrap(),
        json!("failover:backup")
    );
    let map: RateLimitPolicy =
        serde_json::from_value(json!({"claude":"fail","codex":"wait"})).unwrap();
    let RateLimitPolicy::PerEngine(actions) = map else {
        panic!("expected a per-engine map");
    };
    assert_eq!(actions["claude"], RateLimitAction::Fail);
    assert_eq!(actions["codex"], RateLimitAction::Wait);
    assert!(serde_json::from_value::<RateLimitPolicy>(json!("failover:")).is_err());
    assert!(serde_json::from_value::<RateLimitPolicy>(json!("sometimes")).is_err());
}

#[test]
fn enum_wire_names() {
    assert_eq!(
        serde_json::to_value(AgentStatus::CapExceeded).unwrap(),
        json!("cap-exceeded")
    );
    assert_eq!(
        serde_json::to_value(AgentStatus::Orphaned).unwrap(),
        json!("orphaned")
    );
    assert_eq!(
        serde_json::to_value(AgentSource::Ctx).unwrap(),
        json!("ctx")
    );
    assert_eq!(
        serde_json::to_value(AgentSource::Native).unwrap(),
        json!("native")
    );
    assert_eq!(
        serde_json::to_value(SessionState::WaitingInput).unwrap(),
        json!("waiting_input")
    );
    assert_eq!(
        serde_json::to_value(RateLimitedAction::Waiting).unwrap(),
        json!("waiting")
    );
    assert_eq!(
        serde_json::to_value(TaskPhase::Started).unwrap(),
        json!("started")
    );
    assert_eq!(
        serde_json::to_value(Delivery::Injected).unwrap(),
        json!("injected")
    );
    assert_eq!(
        serde_json::to_value(Delivery::Queued).unwrap(),
        json!("queued")
    );
    assert_eq!(
        serde_json::to_value(Delivery::Relayed).unwrap(),
        json!("relayed")
    );
    assert_eq!(
        serde_json::to_value(ForkWorkspace::Fresh).unwrap(),
        json!("fresh")
    );
    assert_eq!(
        serde_json::to_value(ForkWorkspace::Copy).unwrap(),
        json!("copy")
    );
    assert_eq!(
        serde_json::to_value(ForkMechanism::Native).unwrap(),
        json!("native")
    );
    assert_eq!(
        serde_json::to_value(ForkMechanism::Carry).unwrap(),
        json!("carry")
    );
    assert_eq!(
        serde_json::to_value(ForkInitiator::Operator).unwrap(),
        json!("operator")
    );
    assert_eq!(
        serde_json::to_value(ErrorCode::NotFound).unwrap(),
        json!("not_found")
    );
    assert_eq!(ErrorCode::NotFound.as_str(), "not_found");
}

#[test]
fn event_payload_round_trips() {
    let events = [
        Event::SessionState(SessionStateChange {
            state: SessionState::WaitingInput,
            stop_cause: None,
            reason: Some("question q1 pending".into()),
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".into(),
            text: "done".into(),
            r#final: Some(true),
        }),
        Event::QuestionAsked(QuestionAsked {
            question_id: "q1".into(),
            agent_id: "a1".into(),
            questions: vec![
                QuestionSpec {
                    id: "scope".into(),
                    prompt: "Deploy to staging too?".into(),
                    options: Some(vec![
                        QuestionOption {
                            label: "yes".into(),
                            detail: Some("both environments".into()),
                        },
                        QuestionOption {
                            label: "no".into(),
                            detail: None,
                        },
                    ]),
                    freeform: None,
                    multi: Some(true),
                    allow_other: Some(true),
                    notes: Some(true),
                },
                QuestionSpec {
                    id: "reason".into(),
                    prompt: "Ticket ref?".into(),
                    options: None,
                    freeform: Some(true),
                    multi: None,
                    allow_other: None,
                    notes: None,
                },
            ],
            r#async: true,
        }),
        Event::QuestionExpired(QuestionExpired {
            question_id: "q1".into(),
            agent_id: "a1".into(),
        }),
        Event::AgentFinished(AgentFinished {
            agent_id: "a2".into(),
            status: AgentStatus::CapExceeded,
            stop_cause: None,
            message: Some("max_turns_per_agent reached".into()),
        }),
        Event::Usage(Usage {
            agent_id: "a1".into(),
            input_tokens: 1200,
            cached_input_tokens: Some(800),
            output_tokens: 340,
            cost_usd: None,
        }),
        Event::TurnUsage(TurnUsage {
            agent_id: "a1".into(),
            input_tokens: 23106,
            output_tokens: 4,
        }),
        Event::TaskUpdate(TaskUpdate {
            agent_id: "a1".into(),
            task_id: "t1".into(),
            phase: TaskPhase::Finished,
            call_id: Some("call-9".into()),
            status: Some("completed".into()),
            description: None,
            summary: Some("ok".into()),
            usage: Some(TaskUsage {
                tokens: 11506,
                tool_uses: 0,
                duration_ms: 1409,
            }),
        }),
        Event::TurnInterrupted(TurnInterrupted {
            agent_id: "a1".into(),
        }),
        Event::AgentSteered(AgentSteered {
            agent_id: "a2".into(),
            delivery: Delivery::Injected,
            text: "focus on the parser".into(),
        }),
    ];
    for (seq, event) in events.iter().enumerate() {
        let frame = EventFrame::new("s1", seq as u64, event).unwrap();
        let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
        let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
            panic!("expected an event frame");
        };
        assert_eq!(&Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
    }
}

#[test]
fn session_broken_round_trips() {
    let event = Event::SessionBroken(SessionBroken {
        reason: "event log write failed".into(),
    });
    assert_eq!(event.wire_type(), "session.broken");
    let frame = EventFrame::new("s1", 0, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
}

#[test]
fn agent_text_final_field_name() {
    let event = Event::AgentText(AgentText {
        agent_id: "a1".into(),
        text: "hi".into(),
        r#final: Some(true),
    });
    assert_eq!(
        event.to_data().unwrap(),
        json!({"agent_id":"a1","text":"hi","final":true})
    );
}

#[test]
fn question_asked_carries_async_only_when_set() {
    let asked = |r#async| {
        Event::QuestionAsked(QuestionAsked {
            question_id: "q1".into(),
            agent_id: "a1".into(),
            questions: Vec::new(),
            r#async,
        })
        .to_data()
        .unwrap()
    };
    assert_eq!(
        asked(true),
        json!({"question_id":"q1","agent_id":"a1","questions":[],"async":true})
    );
    assert_eq!(
        asked(false),
        json!({"question_id":"q1","agent_id":"a1","questions":[]})
    );
}

#[test]
fn request_payload_round_trips() {
    let requests = [
        Request::ToolRegister(ToolRegister {
            session: "s1".into(),
            tools: vec![ToolSpec {
                name: "inventory".into(),
                description: "query the fleet inventory".into(),
                json_schema: json!({"type":"object"}),
                ask_first: Some(false),
            }],
        }),
        Request::SessionInterrupt(SessionInterrupt {
            session: "s1".into(),
            agent: Some("a2".into()),
        }),
        Request::SessionSend(SessionSend {
            session: "s1".into(),
            text: "switch over".into(),
            agent: Some("a2".into()),
            model: Some("fake-2".into()),
            effort: Some("high".into()),
            engine: Some("beta".into()),
            restart: true,
        }),
        Request::SessionSend(SessionSend {
            session: "s1".into(),
            text: "stay put".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
        Request::SessionRun(SessionRun {
            session: "s1".into(),
            agent: None,
            messages: vec!["one".into(), "two".into()],
            model: Some("fake-2".into()),
            effort: Some("low".into()),
            engine: Some("beta".into()),
            restart: true,
        }),
        Request::SessionRun(SessionRun {
            session: "s1".into(),
            agent: None,
            messages: Vec::new(),
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
        Request::SessionSteer(SessionSteer {
            session: "s1".into(),
            agent: Some("a2".into()),
            text: "focus on the parser".into(),
            restart: true,
        }),
        Request::SessionSteer(SessionSteer {
            session: "s1".into(),
            agent: None,
            text: "wrap up".into(),
            restart: false,
        }),
        Request::Shutdown(ctx::wire::Shutdown {}),
    ];
    for req in &requests {
        let frame = ReqFrame::new("c1", req).unwrap();
        let text = serde_json::to_string(&Frame::Req(frame)).unwrap();
        let Frame::Req(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
            panic!("expected a req frame");
        };
        assert_eq!(&Request::decode(&parsed.r#type, &parsed.data).unwrap(), req);
    }
}

#[test]
fn image_status_reports_a_stale_image_on_the_wire() {
    let ok = ImageStatusOk {
        image: ImageReport {
            present: true,
            label: Some("2".into()),
            stale: true,
        },
        engines: vec![EngineBinaryStatus {
            engine: "claude".into(),
            version: "2.1.201".into(),
            present: true,
        }],
    };
    let value = serde_json::to_value(&ok).unwrap();
    assert_eq!(
        value,
        json!({
            "image": {"present": true, "label": "2", "stale": true},
            "engines": [{"engine": "claude", "version": "2.1.201", "present": true}]
        })
    );
    assert_eq!(serde_json::from_value::<ImageStatusOk>(value).unwrap(), ok);

    // A current image still carries the field; embedders never infer it.
    let current = serde_json::to_value(ImageReport {
        present: true,
        label: Some("3".into()),
        stale: false,
    })
    .unwrap();
    assert_eq!(
        current,
        json!({"present": true, "label": "3", "stale": false})
    );
}

#[test]
fn unknown_fields_are_ignored() {
    let line = r#"{"v":3,"kind":"req","id":"c3","type":"session.send","trace":"t-9",
        "data":{"session":"s1","text":"hi","priority":7}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionSend(send) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.send");
    };
    assert_eq!(send.session, "s1");
    assert_eq!(send.text, "hi");
    assert_eq!(send.agent, None);
    assert_eq!(send.model, None, "an absent model defaults to none");
    assert_eq!(send.effort, None, "an absent effort defaults to none");
    assert_eq!(send.engine, None, "an absent engine defaults to none");

    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":3,"type":"log","shard":2,
        "data":{"level":"info","message":"ok","origin":"proxy"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    assert!(matches!(
        Event::decode(&frame.r#type, &frame.data),
        Ok(Event::Log(_))
    ));
}

#[test]
fn a_session_send_carries_an_optional_model() {
    let line = r#"{"v":3,"kind":"req","id":"c4","type":"session.send",
        "data":{"session":"s1","text":"hi","model":"opus"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionSend(send) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.send");
    };
    assert_eq!(send.model.as_deref(), Some("opus"));
}

#[test]
fn a_send_and_a_run_carry_an_optional_engine() {
    let line = r#"{"v":3,"kind":"req","id":"c5","type":"session.send",
        "data":{"session":"s1","text":"hi","model":"fake-2","engine":"beta"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionSend(send) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.send");
    };
    assert_eq!(send.engine.as_deref(), Some("beta"));
    assert_eq!(send.model.as_deref(), Some("fake-2"));

    let line = r#"{"v":3,"kind":"req","id":"c6","type":"session.run",
        "data":{"session":"s1","messages":[],"engine":"beta"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionRun(run) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.run");
    };
    assert_eq!(run.engine.as_deref(), Some("beta"));
    assert_eq!(run.model, None);

    // An absent engine never serializes.
    let bare = Request::SessionSend(SessionSend {
        session: "s1".into(),
        text: "hi".into(),
        agent: None,
        model: None,
        effort: None,
        engine: None,
        restart: false,
    });
    assert_eq!(bare.to_data().unwrap(), json!({"session":"s1","text":"hi"}));
}

#[test]
fn a_send_and_a_run_carry_an_optional_effort() {
    // Effort rides a send alone, without a model or an engine.
    let line = r#"{"v":3,"kind":"req","id":"c7","type":"session.send",
        "data":{"session":"s1","text":"hi","effort":"high"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionSend(send) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.send");
    };
    assert_eq!(send.effort.as_deref(), Some("high"));
    assert_eq!(send.model, None);
    assert_eq!(send.engine, None);

    let line = r#"{"v":3,"kind":"req","id":"c8","type":"session.run",
        "data":{"session":"s1","messages":["go"],"model":"fake-2","effort":"low","engine":"beta"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionRun(run) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.run");
    };
    assert_eq!(run.effort.as_deref(), Some("low"));
    assert_eq!(run.model.as_deref(), Some("fake-2"));
    assert_eq!(run.engine.as_deref(), Some("beta"));
}

#[test]
fn a_session_steer_carries_no_rider_fields() {
    // An absent agent (the root target) never serializes.
    let bare = Request::SessionSteer(SessionSteer {
        session: "s1".into(),
        agent: None,
        text: "hi".into(),
        restart: false,
    });
    assert_eq!(bare.wire_type(), "session.steer");
    assert_eq!(bare.to_data().unwrap(), json!({"session":"s1","text":"hi"}));

    let line = r#"{"v":3,"kind":"req","id":"c9","type":"session.steer",
        "data":{"session":"s1","agent":"a2","text":"hi"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionSteer(steer) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.steer");
    };
    assert_eq!(steer.session, "s1");
    assert_eq!(steer.agent.as_deref(), Some("a2"));
    assert_eq!(steer.text, "hi");
}

#[test]
fn a_session_steer_ok_carries_the_delivery_class() {
    let ok = SessionSteerOk {
        delivery: Delivery::Queued,
        interrupted: None,
    };
    let value = serde_json::to_value(ok).unwrap();
    assert_eq!(value, json!({"delivery":"queued"}));
    assert_eq!(serde_json::from_value::<SessionSteerOk>(value).unwrap(), ok);

    // A restart steer's answer says whether it interrupted.
    let ok = SessionSteerOk {
        delivery: Delivery::Queued,
        interrupted: Some(true),
    };
    let value = serde_json::to_value(ok).unwrap();
    assert_eq!(value, json!({"delivery":"queued","interrupted":true}));
    assert_eq!(serde_json::from_value::<SessionSteerOk>(value).unwrap(), ok);
}

#[test]
fn an_agent_steered_event_round_trips() {
    let event = Event::AgentSteered(AgentSteered {
        agent_id: "a2".into(),
        delivery: Delivery::Injected,
        text: "check the tests".into(),
    });
    assert_eq!(event.wire_type(), "agent.steered");
    assert_eq!(
        event.to_data().unwrap(),
        json!({"agent_id":"a2","delivery":"injected","text":"check the tests"})
    );
    let frame = EventFrame::new("s1", 7, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
}

#[test]
fn the_delivery_enum_rejects_unknown_members() {
    assert!(serde_json::from_value::<Delivery>(json!("beamed")).is_err());

    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":4,"type":"agent.steered",
        "data":{"agent_id":"a2","delivery":"beamed","text":"hi"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    assert!(matches!(
        Event::decode(&frame.r#type, &frame.data),
        Err(DecodeError::Payload(_))
    ));
}

#[test]
fn a_tool_denied_event_round_trips() {
    let engine = Event::ToolDenied(ToolDenied {
        agent_id: "a1".into(),
        call_id: Some("toolu_01".into()),
        tool: Some("bash".into()),
        command: Some(r#"rm -rf "$D"/*"#.into()),
        reason: "denied in don't ask mode".into(),
        kind: DenialKind::Rule,
    });
    assert_eq!(engine.wire_type(), "tool.denied");
    assert_eq!(
        engine.to_data().unwrap(),
        json!({
            "agent_id": "a1",
            "call_id": "toolu_01",
            "tool": "bash",
            "command": r#"rm -rf "$D"/*"#,
            "reason": "denied in don't ask mode",
            "kind": "rule"
        })
    );
    // A guard refusal names no call: the optional fields are omitted.
    let guard = Event::ToolDenied(ToolDenied {
        agent_id: "a1".into(),
        call_id: None,
        tool: None,
        command: Some("rm -rf /".into()),
        reason: "refused rm of /".into(),
        kind: DenialKind::Guard,
    });
    assert_eq!(
        guard.to_data().unwrap(),
        json!({"agent_id":"a1","command":"rm -rf /","reason":"refused rm of /","kind":"guard"})
    );
    for (seq, event) in [engine, guard].iter().enumerate() {
        let frame = EventFrame::new("s1", seq as u64, event).unwrap();
        let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
        let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
            panic!("expected an event frame");
        };
        assert_eq!(&Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
    }
}

#[test]
fn the_denial_kind_wire_names_are_a_closed_set() {
    for (kind, name) in [
        (DenialKind::Rule, "rule"),
        (DenialKind::Safety, "safety"),
        (DenialKind::Approval, "approval"),
        (DenialKind::Guard, "guard"),
    ] {
        assert_eq!(serde_json::to_value(kind).unwrap(), json!(name));
    }
    let data = json!({"agent_id":"a1","reason":"no","kind":"policy"});
    assert!(matches!(
        Event::decode("tool.denied", &data),
        Err(DecodeError::Payload(_))
    ));
}

#[test]
fn a_session_create_ok_carries_the_steer_block() {
    let ok = SessionCreateOk {
        session: "s1".into(),
        steer: BTreeMap::from([
            (
                "claude".to_owned(),
                SteerCapability {
                    main: Some(Delivery::Queued),
                    native: None,
                },
            ),
            (
                "codex".to_owned(),
                SteerCapability {
                    main: Some(Delivery::Injected),
                    native: Some(Delivery::Injected),
                },
            ),
        ]),
    };
    let value = serde_json::to_value(&ok).unwrap();
    // A null slot still rides the wire: both keys always present.
    assert_eq!(
        value,
        json!({
            "session": "s1",
            "steer": {
                "claude": {"main": "queued", "native": null},
                "codex": {"main": "injected", "native": "injected"}
            }
        })
    );
    assert_eq!(
        serde_json::from_value::<SessionCreateOk>(value).unwrap(),
        ok
    );
}

#[test]
fn a_session_create_ok_without_steer_reads_empty() {
    // A frame from a server built before the steer block existed.
    let ok: SessionCreateOk = serde_json::from_value(json!({"session":"s1"})).unwrap();
    assert_eq!(ok.session, "s1");
    assert!(ok.steer.is_empty());
}

#[test]
fn a_steer_bearing_create_ok_decodes_for_a_consumer_lacking_the_field() {
    // The payload shape of a consumer built before the steer block
    // existed.
    #[derive(Debug, serde::Deserialize)]
    struct BareCreateOk {
        session: String,
    }

    let value = json!({
        "session": "s1",
        "steer": {"codex": {"main": "injected", "native": null}}
    });
    let bare: BareCreateOk = serde_json::from_value(value).unwrap();
    assert_eq!(bare.session, "s1");
}

#[test]
fn usage_field_is_additive() {
    // The payload shape of a peer built before the field existed.
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct BareUsage {
        agent_id: String,
        input_tokens: u64,
        output_tokens: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cost_usd: Option<f64>,
    }
    let bare = BareUsage {
        agent_id: "a1".to_owned(),
        input_tokens: 1200,
        output_tokens: 340,
        cost_usd: Some(0.5),
    };
    let usage = |cached_input_tokens| {
        Event::Usage(Usage {
            agent_id: "a1".to_owned(),
            input_tokens: 1200,
            cached_input_tokens,
            output_tokens: 340,
            cost_usd: Some(0.5),
        })
    };

    // The older peer reads a frame that carries the field.
    let sent = Frame::Event(EventFrame::new("s1", 7, &usage(Some(800))).unwrap());
    let line = serde_json::to_string(&sent).unwrap();
    assert!(line.contains(r#""cached_input_tokens":800"#), "{line}");
    let Frame::Event(received) = serde_json::from_str(&line).unwrap() else {
        panic!("expected an event frame: {line}");
    };
    assert_eq!(
        serde_json::from_value::<BareUsage>(received.data).unwrap(),
        bare
    );

    // Its own frame decodes as not reported and is written back as it came.
    let old = serde_json::to_value(&bare).unwrap();
    let decoded = Event::decode("usage", &old).unwrap();
    assert_eq!(decoded, usage(None));
    assert_eq!(decoded.to_data().unwrap(), old);
}

#[test]
fn an_agent_model_event_round_trips() {
    // A model-only rebind's payload carries no effort field.
    let bare = Event::AgentModel(AgentModel {
        agent_id: "a1".into(),
        model: "fake-2".into(),
        effort: None,
    });
    assert_eq!(bare.wire_type(), "agent.model");
    assert_eq!(
        bare.to_data().unwrap(),
        json!({"agent_id":"a1","model":"fake-2"})
    );

    // An effort-carrying rebind's payload is the full binding.
    let bound = Event::AgentModel(AgentModel {
        agent_id: "a1".into(),
        model: "fake-2".into(),
        effort: Some("high".into()),
    });
    assert_eq!(
        bound.to_data().unwrap(),
        json!({"agent_id":"a1","model":"fake-2","effort":"high"})
    );
    let frame = EventFrame::new("s1", 4, &bound).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), bound);
}

#[test]
fn an_agent_engine_event_round_trips() {
    let event = Event::AgentEngine(AgentEngine {
        agent_id: "a1".into(),
        engine: "beta".into(),
        model: "fake-2".into(),
        effort: None,
    });
    assert_eq!(event.wire_type(), "agent.engine");
    assert_eq!(
        event.to_data().unwrap(),
        json!({"agent_id":"a1","engine":"beta","model":"fake-2"})
    );
    let frame = EventFrame::new("s1", 4, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);

    // A switch whose send supplied an effort carries it in the payload.
    let bound = Event::AgentEngine(AgentEngine {
        agent_id: "a1".into(),
        engine: "beta".into(),
        model: "fake-2".into(),
        effort: Some("high".into()),
    });
    assert_eq!(
        bound.to_data().unwrap(),
        json!({"agent_id":"a1","engine":"beta","model":"fake-2","effort":"high"})
    );
    let frame = EventFrame::new("s1", 5, &bound).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), bound);
}

#[test]
fn an_agent_started_event_round_trips() {
    let started = Event::AgentStarted(AgentStarted {
        agent_id: "a1".into(),
        parent_id: None,
        engine: "beta".into(),
        source: AgentSource::Ctx,
        model: Some("fake-1".into()),
        effort: None,
        name: None,
        depth: 0,
        definition: None,
        phase_index: None,
        phase_title: None,
    });
    assert_eq!(started.wire_type(), "agent.started");
    assert_eq!(
        started.to_data().unwrap(),
        json!({"agent_id":"a1","engine":"beta","source":"ctx","model":"fake-1","depth":0})
    );
    let frame = EventFrame::new("s1", 4, &started).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(
        Event::decode(&parsed.r#type, &parsed.data).unwrap(),
        started
    );

    // A native node may carry no model; the engine's label and the
    // phase fields ride instead.
    let native = Event::AgentStarted(AgentStarted {
        agent_id: "a2".into(),
        parent_id: Some("a1".into()),
        engine: "beta".into(),
        source: AgentSource::Native,
        model: None,
        effort: None,
        name: Some("scout".into()),
        depth: 1,
        definition: None,
        phase_index: Some(2),
        phase_title: Some("survey".into()),
    });
    assert_eq!(
        native.to_data().unwrap(),
        json!({"agent_id":"a2","parent_id":"a1","engine":"beta","source":"native",
            "name":"scout","depth":1,"phase_index":2,"phase_title":"survey"})
    );
    let frame = EventFrame::new("s1", 5, &native).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), native);
}

#[test]
fn stop_cause_roundtrip() {
    let events = |stop_cause| {
        [
            Event::AgentFinished(AgentFinished {
                agent_id: "a1".into(),
                status: AgentStatus::Completed,
                stop_cause,
                message: None,
            }),
            Event::SessionState(SessionStateChange {
                state: SessionState::Completed,
                stop_cause,
                reason: None,
            }),
        ]
    };
    for (cause, name) in [
        (StopCause::Completed, "completed"),
        (StopCause::ContextHandoff, "context_handoff"),
        (StopCause::OutputLimit, "output_limit"),
        (StopCause::EmptyReply, "empty_reply"),
        (StopCause::Refusal, "refusal"),
        (StopCause::MaxTurns, "max_turns"),
        (StopCause::CapExceeded, "cap_exceeded"),
        (StopCause::Orphaned, "orphaned"),
        (StopCause::Interrupted, "interrupted"),
        (StopCause::Error, "error"),
        (StopCause::Unknown, "unknown"),
    ] {
        assert_eq!(serde_json::to_value(cause).unwrap(), name);
        assert_eq!(
            serde_json::from_value::<StopCause>(json!(name)).unwrap(),
            cause
        );
        for event in events(Some(cause)) {
            let data = event.to_data().unwrap();
            assert_eq!(data["stop_cause"], name);
            assert_eq!(Event::decode(event.wire_type(), &data).unwrap(), event);
        }
    }
    assert!(serde_json::from_value::<StopCause>(json!("other")).is_err());
    for event in events(None) {
        let mut data = event.to_data().unwrap();
        assert!(data.get("stop_cause").is_none());
        assert_eq!(Event::decode(event.wire_type(), &data).unwrap(), event);
        data["stop_cause"] = json!("other");
        assert_matches!(
            Event::decode(event.wire_type(), &data),
            Err(DecodeError::Payload(_))
        );
    }
}

#[test]
fn an_orphaned_agent_finish_round_trips() {
    let event = Event::AgentFinished(AgentFinished {
        agent_id: "a2".into(),
        status: AgentStatus::Orphaned,
        stop_cause: None,
        message: None,
    });
    assert_eq!(
        event.to_data().unwrap(),
        json!({"agent_id":"a2","status":"orphaned"})
    );
    let frame = EventFrame::new("s1", 6, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
}

#[test]
fn an_agent_carry_event_round_trips() {
    let event = Event::AgentCarry(AgentCarry {
        agent_id: "a1".into(),
        engine: "codex".into(),
        tokens: 4_200,
        budget: 64_600,
        window: 258_400,
        fallback: false,
        elision: CarryElision {
            output_tails_dropped: 3,
            output_tail_bytes: 640,
            messages_trimmed: 2,
            trimmed_bytes: 9_000,
            old_tool_lines_dropped: 14,
            old_tool_line_bytes: 1_200,
            turns_collapsed: 3,
            collapsed_bytes: 5_500,
            inputs_dropped: 1,
            input_bytes: 80,
            tail_tool_lines_dropped: 4,
            tail_tool_line_bytes: 300,
            cap_halvings: 1,
            floor_overrun: true,
        },
        framing: Some(CarryFraming::Replay),
        after: Some(0),
        through: Some(41),
        fork_prefix: true,
        delivery: Some(CarryDelivery::Prompt),
    });
    assert_eq!(event.wire_type(), "agent.carry");
    let data = event.to_data().unwrap();
    assert_eq!(data["elision"]["output_tails_dropped"], json!(3));
    assert_eq!(data["elision"]["output_tail_bytes"], json!(640));
    assert_eq!(data["framing"], json!("replay"));
    assert_eq!(data["after"], json!(0));
    assert_eq!(data["through"], json!(41));
    assert_eq!(data["fork_prefix"], json!(true));
    assert_eq!(data["delivery"], json!("prompt"));
    let frame = EventFrame::new("s1", 5, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);

    // An empty elision still rides the payload, every field explicit;
    // a bridge omits the fork-prefix flag.
    let bridge = Event::AgentCarry(AgentCarry {
        agent_id: "a1".into(),
        engine: "claude".into(),
        tokens: 10,
        budget: 50_000,
        window: 200_000,
        fallback: false,
        elision: CarryElision::default(),
        framing: Some(CarryFraming::Bridge),
        after: Some(17),
        through: Some(29),
        fork_prefix: false,
        delivery: Some(CarryDelivery::Inject),
    });
    let data = bridge.to_data().unwrap();
    assert_eq!(data["elision"]["messages_trimmed"], json!(0));
    assert_eq!(data["elision"]["output_tails_dropped"], json!(0));
    assert_eq!(data["elision"]["output_tail_bytes"], json!(0));
    assert_eq!(data["elision"]["floor_overrun"], json!(false));
    assert_eq!(data["framing"], json!("bridge"));
    assert_eq!(data["after"], json!(17));
    assert_eq!(data["through"], json!(29));
    assert_eq!(data["delivery"], json!("inject"));
    assert!(data.get("fork_prefix").is_none(), "got {data}");
    assert_eq!(Event::decode("agent.carry", &data).unwrap(), bridge);
}

#[test]
fn an_agent_carry_event_written_before_the_range_fields_still_decodes() {
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":9,"type":"agent.carry",
        "data":{"agent_id":"a1","engine":"codex","tokens":1,"budget":2,"window":3,
        "fallback":false,"elision":{}}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::AgentCarry(carry) = Event::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected agent.carry");
    };
    assert_eq!(carry.framing, None);
    assert_eq!(carry.after, None);
    assert_eq!(carry.through, None);
    assert!(!carry.fork_prefix);
    assert_eq!(carry.delivery, None);
    assert_eq!(
        carry.elision,
        CarryElision::default(),
        "absent tail counts read 0"
    );
    // Re-encoding writes none of the absent fields back.
    let data = Event::AgentCarry(carry).to_data().unwrap();
    for key in ["framing", "after", "through", "fork_prefix", "delivery"] {
        assert!(data.get(key).is_none(), "{key} in {data}");
    }
}

#[test]
fn an_agent_carry_event_tolerates_unknown_fields() {
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":9,"type":"agent.carry",
        "data":{"agent_id":"a1","engine":"codex","tokens":1,"budget":2,"window":3,
        "fallback":true,"elision":{"floor_overrun":true,"future_field":1},"extra":"x"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::AgentCarry(carry) = Event::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected agent.carry");
    };
    assert_eq!(carry.window, 3);
    assert!(carry.fallback);
    assert!(carry.elision.floor_overrun);
    assert_eq!(
        carry.elision.messages_trimmed, 0,
        "absent elision fields default"
    );
}

#[test]
fn an_agent_compacted_event_round_trips() {
    let event = Event::AgentCompacted(AgentCompacted {
        agent_id: "a1".into(),
        tokens_before: 180_000,
        tokens_after: 42_000,
        window: 200_000,
        elision: CarryElision {
            output_tails_dropped: 3,
            output_tail_bytes: 640,
            messages_trimmed: 2,
            trimmed_bytes: 9_000,
            old_tool_lines_dropped: 14,
            old_tool_line_bytes: 1_200,
            turns_collapsed: 3,
            collapsed_bytes: 5_500,
            inputs_dropped: 1,
            input_bytes: 80,
            tail_tool_lines_dropped: 4,
            tail_tool_line_bytes: 300,
            cap_halvings: 1,
            floor_overrun: true,
        },
        trigger: Some("auto".into()),
    });
    assert_eq!(event.wire_type(), "agent.compacted");
    let frame = EventFrame::new("s1", 5, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);

    // An empty elision still rides the payload, every field explicit;
    // an absent trigger stays off the payload.
    let empty = Event::AgentCompacted(AgentCompacted {
        agent_id: "a1".into(),
        tokens_before: 100,
        tokens_after: 90,
        window: 200_000,
        elision: CarryElision::default(),
        trigger: None,
    });
    let data = empty.to_data().unwrap();
    assert_eq!(data["elision"]["messages_trimmed"], json!(0));
    assert_eq!(data["elision"]["floor_overrun"], json!(false));
    assert!(data.get("trigger").is_none());
}

#[test]
fn an_agent_compacted_event_tolerates_unknown_fields() {
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":9,"type":"agent.compacted",
        "data":{"agent_id":"a1","tokens_before":5,"tokens_after":2,"window":3,
        "elision":{"floor_overrun":true,"future_field":1},"extra":"x"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::AgentCompacted(compacted) = Event::decode(&frame.r#type, &frame.data).unwrap()
    else {
        panic!("expected agent.compacted");
    };
    assert_eq!(compacted.tokens_before, 5);
    assert_eq!(compacted.tokens_after, 2);
    assert_eq!(compacted.window, 3);
    assert_eq!(compacted.trigger, None, "an absent trigger defaults");
    assert!(compacted.elision.floor_overrun);
    assert_eq!(
        compacted.elision.messages_trimmed, 0,
        "absent elision fields default"
    );
}

#[test]
fn an_agent_started_frame_tolerates_fields_a_consumer_lacks() {
    // The payload shape of a consumer built before the source, name,
    // and phase fields existed.
    #[derive(Debug, serde::Deserialize)]
    struct BareAgentStarted {
        agent_id: String,
        #[serde(default)]
        parent_id: Option<String>,
        engine: String,
        model: String,
        depth: u32,
        #[serde(default)]
        definition: Option<String>,
    }

    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":8,"type":"agent.started",
        "data":{"agent_id":"a2","parent_id":"a1","engine":"beta","source":"ctx",
        "model":"fake-1","name":"scout","depth":1,"phase_index":2,"phase_title":"survey"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let bare: BareAgentStarted = serde_json::from_value(frame.data).unwrap();
    assert_eq!(bare.agent_id, "a2");
    assert_eq!(bare.parent_id.as_deref(), Some("a1"));
    assert_eq!(bare.engine, "beta");
    assert_eq!(bare.model, "fake-1");
    assert_eq!(bare.depth, 1);
    assert_eq!(bare.definition, None);
}

#[test]
fn an_agent_started_frame_without_source_defaults_to_ctx() {
    // A frame written before the source field existed was always a
    // ctx-driven agent.
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":8,"type":"agent.started",
        "data":{"agent_id":"a1","engine":"beta","model":"fake-1","depth":0}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::AgentStarted(started) = Event::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected agent.started");
    };
    assert_eq!(started.source, AgentSource::Ctx);
}

#[test]
fn turn_started_carries_nudge_only_on_nudge_turns() {
    let draining = Event::TurnStarted(TurnStarted {
        agent_id: "a1".into(),
        nudge: false,
        inputs: None,
    });
    let frame = EventFrame::new("s1", 4, &draining).unwrap();
    assert_eq!(frame.data, json!({"agent_id": "a1"}));

    let nudge = Event::TurnStarted(TurnStarted {
        agent_id: "a1".into(),
        nudge: true,
        inputs: None,
    });
    let frame = EventFrame::new("s1", 5, &nudge).unwrap();
    assert_eq!(frame.data, json!({"agent_id": "a1", "nudge": true}));
    assert_eq!(Event::decode(&frame.r#type, &frame.data).unwrap(), nudge);

    // A frame written before the field existed decodes as a draining
    // turn.
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":6,"type":"turn.started",
        "data":{"agent_id":"a1"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&frame.r#type, &frame.data).unwrap(), draining);
}

#[test]
fn a_draining_turn_started_lists_the_input_seqs_it_consumes() {
    let listing = Event::TurnStarted(TurnStarted {
        agent_id: "a1".into(),
        nudge: false,
        inputs: Some(vec![3, 9]),
    });
    let frame = EventFrame::new("s1", 10, &listing).unwrap();
    assert_eq!(frame.data, json!({"agent_id": "a1", "inputs": [3, 9]}));
    assert_eq!(Event::decode(&frame.r#type, &frame.data).unwrap(), listing);
}

#[test]
fn an_agent_input_carries_a_binding_only_when_bound() {
    let bound = Event::AgentInput(AgentInput {
        agent_id: "a1".into(),
        text: "over to beta".into(),
        engine: Some("beta".into()),
        model: Some("fake-2".into()),
        effort: None,
        injected: false,
    });
    let frame = EventFrame::new("s1", 4, &bound).unwrap();
    assert_eq!(
        frame.data,
        json!({"agent_id": "a1", "text": "over to beta", "engine": "beta", "model": "fake-2"})
    );
    assert_eq!(Event::decode(&frame.r#type, &frame.data).unwrap(), bound);

    // An unbound row, and every row written before the fields existed,
    // carries neither.
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":5,"type":"agent.input",
        "data":{"agent_id":"a1","text":"hi"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let unbound = Event::AgentInput(AgentInput {
        agent_id: "a1".into(),
        text: "hi".into(),
        ..AgentInput::default()
    });
    assert_eq!(Event::decode(&frame.r#type, &frame.data).unwrap(), unbound);
    let frame = EventFrame::new("s1", 5, &unbound).unwrap();
    assert_eq!(frame.data, json!({"agent_id": "a1", "text": "hi"}));
}

#[test]
fn an_agent_input_carries_injected_only_when_set() {
    let input = |injected| {
        Event::AgentInput(AgentInput {
            agent_id: "a1".into(),
            text: "hi".into(),
            injected,
            ..AgentInput::default()
        })
    };
    let frame = EventFrame::new("s1", 6, &input(true)).unwrap();
    assert_eq!(
        frame.data,
        json!({"agent_id": "a1", "text": "hi", "injected": true})
    );
    assert_eq!(
        Event::decode(&frame.r#type, &frame.data).unwrap(),
        input(true)
    );
    let frame = EventFrame::new("s1", 7, &input(false)).unwrap();
    assert_eq!(frame.data, json!({"agent_id": "a1", "text": "hi"}));
}

#[test]
fn an_agent_started_event_carries_the_effort_binding() {
    let started = Event::AgentStarted(AgentStarted {
        agent_id: "a2".into(),
        parent_id: Some("a1".into()),
        engine: "beta".into(),
        source: AgentSource::Ctx,
        model: Some("fake-1".into()),
        effort: Some("low".into()),
        name: None,
        depth: 1,
        definition: None,
        phase_index: None,
        phase_title: None,
    });
    assert_eq!(
        started.to_data().unwrap(),
        json!({"agent_id":"a2","parent_id":"a1","engine":"beta","source":"ctx",
            "model":"fake-1","effort":"low","depth":1})
    );
    let frame = EventFrame::new("s1", 4, &started).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(
        Event::decode(&parsed.r#type, &parsed.data).unwrap(),
        started
    );

    // A frame written before the effort field existed reads as absent.
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":8,"type":"agent.started",
        "data":{"agent_id":"a1","engine":"beta","model":"fake-1","depth":0}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::AgentStarted(bare) = Event::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected agent.started");
    };
    assert_eq!(bare.effort, None);
}

/// A resolved kit whose manifest carries a literal value in every lane
/// the redaction must close: `[env]`, mcp headers, mcp env, and a url
/// with userinfo, query, and fragment credentials.
fn secret_bearing_kit() -> ResolvedKit {
    let manifest: KitManifest = toml::from_str(
        r#"
[env]
APP_KEY = "env-secret"

[[skills]]
name = "react"
engines = ["claude"]

[[skills]]
name = "sql"

[[mcp]]
name = "context7"
transport = "stdio"
command = "npx"
args = ["-y", "--token", "arg-secret"]
env = { API_KEY = "stdio-secret" }
egress = ["mcp.context7.com"]

[[mcp]]
name = "exa"
transport = "http"
url = "https://user:pass@mcp.exa.ai:8443/mcp?api_key=query-secret#frag"
headers = { Authorization = "Bearer header-secret" }
egress = ["mcp.exa.ai"]
"#,
    )
    .unwrap();
    ResolvedKit {
        name: "tools".to_owned(),
        manifest,
    }
}

#[test]
fn a_kit_surface_redacts_every_literal_value_to_key_names() {
    let surface = KitSurface::from(&secret_bearing_kit());
    assert_eq!(
        serde_json::to_value(&surface).unwrap(),
        json!({
            "skills": [
                {"name": "react", "engines": ["claude"]},
                {"name": "sql"},
            ],
            "mcp": [
                {"name": "context7", "transport": "stdio", "command": "npx",
                 "egress": ["mcp.context7.com"], "env_keys": ["API_KEY"]},
                {"name": "exa", "transport": "http",
                 "url": "https://mcp.exa.ai:8443/mcp",
                 "egress": ["mcp.exa.ai"], "header_keys": ["Authorization"]},
            ],
            "env_keys": ["APP_KEY"],
        })
    );
}

#[test]
fn a_kit_surface_strips_a_query_string_credential_from_the_url() {
    let mut kit = secret_bearing_kit();
    kit.manifest.mcp[1].url = Some("https://mcp.example.com/sse?token=sekret".to_owned());
    let surface = KitSurface::from(&kit);
    assert_eq!(
        surface.mcp[1].url.as_deref(),
        Some("https://mcp.example.com/sse")
    );
}

#[test]
fn a_kit_surface_drops_an_unparseable_url() {
    let mut kit = secret_bearing_kit();
    kit.manifest.mcp[1].url = Some("not a url".to_owned());
    let surface = KitSurface::from(&kit);
    assert_eq!(surface.mcp[1].url, None);
}

#[test]
fn a_session_kit_event_round_trips() {
    let event = Event::SessionKit(SessionKit {
        name: "tools".into(),
        kit: KitSurface::from(&secret_bearing_kit()),
    });
    assert_eq!(event.wire_type(), "session.kit");
    let frame = EventFrame::new("s1", 2, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
}

#[test]
fn a_kit_list_request_round_trips() {
    let req = Request::KitList(KitList {});
    assert_eq!(req.wire_type(), "kit.list");
    let frame = Frame::Req(ReqFrame::new("c1", &req).unwrap());
    assert_eq!(
        as_value(&frame),
        json!({"v":3,"kind":"req","id":"c1","type":"kit.list","data":{}})
    );
    // A null data field decodes too, like every field-less payload.
    assert_eq!(Request::decode("kit.list", &Value::Null).unwrap(), req);
}

#[test]
fn a_kit_list_row_carries_exactly_one_of_kit_and_error() {
    let ok = KitListOk {
        kits: vec![
            KitRow {
                name: "broken".into(),
                kit: None,
                error: Some("kit.toml is missing".into()),
            },
            KitRow {
                name: "tools".into(),
                kit: Some(KitSurface {
                    skills: vec![],
                    mcp: vec![],
                    env_keys: vec![],
                }),
                error: None,
            },
        ],
    };
    assert_eq!(
        serde_json::to_value(&ok).unwrap(),
        json!({"kits": [
            {"name": "broken", "error": "kit.toml is missing"},
            {"name": "tools", "kit": {"skills": [], "mcp": []}},
        ]})
    );
}

#[test]
fn a_session_list_row_without_a_kit_reads_as_kitless() {
    // A row from a daemon built before the kit field existed.
    let listing: SessionListOk = serde_json::from_value(json!({"sessions": [
        {"session": "s1", "state": "running", "engine": "fake",
         "pins": {}, "profiles": {"fake": "default"}}
    ]}))
    .unwrap();
    assert_eq!(listing.sessions[0].kit, None);
}

#[test]
fn a_session_fork_request_round_trips() {
    let req = Request::SessionFork(SessionFork {
        session: "s1".into(),
        seq: Some(42),
        workspace: ForkWorkspace::Copy,
        engine: Some("codex".into()),
        model: Some("gpt-5.4-mini".into()),
        effort: Some("low".into()),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
    });
    assert_eq!(req.wire_type(), "session.fork");
    let frame = Frame::Req(ReqFrame::new("c1", &req).unwrap());
    assert_eq!(
        as_value(&frame),
        json!({
            "v":3,"kind":"req","id":"c1","type":"session.fork",
            "data":{"session":"s1","seq":42,"workspace":"copy","engine":"codex",
                "model":"gpt-5.4-mini","effort":"low","profiles":{"codex":"default"}}
        })
    );
    let text = serde_json::to_string(&frame).unwrap();
    let Frame::Req(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected a req frame");
    };
    assert_eq!(
        &Request::decode(&parsed.r#type, &parsed.data).unwrap(),
        &req
    );
}

#[test]
fn a_minimal_session_fork_request_omits_absent_fields() {
    let req = Request::SessionFork(SessionFork {
        session: "s1".into(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    });
    assert_eq!(
        req.to_data().unwrap(),
        json!({"session":"s1","workspace":"fresh"})
    );
    assert_eq!(
        Request::decode("session.fork", &json!({"session":"s1","workspace":"fresh"})).unwrap(),
        req
    );
}

#[test]
fn a_session_fork_request_tolerates_unknown_fields() {
    let line = r#"{"v":3,"kind":"req","id":"c7","type":"session.fork",
        "data":{"session":"s1","workspace":"fresh","branch_name":"b1"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Request::SessionFork(fork) = Request::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.fork");
    };
    assert_eq!(fork.session, "s1");
    assert_eq!(fork.workspace, ForkWorkspace::Fresh);
    assert_eq!(fork.seq, None, "an absent seq defaults to none");
    assert_eq!(fork.engine, None);
    assert_eq!(fork.model, None);
    assert_eq!(fork.effort, None);
    assert!(fork.profiles.is_empty(), "absent profiles default empty");
}

#[test]
fn the_fork_workspace_enum_rejects_unknown_members() {
    assert!(serde_json::from_value::<ForkWorkspace>(json!("shared")).is_err());

    let data = json!({"session":"s1","workspace":"shared"});
    assert!(matches!(
        Request::decode("session.fork", &data),
        Err(DecodeError::Payload(_))
    ));

    // The workspace field is required; a fork without one fails decode.
    let data = json!({"session":"s1"});
    assert!(matches!(
        Request::decode("session.fork", &data),
        Err(DecodeError::Payload(_))
    ));
}

#[test]
fn a_session_fork_ok_round_trips() {
    let ok = SessionForkOk {
        session: "s2".into(),
        seq: 17,
        mechanism: ForkMechanism::Native,
        engine: "claude".into(),
        model: "haiku".into(),
    };
    let value = serde_json::to_value(&ok).unwrap();
    assert_eq!(
        value,
        json!({
            "session": "s2", "seq": 17, "mechanism": "native",
            "engine": "claude", "model": "haiku"
        })
    );
    assert_eq!(serde_json::from_value::<SessionForkOk>(value).unwrap(), ok);
}

#[test]
fn a_session_fork_ok_tolerates_unknown_fields() {
    let ok: SessionForkOk = serde_json::from_value(json!({
        "session": "s2", "seq": 17, "mechanism": "carry",
        "engine": "codex", "model": "gpt-5.4-mini", "cache": "warm"
    }))
    .unwrap();
    assert_eq!(ok.mechanism, ForkMechanism::Carry);
    assert_eq!(ok.seq, 17);
}

#[test]
fn a_session_lineage_event_round_trips() {
    let event = Event::SessionLineage(SessionLineage {
        parent: "s1".into(),
        seq: 17,
        requested_seq: Some(23),
        initiator: ForkInitiator::Operator,
        mechanism: ForkMechanism::Native,
        engine: "claude".into(),
        model: "haiku".into(),
    });
    assert_eq!(event.wire_type(), "session.lineage");
    let frame = EventFrame::new("s2", 2, &event).unwrap();
    let text = serde_json::to_string(&Frame::Event(frame)).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);

    // A fork requested without a seq carries no requested_seq at all.
    let newest = Event::SessionLineage(SessionLineage {
        parent: "s1".into(),
        seq: 17,
        requested_seq: None,
        initiator: ForkInitiator::Operator,
        mechanism: ForkMechanism::Carry,
        engine: "codex".into(),
        model: "gpt-5.4-mini".into(),
    });
    assert_eq!(
        newest.to_data().unwrap(),
        json!({
            "parent": "s1", "seq": 17, "initiator": "operator",
            "mechanism": "carry", "engine": "codex", "model": "gpt-5.4-mini"
        })
    );
}

#[test]
fn a_session_lineage_event_tolerates_unknown_fields() {
    let line = r#"{"v":3,"kind":"event","sid":"s2","seq":2,"type":"session.lineage",
        "data":{"parent":"s1","seq":17,"initiator":"operator","mechanism":"native",
        "engine":"claude","model":"haiku","depth":1}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::SessionLineage(lineage) = Event::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.lineage");
    };
    assert_eq!(lineage.parent, "s1");
    assert_eq!(lineage.seq, 17);
    assert_eq!(
        lineage.requested_seq, None,
        "an absent requested_seq defaults to none"
    );
    assert_eq!(lineage.mechanism, ForkMechanism::Native);
}

#[test]
fn a_session_forked_event_round_trips() {
    let event = Event::SessionForked(SessionForked {
        session: "s2".into(),
        seq: 17,
        initiator: ForkInitiator::Operator,
    });
    assert_eq!(event.wire_type(), "session.forked");
    let frame = EventFrame::new("s1", 40, &event).unwrap();
    let value = as_value(&Frame::Event(frame));
    assert_eq!(
        value["data"],
        json!({"session": "s2", "seq": 17, "initiator": "operator"})
    );
    let text = serde_json::to_string(&value).unwrap();
    let Frame::Event(parsed) = serde_json::from_str::<Frame>(&text).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(Event::decode(&parsed.r#type, &parsed.data).unwrap(), event);
}

#[test]
fn a_session_forked_event_tolerates_unknown_fields() {
    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":40,"type":"session.forked",
        "data":{"session":"s2","seq":17,"initiator":"operator","label":"edit"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    let Event::SessionForked(forked) = Event::decode(&frame.r#type, &frame.data).unwrap() else {
        panic!("expected session.forked");
    };
    assert_eq!(forked.session, "s2");
    assert_eq!(forked.seq, 17);
    assert_eq!(forked.initiator, ForkInitiator::Operator);
}

#[test]
fn the_fork_initiator_enum_rejects_unknown_members() {
    assert!(serde_json::from_value::<ForkInitiator>(json!("scheduler")).is_err());

    let line = r#"{"v":3,"kind":"event","sid":"s1","seq":40,"type":"session.forked",
        "data":{"session":"s2","seq":17,"initiator":"scheduler"}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    assert!(matches!(
        Event::decode(&frame.r#type, &frame.data),
        Err(DecodeError::Payload(_))
    ));
}

#[test]
fn a_session_attach_ok_carries_an_optional_lineage() {
    let ok = SessionAttachOk {
        last_seq: 40,
        lineage: Some(Lineage {
            parent: "s1".into(),
            seq: 17,
            initiator: ForkInitiator::Operator,
        }),
    };
    let value = serde_json::to_value(&ok).unwrap();
    assert_eq!(
        value,
        json!({
            "last_seq": 40,
            "lineage": {"parent": "s1", "seq": 17, "initiator": "operator"}
        })
    );
    assert_eq!(
        serde_json::from_value::<SessionAttachOk>(value).unwrap(),
        ok
    );

    // A non-fork's attach ok carries no lineage field at all.
    let root = SessionAttachOk {
        last_seq: 40,
        lineage: None,
    };
    assert_eq!(
        serde_json::to_value(&root).unwrap(),
        json!({"last_seq": 40})
    );

    // A frame from a server built before the field existed reads as a
    // non-fork.
    let old: SessionAttachOk = serde_json::from_value(json!({"last_seq": 7})).unwrap();
    assert_eq!(old.lineage, None);
}

#[test]
fn a_session_list_row_carries_an_optional_lineage() {
    let listing: SessionListOk = serde_json::from_value(json!({"sessions": [
        {"session": "s2", "state": "waiting_input", "engine": "fake", "pins": {},
         "lineage": {"parent": "s1", "seq": 17, "initiator": "operator"}},
        {"session": "s1", "state": "running", "engine": "fake", "pins": {}}
    ]}))
    .unwrap();
    assert_eq!(
        listing.sessions[0].lineage,
        Some(Lineage {
            parent: "s1".into(),
            seq: 17,
            initiator: ForkInitiator::Operator,
        })
    );
    assert_eq!(listing.sessions[1].lineage, None);

    // A rootless row serializes without the field.
    let value = serde_json::to_value(&listing).unwrap();
    assert!(value["sessions"][1].get("lineage").is_none());
}

#[test]
fn unknown_event_type_is_skippable() {
    let line =
        r#"{"v":3,"kind":"event","sid":"s1","seq":7,"type":"session.hologram","data":{"x":1}}"#;
    let Frame::Event(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected an event frame");
    };
    assert_eq!(frame.seq, 7);
    let Err(DecodeError::UnknownType(t)) = Event::decode(&frame.r#type, &frame.data) else {
        panic!("expected an unknown type");
    };
    assert_eq!(t, "session.hologram");
}

#[test]
fn unknown_request_type_routes_to_unsupported() {
    let line = r#"{"v":3,"kind":"req","id":"c9","type":"session.freeze","data":{"session":"s1"}}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    let Err(DecodeError::UnknownType(t)) = Request::decode(&frame.r#type, &frame.data) else {
        panic!("expected an unknown type");
    };
    let res = ResFrame::error(
        &frame.id,
        ErrorCode::Unsupported,
        format!("unknown request type {t:?}"),
    );
    let value = serde_json::to_value(Frame::Res(res)).unwrap();
    assert_eq!(value["id"], "c9");
    assert_eq!(value["ok"], json!(false));
    assert_eq!(value["error"]["code"], "unsupported");
}

#[test]
fn request_without_data_decodes() {
    let line = r#"{"v":3,"kind":"req","id":"c4","type":"shutdown"}"#;
    let Frame::Req(frame) = serde_json::from_str::<Frame>(line).unwrap() else {
        panic!("expected a req frame");
    };
    assert!(matches!(
        Request::decode(&frame.r#type, &frame.data),
        Ok(Request::Shutdown(_))
    ));
}

fn hello_frame(id: &str) -> Frame {
    Frame::Req(
        ReqFrame::new(
            id,
            &Request::Hello(Hello {
                proto: vec![3],
                ..Hello::default()
            }),
        )
        .unwrap(),
    )
}

fn encode_lines(frames: &[Frame]) -> Vec<u8> {
    let mut out = Vec::new();
    for frame in frames {
        serde_json::to_writer(&mut out, frame).unwrap();
        out.push(b'\n');
    }
    out
}

#[tokio::test]
async fn reads_multiple_frames_from_one_buffer() {
    let frames = vec![hello_frame("c1"), hello_frame("c2"), hello_frame("c3")];
    let bytes = encode_lines(&frames);
    let mut reader: FrameReader<&[u8]> = FrameReader::new(bytes.as_slice(), FrameCodec);
    let mut seen = Vec::new();
    while let Some(item) = reader.next().await {
        seen.push(item.unwrap().unwrap());
    }
    assert_eq!(seen, frames);
}

#[test]
fn decodes_frame_split_across_reads() {
    let bytes = encode_lines(&[hello_frame("c1")]);
    let (first, rest) = bytes.split_at(10);
    let mut codec = FrameCodec;
    let mut buf = BytesMut::from(first);
    assert!(codec.decode(&mut buf).unwrap().is_none());
    buf.extend_from_slice(rest);
    let frame = codec.decode(&mut buf).unwrap().unwrap().unwrap();
    assert_eq!(frame, hello_frame("c1"));
    assert!(buf.is_empty());
}

#[tokio::test]
async fn malformed_line_recovers() {
    let mut bytes = b"this is not json\n".to_vec();
    bytes.extend_from_slice(&encode_lines(&[hello_frame("c1")]));
    let mut reader: FrameReader<&[u8]> = FrameReader::new(bytes.as_slice(), FrameCodec);
    let first = reader.next().await.unwrap().unwrap();
    assert!(first.is_err());
    let second = reader.next().await.unwrap().unwrap();
    assert_eq!(second.unwrap(), hello_frame("c1"));
    assert!(reader.next().await.is_none());
}

#[tokio::test]
async fn torn_final_line_is_not_yielded() {
    let mut bytes = encode_lines(&[hello_frame("c1")]);
    bytes.extend_from_slice(br#"{"v":3,"kind":"req","id":"c2"#);
    let mut reader: FrameReader<&[u8]> = FrameReader::new(bytes.as_slice(), FrameCodec);
    let first = reader.next().await.unwrap().unwrap();
    assert_eq!(first.unwrap(), hello_frame("c1"));
    assert!(reader.next().await.is_none());
}

#[tokio::test]
async fn writer_reader_round_trip() {
    let frames = vec![
        hello_frame("c1"),
        Frame::Res(ResFrame::error("c2", ErrorCode::Stale, "already answered")),
        Frame::Event(
            EventFrame::new(
                "s1",
                1,
                &Event::SessionState(SessionStateChange {
                    state: SessionState::Running,
                    stop_cause: None,
                    reason: None,
                }),
            )
            .unwrap(),
        ),
    ];
    let mut writer: FrameWriter<Vec<u8>> = FrameWriter::new(Vec::new(), FrameCodec);
    for frame in &frames {
        writer.send(frame).await.unwrap();
    }
    let bytes = writer.into_inner();
    #[expect(
        clippy::naive_bytecount,
        reason = "a few bytes; not worth a bytecount dependency"
    )]
    let newlines = bytes.iter().filter(|b| **b == b'\n').count();
    assert_eq!(newlines, frames.len());
    let mut reader: FrameReader<&[u8]> = FrameReader::new(bytes.as_slice(), FrameCodec);
    let mut seen = Vec::new();
    while let Some(item) = reader.next().await {
        seen.push(item.unwrap().unwrap());
    }
    assert_eq!(seen, frames);
}

#[test]
fn session_list_round_trips_optional_stop_causes() {
    let rows = json!({"sessions":[
        {"session":"s1","engine":"fake","state":"failed","pins":{},"stop_cause":"refusal"},
        {"session":"s2","engine":"fake","state":"running","pins":{}}
    ]});
    let listed: SessionListOk = serde_json::from_value(rows.clone()).unwrap();
    assert_eq!(serde_json::to_value(listed).unwrap(), rows);
}

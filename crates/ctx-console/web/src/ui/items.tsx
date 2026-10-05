import { useEffect, useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import {
  answerApproval,
  answerQuestion,
  downloadWorkspaceFile,
  openSession,
  readWorkspaceFile,
} from "../actions";
import { fileName, isImagePath, splitAttachments } from "../attachments";
import { argsCommand, argsPaths, compactJson, fmtCost, fmtTokens, prettyJson } from "../format";
import type { CarryElision, Item, QuestionSpec } from "../store";
import type { QuestionAnswer, QuestionAnswers } from "../wire";
import { Spinner } from "./bits";

const G = {
  text: "\u25CF",
  thinking: "\u2733\uFE0E",
  toolRun: "\u25CB",
  toolDone: "\u25CF",
  callback: "\u25C8",
  question: "?",
  approval: "!",
  agentStart: "\u25B8",
  agentEnd: "\u25AA",
  result: "\u25C6",
  dot: "\u00B7",
  cross: "\u00D7",
};

function Row({
  glyph,
  glyphClass,
  depth,
  children,
  bodyClass,
}: {
  glyph: ComponentChildren;
  glyphClass?: string;
  depth: number;
  children: ComponentChildren;
  bodyClass?: string;
}) {
  return (
    <div class={`tl-row${depth > 0 ? " tl-nested" : ""}`} style={depth > 0 ? { paddingLeft: `${depth * 20}px` } : undefined}>
      <span class={`tl-gutter ${glyphClass ?? ""}`} aria-hidden="true">
        {glyph}
      </span>
      <div class={`tl-body ${bodyClass ?? ""}`}>{children}</div>
    </div>
  );
}

function JsonBlock({ value, label }: { value: unknown; label: string }) {
  const text = prettyJson(value);
  if (text.length > 400) {
    return (
      <details class="fold">
        <summary>
          {label} <span class="fold-hint">({text.length} chars)</span>
        </summary>
        <pre class="code-block">{text}</pre>
      </details>
    );
  }
  return <pre class="code-block">{text}</pre>;
}

// The operator's in-progress entries for one question of a form.
interface AnswerDraft {
  selected: string[];
  other: string;
  notes: string;
  text: string;
}

const EMPTY_DRAFT: AnswerDraft = { selected: [], other: "", notes: "", text: "" };

// Turns a draft into the answer object to submit, or undefined when the
// question was left unanswered and must stay out of the request.
function draftAnswer(q: QuestionSpec, d: AnswerDraft): QuestionAnswer | undefined {
  if (!q.options) {
    const text = d.text.trim();
    return text ? { text } : undefined;
  }
  const a: QuestionAnswer = {};
  if (d.selected.length > 0) a.selected = d.selected;
  const other = d.other.trim();
  if (q.allowOther && other) a.other = other;
  if (a.selected === undefined && a.other === undefined) return undefined;
  const notes = d.notes.trim();
  if (q.notes && notes) a.notes = notes;
  return a;
}

function answerLine(q: QuestionSpec, a: QuestionAnswer | undefined): string {
  if (!a) return "no answer";
  if (!q.options) return `answer: ${a.text ?? ""}`;
  const parts = [...(a.selected ?? [])];
  if (a.other !== undefined) parts.push(a.other);
  const notes = a.notes !== undefined ? ` (${a.notes})` : "";
  return `answer: ${parts.join(", ")}${notes}`;
}

function QuestionCard({ sid, item }: { sid: string; item: Extract<Item, { kind: "question" }> }) {
  const [drafts, setDrafts] = useState<Record<string, AnswerDraft>>({});
  const [busy, setBusy] = useState(false);

  const send = (answers: QuestionAnswers) => {
    setBusy(true);
    void answerQuestion(sid, item.questionId, answers).finally(() => setBusy(false));
  };

  const setDraft = (id: string, part: Partial<AnswerDraft>) => {
    setDrafts((ds) => ({ ...ds, [id]: { ...(ds[id] ?? EMPTY_DRAFT), ...part } }));
  };

  const toggle = (q: QuestionSpec, label: string) => {
    setDrafts((ds) => {
      const d = ds[q.id] ?? EMPTY_DRAFT;
      const had = d.selected.includes(label);
      const selected = q.multi
        ? had
          ? d.selected.filter((l) => l !== label)
          : [...d.selected, label]
        : had
          ? []
          : [label];
      return { ...ds, [q.id]: { ...d, selected } };
    });
  };

  const collect = (): QuestionAnswers => {
    const answers: QuestionAnswers = {};
    for (const q of item.questions) {
      const a = draftAnswer(q, drafts[q.id] ?? EMPTY_DRAFT);
      if (a) answers[q.id] = a;
    }
    return answers;
  };

  const closed = item.answered || item.expired;

  const submit = () => {
    if (busy || closed) return;
    const answers = collect();
    if (Object.keys(answers).length > 0) send(answers);
  };

  const disabled = closed || busy;
  const lone = item.questions.length === 1 ? item.questions[0] : undefined;
  // A lone single-select question with no free input answers straight
  // from its option buttons; everything else drafts and submits as one.
  const oneClick =
    lone !== undefined && lone.options !== undefined && !lone.multi && !lone.allowOther && !lone.notes;
  return (
    <div class={`ask-card${closed ? " ask-done" : ""}`} role="group" aria-label="question from agent">
      <div class="ask-head">
        <span class="ask-badge">question</span>
        {!closed && !item.async && <span class="ask-wait">session is waiting on you</span>}
        {item.answered && <span class="ask-answered">answered</span>}
        {item.expired && <span class="ask-expired">expired</span>}
      </div>
      {item.async && !closed && <p class="ask-note">The agent keeps working while this is open.</p>}
      {item.questions.map((q) => {
        const d = drafts[q.id] ?? EMPTY_DRAFT;
        const got = item.answers?.[q.id];
        return (
          <div key={q.id} class="ask-q">
            <p class="ask-prompt">{q.prompt}</p>
            {q.options && !q.multi && (
              <div class="ask-options">
                {q.options.map((opt) => (
                  <button
                    key={opt.label}
                    class={`btn btn-option${(item.answered ? got?.selected?.includes(opt.label) === true : d.selected.includes(opt.label)) ? " btn-option-picked" : ""}`}
                    disabled={disabled}
                    onClick={() =>
                      oneClick ? send({ [q.id]: { selected: [opt.label] } }) : toggle(q, opt.label)
                    }
                  >
                    {opt.label}
                    {opt.detail && <span class="ask-opt-detail">{opt.detail}</span>}
                  </button>
                ))}
              </div>
            )}
            {q.options && q.multi && (
              <div class="ask-options ask-multi">
                {q.options.map((opt) => (
                  <label key={opt.label} class="ask-check">
                    <input
                      type="checkbox"
                      disabled={disabled}
                      checked={
                        item.answered
                          ? got?.selected?.includes(opt.label) === true
                          : d.selected.includes(opt.label)
                      }
                      onChange={() => toggle(q, opt.label)}
                    />
                    {opt.label}
                    {opt.detail && <span class="ask-opt-detail">{opt.detail}</span>}
                  </label>
                ))}
              </div>
            )}
            {q.options && q.allowOther && !closed && (
              <input
                class="input mono"
                placeholder="Or type another answer"
                value={d.other}
                disabled={disabled}
                onInput={(e) => setDraft(q.id, { other: (e.target as HTMLInputElement).value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && lone === q) submit();
                }}
              />
            )}
            {q.options && q.notes && !closed && (
              <input
                class="input"
                placeholder="Notes (optional, sent with a selection)"
                value={d.notes}
                disabled={disabled}
                onInput={(e) => setDraft(q.id, { notes: (e.target as HTMLInputElement).value })}
              />
            )}
            {!q.options && !closed && (
              <input
                class="input mono"
                placeholder="Type your answer"
                value={d.text}
                disabled={disabled}
                onInput={(e) => setDraft(q.id, { text: (e.target as HTMLInputElement).value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && lone === q) submit();
                }}
              />
            )}
            {item.answered && <p class="ask-final mono">{answerLine(q, got)}</p>}
          </div>
        );
      })}
      {!closed && !oneClick && (
        <div class="ask-actions">
          <button
            class="btn btn-primary btn-sm"
            disabled={disabled || Object.keys(collect()).length === 0}
            onClick={submit}
          >
            {busy ? <Spinner /> : "Answer"}
          </button>
        </div>
      )}
      {item.error && <p class="form-error">{item.error}</p>}
    </div>
  );
}

function ApprovalCard({ sid, item }: { sid: string; item: Extract<Item, { kind: "approval" }> }) {
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);

  const decide = (allow: boolean) => {
    setBusy(true);
    void answerApproval(sid, item.approvalId, allow, reason).finally(() => setBusy(false));
  };

  return (
    <div class={`approve-card${item.decided ? " ask-done" : ""}`} role="group" aria-label="approval request">
      <div class="ask-head">
        <span class="approve-badge">approval</span>
        {item.decided ? (
          <span class={item.allow ? "approve-allowed" : "approve-denied"}>
            {item.allow ? "allowed" : "denied"}
          </span>
        ) : (
          <span class="ask-wait">agent wants to run</span>
        )}
      </div>
      <p class="approve-op mono">{item.op}</p>
      <JsonBlock value={item.args} label="arguments" />
      {!item.decided && (
        <>
          <input
            class="input approve-reason"
            placeholder="Reason (optional, sent with a denial)"
            value={reason}
            disabled={busy}
            onInput={(e) => setReason((e.target as HTMLInputElement).value)}
          />
          <div class="ask-actions">
            <button class="btn btn-primary btn-sm" disabled={busy} onClick={() => decide(true)}>
              Allow
            </button>
            <button class="btn btn-danger btn-sm" disabled={busy} onClick={() => decide(false)}>
              Deny
            </button>
          </div>
        </>
      )}
      {item.error && <p class="form-error">{item.error}</p>}
    </div>
  );
}

function ToolCard({ item }: { item: Extract<Item, { kind: "tool" }> }) {
  const cmd = argsCommand(item.args);
  const paths = argsPaths(item.args);
  const result = item.result;
  const resultText =
    result === undefined
      ? undefined
      : typeof result === "object" &&
          result !== null &&
          "output" in result &&
          typeof result.output === "string"
        ? result.output
        : typeof result === "string"
          ? result
          : prettyJson(result);
  return (
    <div class={`tool-card${item.done ? (item.ok ? " tool-ok" : " tool-err") : " tool-running"}`}>
      <div class="tool-head">
        {!item.done && <Spinner />}
        <span class="tool-name mono">{item.displayName ?? item.tool}</span>
        {item.displayName && <span class="tool-path mono">{item.tool}</span>}
        {paths.length > 0 && <span class="tool-path mono">{paths.join("  ")}</span>}
        {item.done && (
          <span class={`tool-state ${item.ok ? "tool-state-ok" : "tool-state-err"}`}>
            {item.ok ? "ok" : "failed"}
          </span>
        )}
      </div>
      {cmd !== undefined ? (
        <pre class="code-block tool-cmd">
          <span class="tool-prompt">$ </span>
          {cmd}
        </pre>
      ) : (
        <JsonBlock value={item.args} label="arguments" />
      )}
      {item.output && <pre class="tool-out">{item.output}</pre>}
      {item.done && item.error && <p class="tool-error">{item.error}</p>}
      {item.done && item.ok && resultText !== undefined && resultText !== "" && (
        resultText.length > 300 ? (
          <details class="fold">
            <summary>
              result <span class="fold-hint">({resultText.length} chars)</span>
            </summary>
            <pre class="code-block">{resultText}</pre>
          </details>
        ) : (
          <pre class="code-block tool-result">{resultText}</pre>
        )
      )}
    </div>
  );
}

const NOTIFY_GLYPH: Record<string, string> = { info: "i", warn: "!", error: G.cross };

function count(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

// The itemized cuts a carry or compaction reported; empty when the
// producer itemized nothing.
function elisionCuts(e: CarryElision): string[] {
  const cuts: string[] = [];
  if (e.outputTailsDropped) cuts.push(`${count(e.outputTailsDropped, "output tail")} dropped`);
  if (e.messagesTrimmed) cuts.push(`${count(e.messagesTrimmed, "message")} trimmed`);
  if (e.toolLinesDropped) cuts.push(`${count(e.toolLinesDropped, "tool line")} dropped`);
  if (e.turnsCollapsed) cuts.push(`${count(e.turnsCollapsed, "turn")} collapsed`);
  if (e.inputsDropped) cuts.push(`${count(e.inputsDropped, "input")} dropped`);
  if (e.floorOverrun) cuts.push("budget floor overrun");
  return cuts;
}

// An attached image, read out of the workspace over the wire into a
// local object URL for the tag's lifetime.
function AttachmentImage({ sid, rel }: { sid: string; rel: string }) {
  const [url, setUrl] = useState<string | undefined>(undefined);
  useEffect(() => {
    let objectUrl: string | undefined;
    let live = true;
    readWorkspaceFile(sid, rel, Number.MAX_SAFE_INTEGER)
      .then(({ bytes }) => {
        const made = URL.createObjectURL(new Blob([bytes]));
        if (live) {
          objectUrl = made;
          setUrl(made);
        } else {
          URL.revokeObjectURL(made);
        }
      })
      .catch(() => undefined);
    return () => {
      live = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [sid, rel]);
  if (!url) {
    return (
      <span class="tl-attach-file mono" title={rel}>
        {fileName(rel)}
      </span>
    );
  }
  return <img class="tl-attach-img" src={url} alt={fileName(rel)} loading="lazy" />;
}

// An attached file, downloaded over the wire on click.
function AttachmentFile({ sid, rel }: { sid: string; rel: string }) {
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  return (
    <>
      <button
        class="tl-attach-file mono"
        disabled={busy}
        title={rel}
        onClick={() => {
          setBusy(true);
          setFailed(false);
          downloadWorkspaceFile(sid, rel)
            .catch(() => setFailed(true))
            .finally(() => setBusy(false));
        }}
      >
        {fileName(rel)}
      </button>
      {failed && <span class="form-error">Download failed</span>}
    </>
  );
}

export function TimelineItem({
  sid,
  item,
  onFork,
}: {
  sid: string;
  item: Item;
  // offered on input items: fork the session from just before this
  // message, carrying its text for editing
  onFork?: (seq: number, text: string) => void;
}) {
  switch (item.kind) {
    case "divider":
      return (
        <div class={`tl-divider tl-divider-${item.state}`}>
          <span class="tl-divider-label">
            {item.state.replace("_", " ")}
            {item.reason ? ` ${G.dot} ${item.reason}` : ""}
          </span>
        </div>
      );
    case "input": {
      const { text, attachments } = splitAttachments(item.text);
      return (
        <div
          class={`tl-input-row${item.depth > 0 ? " tl-nested" : ""}`}
          style={item.depth > 0 ? { paddingLeft: `${item.depth * 20}px` } : undefined}
        >
          {onFork && (
            <button
              class="input-fork mono"
              title="Fork the session from just before this message"
              aria-label={`fork before the message at seq ${item.seq}`}
              onClick={() => onFork(item.seq, item.text)}
            >
              {"\u21B3"} fork
            </button>
          )}
          <div class={`tl-input-bubble${item.pending ? " tl-input-queued" : ""}`}>
            {item.pending && <span class="tl-input-state">queued</span>}
            {text && <div class="tl-text">{text}</div>}
            {attachments.length > 0 && (
              <div class="tl-attach-list">
                {attachments.map((rel) =>
                  isImagePath(rel) ? (
                    <AttachmentImage key={rel} sid={sid} rel={rel} />
                  ) : (
                    <AttachmentFile key={rel} sid={sid} rel={rel} />
                  ),
                )}
              </div>
            )}
          </div>
        </div>
      );
    }
    case "interrupted":
      return (
        <div class="tl-divider tl-divider-interrupted">
          <span class="tl-divider-label">interrupted</span>
        </div>
      );
    case "profile":
      return (
        <div class="tl-divider tl-divider-profile">
          <span class="tl-divider-label">
            switched to account {item.profile}
          </span>
        </div>
      );
    case "engine-switch":
      return (
        <div class="tl-divider tl-divider-engine">
          <span class="tl-divider-label">
            {item.agentId} {G.dot} {item.from ? `${item.from} \u2192 ` : "switched to "}
            {item.engine}/{item.model}
            {item.effort ? ` (${item.effort})` : ""}
          </span>
        </div>
      );
    case "model-diverged":
      return (
        <div class="tl-divider tl-divider-diverged">
          <span class="tl-divider-label">
            {item.agentId} {G.dot} {`${item.requested} \u2192 ${item.served}`} {G.dot} provider-forced
          </span>
        </div>
      );
    case "carry": {
      const cuts = elisionCuts(item.elision);
      return (
        <Row glyph={G.dot} glyphClass="g-dim" depth={item.depth}>
          <span class="sys-row num">
            <span class="sys-label">carry</span> {fmtTokens(item.tokens)} tokens to {item.engine}{" "}
            {G.dot} budget {fmtTokens(item.budget)} of {fmtTokens(item.window)} window
            {item.fallback ? " (assumed)" : ""}
            {cuts.length > 0 ? ` ${G.dot} elided: ${cuts.join(", ")}` : ""}
          </span>
        </Row>
      );
    }
    case "compacted": {
      const cuts = elisionCuts(item.elision);
      return (
        <Row glyph={G.dot} glyphClass="g-dim" depth={item.depth}>
          <span class="sys-row num">
            <span class="sys-label">compacted</span>{" "}
            {`${fmtTokens(item.tokensBefore)} \u2192 ${fmtTokens(item.tokensAfter)}`} tokens
            {item.window > 0 ? ` ${G.dot} ${fmtTokens(item.window)} window` : ""}
            {item.trigger ? ` ${G.dot} ${item.trigger}` : ""}
            {cuts.length > 0 ? ` ${G.dot} elided: ${cuts.join(", ")}` : ""}
          </span>
        </Row>
      );
    }
    case "agent-start":
      return (
        <Row glyph={G.agentStart} glyphClass="g-dim" depth={item.depth}>
          <span class="sys-row">
            {item.depth > 0 ? "subagent" : "agent"} <span class="mono">{item.agentId}</span> started{" "}
            {G.dot} {item.engine}
            {item.model ? `/${item.model}` : ""}
          </span>
        </Row>
      );
    case "text":
      return (
        <Row
          glyph={G.text}
          glyphClass={item.streaming ? "g-accent g-pulse" : "g-accent"}
          depth={item.depth}
        >
          <div class="tl-text">
            {item.text}
            {item.streaming && <span class="stream-cursor" aria-hidden="true" />}
          </div>
        </Row>
      );
    case "thinking":
      return (
        <Row glyph={G.thinking} glyphClass="g-dim" depth={item.depth}>
          <details class="thinking">
            <summary>thinking</summary>
            <div class="thinking-body">{item.summary}</div>
          </details>
        </Row>
      );
    case "tool":
      return (
        <Row
          glyph={item.done ? G.toolDone : G.toolRun}
          glyphClass={item.done ? (item.ok ? "g-ok" : "g-err") : "g-dim g-pulse"}
          depth={item.depth}
        >
          <ToolCard item={item} />
        </Row>
      );
    case "callback":
      return (
        <Row glyph={G.callback} glyphClass="g-accent" depth={item.depth}>
          <div class="callback-card">
            <div class="tool-head">
              <span class="callback-badge">embedder tool</span>
              <span class="tool-name mono">{item.tool}</span>
            </div>
            <JsonBlock value={item.args} label="arguments" />
          </div>
        </Row>
      );
    case "question":
      return (
        <Row glyph={G.question} glyphClass="g-warn g-strong" depth={item.depth}>
          <QuestionCard sid={sid} item={item} />
        </Row>
      );
    case "approval":
      return (
        <Row glyph={G.approval} glyphClass="g-warn g-strong" depth={item.depth}>
          <ApprovalCard sid={sid} item={item} />
        </Row>
      );
    case "notify":
      return (
        <Row
          glyph={NOTIFY_GLYPH[item.level] ?? "i"}
          glyphClass={`g-${item.level === "error" ? "err" : item.level === "warn" ? "warn" : "info"} g-strong`}
          depth={0}
        >
          <div class={`notify notify-${item.level}`}>{item.message}</div>
        </Row>
      );
    case "login":
      return (
        <Row glyph={G.question} glyphClass="g-warn g-strong" depth={0}>
          <div class="ask-card">
            <div class="ask-head">
              <span class="ask-badge">login</span>
              <span class="sys-row">
                {item.engine}/{item.profile}
              </span>
              {item.done && (
                <span class={item.done.ok ? "approve-allowed" : "approve-denied"}>
                  {item.done.ok ? "done" : `failed${item.done.detail ? `: ${item.done.detail}` : ""}`}
                </span>
              )}
            </div>
            <p class="ask-prompt">{item.instructions}</p>
            {item.url && (
              <p>
                <a class="login-url mono" href={item.url} target="_blank" rel="noreferrer">
                  {item.url}
                </a>
              </p>
            )}
            {item.userCode && <p class="login-code mono">{item.userCode}</p>}
          </div>
        </Row>
      );
    case "agent-end":
      return (
        <Row
          glyph={G.agentEnd}
          glyphClass={item.status === "completed" ? "g-ok" : "g-err"}
          depth={item.depth}
        >
          <span class="sys-row">
            {item.depth > 0 ? "subagent" : "agent"} <span class="mono">{item.agentId}</span>{" "}
            {item.status}
            {item.message ? ` ${G.dot} ${item.message}` : ""}
          </span>
        </Row>
      );
    case "result":
      return (
        <Row glyph={G.result} glyphClass="g-accent g-strong" depth={0}>
          <div class="result-card">
            <div class="result-label">result</div>
            <div class="tl-text">{item.text}</div>
            {item.structured !== undefined && (
              <details class="fold">
                <summary>structured output</summary>
                <pre class="code-block">{prettyJson(item.structured)}</pre>
              </details>
            )}
          </div>
        </Row>
      );
    case "usage":
      return (
        <Row glyph={G.dot} glyphClass="g-dim" depth={item.depth}>
          <span class="sys-row num">
            {fmtTokens(item.input)} in {G.dot} {fmtTokens(item.output)} out
            {item.cost !== undefined ? ` ${G.dot} ${fmtCost(item.cost)}` : ""}
          </span>
        </Row>
      );
    case "system":
      return (
        <Row glyph={G.dot} glyphClass={`g-${item.sev === "dim" ? "dim" : item.sev === "warn" ? "warn" : "err"}`} depth={0}>
          <span class={`sys-row sys-${item.sev}`}>
            <span class="sys-label">{item.label}</span> {item.text}
          </span>
        </Row>
      );
    case "forked":
      return (
        <div class="tl-divider tl-divider-forked">
          <span class="tl-divider-label">
            {"\u21B3"} forked at seq {item.anchorSeq} {G.dot}{" "}
            <button
              class="fork-link mono"
              title={`open fork ${item.session}`}
              onClick={() => void openSession(item.session)}
            >
              {item.session}
            </button>
          </span>
        </div>
      );
    case "unknown":
      return (
        <Row glyph={G.dot} glyphClass="g-dim" depth={0}>
          <span class="sys-row">
            <span class="sys-label">{item.type}</span>{" "}
            <span class="mono">{compactJson(item.data)}</span>
          </span>
        </Row>
      );
  }
}

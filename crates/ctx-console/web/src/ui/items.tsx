import { useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import { answerApproval, answerQuestion, rawFileUrl } from "../actions";
import { fileName, isImagePath, splitAttachments } from "../attachments";
import { argsCommand, argsPaths, compactJson, fmtCost, fmtTokens, prettyJson } from "../format";
import type { Item } from "../store";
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

function QuestionCard({ sid, item }: { sid: string; item: Extract<Item, { kind: "question" }> }) {
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [other, setOther] = useState("");
  const [busy, setBusy] = useState(false);

  const send = (answer: unknown) => {
    setBusy(true);
    void answerQuestion(sid, item.questionId, answer).finally(() => setBusy(false));
  };

  const submitMulti = () => {
    const values = [...picked];
    if (other.trim()) values.push(other.trim());
    send(values);
  };

  const toggle = (opt: string) => {
    const next = new Set(picked);
    if (next.has(opt)) next.delete(opt);
    else next.add(opt);
    setPicked(next);
  };

  const disabled = item.answered || busy;
  // A question without options can only be answered as text, whatever
  // allow_other says: the operator must always have a way to reply.
  const freeText = item.allowOther || !item.options;
  return (
    <div class={`ask-card${item.answered ? " ask-done" : ""}`} role="group" aria-label="question from agent">
      <div class="ask-head">
        <span class="ask-badge">question</span>
        {!item.answered && <span class="ask-wait">session is waiting on you</span>}
        {item.answered && <span class="ask-answered">answered</span>}
      </div>
      <p class="ask-prompt">{item.prompt}</p>
      {item.options && !item.multi && (
        <div class="ask-options">
          {item.options.map((opt) => (
            <button
              key={opt}
              class={`btn btn-option${item.answered && item.answer === opt ? " btn-option-picked" : ""}`}
              disabled={disabled}
              onClick={() => send(opt)}
            >
              {opt}
            </button>
          ))}
        </div>
      )}
      {item.options && item.multi && (
        <div class="ask-options ask-multi">
          {item.options.map((opt) => (
            <label key={opt} class="ask-check">
              <input
                type="checkbox"
                disabled={disabled}
                checked={
                  item.answered
                    ? Array.isArray(item.answer) && (item.answer as unknown[]).includes(opt)
                    : picked.has(opt)
                }
                onChange={() => toggle(opt)}
              />
              {opt}
            </label>
          ))}
        </div>
      )}
      {freeText && !item.answered && (
        <div class="ask-other">
          <input
            class="input mono"
            placeholder={item.options ? "Or type another answer" : "Type your answer"}
            value={other}
            disabled={disabled}
            onInput={(e) => setOther((e.target as HTMLInputElement).value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !item.multi && other.trim()) send(other.trim());
            }}
          />
        </div>
      )}
      {!item.answered && (item.multi || freeText) && (
        <div class="ask-actions">
          <button
            class="btn btn-primary btn-sm"
            disabled={disabled || (item.multi ? picked.size === 0 && !other.trim() : !other.trim())}
            onClick={() => (item.multi ? submitMulti() : send(other.trim()))}
          >
            {busy ? <Spinner /> : "Answer"}
          </button>
        </div>
      )}
      {item.answered && item.answer !== undefined && (
        <p class="ask-final mono">
          answer: {Array.isArray(item.answer) ? (item.answer as string[]).join(", ") : String(item.answer)}
        </p>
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
  const resultText =
    item.result === undefined
      ? undefined
      : typeof item.result === "string"
        ? item.result
        : prettyJson(item.result);
  return (
    <div class={`tool-card${item.done ? (item.ok ? " tool-ok" : " tool-err") : " tool-running"}`}>
      <div class="tool-head">
        {!item.done && <Spinner />}
        <span class="tool-name mono">{item.tool}</span>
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

export function TimelineItem({ sid, item }: { sid: string; item: Item }) {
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
          <div class={`tl-input-bubble${item.pending ? " tl-input-queued" : ""}`}>
            {item.pending && <span class="tl-input-state">queued</span>}
            {text && <div class="tl-text">{text}</div>}
            {attachments.length > 0 && (
              <div class="tl-attach-list">
                {attachments.map((rel) =>
                  isImagePath(rel) ? (
                    <a key={rel} href={rawFileUrl(sid, rel)} target="_blank" rel="noreferrer">
                      <img
                        class="tl-attach-img"
                        src={rawFileUrl(sid, rel)}
                        alt={fileName(rel)}
                        loading="lazy"
                      />
                    </a>
                  ) : (
                    <a key={rel} class="tl-attach-file mono" href={rawFileUrl(sid, rel, true)}>
                      {fileName(rel)}
                    </a>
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
          </span>
        </div>
      );
    case "carry": {
      const e = item.elision;
      const cuts: string[] = [];
      if (e.messagesTrimmed) cuts.push(`${count(e.messagesTrimmed, "message")} trimmed`);
      if (e.toolLinesDropped) cuts.push(`${count(e.toolLinesDropped, "tool line")} dropped`);
      if (e.turnsCollapsed) cuts.push(`${count(e.turnsCollapsed, "turn")} collapsed`);
      if (e.inputsDropped) cuts.push(`${count(e.inputsDropped, "input")} dropped`);
      if (e.floorOverrun) cuts.push("budget floor overrun");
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
    case "agent-start":
      return (
        <Row glyph={G.agentStart} glyphClass="g-dim" depth={item.depth}>
          <span class="sys-row">
            {item.depth > 0 ? "subagent" : "agent"} <span class="mono">{item.agentId}</span> started{" "}
            {G.dot} {item.engine}/{item.model}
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

import type { WireSessionState } from "../wire";
import { fmtTokens } from "../format";

const STATE_LABEL: Record<WireSessionState, string> = {
  created: "created",
  running: "running",
  waiting_input: "waiting for input",
  suspended: "suspended",
  orphaned: "orphaned",
  completed: "completed",
  failed: "failed",
  killed: "killed",
};

export function StateChip({ state }: { state: WireSessionState }) {
  return (
    <span class={`chip chip-${state}`}>
      <span class="chip-dot" aria-hidden="true" />
      {STATE_LABEL[state] ?? state}
    </span>
  );
}

export function Spinner() {
  return <span class="spinner" role="status" aria-label="working" />;
}

export function ContextGauge({
  tokens,
  window: win,
  ceiling,
}: {
  tokens: number;
  window: number;
  ceiling: number;
}) {
  const max = ceiling > 0 ? ceiling : win;
  const frac = max > 0 ? Math.min(tokens / max, 1) : 0;
  const level = frac >= 0.9 ? "hot" : frac >= 0.7 ? "warm" : "ok";
  return (
    <span class="gauge" title={`context: ${tokens} of ${ceiling} tokens (window ${win})`}>
      <span class={`gauge-bar gauge-${level}`}>
        <span class="gauge-fill" style={{ width: `${(frac * 100).toFixed(1)}%` }} />
      </span>
      <span class="gauge-text num">
        {fmtTokens(tokens)} / {fmtTokens(ceiling)}
      </span>
    </span>
  );
}

export function TurnMeter({
  input,
  output,
  running,
}: {
  input: number;
  output: number;
  running: boolean;
}) {
  return (
    <span
      class={`turn-meter${running ? " turn-meter-live" : ""}`}
      aria-label={`${running ? "current" : "last"} turn: ${input} tokens in, ${output} tokens out`}
      title={
        running
          ? "current turn - input tokens and live output estimate"
          : "last turn - exact input and output tokens"
      }
    >
      <span class="turn-meter-dot" aria-hidden="true" />
      <span class="turn-meter-label">turn</span>
      <span class="turn-meter-io">
        <span class="turn-meter-arrow" aria-hidden="true">
          {"↑"}
        </span>
        <span class="num turn-meter-val turn-meter-in">{fmtTokens(input)}</span>
      </span>
      <span class="turn-meter-io">
        <span class="turn-meter-arrow" aria-hidden="true">
          {"↓"}
        </span>
        <span class="num turn-meter-val turn-meter-out">{fmtTokens(output)}</span>
      </span>
    </span>
  );
}

export function Wordmark({ cursor = false }: { cursor?: boolean }) {
  return (
    <span class="wordmark">
      <span class="wordmark-ctx">ctx</span> console
      {cursor && <span class="wordmark-cursor" aria-hidden="true" />}
    </span>
  );
}

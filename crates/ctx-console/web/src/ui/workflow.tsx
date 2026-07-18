import { fmtDuration, fmtTokens } from "../format";
import type { TaskUsage, Timeline, WorkflowPhase, WorkflowRun } from "../store";

const DOT = "\u00B7";

function usageLine(u: TaskUsage): string {
  return `${fmtTokens(u.tokens)} tok ${DOT} ${u.toolUses} tools ${DOT} ${fmtDuration(u.durationMs)}`;
}

// One workflow child: node state, engine-reported task status, result
// preview, and usage, folded from its own node events.
function WorkflowAgent({
  t,
  id,
  onPick,
}: {
  t: Timeline;
  id: string;
  onPick: (id: string) => void;
}) {
  const info = t.agents[id];
  if (!info) return null;
  const view = t.taskViews[id];
  const preview = view?.summary ?? info.endMessage;
  return (
    <button
      class="wf-agent"
      title={`${id}${info.model ? ` ${DOT} ${info.model}` : ""} ${DOT} view this agent's conversation`}
      onClick={() => onPick(id)}
    >
      <span class={`agent-dot agent-dot-${info.status}`} aria-hidden="true" />
      <span class="wf-agent-main">
        <span class="wf-agent-head">
          <span class="agent-name mono">{info.name ?? id}</span>
          {view?.status !== undefined && view.status !== info.status && (
            <span class="wf-agent-state">{view.status}</span>
          )}
          <span class={`agent-status agent-status-${info.status}`}>{info.status}</span>
        </span>
        {preview !== undefined && <span class="wf-agent-preview mono">{preview}</span>}
        {view?.usage && <span class="wf-agent-usage num">{usageLine(view.usage)}</span>}
      </span>
    </button>
  );
}

function Phase({
  t,
  phase,
  onPick,
}: {
  t: Timeline;
  phase: WorkflowPhase;
  onPick: (id: string) => void;
}) {
  const live = phase.agentIds.some((id) => t.agents[id]?.status === "live");
  return (
    <div class="wf-phase">
      <div class="wf-phase-head">
        <span class={`wf-phase-idx${live ? " wf-phase-live" : ""}`}>
          {phase.index !== undefined ? `phase ${phase.index}` : "phase"}
        </span>
        {phase.title !== undefined && <span class="wf-phase-title">{phase.title}</span>}
      </div>
      {phase.agentIds.map((id) => (
        <WorkflowAgent key={id} t={t} id={id} onPick={onPick} />
      ))}
    </div>
  );
}

// A workflow run's progress: the native run node's state and task
// readout, then its child agents grouped by phase.
export function WorkflowView({
  t,
  run,
  onPick,
}: {
  t: Timeline;
  run: WorkflowRun;
  onPick: (id: string) => void;
}) {
  const info = t.agents[run.runId];
  if (!info) return null;
  const view = t.taskViews[run.runId];
  return (
    <section class="wf-view" aria-label="workflow progress">
      <div class="wf-head">
        <span class="wf-label">workflow</span>
        <span class="wf-name mono">{info.name ?? run.runId}</span>
        {view?.status !== undefined && view.status !== info.status && (
          <span class="wf-agent-state">{view.status}</span>
        )}
        <span class={`agent-status agent-status-${info.status}`}>{info.status}</span>
        {view?.usage && <span class="wf-usage num">{usageLine(view.usage)}</span>}
      </div>
      {view?.summary !== undefined && <div class="wf-summary">{view.summary}</div>}
      {run.phases.map((phase, i) => (
        <Phase key={`${phase.index ?? i}:${phase.title ?? ""}`} t={t} phase={phase} onPick={onPick} />
      ))}
    </section>
  );
}

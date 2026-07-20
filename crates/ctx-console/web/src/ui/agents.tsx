import { Fragment } from "preact";
import { fmtTokens } from "../format";
import type { AgentInfo, Item, TaskInfo, Timeline } from "../store";
import { agentChildren, agentPath, agentTasks, taskState } from "../store";

const DOT = "\u00B7";

// One line of engine or workflow context under an agent's name.
function detailText(info: AgentInfo): string {
  if (info.phaseIndex !== undefined || info.phaseTitle !== undefined) {
    const idx = info.phaseIndex !== undefined ? `phase ${info.phaseIndex}` : "phase";
    return info.phaseTitle ? `${idx} ${DOT} ${info.phaseTitle}` : idx;
  }
  const base = info.model ? `${info.engine}/${info.model}` : info.engine;
  return typeof info.effort === "string" ? `${base} ${DOT} ${info.effort}` : base;
}

interface TreeRow {
  id: string;
  info: AgentInfo;
  depth: number;
}

// The agent tree flattened parent-first in first-appearance order; a
// node whose parent never registered surfaces at the top level with its
// subtree intact.
function treeRows(t: Timeline): TreeRow[] {
  const rows: TreeRow[] = [];
  const seen = new Set<string>();
  const walk = (parent: string | undefined, depth: number): void => {
    for (const id of agentChildren(t, parent)) {
      const info = t.agents[id];
      if (!info || seen.has(id)) continue;
      seen.add(id);
      rows.push({ id, info, depth });
      walk(id, depth + 1);
    }
  };
  walk(undefined, 0);
  for (const id of t.agentOrder) {
    const info = t.agents[id];
    if (!info || seen.has(id)) continue;
    seen.add(id);
    rows.push({ id, info, depth: 0 });
    walk(id, 1);
  }
  return rows;
}

// An item re-based to the drilled agent's depth, so its rows sit flush
// left in the drill-in view.
export function rebased(it: Item, base: number): Item {
  if (base === 0 || !("depth" in it) || it.depth === 0) return it;
  return { ...it, depth: Math.max(0, it.depth - base) };
}

function AgentRow({
  row,
  selected,
  onPick,
}: {
  row: TreeRow;
  selected: boolean;
  onPick: () => void;
}) {
  const { id, info, depth } = row;
  return (
    <button
      class={`agent-row${selected ? " agent-row-sel" : ""}`}
      style={depth > 0 ? { paddingLeft: `${10 + depth * 14}px` } : undefined}
      aria-pressed={selected}
      title={`${id} ${DOT} ${info.status} ${DOT} view this agent's conversation`}
      onClick={onPick}
    >
      <span class={`agent-dot agent-dot-${info.status}`} aria-hidden="true" />
      <span class="agent-row-main">
        <span class="agent-row-head">
          <span class="agent-name mono">{info.name ?? id}</span>
          {info.source === "native" && <span class="agent-native">native</span>}
          <span class={`agent-status agent-status-${info.status}`}>{info.status}</span>
        </span>
        <span class="agent-detail">{detailText(info)}</span>
      </span>
    </button>
  );
}

// The per-agent conversation picker: the session's agent tree with live
// status, native nodes marked distinct from ctx spawns.
export function AgentRail({
  t,
  sel,
  onPick,
}: {
  t: Timeline;
  sel?: string;
  onPick: (id?: string) => void;
}) {
  const rows = treeRows(t);
  return (
    <aside class="agents-rail" aria-label="session agents">
      <div class="agents-rail-title">
        agents <span class="agents-rail-count num">{rows.length}</span>
      </div>
      <button
        class={`agent-row agent-row-all${sel === undefined ? " agent-row-sel" : ""}`}
        aria-pressed={sel === undefined}
        title="view every agent's activity"
        onClick={() => onPick(undefined)}
      >
        <span class="agent-all-glyph" aria-hidden="true">
          {"\u25C6"}
        </span>
        <span class="agent-row-main">
          <span class="agent-row-head">
            <span class="agent-name">Whole session</span>
          </span>
        </span>
      </button>
      {rows.map((row) => (
        <AgentRow key={row.id} row={row} selected={sel === row.id} onPick={() => onPick(row.id)} />
      ))}
    </aside>
  );
}

// The drill-in header: the path from the session root to the drilled
// agent, each ancestor a step back up.
export function DrillBar({
  t,
  sel,
  onPick,
}: {
  t: Timeline;
  sel: string;
  onPick: (id?: string) => void;
}) {
  const info = t.agents[sel];
  if (!info) return null;
  const path = agentPath(t, sel);
  return (
    <div class="drill-bar">
      <nav class="drill-crumbs mono" aria-label="agent path">
        <button class="crumb" onClick={() => onPick(undefined)}>
          session
        </button>
        {path.map((id) => (
          <Fragment key={id}>
            <span class="crumb-sep"> / </span>
            <button class="crumb" disabled={id === sel} onClick={() => onPick(id)}>
              {t.agents[id]?.name ?? id}
            </button>
          </Fragment>
        ))}
      </nav>
      <span class={`agent-status agent-status-${info.status}`}>{info.status}</span>
      {info.source === "native" && <span class="agent-native">native</span>}
      <span class="drill-meta">{detailText(info)}</span>
      <button
        class="draft-remove"
        aria-label="back to the whole session"
        title="Back to the whole session"
        onClick={() => onPick(undefined)}
      >
        {"\u00D7"}
      </button>
    </div>
  );
}

// One engine-managed task folded to its latest state.
function TaskChip({ id, task, owner }: { id: string; task: TaskInfo; owner?: string }) {
  const state = taskState(task);
  const label = task.summary ?? task.description ?? id;
  return (
    <span
      class="drill-task"
      role="listitem"
      title={owner !== undefined ? `${owner} ${DOT} ${label}` : label}
    >
      <span class={`agent-dot task-dot-${state}`} aria-hidden="true" />
      <span class="drill-task-text">{task.description ?? task.status ?? id}</span>
      {task.status !== undefined && task.description !== undefined && (
        <span class="drill-task-status">{task.status}</span>
      )}
      {/* mid-run the status is the live readout; the summary is the settled result */}
      {state !== "running" && task.summary !== undefined && task.summary !== task.description && (
        <span class="drill-task-summary">{task.summary}</span>
      )}
      {task.usage && (
        <span class="drill-task-usage num">
          {fmtTokens(task.usage.tokens)} tok {DOT} {task.usage.toolUses} tools
        </span>
      )}
    </span>
  );
}

// The engine-managed tasks attributed to the drilled agent, folded to
// their latest state.
export function DrillTasks({ t, sel }: { t: Timeline; sel: string }) {
  const tasks = agentTasks(t, sel);
  if (tasks.length === 0) return null;
  return (
    <div class="drill-tasks" role="list" aria-label="engine tasks">
      {tasks.map(({ id, task }) => (
        <TaskChip key={id} id={id} task={task} />
      ))}
    </div>
  );
}

// Every engine-managed task in the session, running and finished, in
// first-update order.
export function TaskStrip({ t }: { t: Timeline }) {
  if (t.taskOrder.length === 0) return null;
  return (
    <div class="drill-tasks task-strip" role="list" aria-label="engine tasks">
      <span class="task-strip-label" aria-hidden="true">
        tasks
      </span>
      {t.taskOrder.map((id) => {
        const task = t.tasks[id];
        if (!task) return null;
        return (
          <TaskChip
            key={id}
            id={id}
            task={task}
            owner={t.agents[task.agentId]?.name ?? task.agentId}
          />
        );
      })}
    </div>
  );
}

// Holds a session execution open while its own background work runs, so
// `session/prompt` answers once, after the last wake, as `opencode run` does.
//
// Options:
//   hold                 false: no hold and no command, only the tool removal and timeout clamp
//   backgroundGraceMs    how long an idle session waits for a shell started with `background: true`
//   shellGraceMs         how long an idle session waits for a shell moved to the background at its timeout
//   backgroundTimeoutMs  timeout cap applied to `background: true` shells
const EVENTS = [
  "session.inbox.enqueued",
  "session.inbox.delivered",
  "session.inbox.cancelled",
  "session.execution.interrupted",
  "experimental.job.updated",
  "shell.created",
  "shell.deleted",
]
const NOTICE_GRACE_MS = 2000
const key = (work) => work.shellID ?? work.childSessionID ?? work.childID ?? work.jobID ?? work.path

export default {
  id: "ctx.turn",
  setup: async (ctx) => {
    const options = ctx.options ?? {}
    // Its permission action is `edit`, so no deny rule can name it.
    await ctx.tool.transform((editor) => editor.remove("opencode_worktree_remove"))
    if (options.backgroundTimeoutMs !== undefined) {
      const cap = Number(options.backgroundTimeoutMs)
      await ctx.tool.hook("execute.before", (event) => {
        const input = event.input
        if (event.tool === "shell" && input?.background === true) {
          const timeout = Number(input.timeout)
          if (input.timeout === undefined || !Number.isFinite(timeout) || timeout <= 0 || timeout > cap)
            event.input = { ...input, timeout: cap }
        }
      })
    }
    if (options.hold === false) return

    const shellGrace = Number(options.shellGraceMs ?? Infinity)
    const backgroundGrace = Number(options.backgroundGraceMs ?? 5000)
    const sessions = new Map()
    const waiters = new Set()
    const asked = new Set() // shells started with `background: true`
    let dead // why the event stream ended, once it has
    const of = (id) => {
      if (!sessions.has(id)) {
        sessions.set(id, {
          queued: new Set(),
          owed: new Map(),
          dropped: new Set(),
          done: new Set(),
          interrupts: 0,
        })
      }
      return sessions.get(id)
    }
    const changed = () => { for (const wake of [...waiters]) wake() }
    const next = (ms) => new Promise((resolve) => {
      const done = () => { clearTimeout(timer); waiters.delete(done); resolve() }
      const timer = ms === Infinity ? undefined : setTimeout(done, Math.max(0, ms))
      waiters.add(done)
    })
    const owe = (state, work) => {
      const id = key(work)
      if (id !== undefined && !state.done.has(id) && !state.dropped.has(id) && !state.owed.has(id))
        state.owed.set(id, { id, kind: work.kind })
    }
    const consume = async () => {
      for await (const event of ctx.event.subscribe({ types: EVENTS })) {
        const data = event.data
        if (event.type === "shell.created") {
          if (data.info.metadata?.background === true) asked.add(data.info.id)
        } else if (event.type === "shell.deleted") asked.delete(data.id)
        else if (event.type === "experimental.job.updated") {
          const job = data.info
          const state = of(job.sessionID)
          const id = key(job)
          if (job.status === "running") {
            if (id !== undefined) state.done.delete(id)
            if (job.persistent !== true) owe(state, job)
          } else if (id !== undefined) {
            state.dropped.delete(id)
            const work = state.owed.get(id)
            if (work) work.ended ??= performance.now()
            else state.done.add(id)
          }
        } else {
          const state = of(data.sessionID)
          if (event.type === "session.inbox.enqueued") {
            state.queued.add(data.inboxID)
            const meta = data.item?.payload?.metadata
            const id = meta && key(meta)
            if (id !== undefined) {
              state.owed.delete(id)
              state.dropped.delete(id)
              state.done.add(id)
            }
          } else if (event.type === "session.execution.interrupted") state.interrupts++
          else state.queued.delete(data.inboxID)
        }
        changed()
      }
    }
    // Without events no wait can end, so every hook returns from here on and the query command reports it.
    const lost = (reason) => { dead = reason || "error"; changed() }
    consume().then(() => lost("ended"), (error) => lost(String(error)))

    // Listed in ACP's `available_commands_update`, so the client can tell that this plugin loaded.
    await ctx.command.transform((editor) =>
      editor.add({
        name: "ctx-turn-hold",
        description: "2",
        // ACP answers a failed command with its message and starts no model work, so this is a read-only query.
        execute: async ({ sessionID }) => {
          const state = of(sessionID)
          let dropped = 0
          for (const s of sessions.values()) dropped += s.dropped.size
          throw new Error(JSON.stringify({
            queued: state.queued.size,
            owed: state.owed.size,
            dropped,
            ...(dead ? { dead } : {}),
          }))
        },
      }))
    await ctx.session.hook("experimental.idle", async (event) => {
      const state = of(event.sessionID)
      for (const work of event.background) if (work.sessionID === event.sessionID) owe(state, work)
      const interrupts = state.interrupts
      let shellBoundStart
      while (!dead && state.owed.size > 0 && state.interrupts === interrupts) {
        if (state.queued.size > 0) {
          // The event stream can trail the runner: ignore an item that its delivery is about to clear.
          await new Promise((resolve) => setTimeout(resolve, 25))
          if (state.queued.size > 0) return
          continue
        }
        const now = performance.now()
        const works = [...state.owed.values()]
        const bounded = works.every((work) => work.kind === "shell")
        if (bounded) shellBoundStart ??= now
        else shellBoundStart = undefined
        let wake = Infinity
        for (const work of works) {
          const isAsked = work.kind === "shell" && asked.has(work.id)
          // Counted from the first time the session was idle with the shell running, across wakes.
          if (isAsked) work.idle ??= now
          const until = work.ended ? work.ended + NOTICE_GRACE_MS
            : isAsked ? work.idle + backgroundGrace
              : bounded ? shellBoundStart + shellGrace : Infinity
          if (now >= until) {
            state.owed.delete(work.id)
            if (work.ended) state.done.add(work.id)
            else state.dropped.add(work.id)
            // What is left can have a deadline only now that this work is gone.
            wake = 0
          }
          else wake = Math.min(wake, until - now)
        }
        if (state.owed.size > 0) await next(wake)
      }
    })
  },
}

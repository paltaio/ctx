// Runs the turn plugin named by the first argument against a fake `ctx` and
// a virtual clock, and exits nonzero when a case fails.
import assert from "node:assert/strict"
import { pathToFileURL } from "node:url"

const settle = () => new Promise((resolve) => setImmediate(resolve))

const clock = {
  now: 0,
  timers: new Map(),
  nextID: 1,
  async advance(ms) {
    const target = this.now + ms
    await settle()
    for (;;) {
      const due = [...this.timers].filter(([, timer]) => timer.at <= target)
      if (due.length === 0) break
      const [id, timer] = due.reduce((a, b) => (b[1].at < a[1].at ? b : a))
      this.timers.delete(id)
      this.now = Math.max(this.now, timer.at)
      timer.run()
      await settle()
    }
    this.now = target
  },
}
Object.defineProperty(globalThis, "performance", { value: { now: () => clock.now } })
globalThis.setTimeout = (run, ms = 0) => {
  const id = clock.nextID++
  clock.timers.set(id, { at: clock.now + ms, run })
  return id
}
globalThis.clearTimeout = (id) => clock.timers.delete(id)

const plugin = (await import(pathToFileURL(process.argv[2]).href)).default

const ROOT = "ses_root"

async function start() {
  const events = []
  let failure
  let arrived = () => {}
  let hold
  let idle
  await plugin.setup({
    options: { backgroundGraceMs: 5_000, shellGraceMs: 600_000 },
    tool: { transform: async (edit) => edit({ remove() {} }), hook: async () => {} },
    command: { transform: async (edit) => edit({ add: (command) => { hold = command } }) },
    session: { hook: async (_name, run) => { idle = run } },
    event: {
      async *subscribe() {
        for (;;) {
          while (events.length > 0) yield events.shift()
          if (failure) throw failure.reason
          await new Promise((resolve) => { arrived = resolve })
        }
      },
    },
  })
  const emit = async (type, data) => {
    events.push({ type, data })
    arrived()
    await settle()
  }
  return {
    fail: async (reason) => {
      failure = { reason }
      arrived()
      await settle()
    },
    askShell: (id) => emit("shell.created", { info: { id, metadata: { background: true } } }),
    job: (work, status) => emit("experimental.job.updated", { info: { ...work, status } }),
    // The engine queues the result of a finished job and wakes the session with it.
    async notify(work) {
      const { sessionID, kind, ...metadata } = work
      const inboxID = `inbox_${Object.values(metadata)[0]}`
      await emit("session.inbox.enqueued", { sessionID, inboxID, item: { payload: { metadata } } })
      return () => emit("session.inbox.delivered", { sessionID, inboxID })
    },
    idle(sessionID, background) {
      const hook = { done: false }
      idle({ sessionID, background }).then(() => { hook.done = true })
      return hook
    },
    query: (sessionID = ROOT) => hold.execute({ sessionID }).then(
      () => assert.fail("the hold query must answer with an error"),
      (error) => JSON.parse(error.message),
    ),
  }
}

const shell = (shellID, sessionID = ROOT) => ({ sessionID, kind: "shell", shellID })
const child = (childSessionID) => ({ sessionID: ROOT, kind: "subagent", childSessionID })
const IDLE = { queued: 0, owed: 0, dropped: 0 }

const cases = {
  async "a finished job in a stale idle snapshot is not waited for"() {
    const p = await start()
    const job = shell("sh_1")
    await p.job(job, "running")
    await p.job(job, "completed")
    await (await p.notify(job))()
    const hook = p.idle(ROOT, [job])
    await clock.advance(0)
    assert.equal(hook.done, true)
    assert.deepEqual(await p.query(), IDLE)
  },

  async "a shell that outlives its grace and then exits is not dropped"() {
    const p = await start()
    const sh = shell("sh_1")
    const kid = child("ses_kid")
    await p.askShell("sh_1")
    await p.job(sh, "running")
    await p.job(kid, "running")
    let hook = p.idle(ROOT, [sh, kid])
    await clock.advance(6_000)
    assert.equal(hook.done, false)
    assert.deepEqual(await p.query(), { queued: 0, owed: 1, dropped: 1 })

    await clock.advance(2_000)
    await p.job(sh, "completed")
    let deliver = await p.notify(sh)
    await clock.advance(25)
    assert.equal(hook.done, true)
    await deliver()
    assert.deepEqual(await p.query(), { queued: 0, owed: 1, dropped: 0 })

    hook = p.idle(ROOT, [kid])
    await clock.advance(3_975)
    await p.job(kid, "completed")
    deliver = await p.notify(kid)
    await clock.advance(25)
    assert.equal(hook.done, true)
    await deliver()
    assert.deepEqual(await p.query(), IDLE)
  },

  async "an endless shell of a child counts as dropped on the root"() {
    const p = await start()
    const sh = shell("sh_1", "ses_kid")
    await p.askShell("sh_1")
    await p.job(sh, "running")
    const hook = p.idle("ses_kid", [sh])
    await clock.advance(4_999)
    assert.equal(hook.done, false)
    await clock.advance(1)
    assert.equal(hook.done, true)
    assert.deepEqual(await p.query(), { queued: 0, owed: 0, dropped: 1 })
  },

  async "an ended job whose result never arrives is not dropped"() {
    const p = await start()
    const sh = shell("sh_1")
    await p.job(sh, "running")
    const hook = p.idle(ROOT, [sh])
    await clock.advance(1_000)
    await p.job(sh, "completed")
    await clock.advance(1_999)
    assert.equal(hook.done, false)
    await clock.advance(1)
    assert.equal(hook.done, true)
    assert.deepEqual(await p.query(), IDLE)
  },

  async "the grace of a moved shell starts once no other work is owed"() {
    const p = await start()
    const sh = shell("sh_1")
    const kid = child("ses_kid")
    await p.job(sh, "running")
    await p.job(kid, "running")
    const hook = p.idle(ROOT, [sh, kid])
    await clock.advance(700_000)
    assert.deepEqual(await p.query(), { queued: 0, owed: 2, dropped: 0 })
    await p.job(kid, "completed")
    await clock.advance(2_000)
    assert.deepEqual(await p.query(), { queued: 0, owed: 1, dropped: 0 })
    await clock.advance(599_999)
    assert.equal(hook.done, false)
    await clock.advance(1)
    assert.equal(hook.done, true)
    assert.deepEqual(await p.query(), { queued: 0, owed: 0, dropped: 1 })
  },

  async "an event stream that fails with an empty reason reads as dead"() {
    const p = await start()
    const sh = shell("sh_1")
    await p.job(sh, "running")
    const hook = p.idle(ROOT, [sh])
    await clock.advance(1_000)
    assert.equal(hook.done, false)
    await p.fail("")
    await clock.advance(0)
    assert.equal(hook.done, true)
    assert.deepEqual(await p.query(), { queued: 0, owed: 1, dropped: 0, dead: "error" })
  },
}

for (const [name, run] of Object.entries(cases)) {
  clock.now = 0
  clock.timers.clear()
  try {
    await run()
    console.log(`ok ${name}`)
  } catch (error) {
    console.log(`FAIL ${name}: ${error.message}`)
    process.exitCode = 1
  }
}

// The tool budget of a policy-finder agent session (OpenCode 1.19.6 plugin),
// as Levin decided it (2026-11-29).
//
// export_instance.py puts this file into the export's .opencode/plugins/,
// which OpenCode loads at start (read-only to the agent); opencode_run.py
// switches it on with PF_TOOL_BUDGET (the number of tool calls, default 100
// there), PF_TOOL_WARN (the calls left at the reminder, default 10) and
// PF_TOOL_BUDGET_STATE (a JSON file the runner reads). Without
// PF_TOOL_BUDGET it does nothing.
//
// - Every tool call counts: it is counted in `tool.execute.before`, which
//   OpenCode runs before every tool. That includes a call that then fails,
//   and a malformed one (a tool that does not exist, or arguments that do
//   not fit the tool): OpenCode repairs those into a call of its tool
//   `invalid` (session/llm.ts, experimental_repairToolCall), which runs
//   through the same hook.
// - The reminder rides on the result of the call that leaves PF_TOOL_WARN
//   calls (`tool.execute.after`, which OpenCode runs only after a tool that
//   succeeded; if that call failed, the next successful result carries it,
//   with the calls then left).
// - The call past the budget does not run: the model gets the refusal as
//   the tool's error, and the session is ended (OpenCode's session abort) a
//   moment later, once the refusal is recorded; a further call in between
//   ends it at once. Files written stay.
//
// The default export is OpenCode's plugin module form ({id, server}): with
// it OpenCode calls only `server`, so the texts may be exported too (for the
// tests); the older form would call every exported function.
import fs from "node:fs"

export const REMINDER_TEXT = (left) =>
  `${left} tool call${left === 1 ? "" : "s"} left. Finish the rule and your notes now.`
export const END_TEXT = "No tool calls left. The session ends here."
//: milliseconds between the refusal and the end: the refusal is recorded first
const END_DELAY_MS = 300

export const ToolBudget = async ({ client }) => {
  const budget = Number(process.env.PF_TOOL_BUDGET || 0)
  if (!(budget > 0)) return {}
  const warnLeft = Number(process.env.PF_TOOL_WARN || 10)
  const statePath = process.env.PF_TOOL_BUDGET_STATE
  const state = {
    budget, warn_left: warnLeft, calls: 0, tools: {}, reminded_at_call: null,
    reminder_pending: false, refused: 0, ended: false, end_reason: null,
  }
  const save = () => {
    if (!statePath) return
    try {
      fs.writeFileSync(statePath, JSON.stringify(state, null, 1))
    } catch (e) {}
  }
  save()
  return {
    "tool.execute.before": async (input, output) => {
      if (state.calls >= budget) {
        state.refused += 1
        const abort = () =>
          client.session.abort({ path: { id: input.sessionID } }).catch(() => {})
        if (!state.ended) {
          // the first call past the budget: refused, its text recorded, then
          // the end (a model that answers within the delay calls again: below)
          state.ended = true
          state.end_reason = "tool budget"
          setTimeout(abort, END_DELAY_MS)
        } else {
          abort()  // a further call before the end landed: end now
        }
        save()
        throw new Error(END_TEXT)
      }
      state.calls += 1
      state.tools[input.tool] = (state.tools[input.tool] || 0) + 1
      if (budget - state.calls === warnLeft) state.reminder_pending = true
      save()
    },
    "tool.execute.after": async (input, output) => {
      if (!state.reminder_pending) return
      state.reminder_pending = false
      state.reminded_at_call = state.calls
      output.output = `${output.output ?? ""}\n\n${REMINDER_TEXT(budget - state.calls)}`
      save()
    },
  }
}

export default { id: "tool-budget", server: ToolBudget }

// The tool budget of a policy-finder agent session (OpenCode 1.19.6 plugin).
//
// export_instance.py puts this file into the export's .opencode/plugins/,
// which OpenCode loads at start (read-only to the agent); opencode_run.py
// switches it on with PF_TOOL_BUDGET (the number of tool calls), PF_TOOL_WARN
// (the calls left at which the agent is told to wrap up) and
// PF_TOOL_BUDGET_STATE (a JSON file the runner reads). Without
// PF_TOOL_BUDGET it does nothing.
//
// - Every tool call the model makes counts, a failing one and a call of a
//   tool it does not have (OpenCode's `invalid`) included: it is counted in
//   `tool.execute.before`, which OpenCode runs before every tool.
// - The warning rides on a tool result: `tool.execute.after`, which OpenCode
//   runs only after a tool that succeeded, appends it to the result's text.
//   The first result at or below PF_TOOL_WARN calls left gets the warning,
//   each later one the count; a failing call carries nothing, so the next
//   successful one does.
// - The last call's result says it was the last. A call after it is
//   rejected (the model sees the text below as the tool's error); a second
//   one ends the session (OpenCode's session abort), as does the first if
//   PF_TOOL_GRACE is 0. Files written so far stay as they are.
// The default export is OpenCode's plugin module form ({id, server}): with
// it OpenCode calls only `server`, so the texts below may be exported too
// (for the tests); the older form would call every exported function.
import fs from "node:fs"

export const WARN_TEXT = (left, budget) =>
  `[Tool budget: ${left} of your ${budget} tool calls are left. Use them to ` +
  `finish: write your rule and your notes now, and validate the rule.]`
export const COUNT_TEXT = (left, budget) =>
  `[Tool budget: ${left} of ${budget} tool calls left.]`
export const LAST_TEXT = (budget) =>
  `[Tool budget: this was the last of your ${budget} tool calls. No further ` +
  `tool call will run; reply with your final report.]`
export const END_TEXT = (budget) =>
  `Tool budget used up: all ${budget} tool calls are spent, so this call did ` +
  `not run, and the session ends now. What you have written is kept.`
export const REJECT_TEXT = (budget) =>
  `Tool budget used up: all ${budget} tool calls are spent, so this call did ` +
  `not run. Reply with your final report without calling a tool; another ` +
  `tool call ends the session.`

export const ToolBudget = async ({ client }) => {
  const budget = Number(process.env.PF_TOOL_BUDGET || 0)
  if (!(budget > 0)) return {}
  const warnLeft = Number(process.env.PF_TOOL_WARN || 10)
  const grace = Number(process.env.PF_TOOL_GRACE ?? 1)
  const statePath = process.env.PF_TOOL_BUDGET_STATE
  const state = {
    budget, warn_left: warnLeft, grace, calls: 0, tools: {}, warned_at_call: null,
    rejected: 0, ended: false, end_reason: null,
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
        state.rejected += 1
        if (state.rejected > grace) {
          state.ended = true
          state.end_reason = "tool budget"
          save()
          try {
            await client.session.abort({ path: { id: input.sessionID } })
          } catch (e) {}
          throw new Error(END_TEXT(budget))
        }
        save()
        throw new Error(REJECT_TEXT(budget))
      }
      state.calls += 1
      state.tools[input.tool] = (state.tools[input.tool] || 0) + 1
      save()
    },
    "tool.execute.after": async (input, output) => {
      const left = budget - state.calls
      let note = null
      if (left <= 0) note = LAST_TEXT(budget)
      else if (left <= warnLeft) {
        if (state.warned_at_call === null) {
          state.warned_at_call = state.calls
          note = WARN_TEXT(left, budget)
        } else note = COUNT_TEXT(left, budget)
      }
      if (note) {
        output.output = `${output.output ?? ""}\n\n${note}`
        save()
      }
    },
  }
}

export default { id: "tool-budget", server: ToolBudget }

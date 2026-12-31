#!/usr/bin/env bash
# Acceptance check of a policy-finder instance (#236).
#
# Usage:
#   scripts/policy_finder/check_instance.sh <name> [--commit]
#
# Checks the instance's current version (#244), read from its
# .claude/policy_finder.json. Passes when the version changed nothing outside
# its write paths, configs/managers/rule_based/<rule_name>.yml,
# notes/policy_finder/<rule_name>.md and scripts/policy_finder/<name>/
# (<rule_name> is <name> for version 1, <name>-v<k> after): its working
# folder against what the run recorded (run_store.py changed: the code of
# the run and the chain's recorded files; new, changed and deleted files),
# its sweep (pipeline.py) aside; so an earlier version's rule, notes or
# results changed fail it. It also
# needs the rule and its notes, with the notes' sections in order, and the
# rule passing `validate-rule` (#227) within the instance's min_params and
# max_params (null: no upper bound) on its sobol_points design, run with the
# instance's python. Prints what is wrong otherwise.
# The sections: the template of the version's mode, each section with some
# text (change_note.py: zero-shot and a first version Explorations, Findings,
# Rule, Rationale, References; a single-idea version from 2 on also Change,
# before Rule). What the sections say is not checked.
# --commit then records the write paths in the version's folder
# (run_store.py record). PF_RUNS and PF_WORKTREE_ROOT as in new_instance.sh; PF_PYTHON overrides the instance's python, and
# PF_VALIDATE_PYTHON that python for validate-rule alone (the acceptance check
# on DAIS: the sim image, infra/dais/sim_python.sh).

set -euo pipefail

usage() {
    sed -n '4,5p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

NAME=""
COMMIT=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit) COMMIT=1; shift ;;
        -h|--help) usage ;;
        -*) echo "unknown option: $1" >&2; usage ;;
        *) [[ -z "$NAME" ]] || usage; NAME="$1"; shift ;;
    esac
done
[[ -n "$NAME" ]] || usage

[[ -n "${PF_RUNS:-}" ]] || { echo "set PF_RUNS (the run folder)" >&2; exit 2; }
WT_ROOT="${PF_WORKTREE_ROOT:-$PF_RUNS/worktrees}"
export PF_WORKTREE_ROOT="$WT_ROOT"
WT="$WT_ROOT/$NAME"
STORE="$(dirname "$0")/run_store.py"
# run_store.py runs on the driver's python, as in new_instance.sh: the bare
# python3 of a DAIS node is 3.6, which it does not support
STORE_PY="${PF_PYTHON:-python3}"

[[ -d "$WT" ]] || { echo "no working folder at $WT" >&2; exit 1; }

# the current version, from the instance file (instance_settings.py)
CONF="$WT/.claude/policy_finder.json"
{ read -r PY; read -r STEM; read -r MIN_PARAMS; read -r MAX_PARAMS
  read -r SOBOL_POINTS; read -r SETTING; } < <(
    python3 -c 'import json, sys
c = json.load(open(sys.argv[1]))
print(c["python"], c.get("rule_name") or sys.argv[2], c["min_params"], "none" if c["max_params"] is None else c["max_params"],
      c.get("sobol_points", 256), c.get("setting", "exp2"), sep="\n")' "$CONF" "$NAME"
) || { echo "FAIL: cannot read the instance from $CONF" >&2; exit 1; }
PY="${PF_PYTHON:-$PY}"
RULE="configs/managers/rule_based/$STEM.yml"
NOTES="notes/policy_finder/$STEM.md"
SCRIPTS="scripts/policy_finder/$NAME/"
# what pipeline.py records once the check passed
SWEEP_CONFIGS="configs/simulation/policy_finder/${STEM}_sweep"
SWEEP="plots/simulation/policy_finder/${STEM}_sweep"
# the working folder against the run's record: a listing that fails must not
# read as "no changes"
changed="$("$STORE_PY" "$STORE" changed "$PF_RUNS" "$NAME")" \
    || { echo "FAIL: cannot list the changes in $WT" >&2; exit 1; }

bad=0
while read -r status path; do
    [[ -n "$path" ]] || continue
    if [[ "$path" != "$RULE" && "$path" != "$NOTES" && "$path" != "$SCRIPTS"* \
        && "$path" != "$SWEEP_CONFIGS"* && "$path" != "$SWEEP/"* ]]; then
        echo "outside the write paths: $path ($status)" >&2
        bad=1
    fi
done <<< "$changed"
if [[ "$bad" == 1 ]]; then
    echo "FAIL: $NAME changed files outside $RULE, $NOTES and $SCRIPTS" >&2
    exit 1
fi

for path in "$RULE" "$NOTES"; do
    [[ -f "$WT/$path" ]] || { echo "FAIL: no $path" >&2; exit 1; }
done

# the notes' required headings, each after the previous one, each with text
if ! reasons="$("$PY" "$(dirname "$0")/change_note.py" --conf "$CONF" < "$WT/$NOTES")"; then
    while IFS= read -r reason; do
        [[ -n "$reason" ]] && echo "FAIL: $NOTES: $reason" >&2
    done <<< "$reasons"
    exit 1
fi

# the rule passes validate-rule (#227) within the instance's limits
if ! (cd "$WT" && PYTHONPATH="$WT/src${PYTHONPATH:+:$PYTHONPATH}" "${PF_VALIDATE_PYTHON:-$PY}" -m aimanager validate-rule "$RULE" \
    --min-params "$MIN_PARAMS" --max-params "$MAX_PARAMS" \
    --sobol-points "$SOBOL_POINTS" --setting "$SETTING"); then
    echo "FAIL: $RULE does not pass validate-rule" >&2
    exit 1
fi

echo "OK: $NAME touches only $RULE, $NOTES and $SCRIPTS"

if [[ "$COMMIT" == 1 ]]; then
    paths=("$RULE" "$NOTES")
    if [[ -n "$(find "$WT/$SCRIPTS" -type f 2>/dev/null)" ]]; then
        paths+=("$SCRIPTS")
    fi
    record="$("$STORE_PY" "$STORE" record "$PF_RUNS" "$NAME" "$STEM" "${paths[@]}")" \
        || { echo "FAIL: cannot record $STEM's rule, notes and analysis" >&2; exit 1; }
    echo "recorded $STEM: rule, notes and analysis ($record)"
fi

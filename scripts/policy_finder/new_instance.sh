#!/usr/bin/env bash
# Create and run a policy-finder instance (#236), or its next version (#244).
#
# Usage:
#   scripts/policy_finder/new_instance.sh <name> --model NAME --base-url URL
#       [--sobol-points N] [--prompt TEXT] [--setting exp2|exp1]
#       [--mode free|single_idea]
#   scripts/policy_finder/new_instance.sh --iterate-on <name> [--after-failure]
#       [--sobol-points N] [--prompt TEXT] [--model NAME] [--base-url URL]
#
# Makes the run folder $PF_RUNS if it is new (run_store.py init: the code of
# this checkout's HEAD, or of commit PF_BASE, archived once into
# $PF_RUNS/code), then the instance's working folder $PF_RUNS/worktrees/<name>
# (PF_WORKTREE_ROOT overrides; run_store.py new-chain): a plain folder with
# only the paths of scripts/policy_finder/instance_paths (the game rules,
# code, configs and reference sims; no reports or analyses of earlier work),
# copied from the run's code. It writes the instance's
# .claude/policy_finder.json (instance_settings.py) and runs the version:
# scripts/policy_finder/pipeline.py run <name>. That runs the agent on a copy
# of the working folder (export_instance.py, agent_apptainer.py), checks and
# records its work (check_instance.sh --commit), sweeps the rule in the local sim pool (local_cluster.py), fits
# the Gaussian process and runs the final run of its peak and the sweep's 5
# best points (the rule's final result). A version that stopped resumes with
# `pipeline.py run <name>`. The options are checked (instance_settings.py
# --check) before any folder is made. Git is only read (the commit of the
# run's code), never written.
#
# The agent runs OpenCode against the OpenAI-compatible model server
# --base-url of our own (the DAIS job's vLLM), --model its served name; a
# later version keeps them unless they are given again. The rule declares 0
# to 5 params, which the prompts print. --sobol-points (a power of two,
# default 256) sets the size of the sweep's design, which validate-rule,
# check_instance.sh and the pipeline read from the instance. --prompt
# replaces the agent's prompt (default: design your rule).
# --mode free (zero-shot, the default) has a first version only. --mode
# single_idea (the one-change mode) makes version 1 the seed rule of
# scripts/policy_finder/seeds/, written without an agent, and every later
# version one change to the instance's best earlier version, with the
# one-change prompt of scripts/policy_finder/prompts/; an instance keeps its
# setting and mode across versions.
#
# --iterate-on <name> starts the next version of an existing instance in its
# working folder instead: the folder must hold nothing unrecorded
# (run_store.py changed) and its current version's final run must be done
# (the final best the new one is compared with). The version runs on the
# run's code (a run keeps one code commit), and gets the settings of version k: its rule, notes, sweep and report are
# named <name>-v<k>, earlier versions' files stay as they are and the scripts
# folder is shared. --sobol-points defaults to the previous version's.
# --after-failure also iterates on a version whose pipeline failed (its state
# file says so): the working folder goes back to its recorded state
# (run_store.py restore), and what the version recorded stays as an earlier
# version without a final run.
#
# The agent sees its copy of the instance (read-only but for the version's
# rule, notes and scripts folder); on DAIS its shell commands have no network
# (infra/dais/README.md).

set -euo pipefail

usage() {
    sed -n '/^# Usage:/,/^#$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2
    exit 2
}

NAME=""
SOBOL_POINTS=256
SETTING=exp2
SETTING_GIVEN=0
MODE=free
PROMPT=""
ITERATE=0
SOBOL_GIVEN=0
AFTER_FAILURE=0
MODEL_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --iterate-on) [[ -z "$NAME" ]] || usage; ITERATE=1; NAME="${2:-}"; shift 2 ;;
        --sobol-points) SOBOL_POINTS="${2:-}"; SOBOL_GIVEN=1; shift 2 ;;
        --prompt) PROMPT="${2:-}"; shift 2 ;;
        --setting) SETTING="${2:-}"; SETTING_GIVEN=1; shift 2 ;;
        --mode) MODE="${2:-}"; shift 2 ;;
        --after-failure) AFTER_FAILURE=1; shift ;;
        --model|--base-url) MODEL_ARGS+=("$1" "${2:-}"); shift 2 ;;
        -h|--help) usage ;;
        -*) echo "unknown option: $1" >&2; usage ;;
        *) [[ -z "$NAME" ]] || usage; NAME="$1"; shift ;;
    esac
done

[[ -n "$NAME" ]] || usage
if [[ ! "$NAME" =~ ^[a-z0-9][a-z0-9_-]*$ ]]; then
    echo "name must match [a-z0-9][a-z0-9_-]*: $NAME" >&2
    exit 2
fi
if [[ ! "$SOBOL_POINTS" =~ ^[1-9][0-9]*$ ]] || (( SOBOL_POINTS & (SOBOL_POINTS - 1) )); then
    echo "--sobol-points must be a power of two: $SOBOL_POINTS" >&2
    exit 2
fi

MAIN="$(cd "$(dirname "$0")/../.." && pwd -P)"
[[ -n "${PF_RUNS:-}" ]] || { echo "set PF_RUNS (see the header)" >&2; exit 2; }
export PF_RUNS
WT_ROOT="${PF_WORKTREE_ROOT:-$PF_RUNS/worktrees}"
export PF_WORKTREE_ROOT="$WT_ROOT"
WT="$WT_ROOT/$NAME"
PYTHON="${PF_PYTHON:-python3}"
# the python the AGENT is told to use (the instance file's `python`): one that
# exists where the agent runs; PF_AGENT_PYTHON when the driver's (PF_PYTHON)
# is a host path the agent's container does not have (DAIS: python3)
AGENT_PYTHON="${PF_AGENT_PYTHON:-$PYTHON}"
store() { "$PYTHON" "$MAIN/scripts/policy_finder/run_store.py" "$@"; }

# instance_settings.py on the options: in --check mode before any folder is
# made, then for real
settings() {
    "$PYTHON" "$MAIN/scripts/policy_finder/instance_settings.py" "$WT" "$NAME" \
        --version "$VERSION" --sobol-points "$SOBOL_POINTS" --python "$AGENT_PYTHON" \
        --setting "$SETTING" --mode "$MODE" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} "$@"
}

if [[ "$ITERATE" == 1 ]]; then
    # the next version of an existing instance, in its working folder
    [[ -f "$WT/.claude/policy_finder.json" ]] \
        || { echo "no instance $NAME: no working folder at $WT" >&2; exit 1; }
    WT="$(cd "$WT" && pwd -P)"
    { read -r PREV_VERSION; read -r PREV_STEM; read -r PREV_SOBOL; read -r PREV_SETTING
      read -r MODE; } < <(
        python3 -c 'import json, sys
c = json.load(open(sys.argv[1]))
print(c.get("version", 1), c.get("rule_name") or sys.argv[2],
      c.get("sobol_points", 256), c.get("setting", "exp2"), c.get("mode", "free"),
      sep="\n")' "$WT/.claude/policy_finder.json" "$NAME"
    )
    # an instance keeps its game and its mode across versions
    if [[ "$SETTING_GIVEN" == 1 && "$SETTING" != "$PREV_SETTING" ]]; then
        echo "$NAME is a $PREV_SETTING instance: --setting $SETTING does not apply" >&2
        exit 2
    fi
    SETTING="$PREV_SETTING"
    VERSION=$(( PREV_VERSION + 1 ))
    [[ "$SOBOL_GIVEN" == 1 ]] || SOBOL_POINTS="$PREV_SOBOL"
    settings --check
    store init "$PF_RUNS" "$MAIN" >/dev/null  # warns if the checkout moved on
    PREV_FINAL="plots/simulation/policy_finder/${PREV_STEM}_sweep/final/sweep.json"
    PREV_STATE="$WT_ROOT/$PREV_STEM.state.json"
    if [[ ! -f "$WT/$PREV_FINAL" && "$AFTER_FAILURE" == 1 ]] \
        && grep -q '"status": "failed"' "$PREV_STATE" 2>/dev/null; then
        echo "$PREV_STEM failed: discarding its unrecorded files" >&2
        store restore "$PF_RUNS" "$NAME"
    else
        [[ -f "$WT/$PREV_FINAL" ]] || {
            echo "$PREV_STEM has no final run ($PREV_FINAL): finish it first" \
                "(pipeline.py run $NAME), or pass --after-failure if it failed" >&2
            exit 1
        }
    fi
    unrecorded="$(store changed "$PF_RUNS" "$NAME")" \
        || { echo "cannot list the changes in $WT" >&2; exit 1; }
    [[ -z "$unrecorded" ]] || {
        echo "$WT has unrecorded changes: check and record them first" >&2
        echo "$unrecorded" | head -20 >&2
        exit 1
    }
else
    VERSION=1
    settings --check
    if [[ -d "$PF_RUNS/chains/$NAME/versions" ]]; then
        echo "instance $NAME already exists in $PF_RUNS (chains/$NAME)" >&2
        exit 1
    fi
    [[ ! -e "$WT" ]] || { echo "$WT already exists" >&2; exit 1; }
    store init "$PF_RUNS" "$MAIN" >/dev/null
    store new-chain "$PF_RUNS" "$NAME" >/dev/null
    WT="$(cd "$WT" && pwd -P)"
fi

settings
STEM="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["rule_name"])' \
    "$WT/.claude/policy_finder.json")"

echo "instance $NAME, version $VERSION ($STEM): run $PF_RUNS, working folder $WT," \
    "params 0-5, $SOBOL_POINTS Sobol points, setting $SETTING," \
    "mode $MODE"
exec "$PYTHON" "$MAIN/scripts/policy_finder/pipeline.py" run "$NAME" \
    ${PROMPT:+--prompt "$PROMPT"}

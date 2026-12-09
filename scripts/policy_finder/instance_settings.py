"""Write a policy-finder instance's settings for one version (#236, #244).

new_instance.sh runs it once per version of an instance: version 1 when the
instance is made, version k when it iterates on its own branch. It writes
the instance's gitignored .claude/policy_finder.json: the instance `name`,
its `version`, the version's `rule_name` (the stem of its rule, notes and
sweep: `<name>` for version 1, `<name>-v<k>` after), `start_commit` (the
commit the version starts from, which check_instance.sh checks the changes
since), `min_params` and `max_params` (always 0 and 5: PARAMS),
`sobol_points`, `python` (the interpreter the agent and the check run),
`setting` (exp2 or exp1), `model` (the served model's name) and `base_url`
(the OpenAI-compatible model server of our own, such as the DAIS job's vLLM;
`{env:PF_LLM_BASE_URL}` lets OpenCode read it from the agent's environment,
so a resumed job's new port needs no new export), which export_instance.py
turns into the agent's OpenCode config. A later version keeps the model and
base URL unless they are given again; version 1 needs both.

A zero-shot instance (`--mode free`) has a first version only. A single-idea
instance (`--mode single_idea`, the one-change mode) also gets `mode` and,
from version 2 on, `base_version`: the stem of the earlier version with the
highest final result (the GP peak's `pool` in its final `sweep.json`; a tie
goes to the earlier version; version 1 if none has a final), which the
version changes one idea of. Its version 1 is the seed rule of
scripts/policy_finder/seeds/, written by the pipeline, not by an agent.

The prompts (scripts/policy_finder/prompts/) name the instance file
`policy_finder/policy_finder.json` in the export (agent_dir) and the
validation command with `--min-params 0 --max-params 5 --setting <setting>`.
The driver's own copy of the instance file is `.claude/policy_finder.json`
in the worktree.

The write paths are the version's rule and notes and the instance's scripts
folder, shared by every version. The agent's copy of the instance
(export_instance.py) is mounted read-only except these paths.

`--check` only checks the options (and the previous version's instance file
for a later version) and writes nothing: new_instance.sh runs it before it
makes a branch or worktree.

Usage:
    python scripts/policy_finder/instance_settings.py <worktree> <name>
        --version K --start-commit SHA --min-params 0 --max-params 5
        --sobol-points N --python PATH [--setting exp2|exp1]
        [--mode free|single_idea] [--model NAME --base-url URL] [--check]
"""

import argparse
import json
import os


#: The settings with prompts (build_prompts.SETTINGS)
SETTINGS = ("exp2", "exp1")
#: The parameter limits, which the prompts print
PARAMS = (0, 5)


def agent_dir(conf: dict) -> str:
    """The folder of the agent's instance file and reference in its export."""
    return "policy_finder"


def rule_name(name: str, version: int) -> str:
    """The stem of a version's rule, notes and sweep."""
    return name if version == 1 else f"{name}-v{version}"


def write_paths(name: str, version: int) -> tuple:
    """The version's rule and notes, and the instance's scripts folder."""
    stem = rule_name(name, version)
    return (
        f"configs/managers/rule_based/{stem}.yml",
        f"notes/policy_finder/{stem}.md",
        f"scripts/policy_finder/{name}",
    )


def final_pool(wt: str, stem: str):
    """The GP peak's pool in a version's final run, or None without one."""
    path = os.path.join(
        wt, "plots/simulation/policy_finder", f"{stem}_sweep", "final", "sweep.json"
    )
    try:
        with open(path) as f:
            final = json.load(f)
        points = {p["name"]: p for p in final["points"]}
        return float(points[final["best_name"]]["pool"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def base_version(wt: str, name: str, version: int) -> str:
    """The earlier version with the highest final result (ties: the earlier)."""
    best, best_pool = rule_name(name, 1), None
    for v in range(1, version):
        pool = final_pool(wt, rule_name(name, v))
        if pool is not None and (best_pool is None or pool > best_pool):
            best, best_pool = rule_name(name, v), pool
    return best


def model(args, previous):
    """The model keys of the instance file: given, else the previous version's."""
    out = {"model": args.model or previous.get("model"),
           "base_url": args.base_url or previous.get("base_url")}
    if not out["model"] or not out["base_url"]:
        raise SystemExit("an instance needs --model (the served name) and --base-url "
                         "(a model server of our own)")
    return out


def check(args, previous):
    """Why the options do not make an instance version: SystemExit."""
    if args.setting not in SETTINGS:
        raise SystemExit("there are prompts for --setting " + " and ".join(SETTINGS)
                         + " only")
    if args.mode == "free" and args.version > 1:
        raise SystemExit("a zero-shot rule (mode free) is a first version only")
    if (args.min_params, args.max_params) != PARAMS:
        raise SystemExit(f"the prompts print the parameter limits {PARAMS[0]} to "
                         f"{PARAMS[1]}, not {args.min_params} to {args.max_params}")
    return model(args, previous)


def previous_file(wt: str) -> dict:
    path = os.path.join(wt, ".claude", "policy_finder.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write(args):
    wt = os.path.realpath(args.worktree)
    path = os.path.join(wt, ".claude", "policy_finder.json")
    keys = check(args, previous_file(wt))
    if args.check:
        return
    rule, notes, scripts = write_paths(args.name, args.version)
    for directory in (os.path.dirname(rule), os.path.dirname(notes), scripts):
        os.makedirs(os.path.join(wt, directory), exist_ok=True)
    instance = {
        "name": args.name,
        "version": args.version,
        "rule_name": rule_name(args.name, args.version),
        "start_commit": args.start_commit,
        "min_params": args.min_params,
        "max_params": args.max_params,
        "sobol_points": args.sobol_points,
        "python": args.python,
        **keys,
        # the game (manager/rule.py SETTINGS); the prompts read it from the file
        "setting": args.setting,
    }
    if args.mode == "single_idea":
        instance["mode"] = args.mode
        if args.version > 1:
            instance["base_version"] = base_version(wt, args.name, args.version)
    os.makedirs(os.path.join(wt, ".claude"), exist_ok=True)
    with open(path, "w") as f:
        json.dump(instance, f, indent=2)
        f.write("\n")


def bound(value: str):
    return None if value == "none" else int(value)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("worktree")
    ap.add_argument("name")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--start-commit", required=True)
    ap.add_argument("--min-params", type=int, default=PARAMS[0])
    ap.add_argument("--max-params", type=bound, default=PARAMS[1], help="a number or none")
    ap.add_argument("--sobol-points", type=int, default=256)
    ap.add_argument("--python", default="python3")
    ap.add_argument("--setting", default="exp2", choices=SETTINGS)
    ap.add_argument("--mode", default="free", choices=("free", "single_idea"))
    ap.add_argument("--model", help="the served model's name (default: the previous "
                    "version's)")
    ap.add_argument("--base-url", help="the OpenAI-compatible model server of our own "
                    "(default: the previous version's)")
    ap.add_argument("--check", action="store_true", help="check the options only")
    write(ap.parse_args())


if __name__ == "__main__":
    main()

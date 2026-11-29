"""Gather the versions of policy-finder campaigns to label into one JSONL.

    python collect.py <PF_RUNS> --out versions.jsonl [--campaign <name> ...]

Reads every campaign state in <PF_RUNS>/campaign/ (campaign.py's
<name>.json: the members of each generation, as infra/dais/reevaluate.py
lists them), or only the named ones. For each version: its state
(<PF_RUNS>/worktrees/<stem>.state.json), its notes
(<PF_RUNS>/worktrees/<chain>/notes/policy_finder/<stem>.md) and its rule
(<PF_RUNS>/worktrees/<chain>/configs/managers/rule_based/<stem>.yml). A version
without an agent run (the seed of a one-change chain) is skipped, and so is
one whose notes or rule are missing (named on stderr).

One line per version: id (<campaign>/<stem>), campaign, mode (one-change or
zero-shot, from the campaign's name), setting (exp1, exp2), chain, version,
stem, base_version (from the Change section's "Base version:", a number;
None for a first rule), operation, origin_model (the model of the accepted
agent run), status, sections (the notes' "## " sections by heading), code,
params (each parameter's definition, type and sweep range), score and
score_se (the recorded GP peak's pool and its standard error).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

NOTES = "notes/policy_finder"
RULES = "configs/managers/rule_based"


def stem_of(name, version):
    return name if version == 1 else f"{name}-v{version}"


def sections(text):
    """The notes' "## <heading>" sections, {heading: text}, in order."""
    out, heading = {}, None
    for line in text.splitlines():
        match = re.match(r"^## (.+?)\s*$", line)
        if match:
            heading = match.group(1)
            out[heading] = []
        elif heading is not None:
            out[heading].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def change_fields(change, chain):
    """(base version number or None, operation or None) from a Change section."""
    base = re.search(r"Base version:\s*`?([\w.-]+)", change or "")
    op = re.search(r"Operation:\s*`?(\w+)", change or "")
    number = None
    if base:
        found = re.fullmatch(re.escape(chain) + r"(?:-v(\d+))?", base.group(1))
        number = int(found.group(1) or 1) if found else None
    return number, op.group(1).lower() if op else None


def campaign_mode(name):
    for mode in ("one-change", "zero-shot"):
        if mode in name:
            return mode
    return None


def origin_model(state):
    runs = [r for r in state.get("data", {}).get("agent_runs", []) if r.get("models")]
    accepted = [r for r in runs if r.get("accepted")] or runs
    if not accepted:
        return None
    return accepted[-1]["models"][0].split("/", 1)[-1]


def version_record(runs, campaign, name, version):
    """The record of one version, or None (with the reason) if it is skipped."""
    stem = stem_of(name, version)
    state_file = runs / "worktrees" / f"{stem}.state.json"
    if not state_file.exists():
        return None, f"{stem}: no state file"
    state = json.loads(state_file.read_text())
    if not state.get("data", {}).get("agent_runs"):
        return None, None  # the seed: no agent wrote it
    notes = runs / "worktrees" / name / NOTES / f"{stem}.md"
    rule = runs / "worktrees" / name / RULES / f"{stem}.yml"
    if not notes.exists() or not rule.exists():
        return None, f"{stem}: no notes or no rule in worktrees/{name}"
    parts = sections(notes.read_text())
    config = yaml.safe_load(rule.read_text()) or {}
    ranges = config.get("sweep_config") or {}
    params = {
        p: {**(spec or {}), "range": ranges.get(p)}
        for p, spec in (config.get("params") or {}).items()
    }
    base, operation = change_fields(parts.get("Change"), name)
    score = state.get("data", {}).get("score") or {}
    setting = re.search(r"exp\d+", campaign)
    return {
        "id": f"{campaign}/{stem}",
        "campaign": campaign,
        "mode": campaign_mode(campaign),
        "setting": setting.group(0) if setting else None,
        "chain": name,
        "version": version,
        "stem": stem,
        "base_version": base,
        "operation": operation,
        "origin_model": origin_model(state),
        "status": state.get("status"),
        "sections": parts,
        "code": config.get("code", ""),
        "params": params,
        "score": score.get("pool"),
        "score_se": score.get("pool_se"),
    }, None


def collect(runs, campaigns=None):
    """Every agent version of the campaigns in `runs` (all when None)."""
    runs = Path(runs)
    files = sorted(
        f
        for f in (runs / "campaign").glob("*.json")
        if not f.name.endswith(".rows.json")
    )
    if campaigns:
        files = [f for f in files if f.stem in campaigns]
        missing = set(campaigns) - {f.stem for f in files}
        if missing:
            raise SystemExit(f"no campaign state for {sorted(missing)} in {runs}")
    records = []
    for f in files:
        state = json.loads(f.read_text())
        for generation in state.get("generations", []):
            for member in generation["members"]:
                record, why = version_record(
                    runs, f.stem, member["name"], int(member["version"])
                )
                if record:
                    records.append(record)
                elif why:
                    print(f"skipped {why}", file=sys.stderr)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", help="the run folder (PF_RUNS)")
    parser.add_argument("--out", required=True, help="the JSONL to write")
    parser.add_argument("--campaign", nargs="*", help="only these campaigns")
    args = parser.parse_args()
    records = collect(args.runs, args.campaign)
    with open(args.out, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(records)} versions to {args.out}")


if __name__ == "__main__":
    main()

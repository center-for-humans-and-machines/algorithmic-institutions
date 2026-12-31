"""Gather the versions of policy-finder campaigns to label into one JSONL.

    python collect.py <PF_RUNS> [<PF_RUNS> ...] --out versions.jsonl
        [--campaign <name> ...]

Reads every campaign state in each run folder's campaign/ (campaign.py's
<name>.json: the members of each generation, as infra/dais/reevaluate.py
lists them), or only the named ones. For each version, from its version
folder (<PF_RUNS>/chains/<chain>/versions/<stem>/, scripts/policy_finder/
run_store.py), else from the working folders: its state (state.json, else
worktrees/<stem>.state.json), its notes (notes/<stem>.md, else
worktrees/<chain>/notes/policy_finder/<stem>.md) and its rule
(rule/<stem>.yml, else worktrees/<chain>/configs/managers/rule_based/
<stem>.yml), and the rule of its base version (the one its Change section
names). A version without an agent run (the seed of a one-change chain) is
skipped, and so are a version that is not scored (failed, still running or
not yet started) and one whose notes or rule are missing (named on stderr).
A rerun on a folder whose campaign has gone on adds the new versions; rate.py
then rates only those.

One line per version: id (<campaign>/<stem>), run (the run folder's name),
campaign, mode (one-change or
zero-shot, from the campaign's name), setting, chain, version, stem,
base_version, base_id, operation (as the Change section states it),
origin_model (the model of the accepted agent run), status, sections (the
notes' "## " sections by heading, References included when there is one),
references (note_references: a list, or None when the notes give none),
code, params (each parameter's definition, type and sweep range),
base_code, base_params, change_kind, score and score_se (the recorded GP
peak's pool and its standard error).

change_kind, decided by script: "first rule" (no base version), "first
punishment" (the base never punishes: the seed, or code that only sets
zeros), "values only" (the code equals the base's but for whitespace and
comments; only parameters or ranges differ) or "rated" (a rater labels the
change).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

NOTES = "notes/policy_finder"
RULES = "configs/managers/rule_based"
REFERENCE_LINE = re.compile(r"^\s*(?:[-*]\s*)?Reference:\s*(.+?)\s*$", re.I | re.M)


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


ITEM = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def join_wrapped(raw):
    """The items of a References section, one per work: a line that starts
    with a list marker opens an item; an indented line, or any unmarked line
    when the section uses markers, continues the item before it (a citation
    wrapped over lines). Markers dropped."""
    marked = any(ITEM.match(x) for x in raw)
    items = []
    for line in raw:
        if not line.strip():
            continue
        continues = items and not ITEM.match(line) and (marked or line[:1].isspace())
        if continues:
            items[-1] += " " + line.strip()
        else:
            items.append(ITEM.sub("", line).strip())
    return items


def note_references(parts):
    """The works a version's notes cite: the lines of its "## References"
    section (list markers dropped; "none" is an empty list), else the
    Rationale's "Reference: ..." lines; None when the notes have neither."""
    if "References" in parts:
        lines = join_wrapped(parts["References"].splitlines())
    else:
        lines = REFERENCE_LINE.findall(parts.get("Rationale") or "")
        if not lines:
            return None
    # "none" and "none for <an argument>" name no work
    return [x for x in lines if x and not re.match(r"none\b", x.strip(" ."), re.I)]


def change_fields(change, chain):
    """(base version number or None, operation or None) from a Change section."""
    base = re.search(r"Base version:\s*`?([\w.-]+)", change or "")
    op = re.search(r"Operation:\s*`?(\w+)", change or "")
    number = None
    if base:
        found = re.fullmatch(re.escape(chain) + r"(?:-v(\d+))?", base.group(1))
        short = re.fullmatch(r"v(\d+)", base.group(1))  # "Base version: v9"
        if found:
            number = int(found.group(1) or 1)
        elif short:
            number = int(short.group(1))
    return number, op.group(1).lower() if op else None


def bare_code(code):
    """The code without comments and whitespace, for comparing two rules."""
    return re.sub(r"\s+", "", re.sub(r"#[^\n]*", "", code or ""))


def never_punishes(code):
    return (
        re.fullmatch(r"punishment=th\.zeros_like\([^;]*\)", bare_code(code)) is not None
    )


def change_kind(base, code, base_code):
    """first rule, first punishment, values only or rated (module doc)."""
    if base is None:
        return "first rule"
    if base["seed"] or never_punishes(base_code):
        return "first punishment"
    if bare_code(code) == bare_code(base_code):
        return "values only"
    return "rated"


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


def read_rule(path):
    """(code, params with their ranges) of a rule file."""
    config = yaml.safe_load(path.read_text()) or {}
    ranges = config.get("sweep_config") or {}
    params = {
        p: {**(spec or {}), "range": ranges.get(p)}
        for p, spec in (config.get("params") or {}).items()
    }
    return config.get("code", ""), params


def version_file(runs, name, stem, kind):
    """The path of a version's state, notes or rule: in its version folder
    when it is there, else in the working folders (which may not exist)."""
    folder = runs / "chains" / name / "versions" / stem
    archived = {
        "state": folder / "state.json",
        "notes": folder / "notes" / f"{stem}.md",
        "rule": folder / "rule" / f"{stem}.yml",
    }[kind]
    if archived.exists():
        return archived
    return {
        "state": runs / "worktrees" / f"{stem}.state.json",
        "notes": runs / "worktrees" / name / NOTES / f"{stem}.md",
        "rule": runs / "worktrees" / name / RULES / f"{stem}.yml",
    }[kind]


def version_record(runs, campaign, name, version):
    """The record of one version, or None (with the reason) if it is skipped."""
    stem = stem_of(name, version)
    state_file = version_file(runs, name, stem, "state")
    if not state_file.exists():
        return None, f"{stem}: no state file"
    state = json.loads(state_file.read_text())
    if not state.get("data", {}).get("agent_runs"):
        return None, None  # the seed: no agent wrote it
    if state.get("status") != "scored":
        return None, f"{stem}: {state.get('status')}, not scored"
    notes = version_file(runs, name, stem, "notes")
    rule = version_file(runs, name, stem, "rule")
    if not notes.exists() or not rule.exists():
        return None, f"{stem}: no notes or no rule"
    parts = sections(notes.read_text())
    code, params = read_rule(rule)
    number, operation = change_fields(parts.get("Change"), name)
    base, base_code, base_params = None, None, None
    if number is not None and number != version:
        base_stem = stem_of(name, number)
        base_rule = version_file(runs, name, base_stem, "rule")
        if not base_rule.exists():
            return None, f"{stem}: no rule of its base {base_stem}"
        base_code, base_params = read_rule(base_rule)
        base_state = version_file(runs, name, base_stem, "state")
        seed = not (
            base_state.exists()
            and json.loads(base_state.read_text()).get("data", {}).get("agent_runs")
        )
        base = {"id": f"{campaign}/{base_stem}", "seed": seed}
    if base is None and campaign_mode(campaign) == "one-change":
        print(
            f"{stem}: its Change section names no base: a first rule", file=sys.stderr
        )
    score = state.get("data", {}).get("score") or {}
    setting = re.search(r"exp\d+", campaign)
    return {
        "id": f"{campaign}/{stem}",
        "run": runs.name,
        "campaign": campaign,
        "mode": campaign_mode(campaign),
        "setting": setting.group(0) if setting else None,
        "chain": name,
        "version": version,
        "stem": stem,
        "base_version": number if base else None,
        "base_id": base["id"] if base else None,
        "operation": operation,
        "origin_model": origin_model(state),
        "status": state.get("status"),
        "sections": parts,
        "references": note_references(parts),
        "code": code,
        "params": params,
        "base_code": base_code,
        "base_params": base_params,
        "change_kind": change_kind(base, code, base_code),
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
    parser.add_argument("runs", nargs="+", help="the run folders (PF_RUNS)")
    parser.add_argument("--out", required=True, help="the JSONL to write")
    parser.add_argument("--campaign", nargs="*", help="only these campaigns")
    args = parser.parse_args()
    records = [r for runs in args.runs for r in collect(runs, args.campaign)]
    missing = set(args.campaign or ()) - {r["campaign"] for r in records}
    if missing:
        raise SystemExit(f"no versions of the campaigns {sorted(missing)}")
    with open(args.out, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    kinds = {}
    for r in records:
        kinds[r["change_kind"]] = kinds.get(r["change_kind"], 0) + 1
    print(f"{len(records)} versions to {args.out}: {kinds}")


if __name__ == "__main__":
    main()

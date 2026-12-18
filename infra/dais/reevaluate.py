"""Re-evaluate every version of a policy-finder campaign on common fresh
seeds: the campaign's result is the rule its search selected (the highest
recorded score), at its re-evaluated score and standard error.

    python infra/dais/reevaluate.py <campaign state.json> <out dir>
        [--run <run folder>] [--target-se 0.3] [--seed 100000] [--slices K]
        [--keep-snapshots] [--references <file>] [--references-only] [--resume]
        [--code <ref>] [--slices-from <slices.tsv>]

<campaign state.json> is campaign.py's state ($PF_RUNS/campaign/<name>.json:
the members of each generation, {"generations": [{"index", "members":
[{"name", "version"}]}]}), or the same written by hand for a campaign that
ran elsewhere. The versions' files come from the run folder (run_store.py;
--run, default the folder that holds the state's campaign/, so a run fetched
from S3 works too): from each version's folder,
chains/<name>/versions/<stem>/, or, for a version not recorded there, from
the chain's working folder: its final run's config and result
(configs/simulation/policy_finder/<stem>_sweep_final.yml,
plots/simulation/policy_finder/<stem>_sweep/final/sweep.json, whose `best_name`
is the GP peak the campaign scored) and its rule, played on the run's code
(code/). A version without them (it failed, or stopped before its final run)
is listed as "no final" and counts as no improvement, as in campaign.py.

Each version's GP peak is played alone (with the setting's other managers,
`ah` in exp2) in K slices of the final run's size, on seeds `--seed` + the
batches of the slices before it, the same seeds for every version and none
the campaign used. K is the smallest number for which the largest recorded
GP-peak standard error of the campaign, divided by sqrt(K), is at most
--target-se. A slice is a whole number of batches, single-threaded, in the
local sim pool (scripts/policy_finder/local_cluster.py; infra/dais/
pipeline.slurm.sh `python` mode). Fails if any slice fails.

The selected rule is the best so far at the last generation of the curve
(curve.tsv: per generation, the best version so far by recorded score, its
re-evaluated score, and its paired gain over generation 1's best, which in a
single-idea campaign is the seed). lineages.tsv holds each lineage's best so
far per generation.

--resume: reuse the slices an interrupted run of the same arguments already
finished in <out dir> (a version slice whose sweep.json was fetched, a
reference slice whose score was saved); the rest are run. Seeds are those
of a run from scratch.

--references <file> (infra/dais/references/<setting>.yml) names fixed
managers to play beside the versions: each in K slices of the same final
run's setting and size (the first version with a final is the template: its
artificial humans, its other managers and its score), with the run's code
(its src/aimanager that of --code when given). A batched reference plays the versions'
seeds; one that runs only unbatched (`rl`, `human`) plays its own, disjoint
ones (`common_seeds` false), as a batch's seeds differ from an episode's. A
reference is scored from its slices' per_round.parquet as the sweeps score a
point (pool against `ah` in exp2, the average payoff in exp1) and listed in
references.tsv and the summary. --references-only plays the references
alone, with the campaign's versions as the template only.

Writes to <out dir>: versions.tsv (generation, lineage, version, stem, status,
recorded score and se, re-evaluated score and se, episodes, commit: the
run's code commit),
slices.tsv (every slice's score), curve.tsv, lineages.tsv and summary.json
(`selected`: the selected rule, its recorded and re-evaluated score and se;
the curve; the references).
"""

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / "scripts/policy_finder"))
import local_cluster  # noqa: E402
import run_store  # noqa: E402

CONFIGS = "configs/simulation/policy_finder"
OUT = "plots/simulation/policy_finder"
EVAL_CONFIGS = "configs/simulation/reevaluate"
EVAL_OUT = "plots/simulation/reevaluate"


def stem_of(name, version):
    return name if version == 1 else f"{name}-v{version}"


def git(*args, check=True, env=None):
    result = subprocess.run(["git", "-C", str(MAIN), *args], capture_output=True,
                            text=True, env={**os.environ, **(env or {})})
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip() if result.returncode == 0 else None


def version_files(run, name, stem, wt_root=None):
    """({repo path: file} of the version's rule and final run config, the final
    config dict, the recorded final sweep.json), or None when the version has
    no final run. From its version folder, else from the chain's working
    folder; a chain the run does not have is an error, not a version without a
    final."""
    rule = f"configs/managers/rule_based/{stem}.yml"
    config = f"{CONFIGS}/{stem}_sweep_final.yml"
    final = f"{OUT}/{stem}_sweep/final/sweep.json"
    files = run_store.version_files(run, name, stem)
    if not all(path in files for path in (rule, config, final)):
        wt = Path(wt_root or run_store.worktree_root(run)) / name
        if not wt.is_dir() and not run_store.chain_dir(run, name).is_dir():
            raise SystemExit(f"no chain {name} in {run}: fetch the run folder first")
        files = {path: wt / path for path in (rule, config, final)
                 if (wt / path).is_file()}
    if not all(path in files for path in (rule, config, final)):
        return None
    result = json.loads(Path(files[final]).read_text())
    if "best_name" not in result:
        return None  # not marked by --score-final: the version did not finish
    return ({path: files[path] for path in (rule, config)},
            yaml.safe_load(Path(files[config]).read_text()), result)


def code_tree(code, commit, code_ref, out):
    """(folder, id) of the run's code with src/aimanager of `code_ref` (a ref
    of this checkout): the versions' rules and configs played by other
    simulator code. Made once in <out>/code/<id>."""
    ref = git("rev-parse", "--verify", f"{code_ref}^{{commit}}")
    code_id = f"{commit}+src/aimanager@{ref}"
    folder = Path(out) / "code" / f"{commit[:12]}-{ref[:12]}"
    if not (folder / ".complete").exists():
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(code, folder, symlinks=True,
                        ignore=lambda d, names: ["aimanager"]
                        if Path(d) == Path(code) / "src"
                        else [])
        archive = subprocess.run(
            ["git", "-C", str(MAIN), *run_store.NO_LFS, "archive", "--format=tar", ref,
             "src/aimanager"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(folder)], input=archive.stdout,
                       check=True)
        (folder / ".complete").write_text(ref + "\n")
    return folder, code_id


def gp_config(final_config, gp, seed, out):
    """The final run's config with only the GP peak among the version's points
    (its rival managers and pairings stay), at `seed`, writing to `out`."""
    stem = gp.rsplit("_", 1)[0]
    config = dict(final_config)
    dropped = {m for m in config["managers"] if m.startswith(f"{stem}_") and m != gp}
    config["managers"] = {k: v for k, v in config["managers"].items() if k not in dropped}
    if "pairings" in config:
        config["pairings"] = [p for p in config["pairings"]
                              if p["group_0"] not in dropped and p["group_1"] not in dropped]
    config.update(seed=seed, output_dir=out, figure_name=Path(out).name,
                  save_per_round=False)
    return config


def batches(config):
    """Seed batches one slice of `config` takes (generate_sim_config's seeding)."""
    if config.get("seed_cycle"):
        return config["seed_cycle"]
    pairings = len(config.get("pairings") or []) or 1
    return math.ceil(config["n_episodes"] * pairings / config.get("episode_batch_size", 1))


def slice_count(ses, target_se, slices=None):
    """(largest recorded se, K): `slices` when given, else the smallest K
    with largest / sqrt(K) <= target_se; at least 1. Without --slices a
    positive recorded se is required."""
    largest = max((se for se in ses if se is not None), default=0.0)
    if slices is not None:
        if slices < 1:
            sys.exit(f"--slices is at least 1, not {slices}")
        return largest, slices
    if not largest > 0:
        sys.exit("no version has a positive recorded se: pass --slices")
    return largest, max(1, math.ceil((largest / target_se) ** 2))


def combine(slices):
    """Equal-sized slices: the mean of their means, its se."""
    k = len(slices)
    return (sum(p for p, _ in slices) / k,
            math.sqrt(sum(se * se for _, se in slices)) / k)


def paired(a, b):
    """Mean and se of b - a over slices played on the same seeds (common
    random numbers: slice j of every version plays seed j's games), from the
    spread of the per-slice differences."""
    d = [y - x for (x, _), (y, _) in zip(a, b)]
    k = len(d)
    mean = sum(d) / k
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (k - 1)) if k > 1 else math.nan
    return mean, sd / math.sqrt(k)


def curve(rows, slices=None):
    """Per generation: the best so far by recorded score (the campaign's
    selection), with its re-evaluated score and, with `slices` ({stem: per
    slice (pool, se)}), its paired gain over generation 1's best."""
    out, best, first = [], None, None
    for g in sorted({r["generation"] for r in rows}):
        for r in rows:
            if r["generation"] == g and r["recorded"] is not None and (
                    best is None or r["recorded"] > best["recorded"]):
                best = r
        if g == min(r["generation"] for r in rows):
            first = best  # None when no generation-1 version has a final
        point = {"generation": g, "best_so_far": best["stem"] if best else None}
        for key in ("recorded", "recorded_se", "reevaluated", "reevaluated_se"):
            point[key] = best[key] if best else None
        point["gain_vs_first"] = point["gain_se"] = None
        if slices and best is not None and first is not None:
            point["gain_vs_first"], point["gain_se"] = paired(
                slices[first["stem"]], slices[best["stem"]])
        out.append(point)
    return out


#: Managers that punish only unbatched (CLAUDE.md, Manager Comparison)
UNBATCHED = ("rl", "human")
#: The sweep metrics a reference can be scored by (sweep.py), with the anchor
#: a reference plays against (None: alone with the clones)
REFERENCE_METRICS = {"pool_vs_anchor": "ah", "group_payoff": None}


def reference_config(template, name, spec, seed, out):
    """A final run's config `template` with its design points replaced by the
    reference `name` (`spec` a sim config's manager entry, or None for the
    template's own manager of that name), not a sweep, keeping per_round."""
    metric = template.get("sweep_metric", "pool_vs_anchor")
    if metric not in REFERENCE_METRICS:
        raise SystemExit(f"references: setting with sweep_metric {metric} not supported")
    anchor = REFERENCE_METRICS[metric]
    own = {k: v for k, v in template["managers"].items() if v.get("type") != "rule_based"}
    if spec is None and name not in own:
        raise SystemExit(f"references: {name} is null but the setting has no such manager")
    managers = {**own, name: spec if spec is not None else own[name]}
    config = {k: v for k, v in template.items() if not k.startswith("sweep")}
    config["managers"] = {k: v for k, v in managers.items() if k in (name, anchor)}
    if anchor is not None:
        config["pairings"] = [{"name": f"{name}_vs_{anchor}", "group_0": name,
                               "group_1": anchor}]
    if config["managers"][name].get("type") in UNBATCHED:
        config["episode_batch_size"] = 1
    config.update(seed=seed, output_dir=out, figure_name=Path(out).name,
                  save_per_round=True)
    return config


def reference_score(per_round, metric, name):
    """(score, se) of reference `name` in one slice, as sweep.py scores a point
    by `metric` (the template's sweep_metric)."""
    sys.path.insert(0, str(MAIN / "src"))
    import pandas as pd
    from aimanager.simulation import pool_scores

    df = pool_scores.add_pool(pd.read_parquet(per_round))
    anchor = REFERENCE_METRICS[metric]
    scores = (pool_scores.group_payoff_scores(df) if anchor is None
              else pool_scores.against_anchor(df, anchor))
    pool = scores[name]["pool"]
    return float(pool.mean()), float(pool.std(ddof=1) / math.sqrt(len(pool)))


def lineage_curves(rows):
    """Per lineage and generation: its best version so far by recorded score,
    with that version's re-evaluated score."""
    out = []
    for name in sorted({r["lineage"] for r in rows},
                       key=lambda n: int(n.rsplit("-", 1)[-1]) if n.rsplit("-", 1)[-1].isdigit()
                       else 0):
        best = None
        for g in sorted({r["generation"] for r in rows}):
            for r in rows:
                if r["lineage"] == name and r["generation"] == g and r["recorded"] is not None \
                        and (best is None or r["recorded"] > best["recorded"]):
                    best = r
            mine = [r for r in rows if r["lineage"] == name and r["generation"] == g]
            out.append({"lineage": name, "generation": g,
                        "version_this_generation": mine[0]["stem"] if mine else None,
                        "best_so_far": best["stem"] if best else None,
                        "recorded": best["recorded"] if best else None,
                        "reevaluated": best["reevaluated"] if best else None,
                        "reevaluated_se": best["reevaluated_se"] if best else None})
    return out


def write_tsv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("NA" if v is None else f"{v:.4f}" if isinstance(v, float)
                                 else v) for k, v in r.items()})


#: What the slices in an out dir were run with (--resume reuses them only
#: under the same seed and code)
RESUME_RECORD = "resume.json"


def check_resume(args, out, k):
    """Record the seed, slice count and code beside the slices; with --resume,
    refuse slices an earlier run made with another seed or code (the slice
    count may differ: slice j's seeds do not depend on it). `commit` is the
    code the slices play (the run's commit, with --code's)."""
    record = {"seed": args.seed, "slices": k, "code": args.code,
              "commit": args.code_id}
    path = out / RESUME_RECORD
    if path.exists():
        earlier = json.loads(path.read_text())
        changed = [key for key in ("seed", "code", "commit")
                   if earlier.get(key) != record[key]]
        if changed and any((out / "slices").glob("*")):
            sys.exit(f"{out}: its slices were run with another "
                     + ", ".join(f"{key} ({earlier.get(key)} here {record[key]})"
                                 for key in changed)
                     + ": choose a new out dir")
    path.write_text(json.dumps(record, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--run", help="the run folder (run_store.py; default: the "
                    "folder whose campaign/ holds the state)")
    ap.add_argument("--target-se", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--slices", type=int, help="instead of --target-se")
    ap.add_argument("--keep-snapshots", action="store_true")
    ap.add_argument("--code", help="play every version with src/aimanager of this ref "
                    "of the checkout")
    ap.add_argument("--references", help="a YAML of fixed managers to play beside "
                    "the versions (infra/dais/references/)")
    ap.add_argument("--slices-from", help="the slices.tsv of an earlier run of this "
                    "state, seed and slice count (its summary.json beside it): the "
                    "versions' scores from it, nothing replayed")
    ap.add_argument("--references-only", action="store_true",
                    help="play only the references, on the campaign's setting")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the slices an interrupted run finished in <out>")
    args = ap.parse_args()
    out = Path(args.out)
    if (not args.resume and (out / "slices").exists()
            and any((out / "slices").iterdir())):
        sys.exit(f"{out} holds slices of an earlier run: choose a new out dir, or"
                 " --resume it")
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads(Path(args.state).read_text())
    run = Path(args.run or Path(args.state).resolve().parents[1])
    try:
        commit = run_store.manifest(run)["commit"]
    except run_store.RunStoreError as e:
        sys.exit(str(e))
    args.code_dir, args.code_id = run / "code", commit
    if args.code:
        args.code_dir, args.code_id = code_tree(run / "code", commit, args.code, out)

    rows, versions = [], {}
    for generation in state["generations"]:
        for m in generation["members"]:
            stem = stem_of(m["name"], m["version"])
            files = version_files(run, m["name"], stem)
            row = {"generation": generation["index"], "lineage": m["name"],
                   "version": m["version"], "stem": stem,
                   "status": "scored" if files else "no final",
                   "recorded": None, "recorded_se": None, "reevaluated": None,
                   "reevaluated_se": None, "episodes": 0, "commit": None}
            if files:
                overlay, config, final = files
                gp = {p["name"]: p for p in final["points"]}[final["best_name"]]
                row.update(recorded=gp["pool"], recorded_se=gp["pool_se"], commit=commit)
                versions[stem] = (overlay, config, final["best_name"])
            rows.append(row)
    missing = [r["stem"] for r in rows if r["status"] == "no final"]
    print(f"{len(rows)} versions, {len(versions)} with a final run; no final: "
          f"{', '.join(missing) or 'none'}", flush=True)
    if not versions:
        sys.exit("no version has a final run")

    largest, k = slice_count([r["recorded_se"] for r in rows], args.target_se, args.slices)
    print(f"largest recorded se {largest:.2f}: {k} slices per version", flush=True)

    check_resume(args, out, k)
    refs = yaml.safe_load(Path(args.references).read_text()) if args.references else {}
    if args.references_only and not refs:
        sys.exit("--references-only needs --references")
    earlier = load_slices(args, versions, k) if args.slices_from else None
    snapshots, jobs = {}, {}
    try:
        results, ref_results = run_slices(args, versions, k, out, snapshots, jobs, refs)
        if earlier is not None:
            results = earlier
    finally:
        if not args.keep_snapshots:  # only those this run made, also after a failure
            for sha in snapshots.values():
                local_cluster.cleanup(sha)
    ref_rows = [{"reference": name, **ref_results[name]} for name in refs]
    if ref_rows:
        write_tsv(out / "references.tsv", ref_rows)
    if args.references_only:
        print("\n".join(reference_lines(ref_rows)))
        return
    for r in rows:
        if r["stem"] in results:
            r["reevaluated"], r["reevaluated_se"] = combine(results[r["stem"]])
            r["episodes"] = k * versions[r["stem"]][1]["n_episodes"]

    # the tables first: they hold whatever the summary below can make of them
    with open(out / "slices.tsv", "w") as f:  # the raw per-slice scores
        f.write("stem\tslice\tpool\tpool_se\n")
        for stem, values in results.items():
            for j, (pool, se) in enumerate(values):
                f.write(f"{stem}\t{j}\t{pool:.6f}\t{se:.6f}\n")
    write_tsv(out / "versions.tsv", rows)
    write_tsv(out / "lineages.tsv", lineage_curves(rows))
    points = curve(rows, results)
    write_tsv(out / "curve.tsv", points)
    summary = {"state": str(args.state),
               "reasoning_effort": state.get("reasoning_effort", "not recorded"),
               "run": str(run), "seed": args.seed,
               "slices": k, "target_se": args.target_se, "code": args.code,
               "no_final": missing, "references": ref_rows,
               "selected": selected(rows, points), "points": points}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"reasoning effort: {summary['reasoning_effort']}")
    print(report(points, summary["selected"]))
    if ref_rows:
        print("== references")
        print("\n".join(reference_lines(ref_rows)))


def reference_lines(ref_rows):
    return [f"{r['reference']}: {_num(r['score'], r['se'])} over {r['episodes']} episodes"
            + ("" if r["common_seeds"] else " (own seeds: runs unbatched)")
            for r in ref_rows]


def _num(x, se=None):
    if x is None:
        return "NA"
    return f"{x:.2f}" + ("" if se is None else f" +- {se:.2f}")


def selected(rows, points):
    """The campaign's result: the rule its search selected (the highest
    recorded score over all versions, the curve's last best so far) with its
    recorded and re-evaluated score and se."""
    stem = points[-1]["best_so_far"] if points else None
    row = next((r for r in rows if r["stem"] == stem), None)
    if row is None:
        return None
    return {key: row[key] for key in ("stem", "generation", "lineage", "recorded",
                                      "recorded_se", "reevaluated", "reevaluated_se")}


def report(points, chosen):
    """The run's summary lines: the curve over the generations (none for a
    campaign of one generation, zero-shot), then the selected rule."""
    if len(points) <= 1:
        return (f"selected: {chosen['stem']}, recorded {_num(chosen['recorded'])},"
                f" re-evaluated {_num(chosen['reevaluated'], chosen['reevaluated_se'])}"
                if chosen else "no version has a final run")
    lines = [f"gen {p['generation']}: {p['best_so_far']} recorded {_num(p['recorded'])}"
             f" re-evaluated {_num(p['reevaluated'], p['reevaluated_se'])}"
             + ("" if p["gain_vs_first"] is None
                else f", over generation 1's best {_num(p['gain_vs_first'], p['gain_se'])}")
             for p in points]
    if chosen:
        lines.append(f"selected: {chosen['stem']}, re-evaluated "
                     f"{_num(chosen['reevaluated'], chosen['reevaluated_se'])}")
    return "\n".join(lines)


def run_slices(args, versions, k, out, snapshots, jobs, refs=None):
    """Every version's and reference's K slices into the pool; ({stem: [(pool,
    se)] by slice}, {reference: its row}). Fails if a slice's sim failed or its
    output is missing. With --resume, slices an earlier run finished in `out`
    are read, not run; with --slices-from, the versions' are not run."""
    done = {}
    skip = args.references_only or getattr(args, "slices_from", None)
    code = (getattr(args, "code_dir", None), getattr(args, "code_id", None))
    for stem, (files, config, gp) in ({} if skip else versions).items():
        seed, todo = args.seed, []
        for j in range(k):
            name = f"{stem}_r{j:02d}"
            cfg = gp_config(config, gp, seed, f"{EVAL_OUT}/{name}")
            seed += batches(cfg)
            if args.resume and (out / "slices" / name / "sweep.json").exists():
                done[name] = stem  # finished by an earlier run: its seeds are these
            else:
                todo.append((name, cfg))
        if not todo:
            continue
        # the run's code with the version's rule and final config; the
        # slices' configs go into the snapshot
        sha = local_cluster.snapshot_id(code[1], files)
        existed = (local_cluster.tree(sha).parent / "complete").exists()
        sha = local_cluster.snapshot(*code, files)
        if not existed:
            snapshots[stem] = sha
        tree = local_cluster.tree(sha)
        for name, cfg in todo:
            path = tree / EVAL_CONFIGS / f"{name}.yml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            jobs[name] = (stem, sha, local_cluster.submit(
                f"{EVAL_CONFIGS}/{name}.yml", sha, run_group="reevaluate"))
    ref_jobs, ref_done = submit_references(args, refs or {}, versions, k, snapshots, out)
    print(f"{len(jobs) + len(ref_jobs)} slices submitted"
          + (f", {len(done) + len(ref_done)} finished before" if args.resume else ""),
          flush=True)
    local_cluster.wait([job for _, _, job in jobs.values()]
                       + [job for *_, job in ref_jobs.values()])

    # by slice number: finished slices (--resume) and new ones interleave,
    # and slice j of every version must stay slice j (common seeds)
    results, failed = {}, []
    ref_slices = {}

    def slice_of(name):
        return int(name.rsplit("_r", 1)[1])
    for name, (ref, sha, cfg, job) in ref_jobs.items():
        code = local_cluster.status(job).get("exit_code")
        try:
            if code != 0:
                raise RuntimeError(f"exit code {code}")
            local_cluster.fetch(sha, f"{EVAL_OUT}/{name}", out / "slices" / name)
            per_round = out / "slices" / name / "per_round.parquet"
            metric = next(iter(versions.values()))[1].get("sweep_metric", "pool_vs_anchor")
            score = reference_score(per_round, metric, ref)
            ref_slices.setdefault(ref, {})[slice_of(name)] = score
            # kept for --resume; the per-round data is large
            (out / "slices" / name / "score.json").write_text(json.dumps(list(score)))
            per_round.unlink()
        except (local_cluster.ClusterError, OSError, KeyError, ValueError,
                RuntimeError) as e:
            failed.append(f"{name} (job {job}): {e!r}")
    for name, (ref, cfg) in ref_done.items():
        score = json.loads((out / "slices" / name / "score.json").read_text())
        ref_slices.setdefault(ref, {})[slice_of(name)] = tuple(score)
    for name, stem in done.items():
        sweep = json.loads((out / "slices" / name / "sweep.json").read_text())
        gp = {p["name"]: p for p in sweep["points"]}[versions[stem][2]]
        results.setdefault(stem, {})[slice_of(name)] = (gp["pool"], gp["pool_se"])
    for name, (stem, sha, job) in jobs.items():
        code = local_cluster.status(job).get("exit_code")
        if code != 0:
            failed.append(f"{name} (job {job}): exit code {code}")
            continue
        try:
            local_cluster.fetch(sha, f"{EVAL_OUT}/{name}", out / "slices" / name)
            sweep = json.loads((out / "slices" / name / "sweep.json").read_text())
            gp = {p["name"]: p for p in sweep["points"]}[versions[stem][2]]
            results.setdefault(stem, {})[slice_of(name)] = (gp["pool"], gp["pool_se"])
        except (local_cluster.ClusterError, OSError, KeyError, ValueError) as e:
            failed.append(f"{name} (job {job}): {e!r}")
    if failed:
        sys.exit("FAILED slices:\n" + "\n".join(failed))
    results = {stem: [v[j] for j in sorted(v)] for stem, v in results.items()}
    ref_slices = {ref: [v[j] for j in sorted(v)] for ref, v in ref_slices.items()}
    ref_rows = {}
    for ref, values in ref_slices.items():
        score, se = combine(values)
        cfg = ([c for r, _, c, _ in ref_jobs.values() if r == ref]
               + [c for r, c in ref_done.values() if r == ref])[0]
        ref_rows[ref] = {"score": score, "se": se, "slices": len(values),
                         "episodes": len(values) * cfg["n_episodes"],
                         "common_seeds": cfg.get("episode_batch_size", 1)
                         == next(iter(versions.values()))[1].get("episode_batch_size", 1)}
    return results, ref_rows


def load_slices(args, versions, k):
    """{stem: [(pool, se)] by slice} from --slices-from, which must hold k
    slices of every version with a final, played at --seed (its summary.json)."""
    path = Path(args.slices_from)
    earlier = json.loads((path.parent / "summary.json").read_text())
    if (earlier.get("seed"), earlier.get("slices"), earlier.get("code")) != (
            args.seed, k, args.code):
        sys.exit(f"{path}: seed {earlier.get('seed')}, {earlier.get('slices')} slices, "
                 f"code {earlier.get('code')}; this run: {args.seed}, {k}, {args.code}")
    results = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            results.setdefault(row["stem"], {})[int(row["slice"])] = (
                float(row["pool"]), float(row["pool_se"]))
    bad = [stem for stem in versions if sorted(results.get(stem, {})) != list(range(k))]
    if bad:
        sys.exit(f"{path}: not {k} slices of {', '.join(bad)}")
    print(f"the versions' slices from {path}, nothing replayed", flush=True)
    return {stem: [results[stem][j] for j in range(k)] for stem in versions}


def submit_references(args, refs, versions, k, snapshots, out=None):
    """Each reference's K slices, on the first version's final run setting;
    ({slice name: (reference, sha, config, job)}, {slice name: (reference,
    config)} of those an earlier run finished (--resume))."""
    if not refs:
        return {}, {}
    template = next(iter(versions.values()))[1]
    code = (getattr(args, "code_dir", None), getattr(args, "code_id", None))
    sha = local_cluster.snapshot_id(code[1])
    existed = (local_cluster.tree(sha).parent / "complete").exists()
    sha = local_cluster.snapshot(*code)
    if not existed:
        snapshots["references"] = sha
    tree = local_cluster.tree(sha)
    size = template.get("episode_batch_size", 1)
    # the out dir's name in the slices' names: re-evaluations that share a
    # snapshot (the same code) must not share a reference's slice dirs
    run = re.sub(r"[^A-Za-z0-9.-]", "-", Path(args.out).resolve().name)
    ref_jobs, ref_done = {}, {}
    for ref, spec in refs.items():
        seed = args.seed
        for j in range(k):
            name = f"ref-{run}-{ref}_r{j:02d}"
            cfg = reference_config(template, ref, spec, seed, f"{EVAL_OUT}/{name}")
            # the versions' seeds when batched alike; else disjoint ones of its own
            seed += max(batches(cfg), batches({**cfg, "episode_batch_size": size}))
            if (getattr(args, "resume", False) and out is not None
                    and (out / "slices" / name / "score.json").exists()):
                ref_done[name] = (ref, cfg)
                continue
            path = tree / EVAL_CONFIGS / f"{name}.yml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            ref_jobs[name] = (ref, sha, cfg, local_cluster.submit(
                f"{EVAL_CONFIGS}/{name}.yml", sha, run_group="reevaluate"))
    return ref_jobs, ref_done


if __name__ == "__main__":
    main()

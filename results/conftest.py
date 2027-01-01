"""Fake run folders and labelling outputs with known answers, shared by every test."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

ZERO = {"exp2": 60.0, "exp1": 588.0}
JITTER = (
    -1.1,
    0.2,
    0.9,
)  # per-slice offsets; they sum to zero, so a score is the slice mean
TAG = {"dsv41": "dsv41", "glm53": "glm53", "mistral5": "mistral5"}
# the labelling's kind of change and operation, by the version's generation
KINDS = {
    2: ("first punishment", "add"),
    3: ("rated", "add"),
    4: ("rated", "modify"),
    5: ("values only", "modify"),
}


def _write(folder: Path, name: str, rows: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / name, sep="\t", index=False, na_rep="NA")


def _campaign(run_dir: Path, campaign: str, versions: list, lineages: list) -> None:
    """versions: (lineage, generation, stem, status, score);
    lineages: (lineage, generation,
    version, best, best score)."""
    folder = run_dir / "reevaluate" / campaign
    scored = [v for v in versions if v[4] is not None]
    _write(
        folder,
        "versions.tsv",
        [
            {
                "generation": g,
                "lineage": lin,
                "version": g,
                "stem": stem,
                "status": "scored" if score is not None else "no final",
                "recorded": score,
                "recorded_se": 1.0,
                "reevaluated": score,
                "reevaluated_se": 0.2,
                "episodes": 6000,
                "commit": "x",
            }
            for lin, g, stem, _, score in versions
        ],
    )
    _write(
        folder,
        "lineages.tsv",
        [
            {
                "lineage": lin,
                "generation": g,
                "version_this_generation": version,
                "best_so_far": best,
                "recorded": score,
                "reevaluated": score,
                "reevaluated_se": 0.2,
            }
            for lin, g, version, best, score in lineages
        ],
    )
    _write(
        folder,
        "slices.tsv",
        [
            {
                "stem": stem,
                "slice": s,
                "pool": score + JITTER[s] * (1 + 0.1 * i),
                "pool_se": 1.0,
            }
            for i, (_, _, stem, _, score) in enumerate(scored)
            for s in range(3)
        ],
    )
    experiment = campaign[-4:]
    _write(
        folder,
        "references.tsv",
        [
            {
                "reference": "zero",
                "score": ZERO[experiment],
                "se": 0.2,
                "slices": 3,
                "episodes": 6000,
                "common_seeds": True,
            }
        ],
    )
    finals = {}
    for lin, g, version, best, score in lineages:
        finals[lin] = (score, best)
    selected = max(finals.values())[1]
    summary = {"seed": 100000, "slices": 3, "selected": {"stem": selected}}
    (folder / "summary.json").write_text(json.dumps(summary))
    status = [{"stem": stem, "status": st} for _, _, stem, st, _ in versions]
    rows = run_dir / "campaign" / f"{campaign}.rows.json"
    rows.parent.mkdir(parents=True, exist_ok=True)
    rows.write_text(json.dumps(status))


def one_change(
    runs: Path,
    run: str,
    experiment: str,
    chains: int,
    changes: int,
    score,
    stopped: dict = None,
) -> None:
    """Chains whose version at generation g scores score(c, g);
    stopped: {chain: [status of
    generations 2..]} for a chain the campaign did not finish."""
    zero = ZERO[experiment]
    prefix = f"pfoc-{experiment}-{run.split('-')[0]}-{run}"
    versions, lineages = [], []
    for c in range(1, chains + 1):
        lineage = f"{prefix}-{c}"
        best, best_score = lineage, zero
        versions.append((lineage, 1, lineage, "scored", zero))
        lineages.append((lineage, 1, lineage, lineage, zero))
        statuses = (stopped or {}).get(c, ["scored"] * changes)
        for g in range(2, changes + 2):
            stem, status = f"{lineage}-v{g}", statuses[g - 2]
            value = score(c, g) if status == "scored" else None
            versions.append((lineage, g, stem, status, value))
            if value is not None and value > best_score:
                best, best_score = stem, value
            lineages.append((lineage, g, stem, best, best_score))
    _campaign(runs / run, f"dais-one-change-{experiment}", versions, lineages)


def zero_shot(runs: Path, run: str, experiment: str, scores: list) -> None:
    prefix = f"pfzs-{experiment}-{run}"
    versions = [
        (f"{prefix}-{i}", 1, f"{prefix}-{i}", "scored", s)
        for i, s in enumerate(scores, 1)
    ]
    lineages = [(stem, 1, stem, stem, s) for stem, _, _, _, s in versions]
    _campaign(runs / run, f"dais-zero-shot-{experiment}", versions, lineages)


def fake_runs(root: Path) -> None:
    """The extended run (3 chains of 3 changes; in exp1 4 changes, chain 2 stopped),
    the
    three-model round (2 chains of 2 changes), zero-shot runs and the RL manager."""
    runs = root / "runs"

    def extended(c, g):  # chain 1's second change is worse and not kept
        return ZERO["exp2"] + (-1 if (c, g) == (1, 3) else c * (g - 1))

    one_change(runs, "glm53-ext-oc20x20-exp2-x", "exp2", 3, 3, extended)
    stopped = {2: ["scored", "failed", "running", "pending"]}
    one_change(
        runs,
        "glm53-ext-oc20x20-exp1-x",
        "exp1",
        3,
        4,
        lambda c, g: ZERO["exp1"] + 10 * c * (g - 1),
        stopped,
    )
    for experiment in ZERO:
        zero_shot(
            runs,
            "glm53-ext-zs20-x",
            experiment,
            [ZERO[experiment] + d for d in (0.5, 1, 1.5, 2)],
        )
        for m, tag in enumerate(TAG):
            one_change(
                runs,
                f"{tag}-oc10x10-x",
                experiment,
                2,
                2,
                lambda c, g, m=m: ZERO[experiment] + m + c * (g - 1),
            )
            zero_shot(
                runs,
                f"{tag}-zs20-x",
                experiment,
                [ZERO[experiment] + m, ZERO[experiment] + m + 1],
            )
    rl = runs / "rl-reference-exp1-x" / "reevaluate" / "rl-deployed-exp1"
    _write(
        rl,
        "references.tsv",
        [
            {
                "reference": "rl_deployed",
                "score": 640.0,
                "se": 0.3,
                "slices": 3,
                "episodes": 6000,
                "common_seeds": False,
            }
        ],
    )


def fake_proprietary(folder: Path) -> None:
    """The proprietary rules: exp2 2 above the extended run's selected one, exp1 630."""
    for campaign, stem, score, slices in (
        ("pf-20261104", "pf-a-v2", 71.0, 3),
        ("pf-20261105", "pf-b-v2", 630.0, 3),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        first = stem.replace("-v2", "-1")
        info = {
            "seed": 100000,
            "slices": 15 if campaign.endswith("4") else 45,
            "final_best": stem,
            "first_generation_best": first,
        }
        (folder / f"{campaign}.summary.json").write_text(json.dumps(info))
        # two first rules (the better recorded one re-evaluates lower), one later
        versions = [
            (1, first, first, score - 4, score - 6),
            (
                1,
                stem.replace("-v2", "-2"),
                stem.replace("-v2", "-2"),
                score - 5,
                score - 3,
            ),
            (2, first, stem, score - 1, score),
        ]
        _write(
            folder,
            f"{campaign}.versions.tsv",
            [
                {
                    "generation": g,
                    "lineage": lineage,
                    "stem": s,
                    "status": "scored",
                    "recorded": recorded,
                    "reevaluated": reevaluated,
                    "reevaluated_se": 0.2,
                }
                for g, lineage, s, recorded, reevaluated in versions
            ],
        )
        _write(
            folder,
            f"{campaign}.slices.tsv",
            [
                {
                    "stem": stem,
                    "slice": s,
                    "pool": score + JITTER[s] * 0.5,
                    "pool_se": 1.0,
                }
                for s in range(slices)
            ],
        )


def fake_labels(folder: Path) -> None:
    """Majority labels of the extended run: every rule has a fixed standard;
    from generation 3
    on also round dependence. Chain 1's exp2 notes cite one found work, one version an
    unresolved one; the rest cite nothing."""
    from shared.vocabulary import FEATURES, ITEMS

    folder.mkdir(parents=True, exist_ok=True)
    labels, cited = [], []
    for experiment, changes in (("exp2", 3), ("exp1", 4)):
        run = f"glm53-ext-oc20x20-{experiment}-x"
        for c in range(1, 4):
            for g in range(2, changes + 2):
                stem = f"pfoc-{experiment}-glm53-{run}-{c}-v{g}"
                features = ["fixed standard"] + (["round dependence"] if g >= 3 else [])
                kind, operation = KINDS[g]
                labels.append(
                    {
                        "id": f"dais-one-change-{experiment}/{stem}",
                        "run": run,
                        "mode": "one-change",
                        "setting": experiment,
                        "version": g,
                        "base_version": g - 1,
                        "change_kind": kind,
                        "operation": operation,
                        "rule [majority]": ";".join(features),
                        "change [majority]": (
                            "round dependence" if g == 3 else "none of these"
                        ),
                        "consistent": "True" if kind == "rated" else "n/a",
                    }
                )
                source = "note" if (experiment, c) == ("exp2", 1) else "none"
                work = "doi:10.1/fehr" if source == "note" else ""
                cited.append(
                    {
                        "id": f"dais-one-change-{experiment}/{stem}",
                        "source": source,
                        "citation": "Fehr and Gaechter 2000" if work else "",
                        "work": work,
                        "found": bool(work),
                        "match_score": 0.9 if work else "",
                    }
                )
        for i in range(1, 5):
            stem = f"pfzs-{experiment}-glm53-ext-zs20-x-{i}"
            labels.append(
                {
                    "id": f"dais-zero-shot-{experiment}/{stem}",
                    "run": "glm53-ext-zs20-x",
                    "mode": "zero-shot",
                    "setting": experiment,
                    "version": 1,
                    "base_version": "",
                    "change_kind": "first rule",
                    "operation": "",
                    "rule [majority]": "fixed standard",
                    "change [majority]": "",
                    "consistent": "n/a",
                }
            )
            cited.append(
                {
                    "id": f"dais-zero-shot-{experiment}/{stem}",
                    "source": "absent",
                    "citation": "",
                    "work": "",
                    "found": "",
                    "match_score": "",
                }
            )
    cited.append(
        {
            "id": "dais-one-change-exp2/pfoc-exp2-glm53-glm53-ext-oc20x20-exp2-x-2-v2",
            "source": "note",
            "citation": "Someone 1999, a lost paper",
            "work": "unresolved:someone",
            "found": False,
            "match_score": 0.3,
        }
    )
    cited = [
        c
        for c in cited
        if not (c["id"].endswith("exp2-x-2-v2") and c["source"] == "none")
    ]
    _write(folder, "labels.tsv", labels)
    _write(folder, "references.tsv", cited)
    works = [
        {
            "work": "doi:10.1/fehr",
            "variants": ["Fehr and Gaechter 2000"],
            "cited_by": [],
            "record": {
                "found": True,
                "authors": ["Ernst Fehr", "Simon Gaechter"],
                "year": 2000,
                "title": "Cooperation and punishment",
                "doi": "10.1/fehr",
            },
        },
        {
            "work": "unresolved:someone",
            "variants": ["Someone 1999, a lost paper"],
            "cited_by": [],
            "record": {"found": False, "best_score": 0.3},
        },
    ]
    (folder / "works.json").write_text(json.dumps(works))
    checks = [
        {
            "citation_key": "someone 1999 a lost paper",
            "class": "untraceable",
            "citation": "Someone 1999, a lost paper",
            "note": "",
        }
    ]
    _write(folder, "citation_checks.tsv", checks)
    pairs = [["a", "b"], ["a", "c"], ["b", "c"]]
    per_feature = {
        f: {
            "fleiss": {"n": 30, "kappa": 0.5 + 0.05 * i},
            "pairs": [
                {
                    "raters": p,
                    "n": 30,
                    "agreement": 0.9,
                    "cohen_kappa": 0.6,
                    "confusion": {},
                }
                for p in pairs
            ],
        }
        for i, f in enumerate(FEATURES)
    }
    overall = {
        "pooled_fleiss": {"n": 240, "kappa": 0.7},
        "pooled_pairs": [
            {"raters": p, "n": 240, "agreement": 0.92, "cohen_kappa": 0.7}
            for p in pairs
        ],
        "mean_feature_fleiss": 0.675,
        "exact_pairs": [{"raters": p, "n": 30, "exact": 0.5} for p in pairs],
        "exact_all": {"n": 30, "rate": 0.4},
    }
    agreement = {item: per_feature for item in ITEMS}
    agreement["overall"] = {item: overall for item in ITEMS}
    agreement["consistency"] = {
        "n": 20,
        "consistent": 15,
        "rate": 0.75,
        "no_difference": 2,
    }
    (folder / "agreement.json").write_text(json.dumps(agreement))


@pytest.fixture(scope="session")
def fake_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Data root with fake runs and labels under search/, and fake proprietary files."""
    root = tmp_path_factory.mktemp("data")
    fake_runs(root / "search")
    fake_labels(root / "search" / "labels")
    fake_proprietary(root / "proprietary")
    return root


@pytest.fixture(scope="session")
def frames(fake_root: Path) -> dict:
    """Every derived frame, built from the fake sources and checked by its schema."""
    import importlib

    sources = {
        "reevaluation": fake_root / "search" / "runs",
        "proprietary_reference": fake_root / "proprietary",
        "labels": fake_root / "search" / "labels",
    }
    built = {}
    for step in (
        "versions",
        "chains",
        "references",
        "slices",
        "labels",
        "agreement",
        "citations",
        "changes",
        "proprietary",
    ):
        module = importlib.import_module(f"strands.search.preprocess.{step}.preprocess")
        built[step] = module.SCHEMA.validate(module.build(sources, {}))
    return built


@pytest.fixture
def fake_data(fake_root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The fake data as the pipeline's data folder; node outputs to a temporary one."""
    monkeypatch.setenv("PF_RESULTS_DATA", str(fake_root))
    monkeypatch.setenv("PF_RESULTS_OUTPUT", str(tmp_path / "output"))
    return fake_root

"""agreement.json of the labelling -> one row per measure, item kind and feature."""

import json

import pandas as pd
import pandera.pandas as pa

from shared.vocabulary import ITEMS

MEASURES = ("fleiss", "pair", "pooled_fleiss", "pooled_pair", "mean_feature_fleiss")
MEASURES += ("exact_pair", "exact_all", "consistency")
SCHEMA = pa.DataFrameSchema(
    {
        "measure": pa.Column(str, pa.Check.isin(MEASURES)),
        "item": pa.Column(str, pa.Check.isin(ITEMS)),
        "feature": pa.Column(str),
        "raters": pa.Column(str),
        "n": pa.Column(float, nullable=True),
        "agreement": pa.Column(float, nullable=True),
        "kappa": pa.Column(float, nullable=True),
    },
    unique=["measure", "item", "feature", "raters"],
    strict=True,
)


def _pair(raters: list) -> str:
    return " / ".join(raters)


def build(sources: dict, params: dict) -> pd.DataFrame:
    results = json.loads((sources["labels"] / "agreement.json").read_text())
    rows = []

    def add(
        measure, item, feature="all", raters="all", n=None, agreement=None, kappa=None
    ):
        rows.append(locals())

    for item in ITEMS:
        for feature, result in results[item].items():
            fleiss = result["fleiss"]
            add("fleiss", item, feature, n=fleiss["n"], kappa=fleiss["kappa"])
            for p in result["pairs"]:
                add("pair", item, feature, _pair(p["raters"]), p["n"], p["agreement"])
                rows[-1]["kappa"] = p["cohen_kappa"]
        overall = results.get("overall", {}).get(item)
        if overall:
            pooled = overall["pooled_fleiss"]
            add("pooled_fleiss", item, n=pooled["n"], kappa=pooled["kappa"])
            add("mean_feature_fleiss", item, kappa=overall["mean_feature_fleiss"])
            for p in overall["pooled_pairs"]:
                add("pooled_pair", item, raters=_pair(p["raters"]), n=p["n"])
                rows[-1].update(agreement=p["agreement"], kappa=p["cohen_kappa"])
            for p in overall["exact_pairs"]:
                add("exact_pair", item, raters=_pair(p["raters"]), n=p["n"])
                rows[-1]["agreement"] = p["exact"]
            exact = overall["exact_all"]
            add("exact_all", item, n=exact["n"], agreement=exact["rate"])
    consistency = results["consistency"]
    add("consistency", "change", n=consistency["n"], agreement=consistency["rate"])
    frame = pd.DataFrame(rows, columns=list(SCHEMA.columns))
    return frame.astype({c: float for c in ("n", "agreement", "kappa")})

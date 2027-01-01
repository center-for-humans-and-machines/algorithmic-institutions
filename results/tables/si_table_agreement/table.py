"""Supplementary table: rater agreement per feature, rules and changes."""

import pandas as pd

from shared.vocabulary import FEATURES, ITEMS, LABEL


def _cell(value: object, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def layout(units: dict, params: dict) -> pd.DataFrame:
    stats = units["rater_agreement"].stats
    rows = []
    for feature in FEATURES:
        row = {"Feature": LABEL[feature]}
        for item in ITEMS:
            found = stats[item]["features"].get(feature, {})
            row[f"{item.capitalize()}s: Fleiss' kappa"] = _cell(
                found.get("fleiss_kappa")
            )
            row[f"{item.capitalize()}s: agreement"] = _cell(
                found.get("pair_agreement_mean")
            )
        rows.append(row)
    pooled = {"Feature": "All features, pooled"}
    for item in ITEMS:
        pooled[f"{item.capitalize()}s: Fleiss' kappa"] = _cell(
            stats[item]["pooled_fleiss_kappa"]
        )
        pooled[f"{item.capitalize()}s: agreement"] = _cell(stats[item]["exact_all"])
    rows.append(pooled)
    return pd.DataFrame(rows)

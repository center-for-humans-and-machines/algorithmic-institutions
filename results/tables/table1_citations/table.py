"""Table 1: the most cited works, per experiment."""

import pandas as pd

from shared.vocabulary import EXPERIMENTS, LABEL


def layout(units: dict, params: dict) -> pd.DataFrame:
    stats = units["works_cited"].stats
    rows = []
    for experiment in EXPERIMENTS:
        group = stats[experiment][params["mode"]]
        for rank, work in enumerate(group["top"][: params["rows"]], 1):
            rows.append(
                {
                    "Setting": LABEL[experiment],
                    "Rank": rank,
                    "Work": work["label"],
                    "Title": work["title"],
                    "Versions citing": f"{work['versions']} "
                    f"({100 * work['share']:.0f}%)",
                    "Chains": work["chains"],
                }
            )
    return pd.DataFrame(rows)

"""Box: the selected rules' parameters, per setting."""

import pandas as pd

from shared.vocabulary import EXPERIMENTS, LABEL


def _value(p: dict) -> str:
    return str(p["value"]) if p["type"] == "int" else f"{p['value']:.3g}"


def layout(units: dict, params: dict) -> pd.DataFrame:
    stats = units["selected_rules"].stats
    rows = []
    for experiment in EXPERIMENTS:
        for name, p in stats[experiment]["parameters"].items():
            low, high = (f"{x:g}" for x in p["range"])
            rows.append(
                {
                    "Setting": LABEL[experiment],
                    "Parameter": name,
                    "Value": _value(p),
                    "Searched": f"{low} to {high}" + (" (log)" if p["log"] else ""),
                    "Definition (the agent's)": p["definition"],
                }
            )
    return pd.DataFrame(rows)

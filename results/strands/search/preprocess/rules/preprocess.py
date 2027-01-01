"""The selected rules' YAMLs and params JSONs -> one row per rule and parameter."""

import json

import pandas as pd
import pandera.pandas as pa
import yaml

from shared.vocabulary import EXPERIMENTS

SCHEMA = pa.DataFrameSchema(
    {
        "experiment": pa.Column(str, pa.Check.isin(EXPERIMENTS)),
        "stem": pa.Column(str),
        "param": pa.Column(str),
        "type": pa.Column(str, pa.Check.isin(["int", "float"])),
        "value": pa.Column(float),
        "definition": pa.Column(str),
        "low": pa.Column(float),
        "high": pa.Column(float),
        "log": pa.Column(bool),
        "code": pa.Column(str),
    },
    unique=["experiment", "param"],
    strict=True,
)


def build(sources: dict, params: dict) -> pd.DataFrame:
    folder = sources["winning_rules"]
    rows = []
    for experiment, stem in params["rules"].items():
        rule = yaml.safe_load((folder / f"{stem}.yml").read_text())
        values = json.loads((folder / "params" / f"{stem}_best.json").read_text())
        for name, spec in rule["params"].items():
            sweep = rule["sweep_config"][name]
            rows.append(
                {
                    "experiment": experiment,
                    "stem": stem,
                    "param": name,
                    "type": spec["type"],
                    "value": float(values[name]),
                    "definition": spec["definition"],
                    "low": float(sweep[0]),
                    "high": float(sweep[1]),
                    "log": len(sweep) > 2 and sweep[2] == "log",
                    "code": rule["code"],
                }
            )
    return pd.DataFrame(rows, columns=list(SCHEMA.columns))

"""references.tsv and works.json of the labelling -> a row per version and work."""

import json

import pandas as pd
import pandera.pandas as pa

SCHEMA = pa.DataFrameSchema(
    {
        "stem": pa.Column(str),
        "source": pa.Column(str, pa.Check.isin(["note", "none", "absent"])),
        "work": pa.Column(str, nullable=True),
        "found": pa.Column(bool),
        "last_names": pa.Column(str, nullable=True),
        "authors": pa.Column(float, nullable=True),
        "year": pa.Column(float, nullable=True),
        "title": pa.Column(str, nullable=True),
        "doi": pa.Column(str, nullable=True),
    },
    strict=True,
)


def _record(work: dict) -> dict:
    """A work's resolved record; an unresolved one has its first citation as title."""
    record = work["record"]
    if not record.get("found"):
        return {"found": False, "title": work["variants"][0]}
    authors = record.get("authors") or []
    return {
        "found": True,
        "last_names": ";".join(a.split()[-1] for a in authors) if authors else None,
        "authors": len(authors),
        "year": record.get("year"),
        "title": record.get("title"),
        "doi": record.get("doi"),
    }


def build(sources: dict, params: dict) -> pd.DataFrame:
    folder = sources["labels"]
    cited = pd.read_csv(folder / "references.tsv", sep="\t", dtype=str)
    works = {
        w["work"]: _record(w) for w in json.loads((folder / "works.json").read_text())
    }
    records = pd.DataFrame.from_dict(works, orient="index").rename_axis("work")
    frame = cited.assign(stem=cited["id"].str.split("/").str[-1]).drop(columns="found")
    frame = frame.merge(records.reset_index(), on="work", how="left")
    frame = frame.reindex(columns=list(SCHEMA.columns))
    frame["found"] = frame["found"].fillna(False).astype(bool)
    return frame.astype({"authors": float, "year": float})

"""references.tsv and works.json of the labelling -> a row per version and work.

citation_checks.tsv is the hand check of the citations (2027-01-01), keyed by the
normalised citation: every citation no database matched and every matched one whose
cited title differs from the record's. Classes: real (the work exists as cited),
altered_title (authors and year of a real paper, the title changed or partly made
up), untraceable (no such publication found), fragment (not a citation: part of a
broken line). A matched citation not in the file is real.
"""

import json
import re
import unicodedata

import pandas as pd
import pandera.pandas as pa

CLASSES = ["real", "altered_title", "untraceable", "fragment"]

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
        "checked": pa.Column(str, pa.Check.isin(CLASSES), nullable=True),
    },
    strict=True,
)


def _key(citation: str) -> str:
    """references.py's normalise: lower-case ASCII words, single spaces."""
    text = unicodedata.normalize("NFKD", citation).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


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
    frame["found"] = frame["found"].fillna(False).astype(bool)
    checks = pd.read_csv(folder / "citation_checks.tsv", sep="\t", dtype=str)
    checked = (
        frame["citation"]
        .fillna("")
        .map(_key)
        .map(checks.set_index("citation_key")["class"])
    )
    frame["checked"] = checked.where(checked.notna() | ~frame.found, "real")
    frame.loc[frame.work.isna(), "checked"] = None
    if (frame.work.notna() & frame.checked.isna()).any():
        raise ValueError("an unmatched citation has no class in citation_checks.tsv")
    frame = frame.reindex(columns=list(SCHEMA.columns))
    return frame.astype({"authors": float, "year": float})

"""Build the policy-finder review page (index.html) from git refs and annotations.

Every diff and code excerpt on the page is generated here from the refs named
in the annotations file; nothing is retyped. The annotations (headings, plain
text, tags, the order of items) live in annotations.yml beside this script:
correct them there and rebuild. The code-book check's sample of coded changes
is drawn here too, with a fixed seed, from the clustering branch's tables and
a local copy of the agents' notes and rules.

Usage (the repository's venv has PyYAML):
    python build_review_page.py [--repo PATH] [--annotations annotations.yml]
        [--template template.html] [--idea PATH] [--out index.html]

Fails when a diff selection or an excerpt marker no longer matches the code,
so an annotation cannot silently drift from the code it describes.
"""

import argparse
import csv
import difflib
import hashlib
import importlib.util
import io
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = "/Users/levinb/repros/algorithmic-institutions"
DEFAULT_IDEA = HERE.parent / "idea"
FOLD_AT = 12  # unchanged runs longer than this are folded
FOLD_KEEP = 3  # lines kept at each end of a folded run


class BuildError(Exception):
    pass


def git(repo, *args):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise BuildError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def short(repo, ref):
    return git(repo, "rev-parse", "--short=8", ref).strip()


# -- diffs -------------------------------------------------------------------

HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@ ?(.*)$")


def parse_diff(text):
    """Unified diff text -> [{"header", "lines": [[kind, old_no, new_no, text]]}]."""
    hunks, cur, o, n = [], None, 0, 0
    for line in text.splitlines():
        m = HUNK.match(line)
        if m:
            cur = {"header": m.group(3).strip(), "lines": []}
            hunks.append(cur)
            o, n = int(m.group(1)), int(m.group(2))
            continue
        if cur is None or line.startswith("\\ No newline"):
            continue
        tag, body = line[:1], line[1:]
        if tag == "+":
            cur["lines"].append(["+", None, n, body])
            n += 1
        elif tag == "-":
            cur["lines"].append(["-", o, None, body])
            o += 1
        else:
            cur["lines"].append([" ", o, n, body])
            o += 1
            n += 1
    return hunks


def fold(lines):
    """Fold long runs of unchanged lines into one ["~", count, None, hidden]."""
    out, run = [], []

    def flush():
        if len(run) > FOLD_AT:
            out.extend(run[:FOLD_KEEP])
            hidden = run[FOLD_KEEP:-FOLD_KEEP]
            out.append(["~", len(hidden), None, hidden])
            out.extend(run[-FOLD_KEEP:])
        else:
            out.extend(run)
        run.clear()

    for line in lines:
        if line[0] == " ":
            run.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return out


def diff_block(repo, spec):
    old, new = spec["old"], spec["new"]
    path = spec["path"]
    old_path = spec.get("old_path", path)
    ctx = spec.get("context", 3)
    text = git(repo, "diff", f"-U{ctx}", "--no-color", f"{old}:{old_path}", f"{new}:{path}")
    hunks = parse_diff(text)
    if not hunks:
        raise BuildError(f"no difference between {old}:{old_path} and {new}:{path}")
    grep = spec.get("grep")
    if grep:
        # matched against the lines with their +, - or space prefix
        def body(h):
            return "\n".join(line[0] + line[3] for line in h["lines"])
        keep = [h for h in hunks if any(g in body(h) for g in grep)]
        missing = [g for g in grep if not any(g in body(h) for h in keep)]
        if missing:
            raise BuildError(f"diff {old_path} -> {path}: no hunk contains {missing}")
        hunks = keep
    window = spec.get("window")
    if window:
        # only the stretch of a hunk from the line containing `start` to the
        # one containing `end` (both matched with their +, - or space prefix)
        cut = []
        for h in hunks:
            text = [line[0] + line[3] for line in h["lines"]]
            a = next((i for i, t in enumerate(text) if window["start"] in t), None)
            if a is None:
                continue
            b = next((i for i in range(a, len(text)) if window["end"] in text[i]), None)
            if b is None:
                raise BuildError(f"diff {path}: window end not found: {window['end']!r}")
            cut.append({"header": h["header"], "lines": h["lines"][a:b + 1]})
        if not cut:
            raise BuildError(f"diff {path}: window start not found: {window['start']!r}")
        hunks = cut
    for h in hunks:
        h["lines"] = fold(h["lines"])
    label = (f"{path}" if old_path == path else f"{old_path} → {path}")
    return {"kind": "diff", "label": label, "old": f"{old}", "new": f"{new}",
            "old_short": short(repo, old), "new_short": short(repo, new),
            "hunks": hunks, "note": spec.get("note")}


def find_line(lines, marker, start=0, path=""):
    for i in range(start, len(lines)):
        if marker in lines[i]:
            return i
    raise BuildError(f"{path}: marker not found after line {start + 1}: {marker!r}")


def excerpt_block(repo, spec):
    ref, path = spec["ref"], spec["path"]
    lines = git(repo, "show", f"{ref}:{path}").splitlines()
    ranges = spec.get("ranges") or [{"start": spec["start"], "end": spec.get("end"),
                                     "count": spec.get("count", 1)}]
    parts = []
    for r in ranges:
        a = find_line(lines, r["start"], 0, path)
        b = find_line(lines, r["end"], a, path) if r.get("end") else a + r.get("count", 1) - 1
        parts.append({"from": a + 1,
                      "lines": [[("+" if spec.get("new_file") else " "), None, a + 1 + k, t]
                                for k, t in enumerate(lines[a:b + 1])]})
    return {"kind": "excerpt", "label": path, "ref": ref, "ref_short": short(repo, ref),
            "new_file": bool(spec.get("new_file")), "parts": parts, "note": spec.get("note")}


def empty_diff_block(repo, spec):
    """A claim that paths did not change: the stat must be empty."""
    old, new, paths = spec["old"], spec["new"], spec["paths"]
    stat = git(repo, "diff", "--stat", old, new, "--", *paths).strip()
    if stat:
        raise BuildError(f"expected no change in {paths}, got:\n{stat}")
    return {"kind": "nochange", "paths": paths, "old_short": short(repo, old),
            "new_short": short(repo, new), "note": spec.get("note")}


def same_blob_block(repo, spec):
    rows = []
    for p in spec["paths"]:
        a = git(repo, "rev-parse", f"{spec['old']}:{p}").strip()
        b = git(repo, "rev-parse", f"{spec['new']}:{p}").strip()
        if a != b:
            raise BuildError(f"{p} differs between {spec['old']} and {spec['new']}")
        rows.append([p, a[:12]])
    return {"kind": "sameblobs", "rows": rows, "old_short": short(repo, spec["old"]),
            "new_short": short(repo, spec["new"])}


def diff_of_diffs_block(repo, spec):
    """How the edit set a -> b differs from the edit set c -> d (changed lines only)."""
    def changed(old, new):
        t = git(repo, "diff", "-U0", "--no-color", old, new)
        return [x for x in t.splitlines()
                if x[:1] in "+-" and not x.startswith(("+++", "---"))]
    e1 = changed(f"{spec['ref']}:{spec['a']}", f"{spec['ref']}:{spec['b']}")
    e2 = changed(f"{spec['ref']}:{spec['c']}", f"{spec['ref']}:{spec['d']}")
    lines = []
    for op in difflib.SequenceMatcher(a=e1, b=e2, autojunk=False).get_opcodes():
        tag, i1, i2, j1, j2 = op
        if tag == "equal":
            seg = e1[i1:i2]
            lines += [[" ", None, None, x] for x in seg]
        else:
            lines += [["-", None, None, x] for x in e1[i1:i2]]
            lines += [["+", None, None, x] for x in e2[j1:j2]]
    return {"kind": "diffofdiffs", "label": spec.get("label", ""),
            "ref_short": short(repo, spec["ref"]), "a": spec["a"], "b": spec["b"],
            "c": spec["c"], "d": spec["d"], "lines": fold(lines),
            "equal": sum(1 for x in lines if x[0] == " "), "note": spec.get("note")}


# -- slimmed sweep files: before and after (export_instance.slim_json) --------

def load_module(repo, ref, path, name):
    src = git(repo, "show", f"{ref}:{path}")
    tmp = Path(tempfile.mkdtemp()) / f"{name}.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def slim_example_block(repo, spec, export_instance):
    text = git(repo, "show", f"{spec['ref']}:{spec['path']}")
    data = json.loads(text)
    slim = export_instance.slim_json(data, "points", spec.get("sort_by", "pool"))
    before = text.splitlines()
    after = slim.splitlines()
    n = spec.get("lines", 30)
    return {"kind": "beforeafter", "label": spec["path"], "ref_short": short(repo, spec["ref"]),
            "before": before[:n], "before_total": len(before), "before_chars": len(text),
            "after": after[:n], "after_total": len(after), "after_chars": len(slim),
            "note": spec.get("note")}


# -- the per-model table (export_instance.LOCAL_MODELS, model profiles) --------

def model_table_block(repo, spec, export_instance):
    profiles = {}
    for name, path in spec["profiles"].items():
        txt = git(repo, "show", f"{spec['ref']}:{path}")
        vals = dict(re.findall(r'^(REASONING_EFFORT_DEFAULT|REASONING_EFFORT_LEVELS)='
                               r'"?([^"\n]*)"?', txt, re.M))
        mml = re.search(r'MAX_MODEL_LEN="\$\{MAX_MODEL_LEN:-(\d+)\}"', txt)
        levels = dict(x.split("=", 1) for x in vals.get("REASONING_EFFORT_LEVELS", "").split())
        profiles[name] = {"default": vals.get("REASONING_EFFORT_DEFAULT", ""),
                          "high": levels.get("high", ""),
                          "levels": " ".join(levels), "context": mml.group(1) if mml else ""}
    rows = []
    for model, entry in export_instance.LOCAL_MODELS.items():
        o, lim = entry.get("options", {}), entry.get("limit", {})
        p = profiles.get(model, {})
        samp = f"{o.get('temperature')} / {o.get('top_p')}" + (
            f", top_k {o['top_k']}" if "top_k" in o else "")
        rows.append([model, samp, f"{lim.get('context'):,}", f"{lim.get('output'):,}",
                     p.get("high") or "no effort setting", p.get("default") or "-",
                     p.get("levels") or "-"])
    return {"kind": "table", "label": spec.get("label", ""),
            "head": ["Served model", "temperature / top_p", "context (LOCAL_MODELS)",
                     "output limit per step", "what “high” renders",
                     "profile default effort", "efforts offered"],
            "rows": rows, "ref_short": short(repo, spec["ref"]), "note": spec.get("note")}


# -- the code book (docs/reports/policy_finder_idea_clustering.md) -----------

def report_lines(repo, ref, path):
    return git(repo, "show", f"{ref}:{path}").splitlines()


def section_of(lines, heading):
    a = find_line(lines, heading)
    b = next((i for i in range(a + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[a + 1:b]


def codebook_block(repo, spec):
    lines = report_lines(repo, spec["ref"], spec["path"])
    out = []
    kind = spec["extract"]
    if kind == "category":
        code = spec["code"]
        rows = [x for x in section_of(lines, "## The category scheme")
                if x.startswith(f"| {code} |")]
        if len(rows) != 1:
            raise BuildError(f"category {code}: {len(rows)} table rows")
        cells = [c.strip() for c in rows[0].strip().strip("|").split("|")]
        out.append(["Category", f"{cells[0]}: {cells[1]}"])
        out.append(["Definition (report table)", cells[2]])
        out.append(["Examples (report table)", cells[3]])
        given = [x for x in section_of(lines, "## Scheme as given to the coders")
                 if x.startswith(f"- {code}:")]
        if len(given) != 1:
            raise BuildError(f"category {code}: {len(given)} scheme bullets")
        out.append(["Scheme as given to the coders", given[0][2:]])
    elif kind == "feature":
        code = spec["code"]
        sec = section_of(lines, "## Features contained in the rules")
        b = [x for x in sec if x.startswith(f"- {code} when")]
        if len(b) != 1:
            raise BuildError(f"feature {code}: {len(b)} bullets")
        out.append(["Feature", code])
        out.append(["Definition (report)", b[0][2:]])
    elif kind == "lines":
        for marker in spec["markers"]:
            i = find_line(lines, marker, 0, spec["path"])
            out.append([spec.get("label", "Report"), lines[i].lstrip("- ")])
    elif kind == "tiebreaks":
        sec = section_of(lines, "## Scheme as given to the coders")
        i = find_line(sec, "Tie-break notes:")
        notes = [x[2:] for x in sec[i + 1:] if x.startswith("- ")]
        prec = lines[find_line(lines, "Precedence when")]
        out.append(["Precedence (report)", prec])
        for k, t in enumerate(notes, 1):
            out.append([f"Tie-break note {k}", t])
    else:
        raise BuildError(f"unknown code-book extract {kind}")
    return {"kind": "codebook", "rows": out, "ref_short": short(repo, spec["ref"]),
            "path": spec["path"]}


# -- a supplied local document (markdown), one section of it ------------------

def localdoc_block(spec, base):
    path = Path(spec["path"])
    path = path if path.is_absolute() else base / path
    lines = path.read_text().splitlines()
    a = find_line(lines, spec["section"], 0, str(path))
    if lines[a].strip() != spec["section"]:
        raise BuildError(f"{path}: {spec['section']!r} is not a heading line")
    b = next((i for i in range(a + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    text = "\n".join(lines[a:b]).strip()
    if spec.get("preamble"):
        first = next(i for i, x in enumerate(lines) if x.startswith("## "))
        text = "\n".join(lines[:first]).strip() + "\n\n" + text
    return {"kind": "localdoc", "label": path.name, "markdown": text}


# -- the code-book check's sample ---------------------------------------------

MODEL_DIR = {"DeepSeek-V4.1": "dsv", "GLM-5.3": "glm"}
FEATURES = ("REF", "SIZE", "TIME", "HIST", "SELECT", "SWITCH", "REF_FIXED")


def tsv(repo, ref, path):
    return list(csv.DictReader(io.StringIO(git(repo, "show", f"{ref}:{path}")),
                               delimiter="\t"))


def band(model, gen):
    gen = int(gen)
    if model.startswith("DeepSeek"):
        return "early" if gen <= 6 else "middle" if gen <= 13 else "late"
    return "early" if gen <= 4 else "middle" if gen <= 8 else "late"


def change_section(text):
    lines = text.splitlines()
    at = [i for i, x in enumerate(lines) if x.strip() == "## Change"]
    if not at:
        return None
    return "\n".join(lines[at[-1] + 1:]).strip()


def rule_diff(base_text, new_text):
    lines = []
    for op in difflib.SequenceMatcher(a=base_text.splitlines(), b=new_text.splitlines(),
                                      autojunk=False).get_opcodes():
        tag, i1, i2, j1, j2 = op
        a, b = base_text.splitlines(), new_text.splitlines()
        if tag == "equal":
            lines += [[" ", i1 + k + 1, j1 + k + 1, a[i1 + k]] for k in range(i2 - i1)]
        else:
            lines += [["-", i1 + k + 1, None, a[i1 + k]] for k in range(i2 - i1)]
            lines += [["+", None, j1 + k + 1, b[j1 + k]] for k in range(j2 - j1)]
    return fold(lines)


def build_sample(repo, cfg, idea, change_note):
    ref, folder = cfg["ref"], cfg["folder"]
    coded = tsv(repo, ref, f"{folder}/coded_versions.tsv")
    feats = tsv(repo, ref, f"{folder}/rule_features.tsv")
    by_key = {(r["model"], r["setting"], r["chain"], r["generation"]): r for r in feats}
    by_stem = {r["stem"]: r for r in feats}
    rng = random.Random(cfg["seed"])
    pool = {}
    for r in coded:
        f = by_key.get((r["model"], r["setting"], r["chain"], r["generation"]))
        if f is None:
            continue
        if f["base"] != r["base"]:
            raise BuildError(f"base mismatch for {f['stem']}: {f['base']} vs {r['base']}")
        d = Path(idea) / MODEL_DIR[r["model"]] / r["setting"]
        note, rule = d / "notes" / f"{f['stem']}.md", d / "rules" / f"{f['stem']}.yml"
        base_rule = d / "rules" / f"{r['base']}.yml"
        if not (note.exists() and rule.exists() and base_rule.exists()):
            continue
        key = (r["model"], r["setting"], band(r["model"], r["generation"]))
        pool.setdefault(key, []).append((r, f, note, rule, base_rule))
    picked = []
    for stratum in cfg["strata"]:
        key = (stratum["model"], stratum["setting"], stratum["band"])
        rows = sorted(pool.get(key, []), key=lambda x: x[1]["stem"])
        forced = [x for x in rows if x[0]["primary"] in stratum.get("force", [])]
        rows = [x for x in rows if x[0]["primary"] not in cfg["exclude_primary"]]
        chosen = []
        for cat in stratum.get("force", []):
            cand = [x for x in forced if x[0]["primary"] == cat]
            if cand:
                chosen.append(rng.choice(cand))
        bycat = {}
        for x in rows:
            bycat.setdefault(x[0]["primary"], []).append(x)
        cats = sorted(bycat)
        rng.shuffle(cats)
        for c in cats:
            rng.shuffle(bycat[c])
        while len(chosen) < stratum["n"] and any(bycat.values()):
            for c in cats:
                if bycat[c] and len(chosen) < stratum["n"]:
                    chosen.append(bycat[c].pop())
        if len(chosen) < stratum["n"]:
            raise BuildError(f"stratum {key}: only {len(chosen)} of {stratum['n']}")
        picked += [(stratum, x) for x in chosen]
    rng.shuffle(picked)
    items = []
    for k, (stratum, (r, f, note, rule, base_rule)) in enumerate(picked, 1):
        text = note.read_text(errors="replace")
        change = change_section(text) or "(no ## Change section in the note)"
        fields = change_note.fields(change)
        base_f = by_stem.get(r["base"], {})
        items.append({
            "id": f"s{k:02d}", "key": f"c-{k:03d}", "stem": f["stem"], "base": r["base"], "model": r["model"],
            "setting": r["setting"], "chain": r["chain"], "generation": int(r["generation"]),
            "band": stratum["band"], "operation": r["operation"], "primary": r["primary"],
            "secondary": r["secondary"], "justification": r["justification"],
            "idea": r["idea_one_liner"], "paper": r["paper"],
            "reevaluated": r["reevaluated_score"], "new_best": r["new_best"],
            "recorded": f.get("recorded"), "features": {x: f[x] for x in FEATURES},
            "base_features": {x: base_f.get(x, "") for x in FEATURES},
            "change": change,
            "evidence": {k2: " / ".join(v) for k2, v in fields.items()
                         if k2 in ("justification", "paper", "claim", "analysis")},
            "rule_diff": rule_diff(base_rule.read_text(errors="replace"),
                                   rule.read_text(errors="replace")),
        })
    return items


def composition(items):
    out = {}
    for it in items:
        k = f"{it['model']} {it['setting']}"
        d = out.setdefault(k, {"total": 0, "bands": {}, "primary": {}})
        d["total"] += 1
        d["bands"][it["band"]] = d["bands"].get(it["band"], 0) + 1
        d["primary"][it["primary"]] = d["primary"].get(it["primary"], 0) + 1
    return out


# -- main ---------------------------------------------------------------------

def build(args):
    ann = yaml.safe_load(Path(args.annotations).read_text())
    repo = args.repo
    meta = ann["meta"]
    export_instance = None
    if "export_instance" in meta:
        e = meta["export_instance"]
        export_instance = load_module(repo, e["ref"], e["path"], "export_instance")
    cn = meta["change_note"]
    change_note = load_module(repo, cn["ref"], cn["path"], "change_note")
    sections, seen_keys = [], set()
    for sec in ann["sections"]:
        items = []
        for item in sec.get("items", []):
            blocks = []
            for b in item.get("blocks", []):
                k = b["kind"]
                if k == "diff":
                    blocks.append(diff_block(repo, b))
                elif k == "excerpt":
                    blocks.append(excerpt_block(repo, b))
                elif k == "nochange":
                    blocks.append(empty_diff_block(repo, b))
                elif k == "sameblobs":
                    blocks.append(same_blob_block(repo, b))
                elif k == "diffofdiffs":
                    blocks.append(diff_of_diffs_block(repo, b))
                elif k == "slim_example":
                    blocks.append(slim_example_block(repo, b, export_instance))
                elif k == "model_table":
                    blocks.append(model_table_block(repo, b, export_instance))
                elif k == "codebook":
                    blocks.append(codebook_block(repo, b))
                elif k == "localdoc":
                    blocks.append(localdoc_block(b, Path(args.annotations).parent))
                elif k == "slot":
                    blocks.append({"kind": "slot", "text": b.get("text", "")})
                else:
                    raise BuildError(f"{item['id']}: unknown block kind {k}")
            # a neutral, stable storage key (the site logs keys in plain text):
            # the section's letter and a hash of the item's id, not its content
            key = f"h-{sec['key']}-{hashlib.sha1(item['id'].encode()).hexdigest()[:6]}"
            if key in seen_keys:
                raise BuildError(f"duplicate key {key} ({item['id']})")
            seen_keys.add(key)
            items.append({**{k: v for k, v in item.items() if k != "blocks"},
                          "key": key, "blocks": blocks})
        sections.append({**{k: v for k, v in sec.items() if k != "items"}, "items": items})
    sample = build_sample(repo, ann["sample"], args.idea, change_note)
    data = {
        "meta": {k: v for k, v in meta.items() if k not in ("export_instance", "change_note")},
        "refs": {k: short(repo, v) for k, v in meta["refs"].items()},
        "sections": sections,
        "sample": {"items": sample, "seed": ann["sample"]["seed"],
                   "strata": ann["sample"]["strata"],
                   "exclude_primary": ann["sample"]["exclude_primary"],
                   "composition": composition(sample),
                   "categories": ann["sample"]["categories"],
                   "features": list(FEATURES), "intro": ann["sample"].get("intro", ""),
                   "questions": ann["sample"].get("questions", {})},
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")  # never close the script element early
    html = Path(args.template).read_text().replace("/*__DATA__*/null", payload)
    html = html.replace("__BUILD_HASH__", hashlib.sha256(payload.encode()).hexdigest()[:12])
    Path(args.out).write_text(html)
    Path(args.out).with_name("sample.json").write_text(json.dumps(
        [{k: it[k] for k in ("id", "stem", "base", "model", "setting", "generation", "band",
                             "primary", "secondary")} for it in sample], indent=1) + "\n")
    print(f"wrote {args.out}: {len(html) / 1e6:.2f} MB")
    for s in sections:
        print(f"  {s['id']}: {len(s['items'])} items")
    print(f"  sample: {len(sample)} items")
    for k, v in composition(sample).items():
        print(f"    {k}: {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--annotations", default=str(HERE / "annotations.yml"))
    ap.add_argument("--template", default=str(HERE / "template.html"))
    ap.add_argument("--idea", default=str(DEFAULT_IDEA))
    ap.add_argument("--out", default=str(HERE / "index.html"))
    try:
        build(ap.parse_args())
    except BuildError as e:
        sys.exit(f"BUILD FAILED: {e}")


if __name__ == "__main__":
    main()

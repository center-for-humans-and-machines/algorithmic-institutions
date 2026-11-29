"""Build the policy-finder review page (index.html) from git refs and annotations.

Every diff, excerpt and side-by-side text on the page is generated here from
the refs named in the annotations file; nothing is retyped. The annotations
(headings, plain text, tags, the order of items) live in annotations.yml
beside this script: correct them there and rebuild.

Usage (the repository's venv has PyYAML):
    python build_review_page.py [--repo PATH] [--annotations annotations.yml]
        [--template template.html] [--out index.html]

Fails when a diff selection or an excerpt marker no longer matches the code,
so an annotation cannot silently drift from the code it describes.
"""

import argparse
import difflib
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = "/Users/levinb/repros/algorithmic-institutions"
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
    if not spec.get("nofold"):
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


# -- side by side, section by section; a commit message ----------------------

def _span(lines, start, end_before, path):
    """Lines from the one equal to (else containing) `start` up to, not
    including, the one equal to (else containing) `end_before` (None: the end)."""
    def find(marker, frm):
        for i in range(frm, len(lines)):
            if lines[i].rstrip() == marker:
                return i
        for i in range(frm, len(lines)):
            if marker in lines[i]:
                return i
        raise BuildError(f"{path}: marker not found: {marker!r}")
    a = find(start, 0)
    b = find(end_before, a + 1) if end_before else len(lines)
    return lines[a:b]


def sections_block(repo, spec):
    old, new = spec["old"], spec["new"]
    ol = git(repo, "show", f"{old['ref']}:{old['path']}").splitlines()
    nl = git(repo, "show", f"{new['ref']}:{new['path']}").splitlines()
    rows = []
    for r in spec["rows"]:
        left = [x for part in r.get("old") or [] for x in
                _span(ol, part["start"], part.get("end_before"), old["path"]) + [""]]
        right = [x for part in r.get("new") or [] for x in
                 _span(nl, part["start"], part.get("end_before"), new["path"]) + [""]]
        rows.append({"label": r["label"], "old": "\n".join(left).strip("\n"),
                     "new": "\n".join(right).strip("\n"), "note": r.get("note")})
    return {"kind": "sections", "old_label": f"{old['path']} at {short(repo, old['ref'])}",
            "new_label": f"{new['path']} at {short(repo, new['ref'])}", "rows": rows,
            "note": spec.get("note")}


def commitmsg_block(repo, spec):
    return {"kind": "commitmsg", "ref_short": short(repo, spec["ref"]),
            "text": git(repo, "log", "-1", "--format=%s%n%n%b", spec["ref"]).strip(),
            "note": spec.get("note")}


# -- slimmed sweep files: before and after (export_instance.slim_json) --------

def load_module(repo, ref, path, name):
    """Import `path` as it is at `ref`, with its folder at that ref on the
    path (a module that imports its siblings)."""
    tmp = Path(tempfile.mkdtemp())
    folder = str(Path(path).parent)
    data = subprocess.run(["git", "-C", repo, "archive", ref, folder],
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(tmp)
    sys.path.insert(0, str(tmp / folder))
    spec = importlib.util.spec_from_file_location(name, tmp / path)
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


# -- main ---------------------------------------------------------------------

def build(args):
    ann = yaml.safe_load(Path(args.annotations).read_text())
    repo = args.repo
    meta = ann["meta"]
    export_instance = None
    if "export_instance" in meta:
        e = meta["export_instance"]
        export_instance = load_module(repo, e["ref"], e["path"], "export_instance")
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
                elif k == "sections":
                    blocks.append(sections_block(repo, b))
                elif k == "commitmsg":
                    blocks.append(commitmsg_block(repo, b))
                elif k == "slim_example":
                    blocks.append(slim_example_block(repo, b, export_instance))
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
    data = {
        "meta": {k: v for k, v in meta.items() if k != "export_instance"},
        "refs": {k: short(repo, v) for k, v in meta["refs"].items()},
        "sections": sections,
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")  # never close the script element early
    html = Path(args.template).read_text().replace("/*__DATA__*/null", payload)
    html = html.replace("__BUILD_HASH__", hashlib.sha256(payload.encode()).hexdigest()[:12])
    Path(args.out).write_text(html)
    print(f"wrote {args.out}: {len(html) / 1e6:.2f} MB")
    for s in sections:
        print(f"  {s['id']}: {len(s['items'])} items")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--annotations", default=str(HERE / "annotations.yml"))
    ap.add_argument("--template", default=str(HERE / "template.html"))
    ap.add_argument("--out", default=str(HERE / "index.html"))
    try:
        build(ap.parse_args())
    except BuildError as e:
        sys.exit(f"BUILD FAILED: {e}")


if __name__ == "__main__":
    main()

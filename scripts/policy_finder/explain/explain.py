"""Each rule in words for the participants, written by one model.

    python explain.py --versions versions.jsonl --runs <run folders> \\
        --out texts.jsonl --base-url <url> --key-file <file> --model <model>
        [--first <stem> ...] [--shard i/n] [--dry-run]

For every version of versions.jsonl (collect.py of the labelling) the model is
asked 20 times: the 10 styles of prompts.json, each once with the fitted values
of the parameters (the "best" of the version's final sweep,
<runs>/<run>/chains/<chain>/versions/<stem>/sims/sweep/final/sweep.json) and
once without any value. One request per text, temperature 0, no system message.
A version without a final sweep gets the texts without values only. The chain's
name is masked as in rate.py. Every record carries the hash of prompts.json and
the prompt it was made from; a rerun asks only for the texts still missing under
this hash. The versions named with --first are asked first.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "labeling"))
from rate import Client, blind, read_jsonl, read_key  # noqa: E402

PROMPTS = HERE / "prompts.json"


def fitted(runs, version):
    """The fitted values of a version's parameters, or None."""
    path = (
        Path(runs)
        / version["run"]
        / "chains"
        / version["chain"]
        / "versions"
        / version["stem"]
        / "sims"
        / "sweep"
        / "final"
        / "sweep.json"
    )
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("best")


def number(value):
    """A value as the model reads it: integers as such, others to 4 digits."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return str(int(value)) if float(value).is_integer() else f"{value:.4g}"


def rule_text(version, values, definitions=True):
    """The rule's parameters (with their fitted values, or without; with the
    agent's definitions, or without) and code."""
    lines = ["The rule's parameters:"]
    for name, spec in (version["params"] or {}).items():
        head = f"  {name} ({spec.get('type')})"
        if values is not None:
            head += f" = {number(values[name])}"
        lines.append(f"{head}: {spec.get('definition', '')}" if definitions else head)
    if not version["params"]:
        lines.append("  none")
    lines += ["", "The rule's code:"]
    lines += ["  " + x for x in (version["code"] or "").rstrip().splitlines()]
    return "\n".join(blind(x, version["chain"]) for x in lines)


def items_of(version, values, prompts):
    """[{"id", "version_id", "variant", "style", "prompt"}] of one version."""
    items = []
    for variant in prompts.get("variants", ["with_values", "without_values"]):
        if variant == "with_values" and (
            values is None or set(values) != set(version["params"] or {})
        ):
            continue
        rule = rule_text(
            version,
            values if variant == "with_values" else None,
            prompts.get("param_definitions", True),
        )
        for style in prompts["styles"]:
            prompt = (
                prompts["shared"]
                .replace("{game}", prompts["games"][version["setting"]])
                .replace("{values}", prompts["values"][variant])
                .replace("{style}", style["text"])
                .replace("{example}", prompts.get("examples", {}).get(variant, ""))
                .replace("{rule}", rule)
            )
            items.append(
                {
                    "id": f"{version['id']}#{variant}#{style['name']}",
                    "version_id": version["id"],
                    "variant": variant,
                    "style": style["name"],
                    "prompt": prompt,
                }
            )
    return items


def explain(client, item, sha):
    t0 = time.time()
    response = client.chat([{"role": "user", "content": item["prompt"]}], None)
    choice = response["choices"][0]
    used = response.get("usage") or {}
    details = used.get("completion_tokens_details") or {}
    text = (choice["message"].get("content") or "").strip()
    return {
        **item,
        "model": client.model,
        "prompts_sha": sha,
        "text": text,
        "valid": bool(text) and choice.get("finish_reason") == "stop",
        "finish_reason": choice.get("finish_reason"),
        "usage": {
            "prompt_tokens": used.get("prompt_tokens") or 0,
            "completion_tokens": used.get("completion_tokens") or 0,
            "reasoning_tokens": details.get("reasoning_tokens") or 0,
        },
        "seconds": round(time.time() - t0, 1),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--versions", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--model", default="none")
    key = parser.add_mutually_exclusive_group()
    key.add_argument("--key-file")
    key.add_argument("--key-env")
    parser.add_argument("--prompts", default=str(PROMPTS))
    parser.add_argument("--first", nargs="*", default=[])
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th version")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--dry-run", action="store_true", help="print one prompt")
    args = parser.parse_args()

    raw = Path(args.prompts).read_bytes()
    sha, prompts = hashlib.sha256(raw).hexdigest(), json.loads(raw)
    versions = read_jsonl(args.versions)
    versions.sort(key=lambda v: v["stem"] not in args.first)
    part, parts = map(int, args.shard.split("/"))
    versions = [v for i, v in enumerate(versions) if i % parts == part]
    items, no_values = [], 0
    for version in versions:
        values = fitted(args.runs, version)
        no_values += values is None
        items += items_of(version, values, prompts)
    done = {
        r["id"]
        for r in read_jsonl(args.out)
        if r.get("valid") and r["model"] == args.model and r["prompts_sha"] == sha
    }
    todo = [i for i in items if i["id"] not in done]
    print(
        f"prompts {sha[:12]}, model {args.model}, shard {args.shard}:"
        f" {len(versions)} versions ({no_values} without fitted values),"
        f" {len(done)} texts before, {len(todo)} to write",
        flush=True,
    )
    if args.dry_run:
        print(todo[0]["prompt"] if todo else "nothing to do")
        return
    client = Client(args.base_url, args.model, read_key(args), args.max_tokens)
    client.guided = False  # plain text answers
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    lock, failed, count = threading.Lock(), [], [0, 0]

    def one(item):
        try:
            record = explain(client, item, sha)
        except RuntimeError as e:  # the endpoint failed: a rerun asks again
            with lock:
                failed.append(item["id"])
                print(f"FAILED {item['id']}: {e}", flush=True)
            return
        with lock:
            with open(args.out, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count[0] += 1
            count[1] += not record["valid"]
            if count[0] % 50 == 0 or not record["valid"]:
                print(
                    f"[{count[0]}/{len(todo)}] {record['id']}"
                    f" {'ok' if record['valid'] else 'INVALID'}"
                    f" {record['seconds']} s, invalid so far {count[1]}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))
    print(
        "summary "
        + json.dumps({"written": count[0], "invalid": count[1], "failed": len(failed)}),
        flush=True,
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

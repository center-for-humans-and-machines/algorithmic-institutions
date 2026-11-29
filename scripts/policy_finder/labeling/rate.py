"""Rate every collected version with one model behind an OpenAI-compatible API.

    python rate.py --base-url <url>/v1 --model <name> --versions versions.jsonl
        --out ratings/<model>.jsonl (--key-file <file> | --key-env <VAR>)
        [--rulebook rulebook.md] [--workers 16] [--max-tokens 32768]

Raters see code, never the notes. Each version gives one or two items: its
rule (code and parameters), and, when its change_kind is "rated", its change
(a diff of the base version's code and parameters against its own). One
request per item: the rulebook word for word as the system message, the
item in its FRAMES wording as the user message; the chain's name (which
carries the model's tag) is replaced by "version <n>". The answer is a JSON
object (the server's guided JSON output when it accepts it, otherwise
parsed from the text), every label checked against the rulebook's
categories and "none of these" only on its own; an invalid answer is asked
again with the reasons, up to ATTEMPTS times. Temperature 0. One line per
item in --out: the model, the rulebook's hash, the labels (None when no
attempt was valid), every attempt's raw answer, the token counts.
Resumable: an item with a valid line for this model and rulebook hash is
not asked again. The key is read from the file or variable and never
printed.
"""

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULEBOOK = HERE / "rulebook.md"
#: The user message of each kind of item (README.md shows them)
FRAMES = {
    "rule": "This is a rule: its parameters and its code. Name the features"
    " the rule contains.\n\n{body}",
    "change": "This is a change to a rule: lines removed are marked -, lines"
    " added are marked +, unmarked lines are unchanged context. Name the"
    " features the change touches.\n\n{body}",
}
#: The one category that stands alone in a choose-all-that-apply answer
NONE = "none of these"
DIFF_CONTEXT = 2
ATTEMPTS = 3
HTTP_TRIES = 5


def parse_rulebook(text):
    """{dimension: {"multi": bool, "categories": [names]}} from the rulebook:
    a dimension is a "## Label: <name>" section with a line "Choose one." or
    "Choose all that apply." and its categories as top-level list items
    "- **<name>**: <definition>"."""
    dims, current = {}, None
    for line in text.splitlines():
        heading = re.match(r"^## (.+?)\s*$", line)
        if heading:
            label = re.match(r"Label:\s*(.+)", heading.group(1))
            current = label.group(1).strip() if label else None
            if current:
                if current in dims:
                    raise ValueError(f"dimension {current!r} twice")
                dims[current] = {"multi": None, "categories": []}
            continue
        if current is None:
            continue
        if line.strip() == "Choose one.":
            dims[current]["multi"] = False
        elif line.strip() == "Choose all that apply.":
            dims[current]["multi"] = True
        category = re.match(r"^- \*\*(.+?)\*\*", line)
        if category:
            dims[current]["categories"].append(category.group(1).strip())
    for name, dim in dims.items():
        if dim["multi"] is None or len(dim["categories"]) < 2:
            raise ValueError(f"dimension {name!r}: no 'Choose ...' line or categories")
        if len(set(dim["categories"])) != len(dim["categories"]):
            raise ValueError(f"dimension {name!r}: a category twice")
    if not dims:
        raise ValueError("no '## Label: ' sections")
    return dims


def load_rulebook(path=RULEBOOK):
    """(text, sha256 of its bytes, dimensions)."""
    data = Path(path).read_bytes()
    text = data.decode("utf-8")
    return text, hashlib.sha256(data).hexdigest(), parse_rulebook(text)


def answer_schema(dims):
    """The JSON schema of an answer, for the server's guided output."""
    props = {}
    for name, dim in dims.items():
        enum = {"type": "string", "enum": dim["categories"]}
        props[name] = {"type": "array", "items": enum} if dim["multi"] else enum
    return {
        "type": "object",
        "properties": props,
        "required": list(dims),
        "additionalProperties": False,
    }


def validate(answer, dims):
    """Why `answer` is not a valid set of labels: [] if it is."""
    if not isinstance(answer, dict):
        return ["the answer is not a JSON object"]
    errors = []
    for name, dim in dims.items():
        value = answer.get(name)
        if dim["multi"]:
            if not isinstance(value, list) or not value:
                errors.append(f"{name!r} must be a non-empty list of categories")
                continue
            bad = [v for v in value if v not in dim["categories"]]
            if bad or len(set(value)) != len(value):
                errors.append(f"{name!r}: {bad or 'a category twice'} not allowed")
            elif NONE in value and len(value) > 1:
                errors.append(f"{name!r}: {NONE!r} only on its own")
        elif value not in dim["categories"]:
            errors.append(f"{name!r}: {value!r} is not one of {dim['categories']}")
    extra = set(answer) - set(dims)
    if extra:
        errors.append(f"unknown keys {sorted(extra)}")
    return errors


def parse_answer(content):
    """The JSON object in a model's answer text (fences and text around it
    allowed), or None."""
    if not content:
        return None
    text = re.sub(r"```(?:json)?", "", content).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except ValueError:
        return None


def blind(text, chain):
    """`text` with the chain's name and its versions' stems, which carry the
    model's tag, replaced by "version <n>"."""
    return re.sub(
        re.escape(chain) + r"(?:-v(\d+))?",
        lambda m: f"version {m.group(1) or 1}",
        text or "",
    )


def rule_lines(code, params):
    """A rule as the rater reads it: its parameters, then its code."""
    lines = ["Parameters:"]
    for name, spec in (params or {}).items():
        span = spec.get("range")
        span = "[" + ", ".join(map(str, span)) + "]" if isinstance(span, list) else span
        lines.append(
            f"  {name} ({spec.get('type')}, range {span}):"
            f" {spec.get('definition', '')}"
        )
    if not params:
        lines.append("  none")
    return lines + ["Code:"] + ["  " + x for x in (code or "").rstrip().splitlines()]


def diff_lines(old, new, context=DIFF_CONTEXT):
    """A unified diff of two lists of lines without its file headers; a
    jump between hunks is a line "..."."""
    out = []
    for line in difflib.unified_diff(old, new, n=context, lineterm=""):
        if line.startswith(("---", "+++")):
            continue
        out.append("..." if line.startswith("@@") else line)
    return out[1:] if out[:1] == ["..."] else out


def items_of(version):
    """The items of a version to rate: [{"id", "version_id", "kind",
    "message"}], its rule, and its change when its change_kind is rated."""
    chain = version["chain"]
    rule = rule_lines(version["code"], version["params"])
    body = "\n".join(blind(x, chain) for x in rule)
    items = [{"kind": "rule", "body": body}]
    if version.get("change_kind") == "rated":
        base = rule_lines(version["base_code"], version["base_params"])
        diff = diff_lines(base, rule)
        items.append(
            {"kind": "change", "body": "\n".join(blind(x, chain) for x in diff)}
        )
    return [
        {
            "id": f"{version['id']}#{i['kind']}",
            "version_id": version["id"],
            "kind": i["kind"],
            "message": FRAMES[i["kind"]].format(body=i["body"]) + "\n",
        }
        for i in items
    ]


class Client:
    """Chat completions against one endpoint; the key never leaves this
    object but in the Authorization header."""

    def __init__(self, base_url, model, key, max_tokens, timeout=900):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self._key = model, key
        self.max_tokens, self.timeout = max_tokens, timeout
        self.guided = True  # off for good after the server refuses it

    def __repr__(self):
        return f"Client({self.url!r}, {self.model!r})"

    def post(self, body):
        request = urllib.request.Request(
            self.url,
            json.dumps(body).encode(),
            {
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def chat(self, messages, schema):
        """The response of one request; retries connection errors and 5xx."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        for i in range(HTTP_TRIES):
            if self.guided:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "labels", "schema": schema},
                }
            else:
                body.pop("response_format", None)
            try:
                return self.post(body)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code == 400 and self.guided and "response_format" in detail:
                    print(f"guided output refused, parsing text: {detail}")
                    self.guided = False
                    continue
                if e.code < 500 or i == HTTP_TRIES - 1:
                    raise RuntimeError(f"HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, OSError) as e:
                if i == HTTP_TRIES - 1:
                    raise RuntimeError(f"no answer: {e}") from None
            time.sleep(10 * (i + 1))
        raise RuntimeError("no answer")


def rate(client, item, system, sha, dims):
    """The rating record of one item: up to ATTEMPTS requests, each after an
    invalid answer with its reasons."""
    schema = answer_schema(dims)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": item["message"]},
    ]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    raw, errors, answer, t0 = [], [], None, time.time()
    for _ in range(ATTEMPTS):
        response = client.chat(messages, schema)
        choice = response["choices"][0]
        content = choice["message"].get("content") or ""
        used = response.get("usage") or {}
        usage["prompt_tokens"] += used.get("prompt_tokens") or 0
        usage["completion_tokens"] += used.get("completion_tokens") or 0
        details = used.get("completion_tokens_details") or {}
        usage["reasoning_tokens"] += details.get("reasoning_tokens") or 0
        raw.append({"content": content, "finish_reason": choice.get("finish_reason")})
        answer = parse_answer(content)
        errors = validate(answer, dims) if answer is not None else ["no JSON object"]
        if choice.get("finish_reason") == "length":
            errors.append("the answer reached the token limit")
        if not errors:
            break
        messages += [
            {"role": "assistant", "content": content},
            {
                "role": "user",
                "content": "Your answer is not valid: "
                + "; ".join(errors)
                + ". Answer again with only the JSON object.",
            },
        ]
    valid = not errors
    return {
        "id": item["id"],
        "version_id": item["version_id"],
        "kind": item["kind"],
        "model": client.model,
        "rulebook_sha": sha,
        "valid": valid,
        "labels": {k: answer[k] for k in dims} if valid else None,
        "errors": errors,
        "attempts": len(raw),
        "guided": client.guided,
        "raw": raw,
        "usage": usage,
        "seconds": round(time.time() - t0, 1),
        "rated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def read_key(args):
    if args.key_file:
        key = Path(args.key_file).read_text().strip()
    else:
        key = os.environ.get(args.key_env, "").strip()
    if not key:
        raise SystemExit("no API key (--key-file or --key-env)")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--versions", required=True)
    parser.add_argument("--out", required=True)
    key = parser.add_mutually_exclusive_group(required=True)
    key.add_argument("--key-file")
    key.add_argument("--key-env")
    parser.add_argument("--rulebook", default=str(RULEBOOK))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=32768)
    args = parser.parse_args()

    system, sha, dims = load_rulebook(args.rulebook)
    client = Client(args.base_url, args.model, read_key(args), args.max_tokens)
    done = {
        r["id"]
        for r in read_jsonl(args.out)
        if r.get("valid") and r["model"] == args.model and r["rulebook_sha"] == sha
    }
    items = [i for v in read_jsonl(args.versions) for i in items_of(v)]
    todo = [i for i in items if i["id"] not in done]
    print(
        f"rulebook {sha[:12]}, model {args.model}: {len(done)} rated before,"
        f" {len(todo)} to rate with {args.workers} workers",
        flush=True,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    lock, failed, records = threading.Lock(), [], []

    def one(item):
        try:
            record = rate(client, item, system, sha, dims)
        except RuntimeError as e:  # the endpoint failed: no line, a rerun asks again
            with lock:
                failed.append(item["id"])
                print(f"FAILED {item['id']}: {e}", flush=True)
            return
        with lock:
            with open(args.out, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)
            u = record["usage"]
            print(
                f"[{len(records)}/{len(todo)}] {record['id']}"
                f" {'valid' if record['valid'] else 'INVALID'}"
                f" attempts {record['attempts']} {record['seconds']} s"
                f" tokens {u['prompt_tokens']}/{u['completion_tokens']}"
                f" (reasoning {u['reasoning_tokens']})",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))
    n = len(records) or 1
    summary = {
        "model": args.model,
        "rulebook_sha": sha,
        "rated": len(records),
        "invalid": sum(not r["valid"] for r in records),
        "retried": sum(r["attempts"] > 1 for r in records),
        "endpoint_failures": len(failed),
        "mean_seconds": round(sum(r["seconds"] for r in records) / n, 1),
        "mean_prompt_tokens": round(
            sum(r["usage"]["prompt_tokens"] for r in records) / n
        ),
        "mean_completion_tokens": round(
            sum(r["usage"]["completion_tokens"] for r in records) / n
        ),
        "guided": client.guided,
    }
    print("summary " + json.dumps(summary), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

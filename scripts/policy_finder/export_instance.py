"""Build what a policy-finder agent sees, and take its work back (#236, #244).

An agent runs in its own container (agent_runner.py), which mounts one export
of its instance: a plain copy of the instance worktree's current state with
no git, read-only except the version's write paths. The container is the only
sandbox, so the export decides what the agent can see.

`build` copies into `<exports>/<stem>/`:
  - the worktree (its sparse checkout, scripts/policy_finder/instance_paths:
    code, configs, data, the game rules and the reference sims, and from
    version 2 on the lineage's earlier versions with their sweeps and final
    runs), without `.git`;
  - AGENT_DATA from the main checkout: the data files the agent reads, which
    are not in git (docs/large_files.md);
then drops what tells of other instances or of earlier results (DENY and
every rule, notes, sim config or scripts folder of another lineage), and keeps
from `.claude/` only the agent definitions and the instance file (on the
open-weight path, nothing: see below). A leak check
then fails the build if any other instance's name (`pf-<date>-<n>`) is left in
a text file. Last, the version's write folders are made (they are mounted
read-write) and every file in them is hashed into `.export_manifest.json`,
outside the export.

An instance with harness opencode, the open-weight path
(instance_settings.py), gets its agent as OpenCode reads it instead:
`.opencode/opencode.json` (the model, the key from the environment, the
upstream providers), `.opencode/agents/policy-finder.md`, the prompt of its
mode and setting assembled from the blocks (build_prompts.py), and the tool
budget's plugin. Its `.claude/` goes; its agent folder is a visible
`policy_finder/` (instance_settings.agent_dir) with the instance file (the
keys the reference describes, AGENT_KEYS) and the reference of its mode and
setting. OpenCode loads AGENTS.md and CLAUDE.md into the context from the
working directory up; the export holds neither (the sparse checkout leaves
CLAUDE.md out), and the build removes any that turns up. A one-change
version's export holds the earlier versions' notes cut to NOTE_CAPS
(cut_notes) and their sweep results in a compact form (slim_sweep_files),
fewer tool calls to read; the worktree keeps both whole. On the handover
path the results are as the pipeline wrote them.

`collect` copies the version's rule and notes and the instance's scripts
folder back into the worktree, and returns the files in the write folders
that the version may not touch but did: a new file other than its rule, notes
or scripts, or a changed or deleted file that was there (an earlier
version's rule, say). The pipeline fails the version on any.

Usage:
    python scripts/policy_finder/export_instance.py build <worktree> <main> <exports>
    python scripts/policy_finder/export_instance.py collect <worktree> <exports>
"""

import argparse
import fnmatch
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import change_note  # noqa: E402
import instance_settings  # noqa: E402

#: Not in git (docs/large_files.md): the human data and the reference sims the
#: agent reads, copied from the main checkout. The same files the old launcher
#: pulled from LFS; the AH models and other large files stay out, as then.
AGENT_DATA = (
    "experiments/2group_8agent_50ep.csv",
    "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched/*",
)
#: Never in an export: earlier results and the tools that list instances.
DENY = (
    "configs/simulation/manager_testing/26_LEVIN_ah_vs_pf_top_batched.yml",
    "configs/simulation/manager_testing/27_LEVIN_pf_proxy_vs_cem_batched.yml",
    "configs/simulation/manager_testing/28_EXP1_baselines.yml",
    "configs/simulation/manager_testing/30_EXP1_pf_vs_rl.yml",
    "configs/simulation/manager_testing/31_EXP1_confirm",
    "configs/simulation/opponents",
    "configs/simulation/manager_testing/32_LEVIN_multi_reference.yml",
    "configs/simulation/manager_testing/33_MULTI_h2h",
    "configs/simulation/manager_testing/34_DIFF_h2h",
    "scripts/policy_finder/observation_app",
    "scripts/policy_finder/campaign.py",
    "scripts/policy_finder/campaigns",
    "scripts/tests",
)
#: Per game (the instance file's `setting`, manager/rule.py SETTINGS): the
#: data the agent reads (AGENT_DATA's role), what else stays out (the other
#: game's rules and data, and for experiment 1 the RL manager it is compared
#: with), and the agent definition the export holds as
#: `.claude/agents/policy-finder.md`, the one policy-finder-host starts.
SETTINGS = {
    "exp2": {
        "agent_data": AGENT_DATA,
        "deny": (
            "docs/reports/basics_exp1.md",
            "docs/reports/basics_exp2_multi.md",
            "docs/reports/basics_exp2_diff.md",
        ),
        "agent": ".claude/agents/policy-finder.md",
    },
    "exp1": {
        "agent_data": (
            "experiments/pilot_random1_player_round_slim.csv",
            "plots/simulation/29_EXP1_reference/*",
        ),
        "deny": (
            "docs/reports/basics.md",
            "docs/reports/basics_exp2_multi.md",
            "docs/reports/basics_exp2_diff.md",
            "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched",
            "artifacts/manager",
        ),
        "agent": ".claude/agents/policy-finder-exp1.md",
    },
    # experiment 2 against several governors: the agent learns nothing of them
    # up front (no game doc naming one, no reference sim of any governor, no
    # sim config, no opponents file) and sees its own results under opaque keys
    "exp2_multi": {
        "agent_data": ("experiments/2group_8agent_50ep.csv",),
        "deny": (
            "docs/reports/basics.md",
            "docs/reports/basics_exp1.md",
            "docs/reports/basics_exp2_diff.md",
            "plots/simulation/25_LEVIN_run1_ah_zero_pairings_batched",
            "plots/simulation/29_EXP1_reference",
            "configs/simulation/manager_testing",
            "configs/simulation/opponents",
            "configs/simulation/policy_finder",
            "configs/training/rl_manager",
            "configs/training/baselines",
            # the human-manager clone, one of the governors: its tests and training
            "configs/simulation/ah_testing",
            "configs/training/artificial_humans/punishment",
            "artifacts/manager",
            "artifacts/baselines",
            "src/aimanager/tests",
            # analyses of earlier sims and of the clones' training, naming the
            # governors they played
            "scripts/plotting",
            "scripts/baselines",
            "scripts/kinit_mpcdf.sh",
        ),
        "agent": ".claude/agents/policy-finder-exp2-multi.md",
        # text that would tell an agent who its opponents are
        "leak_terms": (
            r"(?i)levin",
            r"_vs_ah\b",
            r"punishment_multinomial",
            r"sigmoid_opt",
            r"opponents/exp2_multi",
        ),
    },
    # experiment 2 scored by the lead over `ah`'s group: exp2's view (the
    # reference sims against `ah`), with its own game doc and agent
    "exp2_diff": {
        "agent_data": AGENT_DATA,
        "deny": (
            "docs/reports/basics.md",
            "docs/reports/basics_exp1.md",
            "docs/reports/basics_exp2_multi.md",
            "plots/simulation/29_EXP1_reference",
        ),
        "agent": ".claude/agents/policy-finder-exp2-diff.md",
    },
}
#: Folders that hold one entry per instance or version; only the lineage's own
#: entries stay (and .gitkeep)
PER_INSTANCE = (
    "configs/managers/rule_based",
    "configs/managers/rule_based/params",
    "configs/simulation/policy_finder",
    "notes/policy_finder",
    "plots/simulation/policy_finder",
    "scripts/policy_finder",
)
#: What stays of .claude/
CLAUDE_KEEP = ("agents/policy-finder.md", "agents/policy-finder-host.md", "policy_finder.json")
#: An instance's name, as new_instance.sh and the campaign make them
INSTANCE_NAME = re.compile(r"pf-\d{8}-\d+")


def sibling_pattern(name):
    """Names of instances of the same campaign as `name` (its prefix and any
    lineage number), and of the reference campaigns' (INSTANCE_NAME): a
    campaign's prefix need not look like pf-<date> (a DAIS campaign's prefix names
    its experiment and date)."""
    prefix = re.sub(r"-\d+$", "", name)
    if prefix == name:
        return INSTANCE_NAME
    return re.compile(rf"{INSTANCE_NAME.pattern}|(?<![\w-]){re.escape(prefix)}-\d+")


#: Harness opencode: the folder OpenCode loads from the working directory,
#: and the rule files OpenCode would load into the context
OPENCODE_DIR = ".opencode"
CONTEXT_FILES = ("AGENTS.md", "CLAUDE.md")
#: OpenCode (1.19.6) writes this .gitignore into every config folder it loads
#: and fails when it cannot; the export's folder is read-only, so it is
#: written here with the same content, which OpenCode then leaves alone
OPENCODE_GITIGNORE = "node_modules\npackage.json\npackage-lock.json\nbun.lock\n.gitignore"
#: Text files above this size are not scanned (data files)
SCAN_LIMIT = 20 * 2**20
MANIFEST = ".export_manifest.json"


class ExportError(Exception):
    pass


def instance(wt):
    with open(os.path.join(wt, ".claude", "policy_finder.json")) as f:
        return json.load(f)


def write_dirs(name, stem):
    """The folders mounted read-write: the rule's, the notes' and the scripts'."""
    return (
        "configs/managers/rule_based",
        "notes/policy_finder",
        f"scripts/policy_finder/{name}",
    )


def write_paths(name, stem):
    """The paths the version writes (instance_settings.write_paths)."""
    return (
        f"configs/managers/rule_based/{stem}.yml",
        f"notes/policy_finder/{stem}.md",
        f"scripts/policy_finder/{name}",
    )


def _lineage(entry, name):
    """True for a per-instance entry of the lineage `name`, any version:
    `<name>`, `<name>-v<k>`, then optionally `.`/`_` and more
    (`<name>-v2.yml`, `<name>_sweep_p1of2.yml`); `<name>0...` is another
    instance."""
    return re.match(rf"^{re.escape(name)}(-v\d+)?([._].*)?$", entry) is not None


def _rm(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


def _prune(export, name, deny=()):
    for rel in (*DENY, *deny):
        _rm(os.path.join(export, rel))
    # parents before children: a child folder in PER_INSTANCE is kept by its
    # parent and pruned in its own turn
    for folder in PER_INSTANCE:
        directory = os.path.join(export, folder)
        if not os.path.isdir(directory):
            continue
        for entry in os.listdir(directory):
            keep = (
                entry == ".gitkeep"
                or _lineage(entry, name)
                or f"{folder}/{entry}" in PER_INSTANCE
            )
            if not keep:
                _rm(os.path.join(directory, entry))
    claude = os.path.join(export, ".claude")
    if os.path.isdir(claude):
        for root, dirs, files in os.walk(claude, topdown=False):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), claude)
                if rel not in CLAUDE_KEEP:
                    os.remove(os.path.join(root, f))
            for d in dirs:
                p = os.path.join(root, d)
                if not os.listdir(p):
                    os.rmdir(p)


#: A server of our own (base_url): the model card's sampling settings and
#: its output limit, by served name. OpenCode sends the sampling options with
#: every request. The context is the server's (PF_LLM_CONTEXT, which
#: infra/dais/campaign.slurm.sh sets from MAX_MODEL_LEN; the value here when
#: unset), so that OpenCode compacts a long session before the server refuses.
LOCAL_MODELS = {
    # huggingface.co/Qwen/Qwen3-Coder-Next, "Best Practices" (also its
    # generation_config.json at revision a7fbcb5c); 262,144 tokens natively
    "Qwen/Qwen3-Coder-Next": {
        "options": {"temperature": 1.0, "top_p": 0.95, "top_k": 40},
        "limit": {"context": 262144, "output": 16384},
    },
    # huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (the dated card, at
    # revision 08c8657f), "Recommended sampling parameters": temperature 1.0,
    # top_p 1.0, max_tokens >= 256K, the same at every reasoning effort. The
    # effort is the server's default, chosen per job (REASONING_EFFORT; the
    # profile's default is max: infra/dais/model_profiles/
    # deepseek-v4.1-flash-1017.sh), as is the context (1M tokens).
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {
        "options": {"temperature": 1.0, "top_p": 1.0},
        "limit": {"context": 1048576, "output": 262144},
    },
    # huggingface.co/zai-org/GLM-5.3 at revision ba32f8c1: generation_config
    # temperature 1.0, top_p 0.95 (also the card's HLE and SWE-Marathon runs).
    # The effort is the server's default, chosen per job (REASONING_EFFORT; the
    # profile's default is max, the model's own; the campaigns run at high),
    # as is the context (262,144: infra/dais/model_profiles/glm-5.3.sh).
    # Output 65,536 per step (the card's agentic runs allowed 64K to 128K):
    # OpenCode compacts at 262,144 - 65,536 - 65,536 = 131,072 tokens.
    "zai-org/GLM-5.3": {
        "options": {"temperature": 1.0, "top_p": 0.95},
        "limit": {"context": 262144, "output": 65536},
    },
    # huggingface.co/tencent/Hy4-FP8 (revision 78037597), "Recommended
    # parameters": temperature 0.9, top_p 1.0 (also generation_config.json).
    # The effort is the server's default, chosen per job (REASONING_EFFORT;
    # high or no_think, the profile's default high), as is the context
    # (294,912: infra/dais/model_profiles/hy4-fp8.sh). The card gives no
    # output limit; 65,536 per step is ours: at 32,768 every failed agent
    # attempt of the first real runs was one step's reasoning cut at the
    # limit (94 of 270 attempts). OpenCode compacts at 294,912 - 65,536 -
    # 65,536 = 163,840 tokens, as at 262,144 and 32,768 before.
    "tencent/Hy4-FP8": {
        "options": {"temperature": 0.9, "top_p": 1.0},
        "limit": {"context": 294912, "output": 65536},
    },
    # huggingface.co/moonshotai/Kimi-K3.1-Pro (revision 80aff651), "Evaluation
    # Results": temperature 1.0, top_p 0.95, reasoning effort max; its
    # generation_config.json sets no sampling. The effort is the server's
    # default, chosen per job (REASONING_EFFORT; low, medium, high or max, the
    # profile's default max; the campaigns run at high), as is the context
    # (1M tokens: infra/dais/model_profiles/kimi-k3.1-pro.sh). The card states
    # no output limit: 131072 here.
    "moonshotai/Kimi-K3.1-Pro": {
        "options": {"temperature": 1.0, "top_p": 0.95},
        "limit": {"context": 1048576, "output": 131072},
    },
}
#: Tokens OpenCode keeps free before it compacts (its `compaction.reserved`),
#: beyond the output limit: room for the tool results one step adds (one
#: tool output is capped at 50 KB or 2000 lines, 20-25k tokens of numeric
#: text; a step may make two) and for the compaction request itself. Without
#: it OpenCode sent a request past the server's context, the server refused
#: it, and the compaction that followed failed the same way (9 runs of the
#: first Qwen campaigns ended so).
COMPACTION_MARGIN = 65536


def local_model(model):
    """A local model's OpenCode entry and the compaction setting for it."""
    entry = {"name": model, **LOCAL_MODELS.get(model, {})}
    limit = dict(entry.get("limit") or {"context": 131072, "output": 16384})
    context = os.environ.get("PF_LLM_CONTEXT")
    if context:
        try:
            limit["context"] = int(context)
        except ValueError:
            raise ExportError(f"PF_LLM_CONTEXT is not a number of tokens: {context!r}") from None
    # OpenCode 1.19.6 (session/overflow.ts) applies `compaction.reserved` only
    # to a model with `limit.input`; without one it compacts at context minus
    # the output limit, with no margin at all
    limit["input"] = limit["context"]
    entry["limit"] = limit
    reserved = limit["output"] + COMPACTION_MARGIN
    if limit["context"] - reserved < 32768:  # too little left to work in
        raise ExportError(f"context {limit['context']} is too small for output "
                          f"{limit['output']} and a compaction margin of {COMPACTION_MARGIN}")
    return entry, {"auto": True, "reserved": reserved}


def opencode_config(conf):
    """The instance's OpenCode config: its model, nothing else.

    On OpenRouter by default; with `base_url` in the instance settings, on
    that OpenAI-compatible server instead (a vLLM endpoint, provider id
    `local`, its key in PF_LLM_API_KEY, `model` the served name). The
    image's global config (infra/claude_proxy/container/CC_env/opencode/)
    holds the permissions and turns off what would call out. The key comes
    from the agent's environment and is never written here.
    """
    model = conf["model"]
    if conf.get("base_url"):
        entry, compaction = local_model(model)
        return {
            "$schema": "https://opencode.ai/config.json",
            "enabled_providers": ["local"],
            "model": f"local/{model}",
            "small_model": f"local/{model}",
            "compaction": compaction,
            "provider": {"local": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": conf["base_url"],
                            "apiKey": "{env:PF_LLM_API_KEY}"},
                "models": {model: entry},
            }},
        }
    options = {}
    if conf.get("providers"):
        options["provider"] = {"order": list(conf["providers"]), "allow_fallbacks": False}
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"openrouter/{model}",
        "small_model": f"openrouter/{model}",
        "provider": {"openrouter": {
            "options": {"apiKey": "{env:OPENROUTER_API_KEY}"},
            "models": {model: {"options": options}},
        }},
    }


#: The sweep results an agent reads, under each earlier version's sweep
#: folder: written for the agent in a compact form (slim_sweep_files)
SWEEP_FILES = ("sweep.json", "landscapes.json", "final/sweep.json")


#: Significant digits of the compact files (Levin, 2026-11-29)
SLIM_DIGITS = 4


def _round(x, digits=SLIM_DIGITS):
    """`x` with every float rounded to `digits` significant digits."""
    if isinstance(x, float):
        return float(f"{x:.{digits}g}") if math.isfinite(x) else x
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, digits) for v in x]
    return x


#: OpenCode's read tool returns at most 2000 lines or 50 KB of a file
READ_LIMIT_BYTES = 50 * 1000
READ_LIMIT_LINES = 2000


#: OpenCode's read tool also cuts every line at 2000 characters
READ_LIMIT_LINE_CHARS = 2000
#: Lines this file writes stay under it, with room to spare
LINE_CHARS = 1500


def _dump(x):
    """Compact JSON of `x` in lines of at most LINE_CHARS where it can: a
    dict or list too long for one line puts its items on lines of their
    own, short items grouped (only an atom longer than that, a long
    string, keeps a long line)."""
    one = json.dumps(x, separators=(",", ":"))
    if len(one) <= LINE_CHARS or not isinstance(x, (dict, list)) or not x:
        return one
    if isinstance(x, dict):
        items = [json.dumps(k) + ":" + _dump(v) for k, v in x.items()]
        opening, closing = "{", "}"
    else:
        items = [_dump(v) for v in x]
        opening, closing = "[", "]"
    lines, line = [], ""
    for item in items:
        if line and ("\n" in item or len(line) + 1 + len(item) > LINE_CHARS):
            lines.append(line)
            line = item
        else:
            line = f"{line},{item}" if line else item
    lines.append(line)
    return opening + ",\n".join(lines) + closing


#: A point's name in a sweep file: `<version>_s<index>`
POINT_NAME = re.compile(r"(?:^|_)(s\d+)$")


def _table(head, entries):
    """`entries` as a table: (columns, rows), or None when they do not share
    one layout. A row is the point (`s<index>`, the end of its name), its
    params in order, then its other values; `n_episodes` goes when the head
    holds it with the value every point has."""
    if "columns" in head or not entries or not all(isinstance(e, dict) for e in entries):
        return None
    keys = list(entries[0])
    params = list(entries[0].get("params") or {}) if "params" in keys else []
    if any(list(e) != keys or (params and list(e["params"]) != params) for e in entries):
        return None
    names = [POINT_NAME.search(str(e.get("name", ""))) for e in entries]
    if "name" not in keys or not all(names):
        return None
    values = [k for k in keys if k not in ("name", "params")]
    if "n_episodes" in values and all(
            e["n_episodes"] == head.get("n_episodes") for e in entries):
        values.remove("n_episodes")
    if set(params) & set(values + ["point"]):
        return None  # a param named like a column: no table
    rows = [[m.group(1), *[e["params"][p] for p in params], *[e[v] for v in values]]
            for e, m in zip(entries, names)]
    return ["point", *params, *values], rows


def slim_json(data, rows="points", sort_by=None):
    """A sweep file as the agent gets it: the same keys, floats to SLIM_DIGITS
    significant digits, compact, the head first and then `rows` as a table
    (Levin, 2026-11-29): `columns` once, each point one JSON array in that
    order on its own line (sorted by `sort_by`, highest first, when given);
    without a common layout, one point's object per line. No line over
    LINE_CHARS where it can be broken (the read tool cuts lines at 2000
    characters)."""
    head = {k: v for k, v in data.items() if k != rows}
    entries = list(data.get(rows) or [])
    if sort_by and all(isinstance(e, dict) and isinstance(e.get(sort_by), (int, float))
                       for e in entries):
        entries.sort(key=lambda e: -e[sort_by])
    table = _table(head, entries) if rows in data else None
    if table:
        head = {**head, "columns": table[0]}
        entries = table[1]
    compact = _dump(_round(head))
    if rows not in data:
        return compact + "\n"
    lines = ",\n".join(_dump(_round(e)) for e in entries)
    sep = ",\n" if head else ""
    return f'{compact[:-1]}{sep}"{rows}":[\n{lines}\n]}}\n'


def slim_sweep_files(export):
    """Rewrite the earlier versions' sweep results in the export compactly:
    the agent reads them whole (a pretty-printed sweep.json of 256 points was
    over 3,000 lines and 90k characters, cut by the read tool at 50 KB). The
    worktree keeps the full files for the pipeline (fit_surrogate.py,
    generate_sim_config.py --final, merge_sweeps.py, reevaluate.py), and
    collect() never copies these back: they are outside the write folders.
    Returns {path: (characters before, after)}."""
    sizes = {}
    root = os.path.join(export, "plots/simulation/policy_finder")
    for sweep in sorted(glob.glob(os.path.join(root, "*_sweep"))):
        for rel in SWEEP_FILES:
            path = os.path.join(sweep, rel)
            if not os.path.isfile(path):
                continue
            try:
                with open(path) as f:
                    text = f.read()
                data = json.loads(text)
            except (OSError, ValueError):
                continue  # not ours to judge: left as it is
            sort_by = "pool" if rel.endswith("sweep.json") else "mean"
            slim = slim_json(data, "points", sort_by)
            if (len(slim.encode()) > READ_LIMIT_BYTES
                    or slim.count("\n") >= READ_LIMIT_LINES):
                # the read tool cuts the tail, the lowest-scoring points
                # (best first); fewer digits would merge the scores instead
                print(f"WARNING: {os.path.relpath(path, export)} is {len(slim.encode())} "
                      f"bytes, over the agent's read limit of {READ_LIMIT_BYTES}: its "
                      f"lowest points are cut when read", file=sys.stderr, flush=True)
            with open(path, "w") as f:
                f.write(slim)
            sizes[os.path.relpath(path, export)] = (len(text), len(slim))
    return sizes


#: The tool budget's OpenCode plugin (opencode_run.py --tool-budget)
TOOL_BUDGET_PLUGIN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "opencode_plugins", "tool-budget.js")


#: The open-weight path's prompts and references (build_prompts.py)
PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "built")
#: What the agent's copy of the instance file holds (the reference lists them)
AGENT_KEYS = ("name", "version", "rule_name", "min_params", "max_params",
              "sobol_points", "python", "setting", "mode", "base_version")
INSTANCE_FILE = "policy_finder.json"
REFERENCE_FILE = "policy_finder_reference.md"


def prompt_files(conf):
    """The open-weight prompt and reference of an instance version."""
    mode, setting = change_note.prompt_mode(conf), conf.get("setting", "exp2")
    agent = os.path.join(PROMPTS, f"{mode}-{setting}.md")
    reference = os.path.join(PROMPTS, f"reference-{mode}-{setting}.md")
    for path in (agent, reference):
        if not os.path.isfile(path):
            raise ExportError(f"no open-weight prompt for {mode} in setting {setting}: "
                              f"{path}")
    return agent, reference


def write_agent_dir(export, conf):
    """The open-weight agent's folder: its instance file and reference."""
    folder = os.path.join(export, instance_settings.agent_dir(conf))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, INSTANCE_FILE), "w") as f:
        json.dump({k: conf[k] for k in AGENT_KEYS if k in conf}, f, indent=2)
        f.write("\n")
    shutil.copy2(prompt_files(conf)[1], os.path.join(folder, REFERENCE_FILE))


#: What a later version receives of an earlier version's notes, in characters
#: per section (Levin, 2026-11-29). A section runs from the first line that is
#: its heading to the next such template heading, so other headings, and a
#: `## ` line in a code fence, stay inside it and are capped with it; a
#: repeated template heading too. Text before the first template heading but
#: the title line is not passed on (PREAMBLE_MARK). The Rule only from the
#: version built on (RULE_MARK for the others).
NOTE_CAPS = {"## Explorations": 6000, "## Findings": 2500, "## Change": 1500,
             "## Rule": 2000, "## Rationale": 2000}
CUT_MARK = ("[cut: the next {cut:,} of {total:,} characters of this section are not "
            "shown; the full note is kept]")
RULE_MARK = "[not passed on: the Rule of a version other than the one you build on]"
PREAMBLE_MARK = "[not passed on: the text before the first section]"


def cut_note(text, base):
    """An earlier version's notes as a later version receives them; `base`:
    whether it is the version built on."""
    lines = text.splitlines(keepends=True)
    starts, seen = [], set()
    for i, line in enumerate(lines):
        heading = line.rstrip()
        if heading in NOTE_CAPS and heading not in seen:
            seen.add(heading)
            starts.append(i)
    head = lines[:starts[0]] if starts else lines
    title = head[0] if head and head[0].startswith("# ") else ""
    out = [title]
    if "".join(head[1 if title else 0:]).strip():
        out.append(f"\n{PREAMBLE_MARK}\n\n" if title else f"{PREAMBLE_MARK}\n\n")
    elif title:
        out.append("\n")
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        heading = lines[start].rstrip()
        content = "".join(lines[start + 1:end]).strip("\n")
        cap = NOTE_CAPS[heading]
        if heading == "## Rule" and not base:
            content = RULE_MARK
        elif len(content) > cap:
            stop = content.rfind("\n", 0, cap + 1)
            kept = content[:stop if stop > 0 else cap].rstrip("\n")
            mark = CUT_MARK.format(cut=len(content) - len(kept), total=len(content))
            content = f"{kept}\n{mark}"
        out.append(f"{heading}\n\n{content}\n\n")
    return "".join(out).rstrip("\n") + "\n"


def cut_notes(export, conf):
    """Cut every earlier version's notes in the export (cut_note); returns
    {path: (characters before, after)}."""
    name, base = conf["name"], conf.get("base_version")
    sizes = {}
    for v in range(1, int(conf.get("version", 1))):
        stem = instance_settings.rule_name(name, v)
        path = os.path.join(export, "notes/policy_finder", f"{stem}.md")
        if not os.path.isfile(path):
            continue
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        short = cut_note(text, stem == base)
        Path(path).write_text(short, encoding="utf-8")
        sizes[os.path.relpath(path, export)] = (len(text), len(short))
    return sizes


def write_opencode(export, conf):
    folder = os.path.join(export, OPENCODE_DIR)
    os.makedirs(os.path.join(folder, "agents"), exist_ok=True)
    with open(os.path.join(folder, "opencode.json"), "w") as f:
        json.dump(opencode_config(conf), f, indent=2)
        f.write("\n")
    shutil.copy2(prompt_files(conf)[0], os.path.join(folder, "agents", "policy-finder.md"))
    Path(folder, ".gitignore").write_text(OPENCODE_GITIGNORE)
    # the tool budget's plugin, inactive unless the runner sets PF_TOOL_BUDGET
    # (opencode_run.py --tool-budget); OpenCode loads .opencode/plugins/
    os.makedirs(os.path.join(folder, "plugins"), exist_ok=True)
    shutil.copy2(TOOL_BUDGET_PLUGIN, os.path.join(folder, "plugins", "tool-budget.js"))
    for root, _, files in os.walk(export):
        for f in files:
            if f in CONTEXT_FILES:
                os.remove(os.path.join(root, f))


def leaks(export, name, terms=()):
    """Text files that name another instance, or match one of `terms`
    (regular expressions): [(path, match)]."""
    patterns = [re.compile(term) for term in terms]
    siblings = sibling_pattern(name)
    found = []
    for root, _, files in os.walk(export):
        for f in files:
            path = os.path.join(root, f)
            try:
                if os.path.getsize(path) > SCAN_LIMIT:
                    continue
                with open(path, "rb") as handle:
                    data = handle.read()
            except OSError:
                continue
            if b"\0" in data[:8192]:
                continue
            text = data.decode("utf-8", "replace")
            rel = os.path.relpath(path, export)
            for match in set(m.group(0) for m in siblings.finditer(text)):
                if match != name:
                    found.append((rel, match))
            for pattern in patterns:
                hit = pattern.search(text)
                if hit:
                    found.append((rel, hit.group(0)))
    return sorted(found)


def _hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _snapshot(export, dirs):
    files = {}
    for d in dirs:
        for root, _, names in os.walk(os.path.join(export, d)):
            for f in names:
                path = os.path.join(root, f)
                files[os.path.relpath(path, export)] = _hash(path)
    return files


def manifest_path(exports, stem):
    return os.path.join(exports, f"{stem}{MANIFEST}")


def write_claude_agent(export, wt, conf):
    """The handover path's agent: the definition of the instance's setting as
    `.claude/agents/policy-finder.md`, the one policy-finder-host starts. Its
    mode is free (the one-change mode is the open-weight path's)."""
    mode, setting = conf.get("mode", "free"), conf.get("setting", "exp2")
    if mode != "free":
        raise ExportError(f"no agent for mode {mode} on the handover path")
    agent_path = SETTINGS[setting]["agent"]
    agent = os.path.join(export, agent_path)
    target = os.path.join(export, ".claude/agents/policy-finder.md")
    if not os.path.isfile(agent):
        raise ExportError(f"no agent definition {agent_path} in {wt}")
    if agent != target:
        # policy-finder-host starts the subagent by its frontmatter name
        text = Path(agent).read_text()
        head, sep, body = text.partition("\n---\n")
        head = re.sub(r"(?m)^name: .*$", "name: policy-finder", head, count=1)
        Path(target).write_text(head + sep + body)


def build(wt, main, exports):
    """Build `<exports>/<stem>/` from the worktree; return its path."""
    wt, main = os.path.realpath(wt), os.path.realpath(main)
    conf = instance(wt)
    name, stem = conf["name"], conf["rule_name"]
    setting = SETTINGS[conf.get("setting", "exp2")]
    export = os.path.join(exports, stem)
    _rm(export)
    shutil.copytree(
        wt, export, symlinks=False, ignore=shutil.ignore_patterns(".git")
    )
    open_weight = instance_settings.open_weight(conf)
    if open_weight:
        # the open-weight path's own prompts; no .claude/ (write_agent_dir)
        write_opencode(export, conf)
        _rm(os.path.join(export, ".claude"))
        write_agent_dir(export, conf)
    else:
        write_claude_agent(export, wt, conf)
    for pattern in setting["agent_data"]:
        base = os.path.dirname(pattern)
        source_dir = os.path.join(main, base)
        if not os.path.isdir(source_dir):
            raise ExportError(f"no {source_dir}: fetch it (docs/large_files.md)")
        matched = [
            f for f in sorted(os.listdir(source_dir))
            if fnmatch.fnmatch(os.path.join(base, f), pattern)
            and os.path.isfile(os.path.join(source_dir, f))
        ]
        if not matched:
            raise ExportError(f"no file in the main checkout matches {pattern}")
        os.makedirs(os.path.join(export, base), exist_ok=True)
        for f in matched:
            shutil.copy2(os.path.join(source_dir, f), os.path.join(export, base, f))
    _prune(export, name, setting["deny"])
    if open_weight:
        cut_notes(export, conf)
        slim_sweep_files(export)
    found = leaks(export, name, setting.get("leak_terms", ()))
    if found:
        listing = ", ".join(f"{p} ({n})" for p, n in found[:20])
        raise ExportError(
            f"the export of {stem} names other instances or its opponents: {listing}"
        )
    dirs = write_dirs(name, stem)
    for d in dirs:
        os.makedirs(os.path.join(export, d), exist_ok=True)
    with open(manifest_path(exports, stem), "w") as f:
        json.dump({"name": name, "stem": stem, "files": _snapshot(export, dirs)}, f,
                  indent=1)
    return export


def collect(wt, exports):
    """Copy the version's write paths back into the worktree; return strays.

    A stray is a file in the write folders, other than the version's rule,
    notes and scripts folder, that is new, changed or gone since the build.
    """
    wt = os.path.realpath(wt)
    conf = instance(wt)
    name, stem = conf["name"], conf["rule_name"]
    export = os.path.join(exports, stem)
    with open(manifest_path(exports, stem)) as f:
        before = json.load(f)["files"]
    after = _snapshot(export, write_dirs(name, stem))
    rule, notes, scripts = write_paths(name, stem)

    def own(rel):
        return rel in (rule, notes) or rel.startswith(scripts + "/")

    strays = sorted(
        rel for rel in set(before) | set(after)
        if before.get(rel) != after.get(rel) and not own(rel)
    )
    for rel in (rule, notes):
        source = os.path.join(export, rel)
        if os.path.isfile(source):
            os.makedirs(os.path.dirname(os.path.join(wt, rel)), exist_ok=True)
            shutil.copy2(source, os.path.join(wt, rel))
    source = os.path.join(export, scripts)
    if os.path.isdir(source):
        target = os.path.join(wt, scripts)
        _rm(target)
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    return strays


def remove(exports, stem):
    _rm(os.path.join(exports, stem))
    _rm(manifest_path(exports, stem))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("worktree")
    b.add_argument("main")
    b.add_argument("exports")
    c = sub.add_parser("collect")
    c.add_argument("worktree")
    c.add_argument("exports")
    args = ap.parse_args()
    try:
        if args.cmd == "build":
            print(build(args.worktree, args.main, args.exports))
        else:
            strays = collect(args.worktree, args.exports)
            for s in strays:
                print(f"outside the write paths: {s}", file=sys.stderr)
            sys.exit(1 if strays else 0)
    except ExportError as e:
        sys.exit(f"FAIL: {e}")


if __name__ == "__main__":
    main()

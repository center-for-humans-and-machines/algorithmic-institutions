"""A model's engine start (KV cache planning, layout, kernel block mapping, one
generated token) on one GPU, with random weights of a model cut to a few
layers: what a full start shows only after loading every weight.

The cut model is the real repository (its code, tokenizer and quantisation
config, by symlink) with config.json changed: the text model's first
`--layers` layers in the real pattern, and `--heads` attention and
linear-attention heads, the per-GPU count of the real tensor parallel size,
so that per-GPU state and page sizes (and so vLLM's block size) come out as
in the real server. Each variant runs in its own process:

    python3 engine_check.py <snapshot> <work dir> --heads 12 \
        --variant 'name' '<env JSON>' '<engine kwargs JSON>' ... -- <vllm serve args>

Prints ENGINE OK <variant> or ENGINE FAILED <variant>: <last error line>.
Exits 1 if the first variant fails.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def cut_model(snapshot, out, layers, heads):
    """The repository with a config of `layers` layers and `heads` heads."""
    out.mkdir(parents=True, exist_ok=True)
    for f in Path(snapshot).iterdir():
        skip = ("config.json", "model.safetensors.index.json")
        if f.suffix == ".safetensors" or f.name in skip:
            continue
        link = out / f.name
        if not link.exists():
            link.symlink_to(f)
    cfg = json.loads((Path(snapshot) / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    text["num_hidden_layers"] = layers
    # the real lists are 1-based layer numbers; keep those within the cut
    lin = text.get("linear_attn_config") or {}
    for key in ("kda_layers", "full_attn_layers"):
        if key in lin:
            lin[key] = [i for i in lin[key] if i <= layers]
    dsa = text.get("dsa_config") or {}
    if "dsa_layers" in dsa:
        dsa["dsa_layers"] = [i for i in dsa["dsa_layers"] if i <= layers]
    if heads:
        if lin:
            lin["num_heads"] = heads
        # head_dim as the real model derives it (hidden / its heads), not
        # from the cut head count (a config check wants it even)
        text.setdefault("head_dim",
                        text["hidden_size"] // text["num_attention_heads"])
        text["num_attention_heads"] = heads
        text["num_key_value_heads"] = heads
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"cut model: {layers} layers, kda {lin.get('kda_layers')}, "
          f"full attention {lin.get('full_attn_layers')}, heads {heads}", flush=True)


RUN = r"""
import json, sys
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

model, kwargs, argv = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--model", model, *argv])
fields = EngineArgs.__dataclass_fields__
engine = {k: v for k, v in vars(args).items() if k in fields and k != "model"}
engine.update({"load_format": "dummy", "enforce_eager": True})
engine.update(kwargs)  # a variant may override both (enforce_eager False: graphs)

# ENGINE_AGENTS=<agents>,<seconds>: staggered agents on the async engine, as
# a server sees them: each extends its own context turn by turn (its output
# and 500-4000 new tokens), pausing 0-3 s between turns, so prefills of some
# interleave with decodes of others; stops at the deadline or on an error.
import os
if os.environ.get("ENGINE_AGENTS"):
    import asyncio, random, time
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    n, seconds = (int(x) for x in os.environ["ENGINE_AGENTS"].split(","))
    stats = {"turns": 0, "prompt": 0, "cached": 0, "generated": 0, "longest": 0}

    async def agent(eng, i, deadline):
        rng = random.Random(i)
        ctx = [rng.randrange(1000, 150000) for _ in range(rng.randrange(13000, 80000))]
        turn = 0
        while time.time() < deadline:
            params = SamplingParams(max_tokens=rng.randrange(50, 700), ignore_eos=True)
            final = None
            async for out in eng.generate({"prompt_token_ids": list(ctx)}, params,
                                          f"a{i}-t{turn}"):
                final = out
            stats["turns"] += 1
            stats["prompt"] += len(ctx)
            stats["cached"] += final.num_cached_tokens or 0
            stats["generated"] += len(final.outputs[0].token_ids)
            ctx.extend(final.outputs[0].token_ids)
            ctx.extend(rng.randrange(1000, 150000)
                       for _ in range(rng.randrange(500, 4000)))
            stats["longest"] = max(stats["longest"], len(ctx))
            turn += 1
            await asyncio.sleep(rng.uniform(0, 3))

    async def report(t0, deadline):
        while time.time() < deadline:
            await asyncio.sleep(60)
            print(f"agents at {time.time() - t0:.0f} s: {json.dumps(stats)}",
                  flush=True)

    async def main():
        eng = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model, **engine))
        t0 = time.time()
        deadline = t0 + seconds
        try:
            await asyncio.gather(report(t0, deadline),
                                 *(agent(eng, i, deadline) for i in range(n)))
        except Exception as e:
            print(f"ENGINE DEAD after {time.time() - t0:.0f} s: "
                  f"{type(e).__name__}: {e}", flush=True)
            raise
        finally:
            print(f"agents done after {time.time() - t0:.0f} s: {json.dumps(stats)}",
                  flush=True)
            eng.shutdown()

    asyncio.run(main())
    sys.exit(0)

llm = LLM(model=model, **engine)
out = llm.generate(["Hello"], SamplingParams(max_tokens=2))
print("generated", repr(out[0].outputs[0].text), flush=True)

# ENGINE_LOAD=<rounds>,<sequences>: an agent-like load. Every sequence has a
# long context (13k to 80k tokens, not block-aligned) and each round extends
# its previous prompt and output by a few thousand tokens, so prefix-cache
# hits, chunked prefills and decodes run in the same batches.
import os, random
load = os.environ.get("ENGINE_LOAD")
if load:
    rounds, n = (int(x) for x in load.split(","))
    rng = random.Random(0)
    prompts = [[rng.randrange(1000, 150000)
                for _ in range(rng.randrange(13000, 80000))] for _ in range(n)]
    import time
    for r in range(rounds):
        t0 = time.time()
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                            SamplingParams(max_tokens=rng.randrange(50, 700),
                                           ignore_eos=True))
        dt = time.time() - t0
        prompt = sum(len(p) for p in prompts)
        cached = sum(o.num_cached_tokens or 0 for o in outs)
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        print(f"load round {r + 1} timing: {dt:.1f} s, prompt {prompt} tokens "
              f"({cached} cached, {prompt - cached} computed: "
              f"{(prompt - cached) / dt:.0f} computed prompt tokens/s), "
              f"{gen} generated", flush=True)
        for p, o in zip(prompts, outs):
            p.extend(o.outputs[0].token_ids)
            extra = rng.randrange(500, 4000)
            p.extend(rng.randrange(1000, 150000) for _ in range(extra))
        print(f"load round {r + 1}/{rounds}: {n} sequences, contexts up to "
              f"{max(len(p) for p in prompts)} tokens", flush=True)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("work", type=Path)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=0)
    ap.add_argument("--variant", nargs=3, action="append", required=True,
                    metavar=("NAME", "ENV", "KWARGS"))
    argv = sys.argv[1:]
    serve = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    model = a.work / "model"
    cut_model(a.snapshot, model, a.layers, a.heads)
    first_ok = None
    for name, env, kwargs in a.variant:
        print(f"== variant {name}: env {env}, kwargs {kwargs}", flush=True)
        log = a.work / f"{name}.log"
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "-c", RUN, str(model), kwargs, *serve],
                                env={**os.environ, **json.loads(env)},
                                stdout=f, stderr=subprocess.STDOUT).returncode
        lines = log.read_text().splitlines()
        info = [ln for ln in lines if any(k in ln for k in (
            "block size", "KV cache layout", "Padding mamba", "kv lcm block",
            "GPU KV cache size", "generated", "load round", "Assertion",
            "device-side assert", "agents ", "ENGINE DEAD"))]
        for ln in info[-6:]:
            print("   ", ln[-230:])
        if rc == 0:
            print(f"ENGINE OK {name}", flush=True)
        else:
            errs = [ln for ln in lines if "Error" in ln or "error" in ln]
            print(f"ENGINE FAILED {name}: {(errs or lines or ['?'])[-1][-300:]}",
                  flush=True)
        if first_ok is None:
            first_ok = rc == 0
    return 0 if first_ok else 1


if __name__ == "__main__":
    sys.exit(main())

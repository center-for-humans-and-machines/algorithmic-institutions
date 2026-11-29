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
engine.update(kwargs, load_format="dummy", enforce_eager=True)
llm = LLM(model=model, **engine)
out = llm.generate(["Hello"], SamplingParams(max_tokens=2))
print("generated", repr(out[0].outputs[0].text), flush=True)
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
            "GPU KV cache size", "generated"))]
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

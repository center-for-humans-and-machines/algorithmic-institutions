"""Ask a model on OpenRouter to write the rule in prompt.txt in words.

    python sample.py <env file with OPENROUTER_API_KEY> <seed> [model] [temperature]

Prints a JSON line with the model, provider, seed and text. The ten texts for the
selected two-group rule (seeds 1 to 10, temperature 0.7, z-ai/glm-5.3, high
reasoning effort) are in
docs/reports/labeling/glm53-ext-2026-12-31/rule_in_words_sample.jsonl.
"""

import json
import sys
import urllib.request
from pathlib import Path

env = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip("\"'")
seed = int(sys.argv[2])
model = sys.argv[3] if len(sys.argv) > 3 else "z-ai/glm-5.3"
temperature = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7
body = {
    "model": model,
    "messages": [
        {"role": "user", "content": (Path(__file__).parent / "prompt.txt").read_text()}
    ],
    "temperature": temperature,
    "seed": seed,
    "max_tokens": 16384,
    "reasoning": {"effort": "high"},
}
request = urllib.request.Request(
    "https://openrouter.ai/api/v1/chat/completions",
    json.dumps(body).encode(),
    {
        "Authorization": "Bearer " + env["OPENROUTER_API_KEY"],
        "Content-Type": "application/json",
    },
)
reply = json.loads(urllib.request.urlopen(request, timeout=600).read().decode())
print(
    json.dumps(
        {
            "model": reply.get("model"),
            "provider": reply.get("provider"),
            "seed": seed,
            "temperature": temperature,
            "text": reply["choices"][0]["message"].get("content"),
        }
    )
)

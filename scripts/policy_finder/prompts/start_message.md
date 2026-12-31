<!-- Block E: the start message. Printed in the supplement with the prompts; sent by the pipeline (`pipeline.py`), not part of the definition. -->

## Start message

The session opens with one user message: "Design your rule." for a first version (every zero-shot rule), and "Design version k of your rule." for version k of a one-change chain (k ≥ 2; version 1 is the seed rule, which no agent writes).

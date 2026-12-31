# The policy finder's winning rules

The final runs of the policy finder (GLM-5.3, extended one-change run of 2026-12-26 on
DAIS; `docs/data_provenance.md`) selected one rule per setting. This note says what each
rule does, what it reads, how it was scored and how to play it.

| | two groups (experiment 2) | one group (experiment 1) |
|---|---|---|
| rule | `pfoc-exp2-glm53-high-ext-1-v19` | `pfoc-exp1-glm53-high-ext-20-v20` |
| use | goes to the human experiment | Supplementary Information only |
| rule file | `configs/managers/rule_based/pfoc-exp2-glm53-high-ext-1-v19.yml` | `configs/managers/rule_based/pfoc-exp1-glm53-high-ext-20-v20.yml` |
| values | `configs/managers/rule_based/params/pfoc-exp2-glm53-high-ext-1-v19_best.json` | `configs/managers/rule_based/params/pfoc-exp1-glm53-high-ext-20-v20_best.json` |
| sim that reproduces the score | `configs/simulation/manager_testing/31_LEVIN_pfoc_exp2_winner_reeval.yml` | `configs/simulation/manager_testing/32_EXP1_pfoc_exp1_winner_reeval.yml` |
| re-evaluated score | 73.05 +- 0.29 | 653.87 +- 0.19 |
| never punishing, same seeds | 60.62 +- 0.25 | 588.21 +- 0.22 |

Test: `src/aimanager/tests/test_winning_rules.py`.

## How a rule runs (both rules)

A rule-based manager is a config, not code: the rule YAML (its parameters, the ranges its
sweep searched, and `code`) plus the values of its parameters. `src/aimanager/manager/rule.py`
documents the schema and the inputs (`RULE_INPUTS`, `SETTINGS`); `RuleBasedManager` in
`src/aimanager/manager/api_manager.py` runs it. What holds for both rules:

- **When.** Rounds are numbered 0 to 23 (24 rounds). The manager punishes round t after
  all contributions of round t are in and before any punishment of round t; the rule runs
  once per round, round 0 included.
- **What it sees.** The raw history of every player up to and including round t: `c`
  (contribution 0-20), `valid` (1 if the player contributed, 0 if timed out), `p`
  (punishment charged in rounds 0 to t-1), in experiment 2 also `in_group` (1 where the
  player was in this manager's group in that round), and `t`. Each is a float tensor
  `[B, A, t+1]` (`p`: `[B, A, t]`) over episodes B, players A and rounds; `t` is a
  number. A player keeps its index for the whole game.
- **What it returns.** One raw number per player. The manager then clamps it to [0, 30]
  and casts it to an integer, which truncates: 7.9 becomes 7, 0.96 becomes 0. In a two-group
  game it runs the rule once for each group it manages and gives each player the value of
  the run for the group the player is in now; a player of the other group gets nothing from
  this manager.
- **Timeouts.** The environment charges no punishment to a player who timed out in round
  t, whatever the rule computes. In experiment 1, `rule_inputs` also reads a timed-out
  player's contribution as 0; in experiment 2 the rule sees the recorded value (the sims
  record 0: `timeout_contribution: 0`).
- **Randomness.** None: the same history always gives the same punishments.

## Two groups: `pfoc-exp2-glm53-high-ext-1-v19`

Scored against the human-like punisher clone `ah` running the other group, on Levin's
stack (`24_LEVIN_*`: contribution, timeout and switching clones of experiment 2; 2 groups
of 4, 8 players, group switching every 4 rounds).

### What it does, round by round

1. **Target.** Take the contributions of the last four rounds, t-3 to t (fewer in rounds 0
   to 2), of every player who was in this manager's group in that round and contributed
   (not timed out). Their mean is `m`; with no such player-round `m` is 0. The target is
   `(1 - pull) * m + pull * norm`: the group's own recent level, pulled towards `norm`.
   With the values below, a group mean of 0, 5, 10, 15 or 20 gives a target of 2.66, 6.18,
   9.70, 13.22 or 16.74.
2. **Shortfall.** Each player's shortfall is how far this round's contribution lies below
   the target (0 if at or above it).
3. **Punishment.** `slope * shortfall + dose * phase * shortfall / 20`, where `phase`
   falls linearly from 1 in round 0 to 0 in round `taper` (13) and stays 0. So the rate per
   point of shortfall is 5.93 in round 0, 4.14 in round 4, 2.35 in round 8, 0.57 in round 12
   and 0.12 from round 13 on. Early, a shortfall of 5.1 points or more reaches the cap of 30;
   from round 13 on, a shortfall below 8.34 points rounds down to 0, so late punishment is
   rare and small.
4. **Truce.** In rounds 3, 7, 11, 15, 19 and 23 (t mod 4 = 3), the last round of each
   block of four, after which players decide whether to switch groups, nobody is punished.

Per point of shortfall, raw (before the cap and the truncation):

| round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 to 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rate | 5.93 | 5.48 | 5.03 | 0 | 4.14 | 3.69 | 3.25 | 0 | 2.35 | 1.91 | 1.46 | 0 | 0.57 | 0.12 (0 in 15, 19, 23) |

### Parameters

| name | value | meaning |
|---|---|---|
| `norm` | 9 | contribution level the target is pulled towards (int) |
| `slope` | 0.11995395017079279 | punishment points per point of shortfall, every round |
| `dose` | 116.10852649472508 | opening burst: extra points per point of shortfall, divided by 20, at full strength in round 0 |
| `taper` | 13 | round by which the burst has fallen linearly to zero (int) |
| `pull` | 0.295970460811285 | weight of `norm` in the target (0: the group's own mean, 1: `norm`) |

The values are the Gaussian-process peak of the version's sweep (`best` of its final
run's `sweep.json`), the point the final run and the re-evaluation played. Searched
ranges (`sweep_config`): norm 9-12, slope 0.05-0.35 (log), dose 60-122, taper 9-13,
pull 0.05-0.7.

### What it reads

`c`, `valid` and `in_group` of the last four rounds (t-3 to t), this round's `c` and `t`.
It does not read `p` (past punishments) and nothing of the other group: `in_group`
restricts the mean to this manager's group, round by round, so a player who has left still
counts for the rounds it was in the group, and a newcomer counts only from its first round
here. The shortfall is computed for every player, but only the players in the group now are
punished by this manager. A timed-out player is left out of the mean (`valid`) and, through
the environment, not punished; its recorded contribution does not matter.

## One group: `pfoc-exp1-glm53-high-ext-20-v20`

Scored alone with experiment 1's clones (21/22 v4 contribution and timeout clones; one
group of 4, no switching), by experiment 1's average payoff.

### What it does, round by round

1. **Norm.** A player who contributes below `threshold` (18) has a shortfall
   `threshold - c`; a player at 18 or above is never punished.
2. **Deep surcharge.** A contribution below `deep_cut` (8) is a deep shortfall; the rule
   adds `deep_boost * fl * ((deep_cut - c) / deep_cut)^2`, which grows with the square of the
   deep shortfall, up to `deep_boost * fl` at c = 0. `fl` front-loads it: 1.75 in round 0,
   falling as `1 + 0.75 * ((11 - t) / 11)^2` to 1 in round 11.
3. **Maintenance.** `slope * tp * shortfall`, with `tp` = 1 through round 7, then 0.75,
   0.5 and 0.25 in rounds 8, 9 and 10.
4. **Endgame.** From round 11 on (the last `last_rounds` = 13 rounds) nobody is punished.
5. A timed-out player is not punished (the code multiplies by `valid`).

The rule hard-codes a 24-round game (`24 - t - last_rounds`).

Punishment points (after the cap and the truncation) by round and contribution:

| round | c = 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 | 18 to 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 30 | 29 | 18 | 11 | 7 | 6 | 4 | 3 | 1 | 0 | 0 |
| 4 | 30 | 25 | 16 | 10 | 7 | 6 | 4 | 3 | 1 | 0 | 0 |
| 7 | 30 | 23 | 15 | 10 | 7 | 6 | 4 | 3 | 1 | 0 | 0 |
| 8 | 28 | 19 | 12 | 8 | 5 | 4 | 3 | 2 | 1 | 0 | 0 |
| 9 | 24 | 16 | 9 | 5 | 3 | 3 | 2 | 1 | 0 | 0 | 0 |
| 10 | 20 | 12 | 7 | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| 11 to 23 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Parameters

| name | value | meaning |
|---|---|---|
| `threshold` | 18 | contribution norm; a valid player is punished only below it (int) |
| `slope` | 0.7924968665104696 | points per point of shortfall below the norm at full strength (through round 7) |
| `last_rounds` | 13 | number of final rounds without punishment (int): rounds 11 to 23 |
| `deep_cut` | 8 | contribution below which a shortfall counts as deep, capped at the norm (int) |
| `deep_boost` | 16.847289108779673 | surcharge at c = 0 before the front-load |

Searched ranges: threshold 15-19, slope 0.5-1.4, last_rounds 8-13, deep_cut 4-8,
deep_boost 4-20. Values: the GP peak, as above.

### What it reads

This round's `c` and `valid`, and `t`; nothing of earlier rounds, and not `p`.

## Score and references

Each campaign selected the version with the highest recorded score (its final run: the
GP peak, 2000 episodes on seed 1000). `infra/dais/reevaluate.py` then played every
version's GP peak on common fresh seeds: 100000 + 2j for slice j, slices of 2000 episodes
(15 slices in experiment 2, 45 in experiment 1), with fixed reference managers on the same
seeds.

| | recorded (final run) | re-evaluated | references on the same seeds |
|---|---|---|---|
| exp2 v19 | 71.58 +- 1.10 | 73.05 +- 0.29 (30,000 episodes) | never punishing 60.62, `ah` 56.37, `levin_sigmoid` 69.42, `thr9_p10` 60.96, `pf-20261008-3-v6` (the earlier proprietary-model winner) 72.32 |
| exp1 v20 | 654.51 +- 1.28 | 653.87 +- 0.19 (90,000 episodes) | never punishing 588.21, human-like manager clone 548.62 (own seeds), deployed RL manager 656.43 +- 0.18 (own seeds) |

The score in experiment 2 is definition 4 of #226: the mean common pool per round,
1.6 * sum(c) - sum(p), of the rule's group, in games against `ah` (empty group-rounds count
0). In experiment 1 it is the average payoff: per round the mean payoff of the valid players,
summed over the 24 rounds. The re-evaluations are jobs 1194510 (exp2) and 1202268 (exp1,
the final one; chain 5 of that run was cut on 2026-12-31). The RL reference is
`run_folders/rl-reference-exp1-2026-12-31` (job 1252677); the RL manager and the human-like
clone punish unbatched and so play their own seeds.

**Reproduced on 2026-12-31** with the sim configs of this repo (DAIS job 1253137, partition
`small`, the sim image `algoinst.sif`): the whole sims gave 73.0469 +- 0.2880 (exp2) and
653.8650 +- 0.1933 (exp1); split into the re-evaluation's slices, every slice equals the
re-evaluation's to 1e-5 (15 of 15, 45 of 45). A whole sim takes 3 minutes (exp2) and 2
minutes (exp1) on one CPU thread.

```bash
python -m aimanager simulate configs/simulation/manager_testing/31_LEVIN_pfoc_exp2_winner_reeval.yml
python -m aimanager simulate configs/simulation/manager_testing/32_EXP1_pfoc_exp1_winner_reeval.yml
# the score: plots/simulation/<config name>/sweep.json, points[0].pool and pool_se
```

The models they read are not in git: `python scripts/fetch_large_files.py 'artifacts/*'`
(`docs/large_files.md`).

### How the two-group rule's sweep ranges were chosen

The sweep of every version plays the same 256 design points in the unit cube (scrambled
Sobol sequence with fixed seed 0, `rule.py` `SOBOL_SEED`) on the same games (sweep seed
42), and every final run uses seed 1000. The agent of v19 found this and chose its ranges
with it in mind: its note says that a fixed design point, s217, sweeps high in every version
(78.71 in v15, 79.04 in v18) while its fresh value is 71.1 to 71.6, and that it re-centred
the ranges so that such points land on settings it expected to do well ("this is
deliberate", note, Change). This can lift the sweep's and the final run's numbers of a
version, which decided the selection. The re-evaluated score is not affected: it plays the
selected values on seeds no sweep or final run used, and at 73.05 it lies above the
recorded 71.58.

## Using a rule as a manager

In a sim config, under `managers:`, with the values from the JSON (`params:` also takes the
values inline):

```yaml
managers:
  pf_exp2:
    type: rule_based
    rule: configs/managers/rule_based/pfoc-exp2-glm53-high-ext-1-v19.yml
    params: configs/managers/rule_based/params/pfoc-exp2-glm53-high-ext-1-v19_best.json
  pf_exp1:
    type: rule_based
    rule: configs/managers/rule_based/pfoc-exp1-glm53-high-ext-20-v20.yml
    params: configs/managers/rule_based/params/pfoc-exp1-glm53-high-ext-20-v20_best.json
    setting: exp1          # one group of 4; without it the rule is read as exp2
```

A two-group sim puts managers in groups with `pairings:` (`group_0`, `group_1`), as in
`31_LEVIN_pfoc_exp2_winner_reeval.yml`; `episode_batch_size` up to 20000 runs it batched.

Outside the simulator, `RuleBasedManager(rule=..., params=..., setting=...)` gives the
punishments of the latest round from the round history:
`get_punishments(rounds)` takes one dict per round so far, each with `contribution` (one
per player), `contribution_valid`, `punishment` (as charged; the current round's is not
used), `agent_group` (0 or 1 per player) and `round`, and returns the integer punishment
of every player for the last round (a player of a group this manager does not run must be
ignored by the caller; `MultiManager` does this). `batched_punish` is the same from the
environment's per-round state. `src/aimanager/tests/test_rule_config.py`
(`test_episode_path_matches_batched`) shows that both give the same.

## For a live experiment

- Punishments are integers 0 to 30: clamp, then truncate (not round).
- Round numbering starts at 0. The two-group rule's truce falls in rounds 3, 7, 11, 15,
  19 and 23 (the fourth, eighth, ... round when counting from 1); its burst is gone from
  round 13 (the fourteenth). The one-group rule punishes only in rounds 0 to 10.
- Round 0 is punished at full strength: the two-group rule's target is built from round 0's
  own contributions alone, and in rounds 1 and 2 from two and three rounds.
- The punishment of round t uses round t's contributions, so the manager must wait for all
  of them (or their timeouts).
- The two-group rule reads only its own group (`in_group` per round) and needs each
  player's group in each of the last four rounds; it does not depend on what the other
  group's manager does except through who is in its group.
- A timed-out player: left out of the two-group rule's mean, and punished by neither rule
  (the environment charges 0; keep that in the live game).
- The rules were tuned against clones, not people: the two-group rule against `ah` running
  the other group, the one-group rule against experiment 1's clones.

## Raw files

| | two groups | one group |
|---|---|---|
| run folder on DAIS | `/dais/fs/scratch/levinb/policy-finder-agents/run_folders/glm53-ext-oc20x20-exp2-2026-12-26/` | `.../run_folders/glm53-ext-oc20x20-exp1-2026-12-26/` |
| version folder (rule, note, sweep, final run, agent traces) | `chains/pfoc-exp2-glm53-high-ext-1/versions/pfoc-exp2-glm53-high-ext-1-v19/` | `chains/pfoc-exp1-glm53-high-ext-20/versions/pfoc-exp1-glm53-high-ext-20-v20/` |
| working folder | `worktrees/pfoc-exp2-glm53-high-ext-1/` | `worktrees/pfoc-exp1-glm53-high-ext-20/` |
| agent's note | `notes/policy_finder/pfoc-exp2-glm53-high-ext-1-v19.md` (in both) | `notes/policy_finder/pfoc-exp1-glm53-high-ext-20-v20.md` |
| re-evaluation | `reevaluate/dais-one-change-exp2/` | `reevaluate/dais-one-change-exp1/` |
| on S3 | `s3://chm-algorithmic-institutions/policy_finder/runs/glm53-ext-oc20x20-exp2-2026-12-26/` | `.../runs/glm53-ext-oc20x20-exp1-2026-12-26/` |

What of it is on S3: `docs/data_provenance.md`.

Checksums (sha256). The rule files in this repo are byte-identical to the version folders'
`rule/<stem>.yml` and to the working folders' `configs/managers/rule_based/<stem>.yml`
(checked 2026-12-31). The params JSONs were written from `best` of the final run's
`sweep.json`; their values equal it and the final run config's GP-peak entry exactly.

| file | sha256 |
|---|---|
| `pfoc-exp2-glm53-high-ext-1-v19.yml` | `3277d219ad95557f4e3d1898ab0b3358a7ae9371e527f2e71273e008e48f9dfd` |
| v19 final run `sims/sweep/final/sweep.json` | `cf3894d7483a3311772960ab4303e1684c91254ee29de4ee844ae2589f575877` |
| v19 final run config `sims/configs/..._sweep_final.yml` | `0e5b98becdbae05e76d11991bb8ef66ccaa54b5e7c575477c320806bd66cd80b` |
| `pfoc-exp1-glm53-high-ext-20-v20.yml` | `afdcffdd86e735859426067934a94d242f1fb057a3906b5c50542e908235bc47` |
| v20 final run `sims/sweep/final/sweep.json` | `c605ba9cfec28951fe5f2cd5b2534ab82cad121a5a287938a77eec34c2040d67` |
| v20 final run config | `264dd59bd0ce433f3babf2f5bdce8d01acbe10bc01f545d5d716e1f5e2123513` |

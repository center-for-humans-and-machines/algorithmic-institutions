<!-- Block B1: the one-group setting (experiment 1). Inserted at {{setting}} in core.md. -->

## The game

Four players form one group with one manager and play 24 rounds (t = 0 to 23); nobody joins or leaves. Each round every player receives 20 points and contributes 0–20 of them to the group's pool. The manager then deals each player a punishment of 0–30 points, deducted from both that player's payoff and the pool. A player who times out contributes nothing, cannot be punished and takes no part in that round's pool. A valid player's payoff in a round is `20 - c - p + (1.6 * sum(c) - sum(p)) / n`, the sums and n over the round's valid players.

The score is the average payoff: per round the mean payoff of the valid players (0 if all timed out), summed over the 24 rounds and averaged over the games. Punishment costs twice, the punished player's points and the pool's, so it pays only through the contributions it brings later.

The code sees every player:

| Input | Shape | Meaning |
|---|---|---|
| `c` | [games, 4, t+1] | contribution, 0–20 (0 if timed out) |
| `valid` | [games, 4, t+1] | 1 if the player contributed, 0 if it timed out |
| `p` | [games, 4, t] | punishment charged in earlier rounds |
| `t` | scalar | the current round |

A timed-out player's punishment is dropped.

The evidence is the human pilots, groups of four over 8 or 16 rounds managed by a human or by a rule with random parameters, and reference simulations of the artificial humans over 24 rounds under `zero`, a manager that never punishes, and `humanlike`, a model of the pilots' human managers. Questions worth asking include how contributions respond to punishment and change toward the end, how players respond to each other and to timeouts, and what the human managers' punishments cost or gained them.

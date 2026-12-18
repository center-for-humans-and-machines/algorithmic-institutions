<!-- Block B1: the one-group setting (experiment 1). Inserted at {{setting}} in core.md. -->

## The game

Four players form one group with one manager and play 24 rounds (t = 0 to 23); nobody joins or leaves. Each round every player receives 20 points and contributes 0–20 of them to the group's pool. The manager then deals each player a punishment of 0–30 points, deducted from both that player's payoff and the pool. A player who times out contributes nothing, cannot be punished and takes no part in that round's pool. A valid player's payoff in a round is `20 - c - p + (1.6 * sum(c) - sum(p)) / n`, the sums and n over the round's valid players.

The score is the average payoff: per round the mean payoff of the valid players (0 if all timed out), summed over the 24 rounds and averaged over the games. Punishment costs twice: it is deducted from the punished player's payoff and from the pool.

The code sees every player:

| Input | Shape | Meaning |
|---|---|---|
| `c` | [games, 4, t+1] | contribution, 0–20 (0 if timed out) |
| `valid` | [games, 4, t+1] | 1 if the player contributed, 0 if it timed out |
| `p` | [games, 4, t] | punishment charged in earlier rounds |
| `t` | scalar | the current round |

A timed-out player's punishment is dropped.

The evidence is the human pilots, groups of four over 8 or 16 rounds managed by a human or by a rule with random parameters, and reference simulations: 24-round games of the artificial humans, the players your rule is scored on, under `zero`, a manager that never punishes, and under `humanlike`, a model of the pilots' human managers.

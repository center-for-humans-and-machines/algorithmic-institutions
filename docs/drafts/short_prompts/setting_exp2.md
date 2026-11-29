<!-- Block B2: the two-group setting with switching (experiment 2). Inserted at {{setting}} in core.md. -->

## The game

Eight players form two groups of four, each with its own manager, and play 24 rounds (t = 0 to 23). Each round every player receives 20 points and contributes 0–20 of them to the group's pool. The manager then deals each member a punishment of 0–30 points, deducted from both that player's account and the pool. The pool, 1.6 times the contributions minus the punishments, is shared equally among the members who contributed. A player who times out contributes 0, is not punished and gets no share. After the 4th, 8th, 12th, 16th and 20th rounds (t = 3, 7, 11, 15, 19) players may switch groups, so a group can hold 0 to 8 players.

Your rule manages one group; `ah`, a model of the human managers, manages the other. The score is your group's common pool per round (0 when the group is empty), averaged over the rounds and the games.

The code sees every player of both groups:

| Input | Shape | Meaning |
|---|---|---|
| `c` | [games, 8, t+1] | contribution, 0–20 (0 if timed out) |
| `valid` | [games, 8, t+1] | 1 if the player contributed, 0 if it timed out |
| `p` | [games, 8, t] | punishment charged in earlier rounds, by either manager |
| `in_group` | [games, 8, t+1] | 1 if the player was in your group |
| `t` | scalar | the current round |

Only the punishments of your group's members are applied.

The evidence is the human experiments, 50 games with people as contributors and managers (each game is stored twice with the group labels swapped; keep one copy), and reference simulations of the artificial humans under `ah` against `zero`, a manager that never punishes. Questions worth asking include how contributions respond to punishment and change around the switches, what makes players leave a group, and what the human managers did.

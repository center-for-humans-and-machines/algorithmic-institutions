# Box: the rule the loop arrived at

> **The rule the loop arrived at: two groups (experiment 2, `pfoc-exp2-glm53-high-ext-1-v19`).** After the members of its group have contributed in a round, the manager sets a target: the mean contribution of its group over the last 4 rounds (counting only rounds in which a player was in the group and contributed), moved 30% of the way towards 9 points. A group mean of 0, 5, 10, 15, 20 points gives a target of 2.66, 6.18, 9.70, 13.22, 16.74. Each member below the target is punished in proportion to the shortfall: 5.93 points per point of shortfall in the first round, falling evenly to 0.12 by round 14 and staying there, so a shortfall of 5.1 points already reaches the cap of 30 in the first round, while late in the game only shortfalls of 8.3 points or more are punished at all. In the last round of every block of four (rounds 4, 8, 12, 16, 20 and 24 of 24), after which players may switch groups, nobody is punished.

> **The rule the loop arrived at: one group (experiment 1, `pfoc-exp1-glm53-high-ext-20-v20`).** A player who contributes less than 18 points is punished; one at 18 or above never is. The punishment is 0.79 points per point below 18, plus a surcharge for contributions below 8 that grows with the square of the gap, up to 16.8 points for a contribution of 0 (29.5 in the first round, where it is largest). The per-point part is at full strength through round 8, falls to 75%, 50% and 25% in rounds 9 to 11, and in the last 13 rounds (from round 12 of 24) nobody is punished. A contribution of 0 costs 30 points in the first round (the cap), of 8 costs 7, of 16 costs 1.

Rounds are counted from 1 here; the code and `docs/handover/winning_rules.md` count from 0. Punishment is capped at 30 points and rounded down to a whole number.

| Setting | Parameter | Value | Searched | Definition (the agent's) |
|---|---|---|---|---|
| two-group setting | norm | 9 | 9 to 12 | contribution ceiling; one end of the punishment target's blend, reached when pull = 1 |
| two-group setting | slope | 0.12 | 0.05 to 0.35 (log) | punishment points dealt per point of contribution shortfall below the ratcheting target |
| two-group setting | dose | 116 | 60 to 122 | opening burst; extra punishment points dealt to a member per point of shortfall below the target, measured on the fixed 0-20 contribution scale, decaying linearly to zero by round taper |
| two-group setting | taper | 13 | 9 to 13 | round by which the opening dose has decayed linearly back to zero |
| two-group setting | pull | 0.296 | 0.05 to 0.7 | target-climb weight; the punishment target is the blend (1-pull)*m + pull*norm between the group's trailing 4-round mean contribution over contributing member-rounds only (m) and the ceiling norm, so pull = 0 hugs the group's own mean, 0.5 is the fixed midpoint of the earlier versions and 1 is the fixed ceiling |
| one-group setting | threshold | 18 | 15 to 19 | contribution norm; a valid player is punished only below it |
| one-group setting | slope | 0.792 | 0.5 to 1.4 | punishment points per point of contribution below the norm at full dose; the per-point-of-shortfall dose is full through round 7 and then ramps down linearly to zero at the end of the punishment phase |
| one-group setting | last_rounds | 13 | 8 to 13 | number of final rounds in which the manager punishes nobody; the per-point-of-shortfall dose ramps out from round 7 to the phase end, the deep surcharge stops hard at the phase end |
| one-group setting | deep_cut | 8 | 4 to 8 | contribution level below which a shortfall counts as deep, capped at the norm |
| one-group setting | deep_boost | 16.8 | 4 to 20 | extra punishment points at the deepest shortfall (deep = deep_cut), before the front-load; the surcharge rises quadratically in the deep shortfall, is front-loaded (quadratically to 1.75x in round 0, average over the phase 1.25x, as in the base rule) and stops at the fade boundary |

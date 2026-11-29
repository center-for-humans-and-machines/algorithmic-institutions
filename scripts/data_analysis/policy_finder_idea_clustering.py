"""Stacked bars of the kinds of ideas single-idea policy-finder agents implemented, per generation.

Reads the hand-coded table docs/reports/policy_finder_idea_clustering/coded_versions.tsv (one row per
version >= 2 of every chain) and writes to plots/data_analysis/policy_finder_idea_clustering/:
  ideas_deepseek_exp2.{png,pdf}  counts and shares per generation, DeepSeek exp2 (main figure)
  ideas_all.{png,pdf}            shares per generation, every model x setting (small multiples)
  new_best_by_category.{png,pdf} share of versions per category that became their chain's new best
  features_<model>_<setting>.{png,pdf}  share of chains whose rule contains each feature, by number of
                                 changes: the chain's best rule so far (recorded score) and the rule just made
                                 (from rule_features.tsv and chain_best_by_generation.tsv beside the coded table)
Usage: python scripts/data_analysis/policy_finder_idea_clustering.py
Report: docs/reports/policy_finder_idea_clustering.md
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TSV = REPO / "docs/reports/policy_finder_idea_clustering/coded_versions.tsv"
OUT = REPO / "plots/data_analysis/policy_finder_idea_clustering"
# fixed order and Okabe-Ito colours (colour-blind safe)
CATS = {
    "FIRST": ("First punishment rule", "#999999"),
    "REF": ("Reference standard", "#0072B2"),
    "SIZE": ("Charge size and shape", "#E69F00"),
    "TIME": ("Timing over the game", "#56B4E9"),
    "HIST": ("Player history", "#009E73"),
    "SELECT": ("Selection and group state", "#F0E442"),
    "SWITCH": ("Switching and group composition", "#D55E00"),
    "SIMPLIFY": ("Simplify or remove", "#CC79A7"),
}
PANELS = [("DeepSeek-V4.1", "exp2"), ("DeepSeek-V4.1", "exp1"), ("GLM-5.3", "exp2"), ("GLM-5.3", "exp1")]
SETTING = {"exp2": "two groups of 4, switching", "exp1": "one group of 4"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
df = pd.read_csv(TSV, sep="\t", keep_default_na=False)
df["new_best"] = df.new_best.astype(str).eq("True")


def table(model, setting):
    d = df[(df.model == model) & (df.setting == setting)]
    t = d.pivot_table(index="generation", columns="primary", values="chain", aggfunc="count", fill_value=0)
    return t.reindex(columns=list(CATS), fill_value=0)


def bars(ax, t, share, n_on_top):
    v = t.div(t.sum(1), axis=0) if share else t
    bottom = 0
    for c, (name, col) in CATS.items():
        ax.bar(t.index, v[c], bottom=bottom, color=col, width=0.8, label=name, edgecolor="white", linewidth=0.3)
        bottom = bottom + v[c]
    if n_on_top:
        for g, n in t.sum(1).items():
            ax.text(g, (1 if share else n) + (0.01 if share else 0.3), str(n), ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 1.09 if share else t.sum(1).max() * 1.1)
    ax.set_xticks(t.index)
    ax.set_xlim(t.index.min() - 0.6, t.index.max() + 0.6)
    ax.set_ylabel("share of versions" if share else "versions")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# (a) main figure: DeepSeek exp2, counts and shares
t = table("DeepSeek-V4.1", "exp2")
fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
bars(axs[0], t, False, True)
bars(axs[1], t, True, True)
axs[0].set_title("DeepSeek-V4.1, exp2: kind of idea per change (number of chains on top)", loc="left", pad=12)
axs[1].set_xlabel("generation (version of the rule)")
axs[0].legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -1.45))
save(fig, "ideas_deepseek_exp2")

# (b) small multiples: shares for every model x setting
fig, axs = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True)
for ax, (m, s) in zip(axs.flat, PANELS):
    bars(ax, table(m, s), True, True)
    ax.set_title(f"{m}, {s} ({SETTING[s]})", loc="left", fontsize=9, pad=10)
for ax in axs[1]:
    ax.set_xlabel("generation")
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
save(fig, "ideas_all")

# (c) share of versions per category that became their chain's new best (FIRST left out: always the first rule)
d = df[df.primary != "FIRST"]
r = d.groupby(["model", "setting", "primary"]).new_best.agg(["mean", "size"]).reset_index()
cats = [c for c in CATS if c != "FIRST"]
fig, axs = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
for ax, (m, s) in zip(axs, PANELS):
    x = r[(r.model == m) & (r.setting == s)].set_index("primary").reindex(cats)
    ax.bar(range(len(cats)), x["mean"].fillna(0), color=[CATS[c][1] for c in cats], edgecolor="#333333", linewidth=0.3)
    for i, n in enumerate(x["size"].fillna(0).astype(int)):
        ax.text(i, (x["mean"].fillna(0).iloc[i]) + 0.01, f"n={n}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([CATS[c][0] for c in cats], rotation=60, ha="right", fontsize=7)
    ax.set_title(f"{m}, {s}", loc="left", fontsize=9)
axs[0].set_ylabel("share that became the chain's new best")
fig.tight_layout()
save(fig, "new_best_by_category")
print("wrote", OUT)


# (d) features contained in the rules (a state, not an event), from rule_features.tsv
RF = pd.read_csv(TSV.parent / "rule_features.tsv", sep="\t")
BEST = pd.read_csv(TSV.parent / "chain_best_by_generation.tsv", sep="\t")
FEATS = ["REF", "SIZE", "TIME", "HIST", "SELECT", "SWITCH"]
LINE = {**{f: CATS[f][1] for f in FEATS}, "SELECT": "#B8A400"}  # darker yellow for a thin line


def feature_lines(ax, d, title):
    d = d.assign(changes=d.generation - 1)
    share = d.groupby("changes")[FEATS].mean()
    n = d.groupby("changes").size()
    ends = []
    for f in FEATS:
        if share[f].max() == 0:
            continue
        ax.plot(share.index, share[f], color=LINE[f], lw=2)
        ends.append([share[f].iloc[-1], f])
    ends.sort()
    for i in range(1, len(ends)):  # keep direct labels at least 0.045 apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y, f in ends:
        ax.text(share.index[-1] + 0.4, y, CATS[f][0], color=LINE[f], va="center", fontsize=7)
    for x, k in n.items():
        if x == n.index[-1] or k != n.iloc[0] and k != n.get(x - 1):
            ax.text(x, 1.04, str(k), ha="center", fontsize=6, color="#555555")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.3, share.index[-1] + 0.3)
    ax.set_xlabel("number of changes made")
    ax.set_title(title, loc="left", fontsize=9, pad=12)


for m, s in PANELS:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    sel = lambda t: t[(t.model == m) & (t.setting == s)]
    feature_lines(axs[0], sel(BEST), "the chain's best rule so far (by recorded score)")
    feature_lines(axs[1], sel(RF), "the rule made by that change")
    axs[0].set_ylabel("share of chains whose rule contains it")
    fig.suptitle(f"{m}, {s}: features the rules contain (number of chains shown where it drops)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(w_pad=9)
    save(fig, f"features_{m.split('-')[0].lower()}_{s}")

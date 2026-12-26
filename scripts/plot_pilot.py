#!/usr/bin/env python3
"""Phase 4 pilot figures (static PNG, light mode).

fig 1  <prefix>_distance_curves.png
       How far apart the two games of a pair are, turn by turn, for the focal player:
       |VP difference|, hand difference (L1 over the 5 resources) and |building-count
       difference|. Rows: INC vs DEC (the primary contrast) and NEU1 vs NEU2 (placebo).
       Two lines per panel: CRN (shared dice/deck/steals) vs independent streams.
       A game that has ended carries its final state forward.
fig 2  <prefix>_first_divergence.png
       Cumulative share of CRN seeds whose two games have taken a different action by
       each turn, for INC vs DEC and NEU1 vs NEU2.

Palette: reference default, validated adjacent slots only (1-2 blue/orange; 6-7
green/violet). Text uses text tokens, never series colours.

Usage: python scripts/plot_pilot.py [--prefix pilot] [--max-turn 100]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
MODE_COLOR = {"crn": "#257de0", "independent": "#f47230"}          # slots 1, 2
MODE_NAME = {"crn": "CRN (shared streams)", "independent": "Independent streams"}
PAIR_COLOR = {"INC_DEC": "#008a17", "NEU1_NEU2": "#6a4ce2",       # slots 6, 7, 8
              "REF_NEU1": "#ec4647"}
PAIR_NAME = {"INC_DEC": "INC vs DEC (two swaps apart)",
             "NEU1_NEU2": "NEU1 vs NEU2, placebo (two swaps apart)",
             "REF_NEU1": "REF vs NEU1 (one swap apart)"}
METRICS = [("abs_dvp", "|VP difference|"), ("hand_l1", "Hand difference (cards)"),
           ("abs_dbuild", "|Building-count difference|")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID); ax.spines[s].set_linewidth(1)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)


def end_label(ax, x, y, text):
    ax.annotate(text, xy=(x, y), xytext=(6, 0), textcoords="offset points",
                va="center", ha="left", fontsize=9, color=TEXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="pilot")
    ap.add_argument("--max-turn", type=int, default=100)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})

    # ---- fig 1: distance curves ---------------------------------------------------
    c = pd.read_parquet(RES / f"{args.prefix}_curves.parquet")
    c = c[c["turn"] <= args.max_turn]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for r, pair in enumerate(("INC-DEC", "NEU1-NEU2")):
        for col, (m, label) in enumerate(METRICS):
            ax = axes[r, col]; style(ax)
            for mode in ("crn", "independent"):
                s = c[(c["pair"] == pair) & (c["mode"] == mode)].sort_values("turn")
                ax.plot(s["turn"], s[m], color=MODE_COLOR[mode], linewidth=2,
                        solid_capstyle="round", solid_joinstyle="round")
                if col == 2:
                    end_label(ax, s["turn"].iloc[-1], s[m].iloc[-1],
                              "CRN" if mode == "crn" else "Indep.")
            ax.set_ylim(bottom=0)
            if r == 0:
                ax.set_title(label, fontsize=11, color=TEXT, loc="left")
            if col == 0:
                ax.set_ylabel(("INC vs DEC" if pair == "INC-DEC" else
                               "NEU1 vs NEU2 (placebo)") + "\nfocal player",
                              fontsize=10, color=TEXT)
            if r == 1:
                ax.set_xlabel("Turn", fontsize=10, color=TEXT2)
    handles = [plt.Line2D([], [], color=MODE_COLOR[m], linewidth=2) for m in MODE_COLOR]
    fig.legend(handles, [MODE_NAME[m] for m in MODE_COLOR], loc="upper right",
               frameon=False, fontsize=10, labelcolor=TEXT, ncol=2)
    n = int(c["n"].max())
    fig.suptitle(f"How far apart paired games drift, by turn (pilot, {n} seeds per mode)",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.005, "Mean over seeds. A game that has ended contributes its "
             "final state. Lower = the two games of a pair are still alike.",
             fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    p1 = RES / f"{args.prefix}_distance_curves.png"
    fig.savefig(p1, dpi=150); plt.close(fig)

    # ---- fig 2: first action divergence (CRN) -----------------------------------
    s = pd.read_parquet(RES / f"{args.prefix}_seeds.parquet")
    s = s[(s["mode"] == "crn") & (~s["skipped"])]
    fig, ax = plt.subplots(figsize=(9, 4.8)); style(ax)
    xmax = 25
    turns = np.arange(0, xmax + 1)
    for pair in ("INC_DEC", "NEU1_NEU2", "REF_NEU1"):
        t = s[f"div_{pair}_turn"]
        share = [(t <= k).mean() for k in turns]          # never-diverged counts as no
        ax.step(turns, share, where="post", color=PAIR_COLOR[pair], linewidth=2)
    ax.set_ylim(0, 1.02); ax.set_xlim(0, xmax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Turn (games last a median of ~110 turns)", fontsize=10, color=TEXT2)
    ax.set_ylabel("Share of seeds diverged", fontsize=10, color=TEXT)
    ax.set_title(f"When paired CRN games first take different actions ({len(s)} seeds)",
                 fontsize=12, color=TEXT, loc="left")
    handles = [plt.Line2D([], [], color=PAIR_COLOR[p], linewidth=2) for p in PAIR_COLOR]
    ax.legend(handles, [PAIR_NAME[p] for p in PAIR_COLOR], loc="lower right",
              frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    p2 = RES / f"{args.prefix}_first_divergence.png"
    fig.savefig(p2, dpi=150); plt.close(fig)
    print(p1); print(p2)


if __name__ == "__main__":
    main()

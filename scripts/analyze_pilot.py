#!/usr/bin/env python3
"""Phase 4 pilot analysis: CRN variance reduction, coupling decay, eligibility, power.

BLINDED BY DEFAULT. The pilot exists to measure noise, coupling and eligibility, not
the diversity effect. Means of any contrast involving INC or DEC (the treatment
boards) are withheld unless --unblind is passed, so the pilot cannot inform the
confirmatory H1a test. SDs, variance ratios, correlations and divergence are reported.

Outputs results/<prefix>_summary.json and results/<prefix>_curves.parquet (distance
between paired games by turn, for plotting).

Usage: python scripts/analyze_pilot.py [--prefix pilot] [--unblind]
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CONTRASTS = [("INC", "DEC", "primary"), ("NEU1", "NEU2", "placebo"),
             ("REF", "NEU1", "placement_fit"), ("INC", "NEU1", "secondary"),
             ("NEU1", "DEC", "secondary")]
OUTCOMES = ("rank", "vp", "win")
RES5 = ("lumber", "brick", "wool", "grain", "ore")
B = 10_000


def contrast(w, a, b, outcome):
    """Per-seed contrast, signed so positive = board `a` did better."""
    if outcome == "rank":
        return w[(outcome, b)] - w[(outcome, a)]
    return w[(outcome, a)] - w[(outcome, b)]


def boot_ratio(d_crn, d_ind, rng):
    """Variance ratio crn/independent with a paired bootstrap over seeds."""
    n = len(d_crn)
    idx = rng.integers(0, n, size=(B, n))
    vc = d_crn[idx].var(axis=1, ddof=1); vi = d_ind[idx].var(axis=1, ddof=1)
    ok = vi > 0
    r = vc[ok] / vi[ok]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="pilot")
    ap.add_argument("--unblind", action="store_true")
    ap.add_argument("--delta", type=float, default=None,
                    help="effect of interest; default: calib_v2 summary, else 0.317")
    args = ap.parse_args()
    rng = np.random.default_rng(20261225)

    seeds = pd.read_parquet(RES / f"{args.prefix}_seeds.parquet")
    players = pd.read_parquet(RES / f"{args.prefix}_players.parquet")
    turns = pd.read_parquet(RES / f"{args.prefix}_turns.parquet")
    out = {"prefix": args.prefix, "blinded": not args.unblind}

    # ---- eligibility -------------------------------------------------------------
    sc = seeds[seeds["mode"] == "crn"]
    use = sc[~sc["skipped"]]
    out["eligibility"] = {
        "seeds_tried": int(len(sc)), "usable": int(len(use)),
        "yield": round(len(use) / len(sc), 3),
        "skip_reasons": sc[sc["skipped"]]["reason"].value_counts().to_dict(),
        "baseline_div_included": use["baseline_div"].value_counts().sort_index().to_dict(),
        "baseline_div_excluded": sc[sc["skipped"]]["baseline_div"].value_counts()
                                   .sort_index().to_dict(),
    }

    # ---- design checks -----------------------------------------------------------
    used_all = seeds[~seeds["skipped"]]
    out["design_checks"] = {
        "treatment_ok_all": bool(used_all["treatment_ok"].all()),
        "scarcity_identical_all": bool(used_all["scarcity_identical"].all()),
        "any_divergence_in_setup": bool(used_all.filter(like="_in_setup").any().any()),
        "games_completed_rate": round(float(players.groupby(
            ["seed", "mode", "board"])["completed"].first().mean()), 4),
    }

    # ---- focal outcomes, wide by board ---------------------------------------------
    foc = players[players["is_focal"]]
    wide = {}
    for mode in ("crn", "independent"):
        w = foc[foc["mode"] == mode].pivot_table(index="seed", columns="board",
                                                 values=list(OUTCOMES))
        wide[mode] = w
    common = wide["crn"].index.intersection(wide["independent"].index)
    wc, wi = wide["crn"].loc[common], wide["independent"].loc[common]
    out["n_paired_seeds"] = int(len(common))

    vr = {}
    for a, b, role in CONTRASTS:
        for o in OUTCOMES:
            dc = contrast(wc, a, b, o).to_numpy(float)
            di = contrast(wi, a, b, o).to_numpy(float)
            key = f"{a}-{b}:{o}"
            with np.errstate(invalid="ignore", divide="ignore"):
                r_c = float(np.corrcoef(wc[(o, a)], wc[(o, b)])[0, 1])
                r_i = float(np.corrcoef(wi[(o, a)], wi[(o, b)])[0, 1])
            entry = {"role": role,
                     "sd_crn": round(float(dc.std(ddof=1)), 4),
                     "sd_independent": round(float(di.std(ddof=1)), 4),
                     "corr_crn": round(r_c, 4), "corr_independent": round(r_i, 4)}
            if dc.var(ddof=1) > 0 and di.var(ddof=1) > 0:
                entry["var_ratio"] = round(float(dc.var(ddof=1) / di.var(ddof=1)), 4)
                lo, hi = boot_ratio(dc, di, rng)
                entry["var_ratio_ci95"] = [round(lo, 4), round(hi, 4)]
            blinded = (not args.unblind) and (a in ("INC", "DEC") or b in ("INC", "DEC"))
            if not blinded:
                entry["mean_crn"] = round(float(dc.mean()), 4)
                entry["mean_independent"] = round(float(di.mean()), 4)
            vr[key] = entry
    out["contrasts"] = vr

    # ---- power (H1a: INC-DEC on rank, 90%, two-sided alpha 0.05) --------------------
    delta = args.delta
    src = "cli"
    if delta is None:
        p = RES / "calib_v2_summary.json"
        if p.exists():
            delta, src = json.loads(p.read_text())["final"]["delta_hat"], "calib_v2"
        else:
            delta, src = 0.317, "calib_v1"
    z = 1.959964 + 1.281552
    sd_c = vr["INC-DEC:rank"]["sd_crn"]; sd_i = vr["INC-DEC:rank"]["sd_independent"]
    out["power"] = {"delta": round(float(delta), 4), "delta_source": src,
                    "power": 0.90, "alpha_two_sided": 0.05,
                    "N_pairs_crn": int(np.ceil(z**2 * sd_c**2 / delta**2)),
                    "N_pairs_independent": int(np.ceil(z**2 * sd_i**2 / delta**2)),
                    "N_H3b_interaction_approx": int(np.ceil(4 * z**2 * sd_c**2 / delta**2))}

    # ---- coupling decay: first divergence (crn) -------------------------------------
    uc = used_all[used_all["mode"] == "crn"]
    dv = {}
    for pair in ("INC_DEC", "NEU1_NEU2", "REF_NEU1"):
        t = uc[f"div_{pair}_turn"].dropna().astype(float)
        dv[pair] = {"never_diverged": int(uc[f"div_{pair}_turn"].isna().sum()),
                    "median_turn": float(t.median()), "q25": float(t.quantile(.25)),
                    "q75": float(t.quantile(.75)),
                    "share_by_turn": {str(k): round(float((t <= k).mean()), 3)
                                      for k in (1, 5, 10, 20, 40)}}
    out["first_divergence_crn"] = dv

    # ---- coupling decay: distance between INC and DEC games by turn ------------------
    ft = turns.merge(players[["seed", "mode", "focal"]].drop_duplicates(), on=["seed", "mode"])
    ft = ft[ft["player"] == ft["focal"]]
    curves = []
    for mode in ("crn", "independent"):
        m = ft[ft["mode"] == mode]
        max_t = int(m["turn"].max())
        for a, b in (("INC", "DEC"), ("NEU1", "NEU2")):
            sa = m[m["board"] == a]; sb = m[m["board"] == b]
            def grid(s):
                fin = s[s["turn"] == -1].set_index("seed")
                body = s[s["turn"] >= 1].pivot_table(index="seed", columns="turn",
                                                     values=["vp", *RES5, "settlements",
                                                             "cities", "roads"])
                return body, fin
            ga, fa = grid(sa); gb, fb = grid(sb)
            for t in range(1, max_t + 1):
                vals = {}
                for side, (g, fin) in (("a", (ga, fa)), ("b", (gb, fb))):
                    cols = {c: (g[(c, t)] if (c, t) in g.columns else
                                pd.Series(np.nan, index=g.index))
                            for c in ("vp", *RES5, "settlements", "cities", "roads")}
                    frame = pd.DataFrame(cols)
                    frame = frame.fillna(fin[list(cols)].reindex(frame.index))  # ended -> final
                    vals[side] = frame
                ia = vals["a"].index.intersection(vals["b"].index)
                A, Bf = vals["a"].loc[ia], vals["b"].loc[ia]
                curves.append({
                    "mode": mode, "pair": f"{a}-{b}", "turn": t, "n": int(len(ia)),
                    "abs_dvp": float((A["vp"] - Bf["vp"]).abs().mean()),
                    "hand_l1": float((A[list(RES5)] - Bf[list(RES5)]).abs().sum(axis=1).mean()),
                    "abs_dbuild": float(((A["settlements"] + A["cities"] + A["roads"])
                                         - (Bf["settlements"] + Bf["cities"] + Bf["roads"]))
                                        .abs().mean()),
                })
    cdf = pd.DataFrame(curves)
    cdf.to_parquet(RES / f"{args.prefix}_curves.parquet", index=False)
    snap = cdf[cdf["turn"].isin([1, 5, 10, 20, 40, 60])]
    out["distance_curves_snapshot"] = snap.round(3).to_dict(orient="records")

    # ---- balance / composition (treatment boards) ------------------------------------
    names = dict(enumerate(RES5))
    bal = {}
    for k in ("inc", "dec", "neu1", "neu2"):
        bal[k] = {"gained": uc[f"{k}_focal_gained"].map(names).value_counts().to_dict(),
                  "lost": uc[f"{k}_focal_lost"].map(names).value_counts().to_dict(),
                  "mean_opponents_affected": round(float(uc[f"{k}_n_opp_affected"].mean()), 3),
                  "swap_pips": uc[f"{k}_swap_pips"].value_counts().sort_index().to_dict()}
    out["balance"] = bal

    (RES / f"{args.prefix}_summary.json").write_text(json.dumps(out, indent=2, default=str))

    # ---- console report -------------------------------------------------------------
    e = out["eligibility"]
    print(f"seeds tried {e['seeds_tried']}, usable {e['usable']} (yield {e['yield']})")
    print("design checks:", out["design_checks"])
    print(f"\npaired seeds: {out['n_paired_seeds']}   "
          f"({'BLINDED: no INC/DEC means' if out['blinded'] else 'UNBLINDED'})")
    print(f"{'contrast:outcome':24s} {'SD crn':>7s} {'SD ind':>7s} {'VarRatio':>8s} "
          f"{'95% CI':>17s} {'r crn':>6s} {'r ind':>6s}")
    for k, v in vr.items():
        ci = v.get("var_ratio_ci95")
        print(f"{k:24s} {v['sd_crn']:7.3f} {v['sd_independent']:7.3f} "
              f"{v.get('var_ratio', float('nan')):8.3f} "
              f"{('[%.3f, %.3f]' % tuple(ci)) if ci else '':>17s} "
              f"{v['corr_crn']:6.2f} {v['corr_independent']:6.2f}"
              + (f"   mean crn {v['mean_crn']:+.3f}" if "mean_crn" in v else ""))
    p = out["power"]
    print(f"\npower (90%, two-sided 0.05, delta={p['delta']} from {p['delta_source']}): "
          f"N = {p['N_pairs_crn']} CRN pairs vs {p['N_pairs_independent']} independent; "
          f"H3b ~{p['N_H3b_interaction_approx']}")
    for pair, d in dv.items():
        print(f"first divergence {pair:10s}: median turn {d['median_turn']:.0f} "
              f"(IQR {d['q25']:.0f}-{d['q75']:.0f}), never {d['never_diverged']}, "
              f"share by turn {d['share_by_turn']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 4 pilot runner: quintet seeds in BOTH crn and independent mode.

Each worker task is one seed: build the five boards, play them under crn, then under
independent (same boards, same placement, fresh engine streams). Both modes of a seed
stay on one worker. Seeds start at 10,000 (pre-registration amendment 1) and run until
`--target` usable seeds are collected.

Writes (under results/, prefix default "pilot"):
  <prefix>_seeds.parquet    one row per seed x mode: eligibility, design checks, swap
                            summaries, first-divergence step/turn per board pair
  <prefix>_players.parquet  one row per seed x mode x board x player: outcomes + the
                            initial treatment/confounder features
  <prefix>_turns.parquet    one row per seed x mode x board x turn x player: VP, hand,
                            buildings (coupling-decay curves)
  <prefix>_meta.json        config, git hash, seeds tried, runtime

Usage: CATAN_CHECKPOINT_DIR=... python scripts/run_pilot.py --target 300 --workers 7
"""
import os, sys, json, time, argparse, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "engine"))

PILOT_BASE = 10_000
_AGENT = None
_AGENT_NAME = None


def _init(agent_name):
    import torch
    torch.set_num_threads(1)
    global _AGENT, _AGENT_NAME
    from crn.agent import make_agent
    from crn.runner import ScriptedAgent
    _AGENT_NAME = agent_name
    _AGENT = ScriptedAgent() if agent_name == "scripted" else make_agent(agent_name)


def _worker(seed):
    from crn.pilot import run_quintet
    focal = seed % 4
    t0 = time.time()
    out = {"seed_rows": [], "players": [], "turns": []}
    try:
        r = run_quintet(seed, _AGENT, focal, "crn")
        out["seed_rows"].append(r["seed"])
        if r["seed"]["skipped"]:
            # Boards are mode-independent, so the independent run skips identically.
            out["seed_rows"].append({**r["seed"], "mode": "independent"})
        else:
            out["players"] += r["players"]; out["turns"] += r["turns"]
            ri = run_quintet(seed, _AGENT, focal, "independent")
            out["seed_rows"].append(ri["seed"])
            out["players"] += ri["players"]; out["turns"] += ri["turns"]
    except Exception as e:  # never kill the pool; record the failure
        out["seed_rows"] = [{"seed": seed, "mode": m, "focal": focal, "skipped": True,
                             "reason": f"error:{type(e).__name__}:{e}"}
                            for m in ("crn", "independent")]
        out["players"], out["turns"] = [], []
    for row in out["seed_rows"]:
        row["seconds"] = round(time.time() - t0, 2)
    return out


def _git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300, help="usable seeds to collect")
    ap.add_argument("--start", type=int, default=PILOT_BASE)
    ap.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 2) - 1))
    ap.add_argument("--agent", default="iter17")
    ap.add_argument("--prefix", default="pilot")
    ap.add_argument("--save-every", type=int, default=50)
    args = ap.parse_args()
    if args.start < PILOT_BASE and args.prefix == "pilot":
        sys.exit("pilot seeds must start at >= 10,000 (pre-registration amendment 1)")

    import pandas as pd
    from multiprocessing import Pool

    outdir = ROOT / "results"; outdir.mkdir(exist_ok=True)
    paths = {k: outdir / f"{args.prefix}_{k}.parquet" for k in ("seeds", "players", "turns")}
    seeds_rows, player_rows, turn_rows = [], [], []

    def save():
        pd.DataFrame(seeds_rows).to_parquet(paths["seeds"], index=False)
        pd.DataFrame(player_rows).to_parquet(paths["players"], index=False)
        pd.DataFrame(turn_rows).to_parquet(paths["turns"], index=False)

    t0 = time.time(); usable = 0; tried = 0; next_save = args.save_every
    upper = args.start + args.target * 20          # generous: yield can be low
    if args.prefix == "pilot":
        upper = min(upper, 1_000_000)              # pilot range is [10,000, 1,000,000)
    seeds = range(args.start, upper)
    print(f"[pilot] agent={args.agent} target={args.target} start={args.start} "
          f"workers={args.workers}", flush=True)
    with Pool(args.workers, initializer=_init, initargs=(args.agent,)) as pool:
        for out in pool.imap(_worker, seeds, chunksize=1):
            tried += 1
            seeds_rows += out["seed_rows"]; player_rows += out["players"]
            turn_rows += out["turns"]
            if not out["seed_rows"][0]["skipped"]:
                usable += 1
                if usable >= next_save or usable >= args.target:
                    save(); next_save += args.save_every
                    print(f"[pilot] usable={usable}/{args.target} tried={tried} "
                          f"yield={usable/tried:.2f} {(time.time()-t0)/60:.1f}min",
                          flush=True)
            if usable >= args.target:
                break
        pool.terminate()
    save()
    # Record only the checkpoint directory's basename, never the full (user-local) path.
    _ckpt = (os.environ.get("CATAN_CHECKPOINT_DIR") or "checkpoints").rstrip("/")
    meta = {"agent": args.agent, "target": args.target, "start": args.start,
            "seeds_tried": tried, "usable": usable, "workers": args.workers,
            "runtime_min": round((time.time() - t0) / 60, 1), "git": _git_hash(),
            "checkpoint_dir": os.path.basename(_ckpt)}
    (outdir / f"{args.prefix}_meta.json").write_text(json.dumps(meta, indent=2))
    print("[done] " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()

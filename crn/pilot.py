"""Phase 4: the five-board ("quintet") seed runner for the diversity pilot/main run.

For one seed and one mode, builds and plays five boards that share a reference board
and the agent's recorded placement:

  REF   the reference board itself (placement-fit diagnostic only; not in the main slope)
  INC   equal-pip swap raising the focal's distinct-resource count by 1
  DEC   equal-pip swap lowering it by 1
  NEU1  equal-pip neutral swap (count unchanged, composition changed)
  NEU2  a second, distinct neutral swap

All swaps hold every pip total and board-level scarcity fixed, and the selector picks
the eligible swap touching the fewest opponents (ties broken from the seed). A seed is
eligible only if all four swaps exist.

mode="crn": all five games share dice / dev-deck / steal streams.
mode="independent": each game gets its own engine streams. Boards and placement are
identical across modes for a given seed (see crn.rng.SeedRNG), so a seed's CRN and
independent runs differ ONLY in the engine streams.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ENGINE = Path(__file__).resolve().parent.parent / "engine"
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))

from src.game.constants import NUM_PLAYERS              # noqa: E402

from crn.rng import SeedRNG                              # noqa: E402
from crn.layout import generate_reference_layout          # noqa: E402
from crn.runner import play_game                          # noqa: E402
from crn.arms import record_placement, _placements, ReplayAgent  # noqa: E402
from crn.features import (                                # noqa: E402
    focal_tiles, opp_on_tile_map, choose_diversity_swap, make_placebo_swaps,
    compute_player_features, features_on_layout, board_scarcity,
)

BOARDS = ("REF", "INC", "DEC", "NEU1", "NEU2")
# Game pairs whose first action divergence we record.
DIVERGENCE_PAIRS = (("INC", "DEC"), ("NEU1", "NEU2"), ("REF", "NEU1"),
                    ("INC", "NEU1"), ("NEU1", "DEC"))
TURN_COLS = ("turn", "turn_start_step", "player", "vp", "vp_visible",
             "lumber", "brick", "wool", "grain", "ore",
             "settlements", "cities", "roads", "dev_cards")


def build_quintet(seed: int, agent, focal: int, mode: str = "crn") -> Dict:
    """Construct the five boards + recorded placement WITHOUT playing.

    Draw order on the layout stream is fixed: reference board, INC, DEC, then the two
    neutral swaps. The result is identical for mode="crn" and mode="independent"."""
    sr = SeedRNG(seed, mode, n_boards=len(BOARDS))
    lg = sr.layout_gen()
    ref = generate_reference_layout(lg)
    recorded, st = record_placement(agent, sr.setup_bundle(), ref)
    ftiles = focal_tiles(st, focal)
    opp = opp_on_tile_map(st, focal)
    baseline_div = compute_player_features(st, focal)["div_count"]

    inc = choose_diversity_swap(ref, ftiles, "increase", lg, True, opp)
    dec = choose_diversity_swap(ref, ftiles, "decrease", lg, True, opp)
    plc = make_placebo_swaps(ref, ftiles, lg, True, opp_on_tile=opp)

    if inc is None or dec is None or plc is None:
        if baseline_div >= 5:
            reason = "cap_high_div5"
        elif baseline_div <= 1:
            reason = "cap_low_div1"
        else:
            missing = [n for n, x in (("inc", inc), ("dec", dec), ("neu2x", plc)) if x is None]
            reason = "no_" + "+".join(missing)
        return {"skipped": True, "reason": reason, "baseline_div": int(baseline_div)}

    L_n1, L_n2, prec = plc
    return {
        "skipped": False, "sr": sr, "recorded": recorded, "setup_state": st,
        "baseline_div": int(baseline_div),
        "layouts": {"REF": ref, "INC": inc[0], "DEC": dec[0], "NEU1": L_n1, "NEU2": L_n2},
        "swaps": {"INC": inc[1], "DEC": dec[1], "NEU1": prec["swap1"], "NEU2": prec["swap2"]},
    }


def _first_divergence(trace_a, trace_b, setup_len) -> Optional[int]:
    """Index of the first action where two traces differ, or None if identical.

    Traces are identical through setup (placement is replayed), so the search starts
    there; a difference inside setup would be a replay bug and is reported as-is."""
    n = min(len(trace_a), len(trace_b))
    for i in range(n):
        if trace_a[i] != trace_b[i]:
            return i
    return None if len(trace_a) == len(trace_b) else n


def _turn_of_step(turn_states, step: int) -> Optional[int]:
    """The turn during which action `step` happened (from turn-start steps)."""
    best = None
    for row in turn_states:
        t, start = row[0], row[1]
        if t >= 1 and start <= step and (best is None or t > best):
            best = t
    return best if best is not None else 0   # before turn 1 => during setup


def run_quintet(seed: int, agent, focal: int, mode: str = "crn") -> Dict:
    """Play all five boards for one seed/mode. Returns {"seed": row,
    "players": [rows], "turns": [rows]} (players/turns empty when skipped)."""
    b = build_quintet(seed, agent, focal, mode)
    seed_row = {"seed": seed, "mode": mode, "focal": focal,
                "skipped": b["skipped"], "baseline_div": b["baseline_div"]}
    if b["skipped"]:
        seed_row["reason"] = b["reason"]
        return {"seed": seed_row, "players": [], "turns": []}

    sr, recorded, st = b["sr"], b["recorded"], b["setup_state"]
    sett, cities = _placements(st)
    layouts, swaps = b["layouts"], b["swaps"]
    agents = [agent] * NUM_PLAYERS

    games, init = {}, {}
    for j, name in enumerate(BOARDS):
        games[name] = play_game(agents, sr.board_bundle(j), layouts[name],
                                record_trace=True, turn_log=True,
                                setup_agents=[ReplayAgent(recorded)] * NUM_PLAYERS)
        init[name] = features_on_layout(sett, cities, layouts[name])

    # --- seed-level row: design checks, swap summaries, divergence ---------------
    seed_row["reason"] = ""
    scar = {n: board_scarcity(layouts[n]) for n in BOARDS}
    seed_row["scarcity_identical"] = all(scar[n] == scar["REF"] for n in BOARDS)
    fdiv = {n: init[n][focal]["div_count"] for n in BOARDS}
    seed_row["treatment_ok"] = (fdiv["INC"] == fdiv["REF"] + 1 and
                                fdiv["DEC"] == fdiv["REF"] - 1 and
                                fdiv["NEU1"] == fdiv["REF"] == fdiv["NEU2"])
    for n in ("INC", "DEC", "NEU1", "NEU2"):
        sw, k = swaps[n], n.lower()
        seed_row[f"{k}_focal_lost"] = sw["focal_old_resource"]
        seed_row[f"{k}_focal_gained"] = sw["focal_new_resource"]
        seed_row[f"{k}_swap_pips"] = sw["swap_pips"]
        seed_row[f"{k}_n_opp_affected"] = sw["n_opponents_affected"]
        seed_row[f"{k}_n_candidates"] = sw["n_candidate_swaps"]
    setup_len = len(recorded)
    for a, c in DIVERGENCE_PAIRS:
        step = _first_divergence(games[a]["trace"], games[c]["trace"], setup_len)
        key = f"div_{a}_{c}"
        seed_row[f"{key}_step"] = step
        seed_row[f"{key}_turn"] = (None if step is None
                                   else _turn_of_step(games[a]["turn_states"], step))
        seed_row[f"{key}_in_setup"] = step is not None and step < setup_len

    # --- player rows (one per player per board) ----------------------------------
    players = []
    for name in BOARDS:
        g = games[name]
        for i in range(NUM_PLAYERS):
            f = init[name][i]
            row = {"seed": seed, "mode": mode, "board": name, "player": i,
                   "is_focal": i == focal, "focal": focal,
                   "rank": g["rank"][i], "vp": g["vp"][i], "vp_visible": g["vp_visible"][i],
                   "win": int(g["winner"] == i), "completed": g["completed"],
                   "turns": g["turns"], "steps": g["steps"],
                   "maritime_trades": g["maritime_trades"][i],
                   "bank_scarcity_events": g["bank_scarcity_events"]}
            row.update({f"init_{k}": v for k, v in f.items() if k != "player_id"})
            players.append(row)

    # --- per-turn rows ------------------------------------------------------------
    turns = []
    for name in BOARDS:
        for t in games[name]["turn_states"]:
            turns.append({"seed": seed, "mode": mode, "board": name,
                          **dict(zip(TURN_COLS, t))})

    return {"seed": seed_row, "players": players, "turns": turns}

"""Phase 4 quintet-runner tests (scripted agent; no checkpoint needed).

Checks:
  (1) five boards: board-level scarcity identical; focal distinct count is
      d / d+1 / d-1 / d / d; each swap board is one equal-pip swap (2 tiles) off REF;
      the two neutral swaps differ
  (2) boards + recorded placement identical across crn / independent modes
  (3) crn: all five boards share dice + steal key; independent: they don't
  (4) a played seed: design checks pass, games identical through setup, ranks sum
      to 10 on every board, per-turn rows present with one end-of-game row per player
  (5) deterministic: rerunning a seed reproduces every player row

Run:  python tests/test_pilot.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "engine"))

from crn.runner import ScriptedAgent
from crn.rng import SeedRNG
from crn.pilot import build_quintet, run_quintet, BOARDS
from crn.features import board_scarcity, features_on_layout
from crn.arms import _placements

AG = ScriptedAgent()
BASE = 10_000          # pilot seed range starts here (amendment 2026-12-25)


def _usable(limit=300):
    for s in range(BASE, BASE + limit):
        b = build_quintet(s, AG, s % 4, "crn")
        if not b["skipped"]:
            return s, s % 4, b
    raise RuntimeError("no usable seed for the scripted agent")


def test_five_boards_design():
    seed, focal, b = _usable()
    L = b["layouts"]
    scar = [board_scarcity(L[n]) for n in BOARDS]
    assert all(x == scar[0] for x in scar), "board-level scarcity differs across boards"
    sett, cities = _placements(b["setup_state"])
    d = {n: features_on_layout(sett, cities, L[n])[focal]["div_count"] for n in BOARDS}
    assert (d["INC"], d["DEC"], d["NEU1"], d["NEU2"]) == (d["REF"] + 1, d["REF"] - 1,
                                                          d["REF"], d["REF"]), d
    for n in ("INC", "DEC", "NEU1", "NEU2"):
        changed = [t for t in range(19)
                   if L[n].resource_per_tile[t] != L["REF"].resource_per_tile[t]]
        assert len(changed) == 2, (n, changed)
        assert L[n].number_per_tile == L["REF"].number_per_tile
    assert L["NEU1"].resource_per_tile != L["NEU2"].resource_per_tile
    print(f"(1) seed {seed}: focal div {d}; scarcity identical; each swap is 2 tiles.")


def test_boards_identical_across_modes():
    seed, focal, b = _usable()
    bi = build_quintet(seed, AG, focal, "independent")
    assert not bi["skipped"]
    for n in BOARDS:
        assert b["layouts"][n] == bi["layouts"][n], n
    assert b["recorded"] == bi["recorded"]
    print("(2) boards and recorded placement identical in crn and independent modes.")


def test_engine_streams_by_mode():
    crn, ind = SeedRNG(BASE, "crn"), SeedRNG(BASE, "independent")
    dice = lambda g: [int(g.dice.integers(1, 7)) for _ in range(60)]
    crn_d = [dice(crn.board_bundle(j)) for j in range(5)]
    ind_d = [dice(ind.board_bundle(j)) for j in range(5)]
    assert all(x == crn_d[0] for x in crn_d), "crn boards should share dice"
    assert len({tuple(x) for x in ind_d}) == 5, "independent boards should all differ"
    assert len({crn.board_bundle(j).steal_key for j in range(5)}) == 1
    assert len({ind.board_bundle(j).steal_key for j in range(5)}) == 5
    print("(3) crn: five boards share dice + steal key; independent: all five differ.")


def test_played_seed():
    seed, focal, _ = _usable()
    r = run_quintet(seed, AG, focal, "crn")
    s = r["seed"]
    assert not s["skipped"] and s["treatment_ok"] and s["scarcity_identical"], s
    for a, c in (("INC", "DEC"), ("NEU1", "NEU2"), ("REF", "NEU1")):
        assert not s[f"div_{a}_{c}_in_setup"], f"{a}/{c} diverged during setup replay"
    for n in BOARDS:
        rows = [p for p in r["players"] if p["board"] == n]
        assert len(rows) == 4 and abs(sum(p["rank"] for p in rows) - 10) < 1e-9
        finals = [t for t in r["turns"] if t["board"] == n and t["turn"] == -1]
        assert len(finals) == 4
    div = {f"{a}/{c}": s[f"div_{a}_{c}_turn"] for a, c in (("INC", "DEC"), ("NEU1", "NEU2"))}
    print(f"(4) seed {seed} played: checks pass; first divergence turn {div}; "
          f"{len(r['turns'])} turn rows.")


def test_deterministic():
    seed, focal, _ = _usable()
    a = run_quintet(seed, AG, focal, "independent")
    b = run_quintet(seed, AG, focal, "independent")
    assert a["players"] == b["players"] and a["seed"] == b["seed"]
    print("(5) rerunning a seed reproduces every row exactly.")


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print(f"PASS {t.__name__}")
        except Exception:
            failed += 1; print(f"FAIL {t.__name__}"); traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

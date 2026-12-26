"""Minimal paired-game runner + a deterministic scripted agent.

This is the Phase-1 scaffold: enough to construct a game from an injected
``GameRNG`` + fixed ``Layout`` and play it to termination while recording a
trace. The full experiment runner (parallel pairs, parquet logging, confounders)
is built in later phases on top of this.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional
import numpy as np

_ENGINE = Path(__file__).resolve().parent.parent / "engine"
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))

from src.game.game_state import GameState          # noqa: E402
from src.game.rules import Rules                   # noqa: E402
from src.game.constants import NUM_PLAYERS, Resource  # noqa: E402
from src.game.actions import (                     # noqa: E402
    ACTION_ROLL_DICE, ACTION_END_TURN, ACTION_BUY_DEV_CARD,
    ACTION_BANK_TRADE_START, ACTION_BANK_TRADE_END,
    ACTION_BUILD_ROAD_START, ACTION_BUILD_ROAD_END,
    ACTION_BUILD_SETTLEMENT_START, ACTION_BUILD_SETTLEMENT_END,
    ACTION_BUILD_CITY_START, ACTION_BUILD_CITY_END,
    ACTION_PROPOSE_TRADE_START, ACTION_PROPOSE_TRADE_END,
    ACTION_ACCEPT_TRADE, ACTION_REJECT_TRADE,
    ACTION_COUNTER_OFFER_START, ACTION_COUNTER_OFFER_END,
    ACTION_CANCEL_TRADE,
    ACTION_CONFIRM_TRADE_START, ACTION_CONFIRM_TRADE_END,
    ACTION_DECLINE_TRADE_START, ACTION_DECLINE_TRADE_END,
)


def mask_trading_actions(mask: np.ndarray) -> np.ndarray:
    """Zero out all P2P-trading actions (the no-trading regime used in evals)."""
    m = mask.copy()
    m[ACTION_PROPOSE_TRADE_START:ACTION_PROPOSE_TRADE_END] = False
    m[ACTION_ACCEPT_TRADE] = False
    m[ACTION_REJECT_TRADE] = False
    m[ACTION_COUNTER_OFFER_START:ACTION_COUNTER_OFFER_END] = False
    m[ACTION_CANCEL_TRADE] = False
    m[ACTION_CONFIRM_TRADE_START:ACTION_CONFIRM_TRADE_END] = False
    m[ACTION_DECLINE_TRADE_START:ACTION_DECLINE_TRADE_END] = False
    return m


class ScriptedAgent:
    """A fully deterministic, mask-only agent (consumes NO randomness).

    Priority mirrors a simple builder: roll -> city -> settlement -> dev card ->
    road -> (else lowest legal action, e.g. robber/steal/discard/setup/end).
    Because it never draws from any RNG, a game played by four of these is a pure
    function of the injected engine streams + layout -- ideal for determinism
    tests. It is NOT meant to play well.
    """

    def __init__(self, no_trading: bool = True):
        self.no_trading = no_trading

    def get_action(self, state) -> int:
        mask = Rules.get_legal_actions(state)
        if self.no_trading:
            m = mask_trading_actions(mask)
            if m.any():
                mask = m
        legal = np.flatnonzero(mask)

        def first_in(lo, hi):
            sel = legal[(legal >= lo) & (legal < hi)]
            return int(sel[0]) if len(sel) else None

        if mask[ACTION_ROLL_DICE]:
            return ACTION_ROLL_DICE
        for lo, hi in (
            (ACTION_BUILD_CITY_START, ACTION_BUILD_CITY_END),
            (ACTION_BUILD_SETTLEMENT_START, ACTION_BUILD_SETTLEMENT_END),
        ):
            a = first_in(lo, hi)
            if a is not None:
                return a
        if mask[ACTION_BUY_DEV_CARD]:
            return ACTION_BUY_DEV_CARD
        a = first_in(ACTION_BUILD_ROAD_START, ACTION_BUILD_ROAD_END)
        if a is not None:
            return a
        # Everything else (setup placement, robber, steal, discard, play dev):
        # take the lowest legal action, but prefer END_TURN last.
        non_end = legal[legal != ACTION_END_TURN]
        return int(non_end[0]) if len(non_end) else ACTION_END_TURN


def ranks_from_vp(vp: List[int], winner: Optional[int] = None) -> List[float]:
    """Final rank, 1 = best (amendment 2026-12-25).

    The declared winner (if any) is rank 1, since the rules -- not the VP tally -- decide
    first place (a player can reach 10 VP off-turn, e.g. via Longest Road, without
    winning). Everyone else is ranked by total VP below that, and TIED players share
    the average of the ranks they span (two players tied for 2nd both get 2.5). If the
    game has no winner (step cap), all four are ranked by VP with the same averaging.
    Ranks always sum to 10. Replaces the old lower-seat-id tie-break.
    """
    n = len(vp)
    rank = [0.0] * n
    seats = list(range(n))
    start = 1
    if winner is not None:
        rank[winner] = 1.0
        seats.remove(winner)
        start = 2
    seats.sort(key=lambda i: -vp[i])
    i = 0
    while i < len(seats):
        j = i
        while j + 1 < len(seats) and vp[seats[j + 1]] == vp[seats[i]]:
            j += 1
        avg = start + (i + j) / 2.0          # average of positions start+i .. start+j
        for k in range(i, j + 1):
            rank[seats[k]] = avg
        i = j + 1
    return rank


def run_setup(agents, rng, layout, no_trading: bool = True, max_steps: int = 2000):
    """Step a fresh game through initial placement only; return the GameState.

    Stops as soon as the setup phase ends (each player then has 2 settlements,
    0 cities). Used to compute end-of-initial-placement features without playing
    the whole game.
    """
    state = GameState(rng=rng, layout=layout)
    steps = 0
    while state.is_setup_phase and not state.is_game_over and steps < max_steps:
        p = state.current_player_idx
        a = agents[p].get_action(state)
        Rules.execute_action(state, a)
        steps += 1
    return state


def play_game(agents, rng, layout, no_trading: bool = True, max_steps: int = 20000,
              record_trace: bool = False, feature_every: int = 0,
              setup_agents=None, turn_log: bool = False) -> dict:
    """Play one full game with injected ``rng`` (GameRNG) and fixed ``layout``.

    Args beyond the obvious:
      feature_every : if >0, snapshot per-player features (diversity + ports) every
                      this many turns (and at game end) -> `trajectory` (mediator /
                      divergence logging).
      setup_agents  : optional separate agent list used DURING the setup phase only
                      (Arm A replays recorded placements here); the main `agents`
                      drive the rest of the game.
      turn_log      : if True, record every player's state at the start of each turn
                      (after setup) and at the end -> `turn_states`, a list of tuples
                      (turn, step, player, vp_total, vp_visible, lumber, brick, wool,
                      grain, ore, settlements, cities, roads, dev_cards). `step` is the
                      action index where the turn began, so a divergence step in the
                      trace maps to a turn. Used for Phase-4 coupling-decay curves.

    Returns winner, per-seat VP/rank, dice sequence, maritime-trade counts,
    bank-scarcity events, and (optionally) the trace and feature trajectory.
    """
    from crn.features import compute_all_features   # lazy: avoid import cycle

    state = GameState(rng=rng, layout=layout)
    trace: List[tuple] = []
    dice_seq: List[tuple] = []
    maritime_trades = [0] * NUM_PLAYERS
    trajectory: List[dict] = []
    recorded_turns = set()
    steps = 0
    turn_states: List[tuple] = []
    last_turn_logged = None
    RES = Resource.tradeable()

    def log_turn(tag_turn):
        for i in range(NUM_PLAYERS):
            pl = state.players[i]
            turn_states.append((
                int(tag_turn), int(steps), i,
                int(pl.total_victory_points), int(pl.victory_points),
                *[int(pl.resources[r]) for r in RES],
                len(pl.settlements), len(pl.cities), len(pl.roads),
                int(pl.total_dev_cards),
            ))

    def snapshot():
        feats = compute_all_features(state)
        for f in feats:
            f["turn"] = int(state.turn_number)
        trajectory.append({"turn": int(state.turn_number), "players": feats})

    while not state.is_game_over and steps < max_steps:
        p = state.current_player_idx
        acting = (setup_agents if (setup_agents is not None and state.is_setup_phase)
                  else agents)
        a = acting[p].get_action(state)
        if record_trace:
            trace.append((p, a))
        if ACTION_BANK_TRADE_START <= a < ACTION_BANK_TRADE_END:
            maritime_trades[p] += 1
        Rules.execute_action(state, a)
        if a == ACTION_ROLL_DICE:
            dice_seq.append(tuple(state.last_dice_roll))
        if (feature_every and not state.is_setup_phase
                and state.turn_number % feature_every == 0
                and state.turn_number not in recorded_turns):
            recorded_turns.add(state.turn_number)
            snapshot()
        steps += 1
        if (turn_log and not state.is_setup_phase
                and state.turn_number != last_turn_logged):
            last_turn_logged = state.turn_number
            log_turn(state.turn_number)

    if feature_every:
        snapshot()   # always capture the final state
    if turn_log:
        log_turn(-1)  # final state; turn = -1 marks "end of game"

    vp_total = [int(state.players[i].total_victory_points) for i in range(NUM_PLAYERS)]
    vp_visible = [int(state.players[i].victory_points) for i in range(NUM_PLAYERS)]
    return {
        "winner": state.winner,
        "completed": bool(state.is_game_over),
        "vp": vp_total,
        "vp_visible": vp_visible,
        "rank": ranks_from_vp(vp_total, state.winner),
        "dice_seq": dice_seq,
        "maritime_trades": maritime_trades,
        "bank_scarcity_events": int(getattr(state, "bank_scarcity_events", 0)),
        "steps": steps,
        "trace": trace if record_trace else None,
        "trajectory": trajectory if feature_every else None,
        "turn_states": turn_states if turn_log else None,
        "turns": int(state.turn_number),
        "final_features": compute_all_features(state),
    }

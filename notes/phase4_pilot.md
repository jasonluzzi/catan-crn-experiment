# Phase 4 pilot — CRN variance reduction, coupling decay, eligibility, power

Run 2026-12-25 at git `0f38021`: `scripts/run_pilot.py --target 300 --workers 7`, then
`scripts/analyze_pilot.py` (blinded) and `scripts/plot_pilot.py`. iter17 argmax in all
seats; seeds from 10,000 (pre-registration amendment 1). Raw data in `results/pilot_*`.

**Blinding.** The pilot measures noise, coupling and eligibility only. No mean of any
contrast involving INC or DEC was computed or viewed, so the pilot does not inform the
confirmatory H1a test. Means shown below are for the placebo and placement-fit
contrasts only.

## Run
- 607 seeds tried, 300 usable (yield 49%), 19.9 min on 7 workers. Each usable seed was
  played on all five boards in both modes (3,000 games).
- Design checks passed on every usable seed: treatment correct on all boards
  (INC = d+1, DEC = d−1, NEU = d), board-level scarcity identical across all five,
  no divergence during the replayed placement. All 3,000 games finished with a winner.
- Games last a median of 110 turns. 19% of focal ranks (282 of 1,500 in CRN mode)
  were averaged ties.

## Headline: CRN variance ratio, Var(contrast | CRN) / Var(contrast | independent)
Contrast = focal outcome on one board minus on the other, same seed. Paired bootstrap
over seeds (B = 10,000). Below 1 means CRN reduced noise.

| contrast | outcome | SD CRN | SD indep. | variance ratio | 95% CI | r CRN | r indep. |
|---|---|---|---|---|---|---|---|
| **INC vs DEC (primary)** | **rank** | 1.152 | 1.314 | **0.77** | [0.63, 0.94] | 0.39 | 0.18 |
| INC vs DEC | VP | 2.693 | 3.195 | 0.71 | [0.57, 0.87] | 0.47 | 0.25 |
| INC vs DEC | win | 0.518 | 0.527 | 0.97 | [0.79, 1.18] | 0.26 | 0.23 |
| NEU1 vs NEU2 (placebo) | rank | 1.135 | 1.236 | 0.84 | [0.67, 1.06] | 0.44 | 0.34 |
| REF vs NEU1 (one swap) | rank | 1.114 | 1.274 | 0.77 | [0.62, 0.95] | 0.46 | 0.29 |
| INC vs NEU1 | rank | 1.220 | 1.258 | 0.94 | [0.75, 1.17] | 0.33 | 0.28 |
| NEU1 vs DEC | rank | 1.207 | 1.321 | 0.83 | [0.67, 1.04] | 0.35 | 0.18 |

Reading: on the primary contrast CRN removes about **23% of the variance in rank**
(CI 6%–37%) and about 29% for VP, roughly doubling the within-pair correlation of
rank (0.18 → 0.39). For **win** it removes essentially nothing (ratio 0.97, CI spans
1). That is a real but **modest** gain, far from the near-total cancellation an
"identical games" picture would suggest.

## Why the gain is modest: coupling decays within a few turns
- First action divergence (CRN): INC vs DEC median **turn 3** (IQR 2–4); 87% of seeds
  have diverged by turn 5 and all by turn 20. Games last ~110 turns, so action-level
  coupling covers only the opening few percent of a game.
- Treatment size matters for how long coupling lasts: pairs **one swap apart**
  (REF vs NEU1) diverge later — median turn 5 (IQR 3–8), 58% by turn 5 — than pairs
  **two swaps apart** (INC vs DEC, NEU1 vs NEU2: median turn 3).
- The variance ratio does not separate as clearly: INC–DEC 0.77, REF–NEU1 0.77,
  NEU1–NEU2 0.84. With 300 seeds the CIs overlap heavily, so the pilot cannot rank the
  pairs by variance reduction. (Replaces the dropped full-reshuffle arm; see
  LIMITATIONS.md.)
- The distance curves (`results/pilot_distance_curves.png`) show the same thing:
  both modes drift apart steadily; CRN stays somewhat closer throughout (e.g. focal
  |VP difference| at turn 60: 1.51 CRN vs 1.76 independent; hand difference at turn
  5: 3.3 vs 4.0 cards). Hand differences jump in turn 1 in BOTH modes because the
  boards hand out different starting resources before any roll.
- Plausible mechanism for the remaining reduction after actions diverge: dice are
  shared turn by turn, and number tokens never move, so the same tiles produce on the
  same turns in both games. This is an interpretation, not tested here.

## Power (90%, two-sided α = 0.05, δ = 0.313 from calibration v2)
N = 10.51 × SD² / δ², using the pilot's measured SD of the INC–DEC rank contrast:
- **H1a: 143 CRN pairs** (SD 1.152). Independent sampling would need 186.
  (The calibration-based provisional figure was ~132; the pilot SD is a little larger.)
- **H3b (BC vs PPO interaction, ~4×): ~570 pairs.**
- Caveat: the SD itself is estimated from 300 seeds, so N carries sampling error;
  rounding up gives margin (e.g. 160 pairs for H1a).

## Eligibility (overlap) — who the estimand covers
- Usable seeds by focal baseline diversity: d=3: 69, d=4: 231. Excluded: d=2: 13,
  d=3: 121, d=4: 91, d=5: 82.
- So the analyzed population is players starting at **d = 3 or 4, mostly 4 (77%)**:
  the primary contrast is mostly "3 vs 5 distinct resources", partly "2 vs 4". Every
  d=5 and d=2 player is excluded. The H1b split by baseline is 69 vs 231 seeds.
- Skip reasons: no decrease swap 109, focal already at 5 resources 82, no increase
  swap 48, no second neutral swap 36, combinations 32.

## Composition balance (which resources the swaps move)
| board | gained (count of 300) | lost |
|---|---|---|
| INC | ore 74, brick 68, wool 59, lumber 55, grain 44 | wool 79, grain 68, lumber 66, ore 44, brick 43 |
| DEC | grain 75, wool 73, lumber 72, brick 44, ore 36 | grain 72, ore 66, brick 64, lumber 55, wool 43 |

The INC side tends to **gain ore**, and the DEC side tends to **lose ore and grain**:
the composition confound the design anticipated (ore/grain drive cities). This is
structural (INC must add a resource the focal lacks, and iter17's placements often
lack ore) and is why the pre-registered model adjusts for focal ore+grain production.
Opponents touched per swap: INC 0.97, DEC 1.13, NEU1 0.89, NEU2 1.39 (NEU2 is the
second-choice neutral swap, so it touches more opponents; the placebo contrast
therefore also differs in interference).

## Placebo and placement-fit diagnostics (CRN, rank, positive = first board better)
- NEU1 vs NEU2 (placebo): −0.035, 95% CI [−0.163, +0.092].
- REF vs NEU1 (placement fit): −0.032, CI [−0.162, +0.092]; REF vs NEU2: −0.067,
  CI [−0.198, +0.060].
- No detectable placement-fit advantage for the board the agent placed on, but the
  CIs only rule out effects beyond about ±0.16–0.20 rank (roughly half of δ).

## Implications for the main run
1. CRN is worth keeping (23% fewer pairs for the same power on rank) but is not a
   large multiplier; its value for the win outcome is nil.
2. N for H1a ≈ 143 pairs at 90% power; H3b ≈ 570.
3. Report the estimand as "players at baseline 3–4 distinct resources (mostly 4)".
4. The ore/grain imbalance makes the composition adjustment and the placebo/H2
   comparison essential, not optional.

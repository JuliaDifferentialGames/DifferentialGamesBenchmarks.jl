# DifferentialGamesBenchmarks

<p align="center"><img src="https://raw.githubusercontent.com/JuliaDifferentialGames/DifferentialGames.jl/main/docs/src/assets/logo.png" alt="DifferentialGames.jl logo" width="160"></p>

[![Build Status](https://github.com/JuliaDifferentialGames/DifferentialGamesBenchmarks.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaDifferentialGames/DifferentialGamesBenchmarks.jl/actions/workflows/CI.yml?query=branch%3Amain)

Benchmark cases, assumption-removal challenge transformations, independent
evaluation metrics, experiment orchestration, and Makie-based visualization
for the [JuliaDifferentialGames](https://github.com/JuliaDifferentialGames)
ecosystem. Built on top of
[DifferentialGamesBase.jl](https://github.com/JuliaDifferentialGames/DifferentialGamesBase.jl)'s
game/player/solver types — a benchmark case's `truth` is always a real Base
game, never a private copy.

## Classical Games pack

Four official two-player pursuit-evasion cases, each solvable with
[DifferentialGamesBaseSolvers.jl](https://github.com/JuliaDifferentialGames/DifferentialGamesBaseSolvers.jl)'s
`ALGAMES` (all four are built via the PD-GNEP/`SeparableDynamics` path, and
Homicidal Chauffeur/Game of Two Cars additionally need `:ConstrainedGame` for
their turning-rate bounds — `iLQGames` does not declare `:SeparableDynamics`
and will error on any of them):

| Case | `CaseID` | What's being stressed |
| --- | --- | --- |
| Simple Pursuit | `CaseID(:SimplePursuit, :Nominal, v"1")` | Minimal single-integrator pursuit-evasion |
| Homicidal Chauffeur | `CaseID(:HomicidalChauffeur, :Nominal, v"1")` | Dynamics *asymmetry* — nonholonomic, bounded-turning-radius pursuer vs. a free point evader |
| Game of Two Cars | `CaseID(:GameOfTwoCars, :Nominal, v"1")` | Dynamics *symmetry* — both players share the same bounded-turning-radius car dynamics |
| Lady in the Lake | `CaseID(:LadyInTheLake, :Nominal, v"1")` | Asymmetric *domain* — a free-swimming evader vs. a pursuer confined to a 1D angular shore |

```julia
using DifferentialGamesBenchmarks, DifferentialGamesBase, DifferentialGamesBaseSolvers, CairoMakie

case = HOMICIDAL_CHAUFFEUR_NOMINAL_V1
sol  = DifferentialGamesBase.solve(game(case), ALGAMES())
res  = evaluate(homicidal_chauffeur_evaluator(), game(case), sol)

fig = gameplot(case, sol; preset = :publication)
```

Or run the whole pipeline through `Experiment`/`run`:

```julia
experiment = Experiment(case, ALGAMES(); evaluator = homicidal_chauffeur_evaluator())
result = run(experiment)
dashboard(result)
```

See `test/` for a runnable example of every case, and
`src/cases/common.jl` for the shared two-player pursuit-evasion helpers
(`capture_evaluator`, `two_agent_visual_model`) that the first three cases
build on. Lady in the Lake needs bespoke geometry/cost functions instead —
see `src/cases/lady_in_the_lake.jl` for why.

## FALCON suite

Two hard, non-convex benchmarks ported from the validation suite of FALCON
(Outland & Arya, *A Fast, Convergent Algorithm for Solving Non-convex
Partially-Decoupled Generalized Nash Equilibrium Problems*). They are
solver-agnostic Base games; the differences from the FALCON scripts are listed
at the top of each source file.

| Case | `CaseID` | What's being stressed |
| --- | --- | --- |
| Hallway passing | `CaseID(:HallwayPassing, :Nominal, v"1")` | Three unicycles through an S-shaped double-choke corridor; single-file passage forced by chokes narrower than the safe distance |
| Racing (Austin) | `CaseID(:Racing, :AustinNominal, v"1")` | Two dynamic-bicycle cars (Pacejka tyres) racing head-to-head on a 20 m track segment; competitive terminal progress, contouring/lag cost, track-boundary and collision constraints |

```julia
using DifferentialGamesBenchmarks, DifferentialGamesBase, DifferentialGamesBaseSolvers

P  = HallwayParameters()
g  = hallway_game(P)
ws = hallway_warmstart(P)                        # the straight-line initialisation crosses the walls
sol = DifferentialGamesBase.solve(g, ALGAMES(; outer_iter = 30, inner_iter = 15); warmstart = ws)
evaluate(hallway_passing_evaluator(; params = P), g, sol).quality[:min_separation]

track = austin_track()
g2  = racing_game(track)
sol2 = DifferentialGamesBase.solve(g2, ALGAMES(; outer_iter = 20, inner_iter = 15); warmstart = racing_warmstart(track))
evaluate(racing_evaluator(; track), g2, sol2).quality[:track_clearance]
```

**Neither game is solved to convergence by a solver in this ecosystem.**
`ALGAMES` reaches an almost feasible hallway plan (slowly, and only from a good
warm start); on racing its line search returns a zero step and the result is
the warm-start rollout. The default `:nash_residual` metric is a cost-consistency
check, not an optimality test, and reports 0 for such a result. See the
documentation's *Benchmark suite* section.

## LQ Games family

The second scientific family (analytic/reference backbone): genuine
linear-quadratic Nash games built via `DifferentialGamesBase.LQGameProblem`
and solved *exactly* by `FNELQ`'s coupled Riccati recursion, rather than
approximately by ALGAMES/iLQGames.

| Case | `CaseID` | What's being stressed |
| --- | --- | --- |
| LQ Formation (rendezvous) | `CaseID(:LQFormation, :Nominal, v"1")` | Leader/follower LQ Nash game with a known closed-form solution |

```julia
using DifferentialGamesBenchmarks, DifferentialGamesBase, DifferentialGamesBaseSolvers

case = LQ_FORMATION_NOMINAL_V1
sol  = DifferentialGamesBase.solve(game(case), FNELQ())
res  = evaluate(lq_formation_evaluator(), game(case), sol)
```

**A real bug in `FNELQ` was found while building this case** and is documented in
detail at the top of `src/cases/lq_formation.jl`: its affine (`q`/`r`) cost-term
handling in the backward Riccati recursion has a sign error, causing it to
converge to the mirror image of the intended target whenever a stage/terminal
cost has a nonzero linear term. Reproduced independently against a from-scratch
Riccati recursion. This case works around it by using a zero-offset (rendezvous)
target, which never exercises the buggy code path — the underlying `FNELQ` bug
is not fixed here and should be tracked separately in
`DifferentialGamesBaseSolvers.jl`.

## FALCON suite additions

| Case / function | What it is |
| --- | --- |
| `CaseID(:Racing, :AustinHairpin, v"1")` | The first hairpin of the Austin track (30 m segment, 4 s), the sharp-corner example of the FALCON paper |
| `CaseID(:HallwayPassing, :Communication, v"1")` | The hallway with a hard communication range (convoy constraint), 30 s |
| `austin_benchmark_initial_conditions()` | The 50 initial conditions of the FALCON-vs-DG-SQP comparison and the Python DG-SQP results on them |
| `racing_game_from_ic(i)` | The Austin racing game started from the `i`-th of them |

## Benchmark families

Cases are organised into five collections. The family is a label (see `cases_in_family`, `case_metadata`), not part of
the game types: `game(case)` is always a plain `DifferentialGamesBase` problem, and `CaseMetadata` records the actual
mathematical properties (structure, time model, uncertainty, information, dynamics, constraints, equilibrium, reference).

| Family | Purpose | Cases |
| --- | --- | --- |
| `:classical` | Correctness against established differential-game theory | Simple Pursuit, Homicidal Chauffeur (+ `SingleObstacle`, `ObstacleCorridor`, `MultipleObstacles`), Game of Two Cars, Lady in the Lake |
| `:standard` | Competitive nonlinear multi-agent planning (the former "FALCON suite") | Hallway Passing (+ communication), Racing Austin (+ hairpin, 50 ICs), Drone Racing (`Planar`, `Spatial`) |
| `:marl` | Learning-based comparison (optional, needs `DifferentialGamesMARL`) | MADDPG-paper tasks: `MARLCooperativeNavigation`, `MARLPredatorPrey`, `MARLPhysicalDeception`, `MARLKeepAway` |
| `:spacecraft` | Orbital games in the planar HCW frame, implemented directly in Julia | `SpacecraftPursuitEvasion` (+ `KeepOut`), `LadyBanditGuard` (`OneVsOne`, `TwoVsTwo`), `SunBlocking`, `SpacecraftInspection` |
| `:reference` | Analytical correctness checks for solvers | LQ Formation, `LQReference.GeneralSum`, `LQReference.Symmetric`, stochastic / chance-constrained LQ |

```julia
cases_in_family(:spacecraft)            # CaseIDs
case_metadata(HOMICIDAL_CHAUFFEUR_CORRIDOR_V1)
```

### What is and is not validated

* **Homicidal Chauffeur with obstacles.** The obstacles are hard private state constraints on *both* players, not penalties.
  All three layouts are solved by `ALGAMES` to a feasible plan; `:obstacle_clearance_min` is recomputed from the trajectories.
  The obstacle-free game remains the reference case. (A first corridor with a 0.8 gap was not solved; the shipped gap is 1.2.)
* **Drone racing.** Planar and 3D double integrators with a clock state (solvers disagree on what they pass as `t` to a stage
  cost, so time-dependent references read the clock from the state). `ALGAMES` converges, all gates are passed and the
  separation constraint holds. Gate crossing is a tracking reference plus the `:gates_passed_min` metric, not a hard constraint.
  The rigid-body quadrotor tier is **not** implemented.
* **Spacecraft.** Planar HCW only (no eccentric / CR3BP dynamics). Initial states lie on drift-free relative orbits
  (`ẏ = −2x`): a spacecraft at rest off the origin drifts away exponentially and swamps every game. Pursuit–Evasion,
  Lady–Bandit–Guard (the bandit reaches the lady), Sun-Blocking and Inspection (inspection succeeds) all solve with ALGAMES
  and FALCON, but the two solvers can land on *different* local equilibria (Pursuit–Evasion: ALGAMES captures, FALCON's
  plan escapes). **Sun-Blocking still produces no shadowing (`:shadow_fraction = 0`)**: treat it as a challenge case. The
  `KeepOut` pursuit–evasion variant does not converge with ALGAMES. Inspection uses a fixed horizon, not a variable-duration game.
* **Solver-agnostic by construction.** ALGAMES treats a `SeparableDynamics` function as the continuous right-hand side and
  hands costs/constraints the *joint* vectors; FALCON treats it as the discrete one-step map and hands them the player's *own*
  `(x, u)` plus every player's trajectory in `p.z_full`. All cases therefore use `step_aware_dynamics` (RK4 step when
  `p` carries `:timestep`, continuous RHS otherwise), `solver_agnostic_objective` (rebuilds the joint vectors from
  `p.z_full`) and `agnostic_control_bounds` (a bound that reads the right block of either vector; `ControlBounds`'
  single offset cannot).
* **Reference games.** `lq_feedback_nash_costs` is a from-scratch coupled Riccati recursion; `FNELQ` matches it to
  round-off on both LQ cases. A zero-sum LQ reference is *not* provided: `LQStageCost` requires PSD weights.
* **MARL.** Registered by the package extension when `DifferentialGamesMARL` is loaded. These are the MADDPG-paper *tasks*
  as built by `DifferentialGamesMARL` (separable point masses; pushing contacts replaced by constraints), not bit-compatible
  ports of the MPE / PettingZoo / VMAS code. VMAS and BenchMARL tasks are not included.
* The `:nash_residual` metric is still the cost-consistency check described above, not an optimality measure; it has **not**
  been renamed or replaced by an independent best-response gap.

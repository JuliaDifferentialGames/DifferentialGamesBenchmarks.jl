# ============================================================================
# cases/car_merging.jl
#
# Multi-car traffic merging, the benchmark problem of the RD3G paper (Zhang & Tsiotras,
# ICRA 2025, Sec. V-B.1) and of its reference implementation
# (github.com/Nick-Zhang1996/RD3G, examples/car_merge_kinematic_bicycle.py).
#
# Cars drive in two adjacent lanes. About two thirds start in the main (left) lane, the rest
# in the right lane, with random longitudinal offsets and speeds in [2, 3). Every car wants to
# be in the left lane (`y = y_ref`) at speed `v_ref`, so the right-lane cars must merge into gaps
# that are in general too small for a comfortable merge: the cars have to negotiate.
#
#   state   xᵢ = [x, y, v, θ]            (x forward, y leftward, heading θ counter-clockwise)
#   control uᵢ = [a, δ]                  (acceleration, steering angle)
#   ẋ = [v cos(θ+β), v sin(θ+β), a, (v/l_r) sin β],   β = atan(tan δ · l_r/(l_f+l_r))
#   Jᵢ = Σ_k  q_y (y−y_ref)² + q_v (v−v_ref)² + q_θ θ² + r_u ‖u‖²   (the terminal cost is the state part)
#   hᵢⱼ = R² − (xᵢ−xⱼ)² − (yᵢ−yⱼ)² ≤ 0   for every pair                 (circular exclusion zone)
#
# Defaults are the reference's: T = 20 steps of dt = 0.2, l_f = l_r = 1, lane width 2.2, spacing 5.4,
# R = 2, q = (0.1, 0.01, 1), r_u = 0.3, no control or state bounds, initial controls zero.
#
# Port notes (what differs from the reference script):
#   * The reference hands its solver the forward-Euler map x + dt·ẋ; here, as for every case in this
#     package, the continuous right-hand side is given and each solver integrates it (RK4, zero-order hold).
#   * The reference draws the initial state from an unseeded global RNG; here it is reproducible from
#     `CarMergingParameters.seed` (same distributions: lane split `⌊0.67 N⌋`, main-lane x = 5.4 k + U[0,1),
#     one shared U[−2.5, 2.5) offset for the merge lane, speeds 2 + U[0,1)).
#   * The reference's target lateral position is `y_ref = 1` for every car (merge-lane cars start at −1.1,
#     main-lane cars at +1.1); kept.
# ============================================================================

"""
    CarMergingParameters

Parameters of the merging game, see [`car_merging_game`](@ref). Defaults are those of the RD3G reference
implementation.
"""
Base.@kwdef struct CarMergingParameters
    N::Int                   = 20
    dt::Float64              = 0.2
    track_width::Float64     = 2.2
    spacing::Float64         = 5.4
    main_fraction::Float64   = 0.67
    collision_radius::Float64 = 2.0
    lf::Float64              = 1.0
    lr::Float64              = 1.0
    y_ref::Float64           = 1.0
    v_ref::Float64           = 2.0
    q_y::Float64             = 0.1
    q_v::Float64             = 0.01
    q_θ::Float64             = 1.0
    r_u::Float64             = 0.3
    seed::Int                = 1
end

"""
    car_merging_lane_split(n_cars, p::CarMergingParameters) -> (n_main, n_merge)

Number of cars in the main (left) and merge (right) lane: `min(⌊main_fraction · n_cars⌋, n_cars − 1)` and the rest.
"""
function car_merging_lane_split(n_cars::Int, p::CarMergingParameters)
    n_main = min(floor(Int, p.main_fraction * n_cars), n_cars - 1)
    return n_main, n_cars - n_main
end

"""
    car_merging_initial_states(n_cars, p::CarMergingParameters = CarMergingParameters()) -> Vector{Vector{Float64}}

Initial states `[x, y, v, θ]` of the cars, main-lane cars first (`y = +width/2`), then the merge lane
(`y = −width/2`). Reproducible from `p.seed`.
"""
function car_merging_initial_states(n_cars::Int, p::CarMergingParameters = CarMergingParameters())
    n_cars >= 2 || throw(ArgumentError("car merging needs at least 2 cars"))
    rng = Random.Xoshiro(p.seed)
    n_main, n_merge = car_merging_lane_split(n_cars, p)
    lin(n) = n == 1 ? [0.0] : collect(range(0.0, (n - 1) * p.spacing; length = n))   # numpy linspace(0, (n-1)·spacing, n)
    x_main  = lin(n_main) .+ rand(rng, n_main)
    x_merge = (rand(rng) - 0.5) * 2 * 2.5 .+ lin(n_merge) .+ rand(rng, n_merge)
    v_main  = 2.0 .+ rand(rng, n_main)
    v_merge = 2.0 .+ rand(rng, n_merge)
    return vcat([[x_main[k],  p.track_width / 2, v_main[k],  0.0] for k in 1:n_main],
                [[x_merge[k], -p.track_width / 2, v_merge[k], 0.0] for k in 1:n_merge])
end

"""
    car_bicycle_dynamics(p::CarMergingParameters) -> (x, u, p, t) -> ẋ

Continuous kinematic bicycle `x = [x, y, v, θ]`, `u = [a, δ]` (see the file header).
"""
function car_bicycle_dynamics(p::CarMergingParameters)
    lf, lr = p.lf, p.lr
    return function (x, u, _, _)
        β = atan(tan(u[2]) * lr / (lf + lr))
        return [x[3] * cos(x[4] + β), x[3] * sin(x[4] + β), u[1], x[3] / lr * sin(β)]
    end
end

"""
    car_merging_game(n_cars, p::CarMergingParameters = CarMergingParameters()) -> GameProblem

The `n_cars`-car merging game as a PD-GNEP: separable kinematic-bicycle dynamics, the quadratic-in-state
per-car cost of the file header and one shared inequality with a row per pair of cars (circular exclusion
zone: centre distance `≥ p.collision_radius`).
"""
function car_merging_game(n_cars::Int, p::CarMergingParameters = CarMergingParameters())
    starts = car_merging_initial_states(n_cars, p)
    n_x, n_u = 4, 2
    dyn = step_aware_dynamics(car_bicycle_dynamics(p), p.dt)

    players = map(1:n_cars) do i
        ox, ou = n_x * (i - 1), n_u * (i - 1)
        own_x(x) = length(x) == n_x * n_cars ? x[ox+1:ox+n_x] : x
        own_u(u) = length(u) == n_u * n_cars ? u[ou+1:ou+n_u] : u
        state_cost(xo) = p.q_y * (xo[2] - p.y_ref)^2 + p.q_v * (xo[3] - p.v_ref)^2 + p.q_θ * xo[4]^2
        stage = DifferentialGamesBase.NonlinearStageCost(
            (x, u, _, _) -> (uo = own_u(u); state_cost(own_x(x)) + p.r_u * (uo[1]^2 + uo[2]^2));
            is_separable = true)
        term = DifferentialGamesBase.NonlinearTerminalCost((x, _) -> state_cost(own_x(x)))
        DifferentialGamesBase.PlayerSpec(i, n_x, n_u, starts[i], dyn,
            DifferentialGamesBase.PlayerObjective(i, stage, term), Any[])
    end

    pairs = [(i, j) for i in 1:n_cars for j in i+1:n_cars]
    R2 = p.collision_radius^2
    shared = Any[DifferentialGamesBase.SharedInequality(collect(1:n_cars);
        func = (x, _, _, _) -> [R2 - (x[n_x*(i-1)+1] - x[n_x*(j-1)+1])^2 - (x[n_x*(i-1)+2] - x[n_x*(j-1)+2])^2
                                for (i, j) in pairs],
        dim = length(pairs))]
    return DifferentialGamesBase.PDGNEProblem(players,
        convert(Vector{DifferentialGamesBase.AbstractSharedConstraint}, shared),
        Float64(p.N * p.dt), Float64(p.dt))
end

# ── metrics (recomputed from the trajectories, never from solver flags) ─────────────────────────

"""
    car_merging_min_separation(game, sol) -> Float64

Smallest centre-to-centre distance between any two cars over all time steps.
"""
function car_merging_min_separation(game, sol::DifferentialGamesBase.GNEPSolution)
    fg = _forward_game(game)
    Xm, _, _ = _joint_state_control_matrices(game, sol)
    offs = fg.metadata.state_offsets
    n = DifferentialGamesBase.n_players(fg)
    return minimum(hypot(Xm[offs[i]+1, k] - Xm[offs[j]+1, k], Xm[offs[i]+2, k] - Xm[offs[j]+2, k])
                   for i in 1:n for j in i+1:n for k in axes(Xm, 2))
end

"""
    car_merging_lane_error(game, sol; params) -> Float64

Largest `|y − y_ref|` over the cars at the final time: how far the worst car is from the target lane.
"""
function car_merging_lane_error(game, sol::DifferentialGamesBase.GNEPSolution; params = CarMergingParameters())
    fg = _forward_game(game)
    Xm, _, _ = _joint_state_control_matrices(game, sol)
    offs = fg.metadata.state_offsets
    return maximum(abs(Xm[offs[i]+2, end] - params.y_ref) for i in 1:DifferentialGamesBase.n_players(fg))
end

"""
    car_merging_evaluator(; params = CarMergingParameters()) -> Evaluator

`default_evaluator()` plus `:min_separation` (smallest centre distance, to compare with the exclusion radius)
and `:lane_error` (largest final distance to the target lane).
"""
function car_merging_evaluator(; params = CarMergingParameters())
    ev = default_evaluator()
    ev.quality_metrics[:min_separation] = (g, s) -> car_merging_min_separation(g, s)
    ev.quality_metrics[:lane_error]     = (g, s) -> car_merging_lane_error(g, s; params)
    return ev
end

"""
    car_merging_visual_model(game, sol) -> NamedTuple

Car paths for `gameplot`.
"""
function car_merging_visual_model(game, sol::DifferentialGamesBase.GNEPSolution)
    fg = _forward_game(game)
    Xm, _, times = _joint_state_control_matrices(game, sol)
    offs = fg.metadata.state_offsets
    agents = [(player_id = i, label = "Car $i", positions = Xm[offs[i]+1:offs[i]+2, :],
               heading = Xm[offs[i]+4, :]) for i in 1:DifferentialGamesBase.n_players(fg)]
    return (agents = agents, times = times)
end

# ── registered cases: 2 … 8 cars (the range of the RD3G paper's Table I) ──────────────────────────

"""
    car_merging_case(n_cars; params = CarMergingParameters()) -> BenchmarkCase

The `n_cars`-car merging benchmark case, `CaseID(:CarMerging, :Cars<n>, v"1")`.
"""
car_merging_case(n_cars::Int; params::CarMergingParameters = CarMergingParameters()) = BenchmarkCase{Float64}(
    CaseID(:CarMerging, Symbol("Cars", n_cars), v"1"),
    () -> car_merging_game(n_cars, params),
    FullModelAccess(),
    "$n_cars kinematic-bicycle cars merge from two lanes into one under pairwise circular exclusion " *
    "constraints (T = $(params.N), dt = $(params.dt)). The benchmark problem of the RD3G paper.",
    ["Zhang, Z. & Tsiotras, P. Residual Descent Differential Dynamic Game (RD3G) – A Fast Newton Solver for Constrained General Sum Games. ICRA 2025."],
)

const CAR_MERGING_2_V1 = car_merging_case(2)
const CAR_MERGING_3_V1 = car_merging_case(3)
const CAR_MERGING_4_V1 = car_merging_case(4)
const CAR_MERGING_5_V1 = car_merging_case(5)
const CAR_MERGING_6_V1 = car_merging_case(6)
const CAR_MERGING_7_V1 = car_merging_case(7)
const CAR_MERGING_8_V1 = car_merging_case(8)

for case in (CAR_MERGING_2_V1, CAR_MERGING_3_V1, CAR_MERGING_4_V1, CAR_MERGING_5_V1,
             CAR_MERGING_6_V1, CAR_MERGING_7_V1, CAR_MERGING_8_V1)
    register_case!(case)
    register_visualizer!(case.id, car_merging_visual_model)
end

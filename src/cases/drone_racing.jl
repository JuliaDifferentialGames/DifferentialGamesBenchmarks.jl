# ============================================================================
# cases/drone_racing.jl
#
# Competitive drone racing, a general-sum PD-GNEP in the spirit of Wang,
# Taubner & Schwager (2020), "Multi-agent sensitivity enhanced iterative best
# response: A real-time game theoretic planner for drone racing in 3D
# environments". Two or more drones fly the same ordered gate sequence; each
# minimises its own cost and they are coupled only through the shared pairwise
# separation constraint.
#
# Model (per drone i, point-mass double integrator in `dim` ∈ {2, 3} dimensions):
#     ṗ = v,   v̇ = a,   ċ = 1,       ‖a‖_∞ ≤ a_max,   ‖v‖₂ ≤ v_max.
# The clock state c (c(0) = 0) carries time into the cost: solvers do not agree on what they pass as `t` to a stage
# cost (ALGAMES passes the step index), so a time-varying reference must read the clock from the state instead.
# Cost (general-sum, one per drone):
#     J_i = w_p ‖p_i(T) − g_K − ℓ_i‖_ε  +  ∫ w_e ‖p_i − r(t)‖² + w_u ‖a_i‖² dt
# with r_i(t) the piecewise-linear reference through the gates at uniform gate
# times, shifted by the drone's lateral lane offset (so the drones do not start on top of one another: with a common
# reference the separation constraint has a vanishing gradient at coincidence and the solver stalls there), g_K the last gate, ℓ_i the lane offset, and ‖·‖_ε = sqrt(‖·‖² + ε) (a smooth progress
# measure: ending closer to the finish is better). Coupling constraint:
#     ‖p_i − p_j‖ ≥ d_min   for all pairs.
#
# Differences from the paper (stated rather than hidden): gate crossing is NOT
# a hard constraint — gates enter through the tracking reference, and the
# evaluator reports the independent `:gates_passed` / `:gate_miss_max` metrics —
# and the rigid-body quadrotor model of the roadmap's third tier is not
# implemented; only the planar and 3D double integrators are.
# ============================================================================

"""
    DroneRacingParameters

Course and weights of the drone racing games. `dim` is 2 (planar) or 3.
"""
Base.@kwdef struct DroneRacingParameters
    dim::Int            = 2
    n_drones::Int       = 2
    N::Int              = 60
    dt::Float64         = 0.1
    v_max::Float64      = 3.0
    a_max::Float64      = 6.0
    d_min::Float64      = 0.3
    gate_radius::Float64 = 0.5
    w_p::Float64        = 60.0
    w_e::Float64        = 15.0
    w_u::Float64        = 0.05
    start_spacing::Float64 = 0.4
end

"""
    drone_racing_gates(p::DroneRacingParameters) -> Vector{Vector{Float64}}

Ordered gate centres of the course (a diamond loop; alternating altitude when `dim == 3`).
"""
function drone_racing_gates(p::DroneRacingParameters)
    g2 = [[2.0, 0.0], [4.0, 2.0], [2.0, 4.0], [0.0, 2.0]]
    p.dim == 2 && return g2
    zs = [0.0, 0.6, 1.2, 0.6]
    return [vcat(g2[k], zs[k]) for k in eachindex(g2)]
end

"""
    drone_racing_starts(p) -> Vector{Vector{Float64}}

Initial states `[p; v; clock]` of the drones, staggered along the lateral axis behind the first gate.
"""
function drone_racing_starts(p::DroneRacingParameters)
    return map(1:p.n_drones) do i
        off = (i - (p.n_drones + 1) / 2) * p.start_spacing
        pos = p.dim == 2 ? [-0.5, 0.0] : [-0.5, 0.0, 0.0]
        pos[2] += off
        vcat(pos, zeros(p.dim), 0.0)
    end
end

"""
    drone_racing_lane_offset(p, i) -> Float64

Lateral (y) offset of drone `i`'s reference line.
"""
drone_racing_lane_offset(p::DroneRacingParameters, i::Int) = (i - (p.n_drones + 1) / 2) * p.start_spacing

"""
    drone_racing_reference(p, t, i = 0) -> Vector{Float64}

Reference position at time `t` (lane `i`, or the centre line for `i = 0`) on the piecewise-linear path from the course origin
through the gates (gate `k` is reached at `k·T/K`).
"""
function drone_racing_reference(p::DroneRacingParameters, t::Real, i::Int = 0)
    gates = drone_racing_gates(p)
    K = length(gates)
    T = p.N * p.dt
    pts = vcat([p.dim == 2 ? [-0.5, 0.0] : [-0.5, 0.0, 0.0]], gates)
    τ = clamp(t / T, 0.0, 1.0) * K
    k = min(floor(Int, τ), K - 1)
    α = τ - k
    r = (1 - α) .* pts[k+1] .+ α .* pts[k+2]
    i > 0 && (r[2] += drone_racing_lane_offset(p, i))
    return r
end

"""
    drone_racing_game(p::DroneRacingParameters = DroneRacingParameters()) -> GameProblem

Build the drone racing game as a PD-GNEP. See the file header for the formulation.
"""
function drone_racing_game(p::DroneRacingParameters = DroneRacingParameters())
    d, n_p = p.dim, p.n_drones
    n_x, n_u = 2d + 1, d
    starts = drone_racing_starts(p)
    gates = drone_racing_gates(p)
    gfinal = gates[end]
    ε = 1e-3
    lane_vec(i) = (v = zeros(d); v[2] = drone_racing_lane_offset(p, i); v)
    dyn = (x, u, _, _) -> vcat(x[d+1:2d], u, 1.0)

    players = map(1:n_p) do i
        ox, ou = n_x * (i - 1), n_u * (i - 1)
        own_x(x) = length(x) == n_x * n_p ? x[ox+1:ox+n_x] : x
        own_u(u) = length(u) == n_u * n_p ? u[ou+1:ou+n_u] : u
        stage = DifferentialGamesBase.NonlinearStageCost(
            (x, u, _, _) -> begin
                xo = own_x(x)
                p.w_e * sum(abs2, xo[1:d] .- drone_racing_reference(p, xo[2d+1], i)) + p.w_u * sum(abs2, own_u(u))
            end; is_separable = true)
        term = DifferentialGamesBase.NonlinearTerminalCost(
            (x, _) -> p.w_p * sqrt(sum(abs2, own_x(x)[1:d] .- (gfinal .+ lane_vec(i))) + ε))
        speed = DifferentialGamesBase.PrivateInequality(i;
            func = (x, _, _, _) -> [sum(abs2, own_x(x)[d+1:2d]) - p.v_max^2],
            dim = 1, depends_on_control = false)
        bounds = agnostic_control_bounds(i, fill(n_u, n_p), fill(-p.a_max, n_u), fill(p.a_max, n_u))
        DifferentialGamesBase.PlayerSpec(i, n_x, n_u, starts[i], step_aware_dynamics(dyn, p.dt),
            DifferentialGamesBase.PlayerObjective(i, stage, term), [bounds, speed])
    end

    pairs = [(i, j) for i in 1:n_p for j in i+1:n_p]
    pos(x, i) = x[n_x*(i-1)+1:n_x*(i-1)+d]
    shared = DifferentialGamesBase.AbstractSharedConstraint[
        DifferentialGamesBase.SharedInequality(collect(1:n_p);
            func = (x, _, _, _) -> [p.d_min^2 - sum(abs2, pos(x, i) .- pos(x, j)) for (i, j) in pairs],
            dim = length(pairs))]
    return DifferentialGamesBase.PDGNEProblem(players, shared, Float64(p.N * p.dt), Float64(p.dt))
end

"""
    drone_racing_warmstart(p) -> WarmstartData

Open-loop PD tracking of the reference path by each drone (ignoring the other drones),
saturated to the acceleration bound. Only the controls are used by `ALGAMES`.
"""
function drone_racing_warmstart(p::DroneRacingParameters = DroneRacingParameters())
    d = p.dim
    starts = [s[1:2d] for s in drone_racing_starts(p)]
    kp, kd = 8.0, 4.0
    trajs = map(1:p.n_drones) do i
        x = copy(starts[i])
        U = zeros(d, p.N)
        for k in 1:p.N
            t = (k - 1) * p.dt
            r = drone_racing_reference(p, t + p.dt, i)
            vref = (r .- x[1:d]) ./ p.dt
            vref .*= min(1.0, 0.9 * p.v_max / max(norm(vref), 1e-9))
            u = clamp.(kp .* (r .- x[1:d]) .+ kd .* (vref .- x[d+1:2d]) .- kd .* x[d+1:2d] .* 0, -p.a_max, p.a_max)
            U[:, k] = u
            x = vcat(x[1:d] .+ p.dt .* x[d+1:2d] .+ 0.5 * p.dt^2 .* u, x[d+1:2d] .+ p.dt .* u)
        end
        DifferentialGamesBase.Trajectory{Float64}(i, zeros(2d + 1, p.N + 1), U, collect(0.0:p.dt:p.N*p.dt), 0.0)
    end
    return DifferentialGamesBase.WarmstartData{Float64}(trajs, nothing, Dict{Symbol,Any}())
end

# Per-drone position matrices (dim × steps) from the joint trajectory.
function _drone_positions(game, sol, p::DroneRacingParameters)
    fg = _forward_game(game)
    Xm, _, times = _joint_state_control_matrices(game, sol)
    offs = fg.metadata.state_offsets
    return [Xm[offs[i]+1:offs[i]+p.dim, :] for i in 1:p.n_drones], times
end

"""
    drone_racing_gate_metrics(game, sol; params) -> (gates_passed::Vector{Int}, gate_miss_max::Float64)

Independent gate check on the trajectories: gate `k` counts as passed by a drone when the path comes within
`gate_radius` of it after gate `k−1` was passed (order matters). `gate_miss_max` is the largest distance by which any
drone misses a gate (the distance of closest approach, over all drones and gates).
"""
function drone_racing_gate_metrics(game, sol; params::DroneRacingParameters)
    P, _ = _drone_positions(game, sol, params)
    gates = drone_racing_gates(params)
    passed = Int[]
    miss = 0.0
    for pos in P
        k0 = 1
        n = 0
        for g in gates
            ds = [norm(pos[:, k] .- g) for k in axes(pos, 2)]
            miss = max(miss, minimum(ds))
            idx = findfirst(<=(params.gate_radius), ds[k0:end])
            idx === nothing && break
            n += 1
            k0 += idx - 1
        end
        push!(passed, n)
    end
    return passed, miss
end

"""
    drone_racing_min_separation(game, sol; params) -> Float64
"""
function drone_racing_min_separation(game, sol; params::DroneRacingParameters)
    P, _ = _drone_positions(game, sol, params)
    return minimum(minimum(norm(P[i][:, k] .- P[j][:, k]) for k in axes(P[i], 2))
                   for i in 1:params.n_drones for j in i+1:params.n_drones)
end

"""
    drone_racing_max_speed(game, sol; params) -> Float64
"""
function drone_racing_max_speed(game, sol; params::DroneRacingParameters)
    fg = _forward_game(game)
    Xm, _, _ = _joint_state_control_matrices(game, sol)
    offs = fg.metadata.state_offsets
    d = params.dim
    return maximum(norm(Xm[offs[i]+d+1:offs[i]+2d, k]) for i in 1:params.n_drones for k in axes(Xm, 2))
end

"""
    drone_racing_evaluator(; params) -> Evaluator

`default_evaluator()` plus `:min_separation`, `:max_speed`, `:gates_passed_min` (fewest gates passed by any drone)
and `:gate_miss_max`.
"""
function drone_racing_evaluator(; params::DroneRacingParameters = DroneRacingParameters())
    ev = default_evaluator()
    ev.quality_metrics[:min_separation] = (g, s) -> drone_racing_min_separation(g, s; params)
    ev.quality_metrics[:max_speed] = (g, s) -> drone_racing_max_speed(g, s; params)
    ev.quality_metrics[:gates_passed_min] = (g, s) -> minimum(drone_racing_gate_metrics(g, s; params)[1])
    ev.quality_metrics[:gate_miss_max] = (g, s) -> drone_racing_gate_metrics(g, s; params)[2]
    return ev
end

const DRONE_RACING_2D_V1 = BenchmarkCase{Float64}(
    CaseID(:DroneRacing, :Planar, v"1"),
    () -> drone_racing_game(DroneRacingParameters(dim = 2)),
    FullModelAccess(),
    "Two planar double-integrator drones race through a four-gate diamond course; general-sum costs coupled by a " *
    "pairwise separation constraint. Inexpensive enough to sweep many initial conditions.",
    ["Wang, Z., Taubner, T. & Schwager, M. (2020). Multi-agent sensitivity enhanced iterative best response: a real-time " *
     "game theoretic planner for drone racing in 3D environments. Robotics and Autonomous Systems 125."],
)
const DRONE_RACING_3D_V1 = BenchmarkCase{Float64}(
    CaseID(:DroneRacing, :Spatial, v"1"),
    () -> drone_racing_game(DroneRacingParameters(dim = 3)),
    FullModelAccess(),
    "Two 3D double-integrator drones race through the four-gate course with alternating altitude.",
    ["Wang, Z., Taubner, T. & Schwager, M. (2020). Robotics and Autonomous Systems 125."],
)
register_case!(DRONE_RACING_2D_V1)
register_case!(DRONE_RACING_3D_V1)

function drone_racing_visual_model(game, sol; params::DroneRacingParameters = DroneRacingParameters())
    P, times = _drone_positions(game, sol, params)
    agents = [(player_id = i, label = "Drone $i", positions = P[i][1:2, :]) for i in 1:params.n_drones]
    gates = [(center = g[1:2], radius = params.gate_radius) for g in drone_racing_gates(params)]
    return (agents = agents, gates = gates, times = times)
end
register_visualizer!(DRONE_RACING_2D_V1.id, (g, s) -> drone_racing_visual_model(g, s; params = DroneRacingParameters(dim = 2)))
register_visualizer!(DRONE_RACING_3D_V1.id, (g, s) -> drone_racing_visual_model(g, s; params = DroneRacingParameters(dim = 3)))

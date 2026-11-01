# ============================================================================
# cases/common.jl
#
# Shared helpers for the Classical Games pack. All four games (Simple
# Pursuit, Homicidal Chauffeur, Game of Two Cars, Lady in the Lake) are
# 2-player pursuit-evasion variants built via the PD-GNEP path, so capture-
# style geometry (positions, separation, capture radius) is genuinely shared
# logic — factored here once instead of duplicated per case file.
# ============================================================================

"""
    two_player_positions(game, sol; pos_dim=2) -> (pos1, pos2, times)

Slice out each of the two players' leading `pos_dim` state components from
the *joint* state (via `_joint_state_control_matrices` +
`GameMetadata.state_offsets`), rather than trusting `get_trajectory(sol,
i).states` to already be player `i`'s private slice — some solvers (e.g.
ALGAMES) populate every player's `Trajectory` with the full joint state
rather than a private per-player slice, despite the general `Trajectory`
docstring describing the PD-GNEP private-state convention.
"""
function two_player_positions(game, sol::DifferentialGamesBase.GNEPSolution; pos_dim::Int = 2)
    fg = _forward_game(game)
    Xm, _, times = _joint_state_control_matrices(game, sol)
    off1, off2 = fg.metadata.state_offsets[1], fg.metadata.state_offsets[2]
    return Xm[off1+1:off1+pos_dim, :], Xm[off2+1:off2+pos_dim, :], times
end

"""
    two_player_separation(game, sol; pos_dim=2) -> (dists, times)

Euclidean separation between the two players' positions at every time step.
"""
function two_player_separation(game, sol::DifferentialGamesBase.GNEPSolution; pos_dim::Int = 2)
    pos1, pos2, times = two_player_positions(game, sol; pos_dim = pos_dim)
    Δ = pos1 .- pos2
    return vec(sqrt.(sum(Δ .^ 2, dims = 1))), times
end

"""
    capture_radius_min(game, sol; pos_dim=2) -> Float64

Minimum separation achieved between the two players over the trajectory.
Independent recomputation from the trajectories — never trusts solver
convergence flags.
"""
function capture_radius_min(game, sol::DifferentialGamesBase.GNEPSolution; pos_dim::Int = 2)
    dists, _ = two_player_separation(game, sol; pos_dim = pos_dim)
    return minimum(dists)
end

"""
    time_to_capture(game, sol; capture_radius, pos_dim=2) -> Float64

First time at which separation drops to `capture_radius` or below; `Inf` if
never captured over the horizon.
"""
function time_to_capture(game, sol::DifferentialGamesBase.GNEPSolution;
                          capture_radius::Real, pos_dim::Int = 2)
    dists, times = two_player_separation(game, sol; pos_dim = pos_dim)
    idx = findfirst(<=(capture_radius), dists)
    return idx === nothing ? Inf : times[idx]
end

"""
    escape_flag(game, sol; capture_radius, pos_dim=2) -> Bool

`true` if the evader is never captured over the horizon.
"""
escape_flag(game, sol::DifferentialGamesBase.GNEPSolution; capture_radius::Real, pos_dim::Int = 2) =
    isinf(time_to_capture(game, sol; capture_radius = capture_radius, pos_dim = pos_dim))

"""
    capture_evaluator(capture_radius::Real; pos_dim::Int=2) -> Evaluator

`default_evaluator()` extended with capture-specific quality metrics bound to
`capture_radius` (and `pos_dim`, for games whose position isn't the leading 2
state components). Shared constructor for every pursuit-evasion classical
case — each case only needs to supply its own capture radius.
"""
function capture_evaluator(capture_radius::Real; pos_dim::Int = 2)
    ev = default_evaluator()
    ev.quality_metrics[:capture_radius_min] = (game, sol) -> capture_radius_min(game, sol; pos_dim = pos_dim)
    ev.quality_metrics[:time_to_capture] =
        (game, sol) -> time_to_capture(game, sol; capture_radius = capture_radius, pos_dim = pos_dim)
    ev.quality_metrics[:escape] =
        (game, sol) -> escape_flag(game, sol; capture_radius = capture_radius, pos_dim = pos_dim)
    return ev
end

"""
    two_agent_visual_model(game, sol, labels, capture_radius; pos_dim=2, boundary=nothing) -> NamedTuple

Shared `visual_model` builder for two-agent pursuit-evasion cases: agent
trajectories (labelled `labels[1]`/`labels[2]`) plus a capture-radius circle
centered on the evader at the moment of minimum separation. `boundary`, if
given, is forwarded verbatim (e.g. a lake shoreline circle for Lady in the
Lake) — see `ext/DifferentialGamesBenchmarksVizExt.jl` for how it's drawn.
"""
function two_agent_visual_model(
    game, sol::DifferentialGamesBase.GNEPSolution, labels::NTuple{2,String}, capture_radius::Real;
    pos_dim::Int = 2, boundary = nothing,
)
    pos1, pos2, times = two_player_positions(game, sol; pos_dim = pos_dim)
    dists, _ = two_player_separation(game, sol; pos_dim = pos_dim)
    k_min = argmin(dists)
    agents = [
        (player_id = 1, label = labels[1], positions = pos1),
        (player_id = 2, label = labels[2], positions = pos2),
    ]
    capture_region = (center = pos2[1:2, k_min], radius = capture_radius)
    return boundary === nothing ?
        (agents = agents, capture_region = capture_region, times = times) :
        (agents = agents, capture_region = capture_region, times = times, boundary = boundary)
end

# ----------------------------------------------------------------------------
# Solver-agnostic coupled objectives.
#
# ALGAMES hands a cost the JOINT state/control vectors. FALCON hands it the
# player's OWN `(x_k, u_k)` and puts every player's whole trajectory in
# `p.z_full` (flat per-player blocks of stride n_x + n_u, `p.timestep` the node;
# terminal costs get `p` without `timestep`). `_joint_state`/`_joint_control`
# rebuild the joint vectors in the second case, so a cost written once against
# the joint vector (the cross-player coupling of pursuit, interception, ...) runs
# on both.
# ----------------------------------------------------------------------------

function _joint_state(x, p, i::Int, nxs, nus)
    length(x) == sum(nxs) && return x
    (p isa NamedTuple && hasproperty(p, :z_full)) ||
        error("coupled cost got an own-state vector but no `p.z_full`; cannot rebuild the joint state")
    z = p.z_full
    k = hasproperty(p, :timestep) ? p.timestep : (length(z[1]) - nxs[1]) ÷ (nxs[1] + nus[1])
    return vcat((j == i ? x : z[j][k*(nxs[j]+nus[j])+1:k*(nxs[j]+nus[j])+nxs[j]] for j in eachindex(nxs))...)
end

function _joint_control(u, i::Int, nus)
    length(u) == sum(nus) && return u
    uj = zeros(eltype(u), sum(nus))
    o = sum(nus[1:i-1]; init = 0)
    uj[o+1:o+nus[i]] .= u
    return uj
end

"""
    solver_agnostic_objective(obj, i, nxs, nus) -> PlayerObjective

Wrap player `i`'s objective (written against the JOINT state/control) so it also works for solvers that pass a player's
own `(x, u)` plus `p.z_full` (FALCON). Analytic gradients/Hessians of `obj` are dropped (automatic differentiation is used).
"""
function solver_agnostic_objective(obj::DifferentialGamesBase.PlayerObjective, i::Int, nxs, nus)
    sc, tc = obj.stage_cost.func, obj.terminal_cost.func
    stage = DifferentialGamesBase.NonlinearStageCost(
        (x, u, p, t) -> sc(_joint_state(x, p, i, nxs, nus), _joint_control(u, i, nus), p, t); is_separable = false)
    term = DifferentialGamesBase.NonlinearTerminalCost((x, p) -> tc(_joint_state(x, p, i, nxs, nus), p))
    return DifferentialGamesBase.PlayerObjective(i, stage, term, obj.scaling)
end

# ----------------------------------------------------------------------------
# Solver-agnostic dynamics.
#
# A `SeparableDynamics` player function is the CONTINUOUS right-hand side ẋ = f(x, u) for ALGAMES (which integrates it
# with one RK4 step per `dt`), but FALCON uses the same function as the DISCRETE one-step map x₊ = f(x, u) and calls it
# with `p = (player, timestep[, z_full])`. `step_aware_dynamics` returns a function that is the continuous RHS for
# every caller that passes no such `p`, and the one-step RK4 map (the same scheme ALGAMES uses, zero-order hold on `u`) when
# `p` carries `:timestep` — so one game definition is correct for both.
# ----------------------------------------------------------------------------

_wants_step_map(p) = p isa NamedTuple && hasproperty(p, :timestep)

"""
    step_aware_dynamics(f, dt) -> g

`g(x, u, p, t) = f(x, u, p, t)` (continuous RHS), except when `p` is a `(player, timestep, ...)` NamedTuple
(FALCON), where it returns the RK4 step `x₊` over `dt`.
"""
function step_aware_dynamics(f, dt::Real)
    return function (x, u, p, t)
        _wants_step_map(p) || return f(x, u, p, t)
        k1 = f(x, u, p, t)
        k2 = f(x .+ (dt / 2) .* k1, u, p, t)
        k3 = f(x .+ (dt / 2) .* k2, u, p, t)
        k4 = f(x .+ dt .* k3, u, p, t)
        return x .+ (dt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
end

"""
    agnostic_control_bounds(i, nus, lower, upper) -> PrivateInequality

Box bound `lower ≤ uᵢ ≤ upper` on player `i`'s control that reads the right block whether handed the JOINT control
(evaluator, ALGAMES: player `i`'s block starts at `sum(nus[1:i-1])`) or the player's OWN control (FALCON). `ControlBounds` /
`control_bounds` carry a single offset and so cannot be both.
"""
function agnostic_control_bounds(i::Int, nus, lower::AbstractVector, upper::AbstractVector)
    nu_tot = sum(nus); o = sum(nus[1:i-1]; init = 0); m = nus[i]
    lo, hi = collect(Float64, lower), collect(Float64, upper)
    return DifferentialGamesBase.PrivateInequality(i;
        func = (x, u, _, _) -> begin
            ui = length(u) == nu_tot ? u[o+1:o+m] : u
            vcat(lo .- ui, ui .- hi)
        end, dim = 2m, is_convex = true)
end

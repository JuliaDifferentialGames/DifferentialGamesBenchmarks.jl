# ============================================================================
# cases/homicidal_chauffeur_obstacles.jl
#
# Homicidal Chauffeur with static circular obstacles in the play region. The
# game, dynamics, cost and bounds are exactly those of the obstacle-free
# reference (`homicidal_chauffeur.jl`, which is retained unchanged as the
# reference case); the obstacles are added as hard PRIVATE state constraints
# `||p_i - c_k||^2 >= (r_k + d_margin)^2` on BOTH players — they are real
# constraints, not penalty terms in the objective.
#
# Three configurations (the obstacle sets are exposed through
# `hc_obstacle_set` so evaluators and visualizers recompute clearances):
#
#   :Single    one disk on the line of sight — forces a detour for both players.
#   :Corridor  two disks leaving a narrow gap perpendicular to the line of
#              sight — the players must negotiate the passage.
#   :Multiple  three disks — several homotopy classes of interception/evasion
#              paths, hence several candidate local equilibria.
#
# What this stresses: nonconvex state constraints, feasible-trajectory
# initialisation (the straight-line rollout is infeasible by construction),
# obstacle-induced local equilibria, control bounds interacting with path
# constraints, and sensitivity to the initial condition.
# ============================================================================

"""
    HCObstacle(center, radius)

A disk obstacle of the Homicidal-Chauffeur-with-obstacles games.
"""
struct HCObstacle
    center::Vector{Float64}
    radius::Float64
end

const HC_OBSTACLE_MARGIN = 0.1   # extra clearance demanded from every obstacle

"""
    hc_obstacle_set(variant::Symbol) -> Vector{HCObstacle}

Obstacle layout of `:Single`, `:Corridor` or `:Multiple`. The players start at
(0, 0) (pursuer) and (3, 3) (evader), so the line of sight passes through (1.5, 1.5).
"""
function hc_obstacle_set(variant::Symbol)
    if variant === :Single
        return [HCObstacle([1.5, 1.5], 0.6)]
    elseif variant === :Corridor
        # Two disks offset ±1.2 perpendicular to the line of sight; gap = 2(1.2 - 0.6) = 1.2.
        s = 1.2 / sqrt(2.0)
        return [HCObstacle([1.5 - s, 1.5 + s], 0.6), HCObstacle([1.5 + s, 1.5 - s], 0.6)]
    elseif variant === :Multiple
        return [HCObstacle([1.2, 1.2], 0.4), HCObstacle([0.8, 2.2], 0.4), HCObstacle([2.2, 0.8], 0.4)]
    else
        throw(ArgumentError("unknown Homicidal Chauffeur obstacle variant $variant; use :Single, :Corridor or :Multiple"))
    end
end

"""
    hc_obstacle_clearance(obstacles, pos) -> Float64

Smallest signed distance from `pos` to the surface of any obstacle (negative inside).
"""
hc_obstacle_clearance(obstacles::Vector{HCObstacle}, pos) =
    minimum(norm(pos[1:2] .- o.center) - o.radius for o in obstacles)

function _hc_obstacle_constraint(player_id::Int, obstacles::Vector{HCObstacle}, x_range::UnitRange{Int}, n_own::Int)
    centers = [o.center for o in obstacles]
    radii = [o.radius + HC_OBSTACLE_MARGIN for o in obstacles]
    # Select the player's own block when handed the joint vector.
    own(x) = length(x) == n_own ? x : x[x_range]
    return DifferentialGamesBase.PrivateInequality(player_id;
        func = (x, _, _, _) -> begin
            xo = own(x)
            [radii[k]^2 - ((xo[1] - centers[k][1])^2 + (xo[2] - centers[k][2])^2) for k in eachindex(radii)]
        end,
        dim = length(obstacles), depends_on_control = false)
end

"""
    homicidal_chauffeur_obstacle_game(variant::Symbol) -> DifferentialGame

The Homicidal Chauffeur nominal game with the obstacles of `variant` as hard state
constraints on both players.
"""
function homicidal_chauffeur_obstacle_game(variant::Symbol)
    obstacles = hc_obstacle_set(variant)
    return _build_homicidal_chauffeur_nominal(;
        pursuer_extra = Any[_hc_obstacle_constraint(1, obstacles, 1:3, 3)],
        evader_extra = Any[_hc_obstacle_constraint(2, obstacles, 4:5, 2)])
end

const HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1 = BenchmarkCase{Float64}(
    CaseID(:HomicidalChauffeur, :SingleObstacle, v"1"),
    () -> homicidal_chauffeur_obstacle_game(:Single),
    FullModelAccess(),
    "Homicidal Chauffeur with one disk obstacle on the line of sight, as a hard state constraint on both players.",
    ["Isaacs, R. (1965). Differential Games. Wiley. (Ch. 8)"],
)
const HOMICIDAL_CHAUFFEUR_CORRIDOR_V1 = BenchmarkCase{Float64}(
    CaseID(:HomicidalChauffeur, :ObstacleCorridor, v"1"),
    () -> homicidal_chauffeur_obstacle_game(:Corridor),
    FullModelAccess(),
    "Homicidal Chauffeur with two disk obstacles leaving a passage across the line of sight.",
    ["Isaacs, R. (1965). Differential Games. Wiley. (Ch. 8)"],
)
const HOMICIDAL_CHAUFFEUR_MULTIPLE_OBSTACLES_V1 = BenchmarkCase{Float64}(
    CaseID(:HomicidalChauffeur, :MultipleObstacles, v"1"),
    () -> homicidal_chauffeur_obstacle_game(:Multiple),
    FullModelAccess(),
    "Homicidal Chauffeur with three disk obstacles: several interception/evasion homotopy classes.",
    ["Isaacs, R. (1965). Differential Games. Wiley. (Ch. 8)"],
)
register_case!(HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1)
register_case!(HOMICIDAL_CHAUFFEUR_CORRIDOR_V1)
register_case!(HOMICIDAL_CHAUFFEUR_MULTIPLE_OBSTACLES_V1)

"""
    hc_obstacle_clearance_min(game, sol; obstacles) -> Float64

Smallest signed clearance of either player's path to any obstacle surface (before
the safety margin); negative means a player entered an obstacle. Recomputed from
the trajectories, independent of solver flags.
"""
function hc_obstacle_clearance_min(game, sol::DifferentialGamesBase.GNEPSolution; obstacles::Vector{HCObstacle})
    pos1, pos2, _ = two_player_positions(game, sol)
    return min(minimum(hc_obstacle_clearance(obstacles, pos1[:, k]) for k in axes(pos1, 2)),
               minimum(hc_obstacle_clearance(obstacles, pos2[:, k]) for k in axes(pos2, 2)))
end

"""
    homicidal_chauffeur_obstacle_evaluator(variant::Symbol) -> Evaluator

`homicidal_chauffeur_evaluator()` plus `:obstacle_clearance_min`.
"""
function homicidal_chauffeur_obstacle_evaluator(variant::Symbol)
    obstacles = hc_obstacle_set(variant)
    ev = homicidal_chauffeur_evaluator()
    ev.quality_metrics[:obstacle_clearance_min] = (g, s) -> hc_obstacle_clearance_min(g, s; obstacles = obstacles)
    return ev
end

function _hc_obstacle_visual(variant::Symbol)
    obstacles = hc_obstacle_set(variant)
    return function (game, sol)
        spec = homicidal_chauffeur_visual_model(game, sol)
        return merge(spec, (obstacles = [(center = o.center, radius = o.radius) for o in obstacles],))
    end
end
register_visualizer!(HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1.id, _hc_obstacle_visual(:Single))
register_visualizer!(HOMICIDAL_CHAUFFEUR_CORRIDOR_V1.id, _hc_obstacle_visual(:Corridor))
register_visualizer!(HOMICIDAL_CHAUFFEUR_MULTIPLE_OBSTACLES_V1.id, _hc_obstacle_visual(:Multiple))

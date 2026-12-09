# ============================================================================
# cases/spacecraft.jl — Spacecraft Games family.
#
# Orbital games in the Hill–Clohessy–Wiltshire (HCW) frame, implemented
# directly in Julia (no external simulator). Every spacecraft is an agent
# with its own state in a common LVLH frame centred on a circular-orbit
# chief; x is radial and y along-track. The in-plane (planar) HCW equations
# in nondimensional time (mean motion n = 1):
#
#     ẍ = 3 x + 2 ẏ + a_x,        ÿ = −2 ẋ + a_y,        ‖a‖_∞ ≤ a_max.
#
# Only the in-plane motion is modelled; the out-of-plane oscillator
# z̈ = −z + a_z decouples and is left out. Eccentric-orbit and CR3BP/NRHO
# dynamics (the roadmap's later tiers) are not implemented. All games are
# fixed-horizon PD-GNEPs; variable-duration terminal conditions (e.g. the
# inspection game of the literature) are replaced by a fixed horizon with the
# terminal condition as a cost, which the evaluators then check post hoc.
#
#   SpacecraftPursuitEvasion   1 pursuer vs 1 evader (zero-sum-like, smooth)
#   LadyBanditGuard            1 lady, G guards, B bandits (general-sum teams)
#   SunBlocking                a blocker keeps itself between target and a
#                              rotating sun; the target tries to escape the shadow
#   Inspection                 an inspector accumulates observation of a target
#                              whose observable face rotates; the target evades
# ============================================================================

const SPACECRAFT_CAPTURE_RADIUS = 0.15

_hcw_dynamics(x, u) = [x[3], x[4], 3x[1] + 2x[4] + u[1], -2x[3] + u[2]]

# Offsets of each player's state/control block in the joint vectors.
_block_offsets(dims) = cumsum([0; collect(dims)[1:end-1]])

# Initial state `[x, y, ẋ, ẏ]` on a drift-free (bounded, no secular along-track drift) HCW relative orbit through the in-plane
# position `pos`: ẋ = 0, ẏ = −2x. A spacecraft at rest away from the origin drifts away exponentially (the radial mode
# of the HCW equations is unstable), which would dominate every game.
_driftfree(pos) = [pos[1], pos[2], 0.0, -2.0 * pos[1]]

"""
    SpacecraftPlayer

Internal description of a spacecraft agent used by the builders: initial state, per-player cost
closures over the joint state `x` and joint control `u`, control bound, and extra state dims (clock /
accumulator) appended after the 4 HCW states.
"""
struct SpacecraftPlayer
    x0::Vector{Float64}
    umax::Float64
    stage::Function              # (x_joint, u_joint, offs_x, offs_u) -> Float64
    terminal::Function           # (x_joint, offs_x) -> Float64
    extra_dyn::Function          # (x_own, x_joint, offs_x) -> Vector (derivatives of extra states)
end

function _spacecraft_game(sc::Vector{SpacecraftPlayer}, tf::Float64, dt::Float64;
                          shared_pairs = Tuple{Int,Int}[], d_min::Float64 = 0.0)
    n_p = length(sc)
    nxs = [length(s.x0) for s in sc]
    nus = fill(2, n_p)
    ox, ou = _block_offsets(nxs), _block_offsets(nus)
    n_tot = sum(nxs)
    players = map(1:n_p) do i
        s = sc[i]
        own(x) = length(x) == n_tot ? x[ox[i]+1:ox[i]+nxs[i]] : x
        dyn = (x, u, _, _) -> begin
            xo = own(x)
            vcat(_hcw_dynamics(xo, u), s.extra_dyn(xo, length(x) == n_tot ? x : nothing, ox))
        end
        stage = DifferentialGamesBase.NonlinearStageCost(
            (x, u, p, _) -> s.stage(_joint_state(x, p, i, nxs, nus), _joint_control(u, i, nus), ox, ou); is_separable = false)
        term = DifferentialGamesBase.NonlinearTerminalCost((x, p) -> s.terminal(_joint_state(x, p, i, nxs, nus), ox))
        bounds = agnostic_control_bounds(i, nus, fill(-s.umax, 2), fill(s.umax, 2))
        DifferentialGamesBase.PlayerSpec(i, nxs[i], 2, s.x0, step_aware_dynamics(dyn, dt),
            DifferentialGamesBase.PlayerObjective(i, stage, term), Any[bounds])
    end
    shared = DifferentialGamesBase.AbstractSharedConstraint[]
    if !isempty(shared_pairs)
        push!(shared, DifferentialGamesBase.SharedInequality(collect(1:n_p);
            func = (x, _, _, _) -> [d_min^2 - ((x[ox[i]+1] - x[ox[j]+1])^2 + (x[ox[i]+2] - x[ox[j]+2])^2)
                                    for (i, j) in shared_pairs],
            dim = length(shared_pairs)))
    end
    return DifferentialGamesBase.PDGNEProblem(players, shared, tf, dt)
end

_ctrl(u, ou, i, w) = w * (u[ou[i]+1]^2 + u[ou[i]+2]^2)
_pos(x, ox, i) = (x[ox[i]+1], x[ox[i]+2])
_d2(x, ox, i, j) = (x[ox[i]+1] - x[ox[j]+1])^2 + (x[ox[i]+2] - x[ox[j]+2])^2
const _NOEXTRA = (xo, xj, ox) -> Float64[]

# ── Pursuit–Evasion ──────────────────────────────────────────────────────────

"""
    spacecraft_pursuit_evasion_game(; tf = 2.0, dt = 0.1, a_pursuer = 1.0, a_evader = 0.3,
                                      keepout = 0.0) -> PDGNEProblem

Planar HCW pursuit–evasion: the pursuer minimises its distance to the evader (stage + terminal) and fuel; the evader
minimises a smooth repulsion `exp(-d²/2σ²)` (σ = 1) from the pursuer and fuel. The pursuer has the larger control
authority. A positive `keepout` adds the shared constraint `‖p₁ − p₂‖ ≥ keepout` (a keep-out zone around the evader).
"""
function spacecraft_pursuit_evasion_game(; tf::Float64 = 2.0, dt::Float64 = 0.1,
                                          a_pursuer::Float64 = 1.0, a_evader::Float64 = 0.3, keepout::Float64 = 0.0)
    pursuer = SpacecraftPlayer([0.0, 0.0, 0.0, 0.0], a_pursuer,
        (x, u, ox, ou) -> 2.0 * _d2(x, ox, 1, 2) + _ctrl(u, ou, 1, 0.1),
        (x, ox) -> 20.0 * _d2(x, ox, 1, 2), _NOEXTRA)
    evader = SpacecraftPlayer(_driftfree([0.5, 0.8]), a_evader,
        (x, u, ox, ou) -> 4.0 * exp(-_d2(x, ox, 1, 2) / 2) + _ctrl(u, ou, 2, 0.1),
        (x, ox) -> 40.0 * exp(-_d2(x, ox, 1, 2) / 2), _NOEXTRA)
    return _spacecraft_game([pursuer, evader], tf, dt;
                            shared_pairs = keepout > 0 ? [(1, 2)] : Tuple{Int,Int}[], d_min = keepout)
end

# ── Lady–Bandit–Guard ────────────────────────────────────────────────────────

"""
    spacecraft_lady_bandit_guard_game(; n_guards = 1, n_bandits = 1, tf = 3.0, dt = 0.1) -> PDGNEProblem

Player 1 is the Lady (station-keeping at the origin region, weakly manoeuvring), players `2 .. 1+n_guards` are
the Guards and the rest are Bandits. Bandits minimise their distance to the Lady; Guards minimise their distance
to the interception points `p_L + ½(p_b − p_L)` (halfway between the Lady and each bandit) and stay near the Lady;
the Lady minimises drift and fuel. Bandits are lighter (authority 1.0) than Guards (0.8) and Lady (0.3).
"""
function spacecraft_lady_bandit_guard_game(; n_guards::Int = 1, n_bandits::Int = 1, tf::Float64 = 3.0, dt::Float64 = 0.1)
    @assert n_guards >= 1 && n_bandits >= 1
    gi = collect(2:1+n_guards)
    bi = collect(2+n_guards:1+n_guards+n_bandits)
    ring(r, k, K, φ) = [r * cos(2π * k / K + φ), r * sin(2π * k / K + φ)]
    lady = SpacecraftPlayer([0.0, 0.0, 0.0, 0.0], 0.3,
        (x, u, ox, ou) -> (x[ox[1]+1]^2 + x[ox[1]+2]^2) + _ctrl(u, ou, 1, 0.5),
        (x, ox) -> 5.0 * (x[ox[1]+1]^2 + x[ox[1]+2]^2), _NOEXTRA)
    guards = [SpacecraftPlayer(_driftfree(ring(0.5, k, n_guards, π / 2)), 0.8,
        let i = gi[k]
            (x, u, ox, ou) -> sum(((x[ox[i]+1] - (x[ox[1]+1] + 0.5 * (x[ox[b]+1] - x[ox[1]+1])))^2 +
                                   (x[ox[i]+2] - (x[ox[1]+2] + 0.5 * (x[ox[b]+2] - x[ox[1]+2])))^2) for b in bi) / n_bandits +
                              _ctrl(u, ou, i, 0.1)
        end,
        let i = gi[k]
            (x, ox) -> 10.0 * sum(((x[ox[i]+1] - (x[ox[1]+1] + 0.5 * (x[ox[b]+1] - x[ox[1]+1])))^2 +
                                   (x[ox[i]+2] - (x[ox[1]+2] + 0.5 * (x[ox[b]+2] - x[ox[1]+2])))^2) for b in bi) / n_bandits
        end, _NOEXTRA) for k in 1:n_guards]
    bandits = [SpacecraftPlayer(_driftfree(ring(1.0, k, n_bandits, -π / 4)), 1.0,
        let i = bi[k]
            (x, u, ox, ou) -> _d2(x, ox, i, 1) + _ctrl(u, ou, i, 0.1)
        end,
        let i = bi[k]
            (x, ox) -> 10.0 * _d2(x, ox, i, 1)
        end, _NOEXTRA) for k in 1:n_bandits]
    return _spacecraft_game(vcat([lady], guards, bandits), tf, dt)
end

# ── Sun-Blocking ─────────────────────────────────────────────────────────────

const SUN_BLOCKING_RATE = 0.4     # rad / time-unit of the apparent sun direction
const SUN_BLOCKING_SIGMA = 0.4    # shadow half-width

sun_direction(c; rate = SUN_BLOCKING_RATE) = (cos(rate * c), sin(rate * c))

# Lateral offset of `pb` from the target–sun line and "depth" of pb toward the sun relative to `pt`.
function _sun_geometry(pt, pb, c)
    s = sun_direction(c)
    dx, dy = pb[1] - pt[1], pb[2] - pt[2]
    lat = dx * (-s[2]) + dy * s[1]
    depth = dx * s[1] + dy * s[2]
    return lat, depth
end

"""
    spacecraft_sun_blocking_game(; tf = 3.0, dt = 0.1) -> PDGNEProblem

Player 1 (blocker) tries to sit on the target–sun line (lateral offset² plus a penalty for being on the far side
of the target); player 2 (target) minimises its shadow `exp(-lat²/2σ²)·σ(depth)` and fuel. A clock state `c`
(fifth state of both players) drives the apparent sun direction `(cos 0.4c, sin 0.4c)`.
"""
function spacecraft_sun_blocking_game(; tf::Float64 = 3.0, dt::Float64 = 0.1)
    sig(z) = 1 / (1 + exp(-z))
    # clock lives in player 1's fifth state
    geom(x, ox) = _sun_geometry(_pos(x, ox, 2), _pos(x, ox, 1), x[ox[1]+5])
    clock_dyn = (xo, xj, ox) -> [1.0]
    blocker = SpacecraftPlayer(vcat(_driftfree([0.8, -0.8]), 0.0), 0.8,
        (x, u, ox, ou) -> (g = geom(x, ox); 4.0 * g[1]^2 + 4.0 * max(0.0, -g[2] + 0.3)^2 + _ctrl(u, ou, 1, 0.1)),
        (x, ox) -> (g = geom(x, ox); 20.0 * g[1]^2), clock_dyn)
    target = SpacecraftPlayer([0.0, 0.0, 0.0, 0.0], 0.5,
        (x, u, ox, ou) -> (g = geom(x, ox); 4.0 * exp(-g[1]^2 / (2 * SUN_BLOCKING_SIGMA^2)) * sig(4 * g[2]) +
                                            0.5 * (x[ox[2]+1]^2 + x[ox[2]+2]^2) + _ctrl(u, ou, 2, 0.1)),
        (x, ox) -> (g = geom(x, ox); 10.0 * exp(-g[1]^2 / (2 * SUN_BLOCKING_SIGMA^2)) * sig(4 * g[2])), _NOEXTRA)
    return _spacecraft_game([blocker, target], tf, dt; shared_pairs = [(1, 2)], d_min = 0.15)
end

# ── Inspection ───────────────────────────────────────────────────────────────

const INSPECTION_RANGE = 0.8       # desired inspection range
const INSPECTION_RATE = 0.5        # rotation rate of the target's observable face
const INSPECTION_REQUIRED = 0.8    # accumulated observation needed for success
const INSPECTION_KEEPOUT = 0.3

face_direction(c; rate = INSPECTION_RATE) = (cos(rate * c), sin(rate * c))

# Instantaneous observation quality in [0,1]: close to the desired range and looking at the observable face.
function _inspect_quality(pi, pt, c)
    dx, dy = pi[1] - pt[1], pi[2] - pt[2]
    r = sqrt(dx^2 + dy^2 + 1e-9)
    f = face_direction(c)
    facing = ((dx * f[1] + dy * f[2]) / r + 1) / 2
    return exp(-(r - INSPECTION_RANGE)^2 / (2 * 0.3^2)) * facing^2
end

"""
    spacecraft_inspection_game(; tf = 4.0, dt = 0.1) -> PDGNEProblem

Player 1 (inspector) has states `[x, y, ẋ, ẏ, c]` with a clock `c`; the target (player 2) has `[x, y, ẋ, ẏ]` and an
observable face rotating with the clock. The instantaneous observation quality `q ∈ [0,1]` rewards range near
$(INSPECTION_RANGE) and looking at the face. The inspector pays `−3q` plus a range term and fuel; the target pays `+3q` and fuel
(general-sum in the weights of the range term). A shared keep-out `‖p₁ − p₂‖ ≥ 0.3` applies. The accumulated observation
`∫q dt` is computed by the evaluator (PD-GNEP dynamics see only a player's own state, so it cannot be a state). The fixed
horizon is the proxy of the literature's variable-duration game.
"""
function spacecraft_inspection_game(; tf::Float64 = 4.0, dt::Float64 = 0.1)
    q(x, ox) = _inspect_quality(_pos(x, ox, 1), _pos(x, ox, 2), x[ox[1]+5])
    inspector = SpacecraftPlayer(vcat(_driftfree([0.8, 0.0]), 0.0), 0.8,
        (x, u, ox, ou) -> -3.0 * q(x, ox) + 0.2 * (sqrt(_d2(x, ox, 1, 2)) - INSPECTION_RANGE)^2 + _ctrl(u, ou, 1, 0.1),
        (x, ox) -> 0.0, (xo, xj, ox) -> [1.0])
    target = SpacecraftPlayer([0.0, 0.0, 0.0, 0.0], 0.5,
        (x, u, ox, ou) -> 3.0 * q(x, ox) + _ctrl(u, ou, 2, 0.1),
        (x, ox) -> 0.0, _NOEXTRA)
    return _spacecraft_game([inspector, target], tf, dt; shared_pairs = [(1, 2)], d_min = INSPECTION_KEEPOUT)
end

# ── Metrics ──────────────────────────────────────────────────────────────────

# (Xm, Um, times, state offsets, control offsets) for the spacecraft games (every player has 2 controls).
function _sc_matrices(game, sol)
    fg = _forward_game(game)
    Xm, Um, times = _joint_state_control_matrices(game, sol)
    return Xm, Um, times, fg.metadata.state_offsets
end

"""
    spacecraft_min_distance(game, sol, i, j) -> Float64

Smallest distance between spacecraft `i` and `j` over the horizon.
"""
function spacecraft_min_distance(game, sol::DifferentialGamesBase.GNEPSolution, i::Int, j::Int)
    Xm, _, _, offs = _sc_matrices(game, sol)
    return minimum(hypot(Xm[offs[i]+1, k] - Xm[offs[j]+1, k], Xm[offs[i]+2, k] - Xm[offs[j]+2, k]) for k in axes(Xm, 2))
end

"""
    spacecraft_delta_v(game, sol) -> Vector{Float64}

Fuel proxy per spacecraft: `∫ ‖a_i‖₁ dt`, recomputed from the controls.
"""
function spacecraft_delta_v(game, sol::DifferentialGamesBase.GNEPSolution)
    _, Um, times = (r = _sc_matrices(game, sol); (r[1], r[2], r[3]))
    n_p = size(Um, 1) ÷ 2
    dt = times[2] - times[1]
    return [dt * sum(abs, Um[2i-1:2i, :]) for i in 1:n_p]
end

"""
    spacecraft_shadow_fraction(game, sol) -> Float64

Fraction of time steps at which the blocker shadows the target (lateral offset below the shadow half-width
and the blocker on the sun side of the target).
"""
function spacecraft_shadow_fraction(game, sol::DifferentialGamesBase.GNEPSolution)
    Xm, _, _, offs = _sc_matrices(game, sol)
    hits = count(axes(Xm, 2)) do k
        lat, depth = _sun_geometry((Xm[offs[2]+1, k], Xm[offs[2]+2, k]), (Xm[offs[1]+1, k], Xm[offs[1]+2, k]), Xm[offs[1]+5, k])
        abs(lat) <= SUN_BLOCKING_SIGMA && depth > 0
    end
    return hits / size(Xm, 2)
end

"""
    spacecraft_observation(game, sol) -> Float64

Observation accumulated by the inspector, recomputed by integrating the observation quality along the trajectories
(independent of the accumulator state).
"""
function spacecraft_observation(game, sol::DifferentialGamesBase.GNEPSolution)
    Xm, _, times, offs = _sc_matrices(game, sol)
    dt = times[2] - times[1]
    return dt * sum(_inspect_quality((Xm[offs[1]+1, k], Xm[offs[1]+2, k]), (Xm[offs[2]+1, k], Xm[offs[2]+2, k]), Xm[offs[1]+5, k])
                    for k in 1:size(Xm, 2)-1)
end

function _spacecraft_base_evaluator()
    ev = default_evaluator()
    ev.quality_metrics[:delta_v_total] = (g, s) -> sum(spacecraft_delta_v(g, s))
    return ev
end

"""
    spacecraft_pursuit_evasion_evaluator() -> Evaluator

Capture metrics (`capture_radius_min`, `time_to_capture`, `escape`) at radius $(SPACECRAFT_CAPTURE_RADIUS) plus `:delta_v_total`.
"""
function spacecraft_pursuit_evasion_evaluator()
    ev = capture_evaluator(SPACECRAFT_CAPTURE_RADIUS)
    ev.quality_metrics[:delta_v_total] = (g, s) -> sum(spacecraft_delta_v(g, s))
    return ev
end

"""
    spacecraft_lady_bandit_guard_evaluator(; n_guards = 1, n_bandits = 1) -> Evaluator

`:min_bandit_lady_distance` (closest bandit approach to the Lady), `:lady_breached` (some bandit within the
capture radius), `:delta_v_total`.
"""
function spacecraft_lady_bandit_guard_evaluator(; n_guards::Int = 1, n_bandits::Int = 1)
    bi = 2+n_guards:1+n_guards+n_bandits
    ev = _spacecraft_base_evaluator()
    ev.quality_metrics[:min_bandit_lady_distance] = (g, s) -> minimum(spacecraft_min_distance(g, s, 1, b) for b in bi)
    ev.quality_metrics[:lady_breached] = (g, s) -> minimum(spacecraft_min_distance(g, s, 1, b) for b in bi) <= SPACECRAFT_CAPTURE_RADIUS
    return ev
end

"""
    spacecraft_sun_blocking_evaluator() -> Evaluator

`:shadow_fraction`, `:min_separation`, `:delta_v_total`.
"""
function spacecraft_sun_blocking_evaluator()
    ev = _spacecraft_base_evaluator()
    ev.quality_metrics[:shadow_fraction] = spacecraft_shadow_fraction
    ev.quality_metrics[:min_separation] = (g, s) -> spacecraft_min_distance(g, s, 1, 2)
    return ev
end

"""
    spacecraft_inspection_evaluator() -> Evaluator

`:observation` (accumulated quality), `:inspection_success` (≥ required), `:min_separation` (keep-out check),
`:delta_v_total`.
"""
function spacecraft_inspection_evaluator()
    ev = _spacecraft_base_evaluator()
    ev.quality_metrics[:observation] = spacecraft_observation
    ev.quality_metrics[:inspection_success] = (g, s) -> spacecraft_observation(g, s) >= INSPECTION_REQUIRED
    ev.quality_metrics[:min_separation] = (g, s) -> spacecraft_min_distance(g, s, 1, 2)
    return ev
end

# ── Cases ────────────────────────────────────────────────────────────────────

const SPACECRAFT_PURSUIT_EVASION_V1 = BenchmarkCase{Float64}(
    CaseID(:SpacecraftPursuitEvasion, :Nominal, v"1"),
    () -> spacecraft_pursuit_evasion_game(),
    FullModelAccess(),
    "Planar HCW pursuit–evasion: a high-authority pursuer against a lower-authority evader in the LVLH frame of a " *
    "circular orbit (nondimensional, n = 1).",
    ["Clohessy, W. H. & Wiltshire, R. S. (1960). Terminal guidance system for satellite rendezvous. J. Aerospace Sci. 27(9).",
     "Allen, C. et al. KSPDG: Kerbal Space Program Differential Games (SpaceGym)."],
)
const SPACECRAFT_PURSUIT_EVASION_KEEPOUT_V1 = BenchmarkCase{Float64}(
    CaseID(:SpacecraftPursuitEvasion, :KeepOut, v"1"),
    () -> spacecraft_pursuit_evasion_game(keepout = 0.1),
    FullModelAccess(),
    "Spacecraft pursuit–evasion with a hard keep-out zone of radius 0.1 around the evader (capture counts within 0.15, collision below 0.1 is forbidden).",
    ["Clohessy, W. H. & Wiltshire, R. S. (1960). J. Aerospace Sci. 27(9)."],
)
const SPACECRAFT_LADY_BANDIT_GUARD_V1 = BenchmarkCase{Float64}(
    CaseID(:LadyBanditGuard, :OneVsOne, v"1"),
    () -> spacecraft_lady_bandit_guard_game(),
    FullModelAccess(),
    "One Lady, one Guard and one Bandit in the planar HCW frame: the Bandit approaches the Lady, the Guard interposes. " *
    "General-sum three-player game with heterogeneous control authority.",
    ["Allen, C. et al. KSPDG: Kerbal Space Program Differential Games (SpaceGym)."],
)
const SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1 = BenchmarkCase{Float64}(
    CaseID(:LadyBanditGuard, :TwoVsTwo, v"1"),
    () -> spacecraft_lady_bandit_guard_game(n_guards = 2, n_bandits = 2),
    FullModelAccess(),
    "One Lady, two Guards and two Bandits: the five-player scaling instance of Lady–Bandit–Guard.",
    ["Allen, C. et al. KSPDG: Kerbal Space Program Differential Games (SpaceGym)."],
)
const SPACECRAFT_SUN_BLOCKING_V1 = BenchmarkCase{Float64}(
    CaseID(:SunBlocking, :Nominal, v"1"),
    () -> spacecraft_sun_blocking_game(),
    FullModelAccess(),
    "A blocker keeps itself on the line between a target and a rotating sun; the target manoeuvres to leave the shadow. " *
    "A geometric, time-varying objective (the clock is part of the state).",
    ["Allen, C. et al. KSPDG: Kerbal Space Program Differential Games (SpaceGym)."],
)
const SPACECRAFT_INSPECTION_V1 = BenchmarkCase{Float64}(
    CaseID(:SpacecraftInspection, :Nominal, v"1"),
    () -> spacecraft_inspection_game(),
    FullModelAccess(),
    "An inspector accumulates observation quality of an evading target whose observable face rotates, subject to a keep-out zone. " *
    "Fixed-horizon proxy of the variable-duration inspection game.",
    ["Allen, C. et al. KSPDG: Kerbal Space Program Differential Games (SpaceGym)."],
)
for c in (SPACECRAFT_PURSUIT_EVASION_V1, SPACECRAFT_PURSUIT_EVASION_KEEPOUT_V1, SPACECRAFT_LADY_BANDIT_GUARD_V1,
          SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1, SPACECRAFT_SUN_BLOCKING_V1, SPACECRAFT_INSPECTION_V1)
    register_case!(c)
end

function spacecraft_visual_model(labels)
    return function (game, sol)
        Xm, _, times, offs = _sc_matrices(game, sol)
        agents = [(player_id = i, label = labels[i], positions = Xm[offs[i]+1:offs[i]+2, :]) for i in eachindex(labels)]
        return (agents = agents, times = times)
    end
end
register_visualizer!(SPACECRAFT_PURSUIT_EVASION_V1.id, spacecraft_visual_model(["Pursuer", "Evader"]))
register_visualizer!(SPACECRAFT_PURSUIT_EVASION_KEEPOUT_V1.id, spacecraft_visual_model(["Pursuer", "Evader"]))
register_visualizer!(SPACECRAFT_LADY_BANDIT_GUARD_V1.id, spacecraft_visual_model(["Lady", "Guard", "Bandit"]))
register_visualizer!(SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1.id, spacecraft_visual_model(["Lady", "Guard 1", "Guard 2", "Bandit 1", "Bandit 2"]))
register_visualizer!(SPACECRAFT_SUN_BLOCKING_V1.id, spacecraft_visual_model(["Blocker", "Target"]))
register_visualizer!(SPACECRAFT_INSPECTION_V1.id, spacecraft_visual_model(["Inspector", "Target"]))

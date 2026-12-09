# ============================================================================
# cases/reference_lq.jl — Reference Games: analytical LQ checks for solver correctness.
#
# Small linear-quadratic Nash games whose feedback-Nash equilibrium costs are
# recomputed here from a from-scratch coupled Riccati recursion
# (`lq_feedback_nash_costs`), independently of any solver, so a solver
# implementation can be validated against them.
#
#   LQGeneralSum   two players, coupled dynamics, different (conflicting) quadratic costs
#   LQSymmetric    two players with IDENTICAL state costs and own fuel costs (a
#                  symmetric game with no conflict of interest in the states, so
#                  the equilibrium is cooperative-like but not a team optimum)
#
# Not provided: a zero-sum LQ game. `LQStageCost` requires PSD weights, and a zero-sum
# game needs one player's cost to be the negative of the other's; see `lq_formation.jl`.
# Stochastic LQ references live in `stochastic_lq.jl`.
# ============================================================================

"""
    lq_feedback_nash_costs(A, Bs, Qs, Rs, Qfs, x0, N) -> (costs::Vector, gains)

Feedback-Nash costs of the finite-horizon discrete-time LQ game
`x₊ = A x + Σ Bᵢ uᵢ`, `Jᵢ = ½ Σₖ (xₖ'Qᵢxₖ + uᵢ'Rᵢuᵢ) + ½ x_N'Qfᵢx_N` from a coupled Riccati
recursion (no affine terms). `gains[k][i]` is player `i`'s feedback gain at step `k`.
"""
function lq_feedback_nash_costs(A, Bs, Qs, Rs, Qfs, x0, N::Int)
    np, n = length(Bs), size(A, 1)
    ms = [size(B, 2) for B in Bs]
    offs = cumsum([0; ms])
    P = [copy(Qfs[i]) for i in 1:np]
    gains = Vector{Vector{Matrix{Float64}}}(undef, N)
    for k in N:-1:1
        # Stack: for each i, (Rᵢ + Bᵢ'PᵢBᵢ) Kᵢ + Bᵢ'Pᵢ Σ_{j≠i} Bⱼ Kⱼ = Bᵢ'Pᵢ A
        M = zeros(offs[end], offs[end]); rhs = zeros(offs[end], n)
        for i in 1:np
            ri = offs[i]+1:offs[i+1]
            for j in 1:np
                rj = offs[j]+1:offs[j+1]
                M[ri, rj] = i == j ? Bs[i]' * P[i] * Bs[j] + Rs[i] : Bs[i]' * P[i] * Bs[j]
            end
            rhs[ri, :] = Bs[i]' * P[i] * A
        end
        Kall = M \ rhs
        K = [Kall[offs[i]+1:offs[i+1], :] for i in 1:np]
        Acl = A - sum(Bs[i] * K[i] for i in 1:np)
        P = [Qs[i] + K[i]' * Rs[i] * K[i] + Acl' * P[i] * Acl for i in 1:np]
        gains[k] = K
    end
    return [0.5 * x0' * P[i] * x0 for i in 1:np], gains
end

# Problem data shared by the builders and the reference recursion.
function _lq_reference_data(variant::Symbol)
    dt, N = 0.1, 30
    A = [1.0 dt 0.0 0.0;
         0.0 1.0 0.0 0.0;
         0.0 0.0 1.0 dt;
         0.0 0.0 0.0 1.0]
    A[2, 4] = 0.05; A[4, 2] = 0.05                      # coupling between the two axes
    B1 = [0.5dt^2 0.0; dt 0.0; 0.0 0.0; 0.0 0.0]         # player 1 pushes axis 1
    B2 = [0.0 0.0; 0.0 0.0; 0.5dt^2 0.0; dt 0.0]         # player 2 pushes axis 2
    R = [Matrix{Float64}(I, 1, 1) * 0.2 for _ in 1:2]
    if variant === :GeneralSum
        # Player 1 wants axis 1 at rest and axis 2 near it; player 2 the reverse — conflicting, coupled costs.
        Q1 = Diagonal([2.0, 0.2, 1.0, 0.1]) |> Matrix; Q1[1, 3] = Q1[3, 1] = -0.8
        Q2 = Diagonal([1.0, 0.1, 2.0, 0.2]) |> Matrix; Q2[1, 3] = Q2[3, 1] = 0.8
        Qs = [Q1, Q2]
        Qf = [5 * Q1, 5 * Q2]
    else
        Qt = Diagonal([2.0, 0.2, 2.0, 0.2]) |> Matrix
        Qs = [Qt, Qt]
        Qf = [5 * Qt, 5 * Qt]
    end
    x0 = [1.0, 0.0, -0.5, 0.0]
    return (A = A, Bs = [B1[:, 1:1], B2[:, 1:1]], Qs = Qs, Rs = R, Qfs = Qf, x0 = x0, N = N, dt = dt)
end

function _build_lq_reference(variant::Symbol)
    d = _lq_reference_data(variant)
    return DifferentialGamesBase.LQGameProblem(d.A, d.Bs, d.Qs, d.Rs, d.Qfs, d.x0, d.N * d.dt; dt = d.dt)
end

const LQ_GENERAL_SUM_V1 = BenchmarkCase{Float64}(
    CaseID(:LQReference, :GeneralSum, v"1"),
    () -> _build_lq_reference(:GeneralSum),
    FullModelAccess(),
    "Two-player general-sum LQ Nash game with coupled dynamics and conflicting, cross-coupled costs; " *
    "reference costs from an independent coupled Riccati recursion.",
    ["Başar, T. & Olsder, G.J. (1999). Dynamic Noncooperative Game Theory. SIAM. (Ch. 6)"],
)
const LQ_SYMMETRIC_V1 = BenchmarkCase{Float64}(
    CaseID(:LQReference, :Symmetric, v"1"),
    () -> _build_lq_reference(:Symmetric),
    FullModelAccess(),
    "Two-player LQ game with identical state costs and own fuel costs (no conflict in the state objective); " *
    "reference costs from the independent Riccati recursion.",
    ["Başar, T. & Olsder, G.J. (1999). Dynamic Noncooperative Game Theory. SIAM. (Ch. 6)"],
)
register_case!(LQ_GENERAL_SUM_V1)
register_case!(LQ_SYMMETRIC_V1)

"""
    lq_reference_cost_error(variant::Symbol) -> Function

Metric `(game, sol) -> Float64`: largest relative deviation of the solver's per-player cost from the independent
Riccati reference, for `variant ∈ (:GeneralSum, :Symmetric)`.
"""
function lq_reference_cost_error(variant::Symbol)
    d = _lq_reference_data(variant)
    ref, _ = lq_feedback_nash_costs(d.A, d.Bs, d.Qs, d.Rs, d.Qfs, d.x0, d.N)
    return (game, sol) -> maximum(abs(DifferentialGamesBase.get_cost(sol, i) - ref[i]) / abs(ref[i]) for i in eachindex(ref))
end

"""
    lq_reference_evaluator(variant::Symbol) -> Evaluator

`default_evaluator()` plus `:riccati_cost_error`, the relative deviation from the analytical reference costs.
"""
function lq_reference_evaluator(variant::Symbol)
    ev = default_evaluator()
    ev.quality_metrics[:riccati_cost_error] = lq_reference_cost_error(variant)
    return ev
end

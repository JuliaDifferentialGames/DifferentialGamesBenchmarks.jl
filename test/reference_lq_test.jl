using Test
using DifferentialGamesBenchmarks
using DifferentialGamesBase
using DifferentialGamesBaseSolvers
using LinearAlgebra

@testset "Reference LQ games" begin
    @testset "independent Riccati recursion: scalar single-player = LQR" begin
        A, B = fill(1.0, 1, 1), fill(1.0, 1, 1)
        Q, R, Qf = fill(1.0, 1, 1), fill(1.0, 1, 1), fill(1.0, 1, 1)
        costs, gains = lq_feedback_nash_costs(A, [B], [Q], [R], [Qf], [1.0], 1)
        # one step: min ½(x² + u²) + ½(x+u)² at x = 1 → u = -½, cost = ½(1 + ¼) + ½·¼
        @test costs[1] ≈ 0.5 * (1 + 1 / 4) + 0.5 * (1 / 4)
        @test gains[1][1][1, 1] ≈ 1 / 2
    end

    for (case, v) in ((LQ_GENERAL_SUM_V1, :GeneralSum), (LQ_SYMMETRIC_V1, :Symmetric))
        @testset "$(case.id)" begin
            g = game(case)
            @test DifferentialGamesBase.is_lq_game(g)
            sol = DifferentialGamesBase.solve(g, FNELQ(); verbose = false)
            @test sol.converged
            res = evaluate(lq_reference_evaluator(v), g, sol)
            @test res.quality[:riccati_cost_error] < 1e-8
        end
    end

    @testset "general-sum costs differ (conflict)" begin
        g = game(LQ_GENERAL_SUM_V1)
        sol = DifferentialGamesBase.solve(g, FNELQ(); verbose = false)
        @test abs(get_cost(sol, 1) - get_cost(sol, 2)) > 1.0
    end
end

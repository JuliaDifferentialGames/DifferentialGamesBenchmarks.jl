using Test
using DifferentialGamesBenchmarks
using DifferentialGamesBase
using DifferentialGamesBaseSolvers

@testset "Spacecraft games" begin
    @testset "construction" begin
        for case in (SPACECRAFT_PURSUIT_EVASION_V1, SPACECRAFT_PURSUIT_EVASION_KEEPOUT_V1, SPACECRAFT_LADY_BANDIT_GUARD_V1,
                     SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1, SPACECRAFT_SUN_BLOCKING_V1, SPACECRAFT_INSPECTION_V1)
            @test case == lookup_case(case.id)
            @test game(case) isa DifferentialGamesBase.GameProblem
        end
        @test DifferentialGamesBase.n_players(game(SPACECRAFT_LADY_BANDIT_GUARD_V1)) == 3
        @test DifferentialGamesBase.n_players(game(SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1)) == 5
        @test sun_direction(0.0) == (1.0, 0.0)
    end

    @testset "pursuit-evasion: the pursuer captures the evader" begin
        g = game(SPACECRAFT_PURSUIT_EVASION_V1)
        sol = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false)
        @test sol.converged
        res = evaluate(spacecraft_pursuit_evasion_evaluator(), g, sol)
        @test res.validity[:constraints_satisfied]
        @test res.quality[:capture_radius_min] <= SPACECRAFT_CAPTURE_RADIUS
        @test res.quality[:time_to_capture] < Inf
        @test res.quality[:delta_v_total] > 0
        @test res.robustness[:dynamics_residual] < 1e-4
    end

    @testset "Lady–Bandit–Guard" begin
        for (case, kw) in ((SPACECRAFT_LADY_BANDIT_GUARD_V1, (;)), (SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1, (n_guards = 2, n_bandits = 2)))
            g = game(case)
            sol = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false)
            @test sol.converged
            res = evaluate(spacecraft_lady_bandit_guard_evaluator(; kw...), g, sol)
            @test res.validity[:constraints_satisfied]
            @test haskey(res.quality, :min_bandit_lady_distance)
            @test res.quality[:min_bandit_lady_distance] >= 0
        end
    end

    # The Sun-Blocking and Inspection solutions are reported, not asserted to be "good": ALGAMES converges to plans in
    # which the intended behaviour (shadowing, accumulating observation) is weak. Only well-posedness and the independent
    # metrics are checked (see the README).
    @testset "Sun-Blocking and Inspection are well posed" begin
        g = game(SPACECRAFT_SUN_BLOCKING_V1)
        sol = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false)
        res = evaluate(spacecraft_sun_blocking_evaluator(), g, sol)
        @test 0.0 <= res.quality[:shadow_fraction] <= 1.0
        @test res.quality[:min_separation] > 0

        g = game(SPACECRAFT_INSPECTION_V1)
        sol = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false)
        res = evaluate(spacecraft_inspection_evaluator(), g, sol)
        @test res.quality[:observation] >= 0
        @test res.quality[:min_separation] >= 0.3 - 1e-3          # keep-out
    end
end

using Test
using DifferentialGamesBenchmarks
using DifferentialGamesBase
using DifferentialGamesBaseSolvers

@testset "Homicidal Chauffeur with obstacles" begin
    @testset "obstacle sets" begin
        for v in (:Single, :Corridor, :Multiple)
            obs = hc_obstacle_set(v)
            @test !isempty(obs)
            # The initial positions must be outside every obstacle.
            @test hc_obstacle_clearance(obs, [0.0, 0.0]) > 0
            @test hc_obstacle_clearance(obs, [3.0, 3.0]) > 0
        end
        @test length(hc_obstacle_set(:Corridor)) == 2
        @test_throws ArgumentError hc_obstacle_set(:Nope)
    end

    @testset "obstacle constraints are real state constraints" begin
        g = game(HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1)
        @test DifferentialGamesBase.n_players(g) == 2
        ref = game(HOMICIDAL_CHAUFFEUR_NOMINAL_V1)
        # Same game plus one private obstacle constraint per player.
        @test length(g.private_constraints) == length(ref.private_constraints) + 2
    end

    for (case, v) in ((HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1, :Single),
                      (HOMICIDAL_CHAUFFEUR_CORRIDOR_V1, :Corridor),
                      (HOMICIDAL_CHAUFFEUR_MULTIPLE_OBSTACLES_V1, :Multiple))
        @testset "$(case.id)" begin
            g = game(case)
            sol = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false)
            @test sol.converged
            res = evaluate(homicidal_chauffeur_obstacle_evaluator(v), g, sol)
            @test res.validity[:constraints_satisfied]
            # Independent check: neither player enters an obstacle.
            @test res.quality[:obstacle_clearance_min] > 0
        end
    end
end

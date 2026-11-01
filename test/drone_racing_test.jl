using Test
using DifferentialGamesBenchmarks
using DifferentialGamesBase
using DifferentialGamesBaseSolvers
using LinearAlgebra

@testset "Drone racing" begin
    @testset "course" begin
        P2, P3 = DroneRacingParameters(dim = 2), DroneRacingParameters(dim = 3)
        @test all(length(g) == 2 for g in drone_racing_gates(P2))
        @test all(length(g) == 3 for g in drone_racing_gates(P3))
        @test drone_racing_reference(P2, 0.0) ≈ [-0.5, 0.0]
        @test drone_racing_reference(P2, P2.N * P2.dt) ≈ drone_racing_gates(P2)[end]
        starts = drone_racing_starts(P2)
        @test length(starts) == 2 && length(starts[1]) == 5      # [p; v; clock]
        @test norm(starts[1][1:2] - starts[2][1:2]) >= P2.d_min
    end

    for (case, d) in ((DRONE_RACING_2D_V1, 2), (DRONE_RACING_3D_V1, 3))
        @testset "$(case.id)" begin
            P = DroneRacingParameters(dim = d)
            g = game(case)
            @test DifferentialGamesBase.n_players(g) == 2
            sol = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false, warmstart = drone_racing_warmstart(P))
            @test sol.converged
            res = evaluate(drone_racing_evaluator(params = P), g, sol)
            @test res.validity[:constraints_satisfied]
            @test res.quality[:gates_passed_min] == length(drone_racing_gates(P))
            @test res.quality[:min_separation] >= P.d_min - 1e-3
            @test res.quality[:max_speed] <= P.v_max + 1e-3
        end
    end

    @testset "more drones" begin
        P = DroneRacingParameters(n_drones = 3)
        g = drone_racing_game(P)
        @test DifferentialGamesBase.n_players(g) == 3
    end
end

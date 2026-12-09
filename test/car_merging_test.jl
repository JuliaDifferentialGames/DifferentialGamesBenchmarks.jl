using Test
using LinearAlgebra
using DifferentialGamesBenchmarks
using DifferentialGamesBase

# Straight-line "solution" (zero controls, heading 0): x(t) = x0 + v t exactly, so the metrics can be checked by hand.
function straight_line_solution(game)
    n = DifferentialGamesBase.n_players(game)
    N = DifferentialGamesBase.n_steps(game)
    dt = game.time_horizon.dt
    x0 = game.initial_state
    X = zeros(4n, N + 1)
    for k in 0:N, i in 1:n
        o = 4 * (i - 1)
        X[o+1:o+4, k+1] = [x0[o+1] + x0[o+3] * k * dt, x0[o+2], x0[o+3], 0.0]
    end
    times = collect(0.0:dt:N*dt)
    trajs = [DifferentialGamesBase.Trajectory{Float64}(i, copy(X), zeros(2, N), times, 0.0) for i in 1:n]
    strategy = DifferentialGamesBase.OpenLoopStrategy([zeros(2, N) for _ in 1:n], fill(2, n), times)
    return DifferentialGamesBase.GNEPSolution(game, trajs; state_trajectory = X, strategy = strategy,
        equilibrium_type = :Unknown, converged = true, iterations = 0, solve_time = 0.0, solver_info = Dict{Symbol, Any}()), X
end

@testset "Car merging cases" begin
    p = CarMergingParameters()

    @testset "lane split follows the reference (⌊0.67 N⌋ main-lane cars, at least one merging)" begin
        @test [car_merging_lane_split(n, p) for n in 2:8] ==
              [(1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (4, 3), (5, 3)]
        @test_throws ArgumentError car_merging_initial_states(1)
    end

    @testset "initial states: lanes, speeds, spacing, reproducibility, initial feasibility" begin
        for n in 2:8
            xs = car_merging_initial_states(n, p)
            n_main, n_merge = car_merging_lane_split(n, p)
            @test length(xs) == n
            @test all(x -> length(x) == 4 && x[4] == 0.0, xs)
            @test all(xs[k][2] == 1.1 for k in 1:n_main)                    # main lane, y = +width/2
            @test all(xs[k][2] == -1.1 for k in n_main+1:n)                 # merge lane, y = −width/2
            @test all(2.0 <= x[3] < 3.0 for x in xs)                        # speeds 2 + U[0, 1)
            for (lo, hi) in ((1, n_main), (n_main + 1, n))
                gaps = [xs[k+1][1] - xs[k][1] for k in lo:hi-1]
                @test all(g -> 4.4 < g < 6.4, gaps)                          # 5.4 spacing ± the U[0,1) jitter
            end
            # the lanes are 2.2 apart and the exclusion radius is 2: the initial state is always feasible
            @test all(hypot(a[1] - b[1], a[2] - b[2]) >= p.collision_radius for a in xs for b in xs if a !== b)
        end
        @test car_merging_initial_states(5, p) == car_merging_initial_states(5, p)
        @test car_merging_initial_states(5, p) != car_merging_initial_states(5, CarMergingParameters(seed = 2))
    end

    @testset "kinematic bicycle dynamics" begin
        f = car_bicycle_dynamics(p)
        @test f([1.0, 2.0, 3.0, 0.0], [0.0, 0.0], nothing, 0.0) ≈ [3.0, 0.0, 0.0, 0.0]       # straight line
        @test f([0.0, 0.0, 2.0, 0.0], [0.7, 0.0], nothing, 0.0) ≈ [2.0, 0.0, 0.7, 0.0]       # acceleration
        δ = 0.3; β = atan(tan(δ) * 1.0 / 2.0)
        @test f([0.0, 0.0, 2.0, 0.4], [0.0, δ], nothing, 0.0) ≈
              [2.0 * cos(0.4 + β), 2.0 * sin(0.4 + β), 0.0, 2.0 * sin(β)]
        # for l_f = l_r = 1 the yaw rate is v sin β / l_r
        @test f([0.0, 0.0, 1.0, 0.0], [0.0, δ], nothing, 0.0)[4] ≈ sin(β)
    end

    @testset "game structure and cost" begin
        for n in (2, 5)
            g = car_merging_game(n)
            @test DifferentialGamesBase.n_players(g) == n
            @test DifferentialGamesBase.state_dim(g) == 4n && DifferentialGamesBase.control_dim(g) == 2n
            @test DifferentialGamesBase.n_steps(g) == 20 && g.time_horizon.dt == 0.2
            @test isempty(g.private_constraints)                      # the reference has no bounds
            @test length(g.shared_constraints) == 1
            c = g.shared_constraints[1]
            @test DifferentialGamesBase.constraint_output_dim(c) == n * (n - 1) ÷ 2
            @test DifferentialGamesBase.get_players(c) == collect(1:n)
        end
        g = car_merging_game(3)
        # stage cost of car 2 = 0.1 (y−1)² + 0.01 (v−2)² + θ² + 0.3 ‖u‖², terminal = the state part
        x = vcat([0.0, 1.1, 2.5, 0.1], [3.0, 0.4, 2.2, -0.2], [6.0, -1.1, 2.9, 0.05])
        u = [0.1, 0.2, -0.3, 0.4, 0.5, -0.6]
        obj = DifferentialGamesBase.get_objective(g, 2)
        want_state = 0.1 * (0.4 - 1.0)^2 + 0.01 * (2.2 - 2.0)^2 + (-0.2)^2
        @test DifferentialGamesBase.evaluate_stage_cost(obj.stage_cost, x, u, nothing, 1) ≈ want_state + 0.3 * (0.3^2 + 0.4^2)
        @test DifferentialGamesBase.evaluate_terminal_cost(obj.terminal_cost, x, nothing) ≈ want_state
        # the cost reads the player's own block whether it is handed the joint vector or its own slice
        @test DifferentialGamesBase.evaluate_stage_cost(obj.stage_cost, x[5:8], u[3:4], nothing, 1) ≈
              DifferentialGamesBase.evaluate_stage_cost(obj.stage_cost, x, u, nothing, 1)
        # collision rows are R² − Δx² − Δy² for the pairs (1,2), (1,3), (2,3)
        c = g.shared_constraints[1]
        h = DifferentialGamesBase.evaluate_constraint(c, x, u, nothing, 1)
        @test h ≈ [4.0 - 3.0^2 - 0.7^2, 4.0 - 6.0^2 - 2.2^2, 4.0 - 3.0^2 - 1.5^2]
    end

    @testset "registered cases 2…8 cars" begin
        for (n, case) in zip(2:8, (CAR_MERGING_2_V1, CAR_MERGING_3_V1, CAR_MERGING_4_V1, CAR_MERGING_5_V1,
                                   CAR_MERGING_6_V1, CAR_MERGING_7_V1, CAR_MERGING_8_V1))
            @test case.id == CaseID(:CarMerging, Symbol("Cars", n), v"1")
            @test lookup_case(case.id) === case
            @test DifferentialGamesBase.n_players(game(case)) == n
            @test case_metadata(case).constraints == [:shared]
            @test case_metadata(case).equilibrium === :generalized_nash
        end
        @test game(CAR_MERGING_4_V1).initial_state == vcat(car_merging_initial_states(4, p)...)
        @test DifferentialGamesBase.n_players(game(car_merging_case(3; params = CarMergingParameters(N = 5, seed = 7)))) == 3
    end

    @testset "metrics are recomputed from the trajectories" begin
        g = car_merging_game(4)
        sol, X = straight_line_solution(g)
        want = minimum(hypot(X[4i-3, k] - X[4j-3, k], X[4i-2, k] - X[4j-2, k]) for i in 1:4 for j in i+1:4 for k in axes(X, 2))
        @test car_merging_min_separation(g, sol) ≈ want
        y0 = g.initial_state[2:4:end]
        @test car_merging_lane_error(g, sol) ≈ maximum(abs.(y0 .- 1.0))
        ev = car_merging_evaluator()
        @test haskey(ev.quality_metrics, :min_separation) && haskey(ev.quality_metrics, :lane_error)
        result = evaluate(ev, g, sol)
        @test result.quality[:min_separation] ≈ want
        @test result.quality[:lane_error] ≈ car_merging_lane_error(g, sol)
        vm = visual_model_for(CAR_MERGING_4_V1, g, sol)
        @test length(vm.agents) == 4 && size(vm.agents[1].positions) == (2, 21)
    end
end

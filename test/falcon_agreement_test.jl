using Test
using DifferentialGamesBenchmarks
using DifferentialGamesBase
using DifferentialGamesBaseSolvers

# Every case is a plain Base game that must be correct for both ALGAMES (continuous right-hand side, joint vectors) and FALCON
# (discrete one-step map, own variables plus `p.z_full`). Run only when FALCON is installed.
if Base.find_package("FALCON") !== nothing
    using FALCON
    @testset "solver-agnostic: ALGAMES and FALCON agree" begin
        for (case, ev, tol) in ((SIMPLE_PURSUIT_NOMINAL_V1, simple_pursuit_evaluator(), 0.05),
                                (HOMICIDAL_CHAUFFEUR_NOMINAL_V1, homicidal_chauffeur_evaluator(), 0.05),
                                (HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1, homicidal_chauffeur_obstacle_evaluator(:Single), 0.05))
            g = game(case)
            sa = DifferentialGamesBase.solve(g, ALGAMES(); verbose = false)
            sf = DifferentialGamesBase.solve(g, falcon(max_iterations = 300, ϵ_opt = 2e-2); verbose = false)
            ra, rf = evaluate(ev, g, sa), evaluate(ev, g, sf)
            @test sf.converged
            @test rf.validity[:constraints_satisfied]
            @test abs(ra.quality[:capture_radius_min] - rf.quality[:capture_radius_min]) < tol
        end
        # A pure-FALCON feasibility check on the PD-GNEP cases with a shared constraint.
        P = DroneRacingParameters(dim = 2)
        g = game(DRONE_RACING_2D_V1)
        sf = DifferentialGamesBase.solve(g, falcon(max_iterations = 300, ϵ_opt = 2e-2); verbose = false)
        r = evaluate(drone_racing_evaluator(params = P), g, sf)
        @test sf.converged && r.validity[:constraints_satisfied]
        @test r.quality[:min_separation] >= P.d_min - 1e-3
    end
else
    @info "FALCON not available; skipping the solver-agnostic agreement tests"
end

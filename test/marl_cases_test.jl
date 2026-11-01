using Test
using DifferentialGamesBenchmarks
using DifferentialGamesBase

if Base.find_package("DifferentialGamesMARL") !== nothing
    using DifferentialGamesMARL
    @testset "MARL family (extension)" begin
        ids = cases_in_family(:marl)
        @test length(ids) == 4
        for id in ids
            g = game(lookup_case(id))
            @test g isa DifferentialGamesBase.GameProblem
            @test DifferentialGamesBase.n_players(g) >= 2
        end
        @test DifferentialGamesBase.n_players(game(lookup_case(CaseID(:MARLPredatorPrey, :Nominal, v"1")))) == 4
    end
else
    @info "DifferentialGamesMARL not available; skipping the MARL family tests"
end

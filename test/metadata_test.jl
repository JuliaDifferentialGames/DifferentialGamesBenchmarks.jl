using Test
using DifferentialGamesBenchmarks

@testset "Case metadata and families" begin
    for fam in (:classical, :standard, :spacecraft, :reference)
        @test !isempty(cases_in_family(fam))
    end
    @test CaseID(:HomicidalChauffeur, :SingleObstacle, v"1") in cases_in_family(:classical)
    @test CaseID(:DroneRacing, :Planar, v"1") in cases_in_family(:standard)
    @test CaseID(:LadyBanditGuard, :OneVsOne, v"1") in cases_in_family(:spacecraft)
    @test case_metadata(LQ_GENERAL_SUM_V1).reference === :analytical
    @test case_metadata(HOMICIDAL_CHAUFFEUR_CORRIDOR_V1).constraints == [:control, :state]
    # Every registered case outside the optional MARL family carries metadata.
    for (id, _) in CASE_REGISTRY
        startswith(string(id.family), "MARL") && continue
        @test haskey(CASE_METADATA, id)
    end
    # The domain is a label only: the same game type backs different domains.
    @test case_metadata(STOCHASTIC_LQ_ADDITIVE_V1).uncertainty === :gaussian
end

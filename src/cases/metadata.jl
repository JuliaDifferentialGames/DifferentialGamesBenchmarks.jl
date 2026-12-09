# ============================================================================
# cases/metadata.jl — benchmark families and cross-cutting case metadata.
#
# The four domain families (Classical, Standard, MARL, Spacecraft) plus the
# Reference collection are an organising label only: they are NOT encoded in
# the game types. Each case carries `CaseMetadata` describing its actual
# mathematical properties, kept in a registry keyed by `CaseID` so `game(case)`
# stays a plain DifferentialGamesBase problem.
# ============================================================================

"""
    CaseMetadata

Cross-cutting description of a benchmark case. `domain ∈ (:classical, :standard, :marl, :spacecraft, :reference)`;
the other fields are free-form symbols (see the tables in the README), e.g. `structure = :zero_sum | :general_sum | :team`,
`uncertainty = :deterministic | :stochastic`, `information = :full | :partial`, `reference = :analytical | :numerical | :none`.
"""
Base.@kwdef struct CaseMetadata
    domain::Symbol
    structure::Symbol    = :general_sum
    time_model::Symbol   = :continuous
    uncertainty::Symbol  = :deterministic
    information::Symbol  = :full
    dynamics::Symbol     = :nonlinear
    constraints::Vector{Symbol} = Symbol[]
    equilibrium::Symbol  = :nash
    reference::Symbol    = :none
end

const CASE_METADATA = Dict{CaseID,CaseMetadata}()

"""
    register_metadata!(id::CaseID, meta::CaseMetadata) -> CaseMetadata
"""
register_metadata!(id::CaseID, meta::CaseMetadata) = (CASE_METADATA[id] = meta)

"""
    case_metadata(id_or_case) -> CaseMetadata

Metadata of a registered case. Throws `KeyError` for a case without metadata.
"""
case_metadata(id::CaseID) = CASE_METADATA[id]
case_metadata(case::BenchmarkCase) = CASE_METADATA[case.id]

"""
    cases_in_family(domain::Symbol) -> Vector{CaseID}

All registered cases with metadata whose `domain` is `domain`, sorted by name.
"""
cases_in_family(domain::Symbol) =
    sort!([id for (id, m) in CASE_METADATA if m.domain === domain && haskey(CASE_REGISTRY, id)]; by = string)

function _tag!(domain, ids...; kwargs...)
    for id in ids
        register_metadata!(id, CaseMetadata(; domain, kwargs...))
    end
end

# Classical
_tag!(:classical, SIMPLE_PURSUIT_NOMINAL_V1.id; structure = :zero_sum, dynamics = :linear, equilibrium = :saddle_point, reference = :analytical)
_tag!(:classical, HOMICIDAL_CHAUFFEUR_NOMINAL_V1.id, GAME_OF_TWO_CARS_NOMINAL_V1.id;
      structure = :zero_sum, constraints = [:control], equilibrium = :saddle_point, reference = :analytical)
_tag!(:classical, HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1.id, HOMICIDAL_CHAUFFEUR_CORRIDOR_V1.id,
      HOMICIDAL_CHAUFFEUR_MULTIPLE_OBSTACLES_V1.id;
      structure = :zero_sum, constraints = [:control, :state], equilibrium = :saddle_point, reference = :numerical)
_tag!(:classical, LADY_IN_THE_LAKE_NOMINAL_V1.id; structure = :zero_sum, constraints = [:control, :state],
      equilibrium = :saddle_point, reference = :analytical)
# Standard
_tag!(:standard, HALLWAY_PASSING_NOMINAL_V1.id, HALLWAY_PASSING_COMM_V1.id; constraints = [:control, :state, :shared],
      equilibrium = :generalized_nash)
_tag!(:standard, RACING_AUSTIN_NOMINAL_V1.id, RACING_AUSTIN_HAIRPIN_V1.id; constraints = [:control, :state, :shared],
      equilibrium = :generalized_nash)
_tag!(:standard, DRONE_RACING_2D_V1.id, DRONE_RACING_3D_V1.id; constraints = [:control, :state, :shared],
      equilibrium = :generalized_nash, dynamics = :linear)
_tag!(:standard, CAR_MERGING_2_V1.id, CAR_MERGING_3_V1.id, CAR_MERGING_4_V1.id, CAR_MERGING_5_V1.id,
      CAR_MERGING_6_V1.id, CAR_MERGING_7_V1.id, CAR_MERGING_8_V1.id; constraints = [:shared],
      equilibrium = :generalized_nash)
# Spacecraft
_tag!(:spacecraft, SPACECRAFT_PURSUIT_EVASION_V1.id; dynamics = :linear)
_tag!(:spacecraft, SPACECRAFT_PURSUIT_EVASION_KEEPOUT_V1.id; dynamics = :linear, constraints = [:control, :shared],
      equilibrium = :generalized_nash)
_tag!(:spacecraft, SPACECRAFT_LADY_BANDIT_GUARD_V1.id, SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1.id;
      structure = :team, dynamics = :linear, constraints = [:control])
_tag!(:spacecraft, SPACECRAFT_SUN_BLOCKING_V1.id, SPACECRAFT_INSPECTION_V1.id;
      constraints = [:control, :shared], equilibrium = :generalized_nash)
# Reference
_tag!(:reference, LQ_FORMATION_NOMINAL_V1.id; time_model = :discrete, dynamics = :linear, equilibrium = :feedback_nash, reference = :analytical)
_tag!(:reference, LQ_GENERAL_SUM_V1.id, LQ_SYMMETRIC_V1.id; time_model = :discrete, dynamics = :linear,
      equilibrium = :feedback_nash, reference = :analytical)
_tag!(:reference, STOCHASTIC_LQ_ADDITIVE_V1.id; time_model = :discrete, dynamics = :linear, uncertainty = :gaussian,
      equilibrium = :feedback_nash, reference = :analytical)
_tag!(:reference, CHANCE_CONSTRAINED_LQ_BOUND_V1.id, CHANCE_CONSTRAINED_LQ_JOINT_V1.id; time_model = :discrete,
      dynamics = :linear, uncertainty = :gaussian, constraints = [:chance], equilibrium = :feedback_nash, reference = :numerical)

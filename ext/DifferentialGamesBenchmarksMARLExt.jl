# ============================================================================
# ext/DifferentialGamesBenchmarksMARLExt.jl — MARL Games family.
#
# Loaded when `DifferentialGamesMARL` is in the environment. Registers the
# MADDPG-paper tasks (Lowe et al., 2017) as official benchmark cases. The
# games are the `GameProblem`s built by DifferentialGamesMARL's task
# constructors — the same objects the MADDPG learner is trained on — so a
# solver-based and a learning-based method are compared on one problem.
#
# Fidelity (recorded per case in the description, as the roadmap requires):
# dynamics are the separable damped double-integrator point mass of
# DifferentialGamesMARL, rewards are the particle-environment rewards as costs, and
# the particle environment's soft pushing contacts are replaced by constraints
# (see `DifferentialGamesMARL/src/target_adversary.jl`). They are therefore
# the MADDPG-paper TASKS, not bit-compatible ports of the MPE/PettingZoo code.
# ============================================================================
module DifferentialGamesBenchmarksMARLExt

using DifferentialGamesBenchmarks
import DifferentialGamesMARL

const _LOWE = "Lowe, R. et al. (2017). Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments. NeurIPS."

function _marl_case(family::Symbol, variant::Symbol, build, description)
    case = DifferentialGamesBenchmarks.BenchmarkCase{Float64}(
        DifferentialGamesBenchmarks.CaseID(family, variant, v"1"), build,
        DifferentialGamesBenchmarks.FullModelAccess(), description, [_LOWE])
    DifferentialGamesBenchmarks.register_case!(case)
    DifferentialGamesBenchmarks.register_metadata!(case.id, DifferentialGamesBenchmarks.CaseMetadata(
        domain = :marl, time_model = :continuous, dynamics = :linear,
        constraints = [:control, :shared], equilibrium = :generalized_nash))
    return case
end

function __init__()
    _marl_case(:MARLCooperativeNavigation, :Nominal, () -> DifferentialGamesMARL.cooperative_navigation().game,
        "MADDPG cooperative navigation: 3 agents cover 3 landmarks with shared-reward-style costs and collision avoidance.")
    _marl_case(:MARLPredatorPrey, :Nominal, () -> DifferentialGamesMARL.predator_prey().game,
        "MADDPG predator–prey: 3 predators vs a faster prey (heterogeneous dynamics, team versus adversary).")
    _marl_case(:MARLPhysicalDeception, :Nominal, () -> DifferentialGamesMARL.physical_deception().game,
        "MADDPG physical deception: 2 cooperating agents vs an adversary that does not know the target landmark. " *
        "Information asymmetry lives in the observation function of DifferentialGamesMARL.")
    _marl_case(:MARLKeepAway, :Nominal, () -> DifferentialGamesMARL.keep_away().game,
        "MADDPG keep-away: agents reach the target landmark while an adversary blocks them (pushing replaced by " *
        "collision-avoidance constraints).")
end

end # module

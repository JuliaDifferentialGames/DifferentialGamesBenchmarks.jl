module DifferentialGamesBenchmarks

using LinearAlgebra
using Random
import DifferentialGamesBase

# ============================================================================
# Include order — dependency constraints:
#
#  1. identity/case_id.jl            — CaseID
#  2. access/access_spec.jl          — AccessSpec hierarchy
#  3. identity/benchmark_case.jl     — BenchmarkCase (needs CaseID, AccessSpec)
#  4. challenges/*.jl                — ChallengeProfile + transform functions
#  5. evaluation/evaluator.jl        — Evaluator + independent metrics
#  6. orchestration/budget.jl        — Budget
#  7. orchestration/experiment.jl    — Experiment, Benchmark, run
#     (needs BenchmarkCase, ChallengeProfile, AccessSpec, Budget, Evaluator)
#  8. orchestration/results.jl       — ExperimentResult (needs Experiment)
#  9. registry/case_registry.jl      — CASE_REGISTRY, CASE_VISUALIZERS
# 10. viz_interface.jl               — visual_spec/visual_model extension points
# 11. cases/common.jl                — shared 2-player pursuit-evasion helpers
# 12. cases/*.jl                     — Classical Games pack
# ============================================================================

include("identity/case_id.jl")
include("access/access_spec.jl")
include("identity/benchmark_case.jl")
include("challenges/challenge_profile.jl")
include("challenges/stochastic_challenge.jl")
include("challenges/robust_challenge.jl")
include("challenges/po_challenge.jl")
include("challenges/communication_challenge.jl")
include("evaluation/evaluator.jl")
include("orchestration/budget.jl")
include("orchestration/experiment.jl")
include("orchestration/results.jl")
include("registry/case_registry.jl")
include("viz_interface.jl")
include("cases/common.jl")
include("cases/simple_pursuit.jl")
include("cases/homicidal_chauffeur.jl")
include("cases/homicidal_chauffeur_obstacles.jl")
include("cases/two_cars.jl")
include("cases/lady_in_the_lake.jl")
include("cases/lq_formation.jl")
include("cases/stochastic_lq.jl")
include("cases/reference_lq.jl")
include("cases/hallway_passing.jl")
include("cases/racing.jl")
include("cases/drone_racing.jl")
include("cases/spacecraft.jl")
include("cases/car_merging.jl")
include("cases/falcon_suite.jl")
include("cases/metadata.jl")

export
    CaseID,
    BenchmarkCase,
    game,
    ChallengeProfile,
    NOMINAL_CHALLENGE,
    apply,
    add_process_noise,
    add_disturbance_bound,
    restrict_observation,
    restrict_communication,
    AccessSpec,
    FullModelAccess,
    ApproximateModelAccess,
    SimulatorOnlyAccess,
    ModelFreeAccess,
    MaskedObjectives,
    ObservationOnlyAccess,
    access,
    Evaluator,
    default_evaluator,
    evaluate,
    validity_constraint_satisfaction,
    game_quality_nash_residual,
    robustness_metric_dynamics_residual,
    efficiency_metrics_from_solver_info,
    Budget,
    Experiment,
    Benchmark,
    run,
    ExperimentResult,
    register_case!,
    lookup_case,
    CASE_REGISTRY,
    register_visualizer!,
    visual_model_for,
    CASE_VISUALIZERS,
    visual_spec,
    visual_model,
    gameplot,
    dashboard,
    renderframe,
    animate,
    interactive,
    two_player_positions,
    two_player_separation,
    capture_radius_min,
    time_to_capture,
    escape_flag,
    capture_evaluator,
    solver_agnostic_objective,
    step_aware_dynamics,
    agnostic_control_bounds,
    two_agent_visual_model,
    CarMergingParameters,
    car_merging_game,
    car_merging_case,
    car_merging_initial_states,
    car_merging_lane_split,
    car_bicycle_dynamics,
    car_merging_evaluator,
    car_merging_min_separation,
    car_merging_lane_error,
    car_merging_visual_model,
    CAR_MERGING_2_V1,
    CAR_MERGING_3_V1,
    CAR_MERGING_4_V1,
    CAR_MERGING_5_V1,
    CAR_MERGING_6_V1,
    CAR_MERGING_7_V1,
    CAR_MERGING_8_V1,
    SIMPLE_PURSUIT_NOMINAL_V1,
    SIMPLE_PURSUIT_CAPTURE_RADIUS,
    simple_pursuit_evaluator,
    HOMICIDAL_CHAUFFEUR_NOMINAL_V1,
    HOMICIDAL_CHAUFFEUR_CAPTURE_RADIUS,
    homicidal_chauffeur_evaluator,
    HCObstacle,
    hc_obstacle_set,
    hc_obstacle_clearance,
    hc_obstacle_clearance_min,
    homicidal_chauffeur_obstacle_game,
    homicidal_chauffeur_obstacle_evaluator,
    HOMICIDAL_CHAUFFEUR_SINGLE_OBSTACLE_V1,
    HOMICIDAL_CHAUFFEUR_CORRIDOR_V1,
    HOMICIDAL_CHAUFFEUR_MULTIPLE_OBSTACLES_V1,
    GAME_OF_TWO_CARS_NOMINAL_V1,
    GAME_OF_TWO_CARS_CAPTURE_RADIUS,
    game_of_two_cars_evaluator,
    LADY_IN_THE_LAKE_NOMINAL_V1,
    LADY_IN_THE_LAKE_RADIUS,
    lady_in_the_lake_evaluator,
    lady_in_the_lake_landing_metrics,
    STOCHASTIC_LQ_ADDITIVE_V1,
    CHANCE_CONSTRAINED_LQ_BOUND_V1,
    CHANCE_CONSTRAINED_LQ_JOINT_V1,
    STOCHASTIC_LQ_CHANCE_RISK,
    STOCHASTIC_LQ_CHANCE_BOUND,
    stochastic_policy_rollouts,
    stochastic_expected_cost_error,
    chance_violation_rates,
    LQ_FORMATION_NOMINAL_V1,
    LQ_FORMATION_OFFSET,
    lq_formation_evaluator,
    lq_formation_error,
    HALLWAY_PASSING_NOMINAL_V1,
    HallwayParameters,
    hallway_game,
    hallway_warmstart,
    hallway_centerline,
    hallway_halfwidth,
    hallway_starts_goals,
    hallway_goal_error,
    hallway_min_separation,
    hallway_wall_clearance,
    hallway_passing_evaluator,
    RACING_AUSTIN_NOMINAL_V1,
    RacingParameters,
    RaceTrack,
    austin_track,
    load_race_track,
    track_tangent,
    track_normal,
    track_errors,
    bicycle_dynamics,
    racing_starts,
    racing_collision_distance,
    racing_game,
    racing_warmstart,
    racing_progress,
    racing_min_separation,
    racing_track_clearance,
    racing_lag,
    racing_evaluator,
    austin_hairpin_track,
    austin_benchmark_initial_conditions,
    racing_game_from_ic,
    RACING_AUSTIN_HAIRPIN_V1,
    HALLWAY_PASSING_COMM_V1,
    DroneRacingParameters,
    drone_racing_gates,
    drone_racing_starts,
    drone_racing_lane_offset,
    drone_racing_reference,
    drone_racing_game,
    drone_racing_warmstart,
    drone_racing_gate_metrics,
    drone_racing_min_separation,
    drone_racing_max_speed,
    drone_racing_evaluator,
    DRONE_RACING_2D_V1,
    DRONE_RACING_3D_V1,
    SPACECRAFT_CAPTURE_RADIUS,
    spacecraft_pursuit_evasion_game,
    spacecraft_lady_bandit_guard_game,
    spacecraft_sun_blocking_game,
    spacecraft_inspection_game,
    spacecraft_min_distance,
    spacecraft_delta_v,
    spacecraft_shadow_fraction,
    spacecraft_observation,
    spacecraft_pursuit_evasion_evaluator,
    spacecraft_lady_bandit_guard_evaluator,
    spacecraft_sun_blocking_evaluator,
    spacecraft_inspection_evaluator,
    sun_direction,
    face_direction,
    SPACECRAFT_PURSUIT_EVASION_V1,
    SPACECRAFT_PURSUIT_EVASION_KEEPOUT_V1,
    SPACECRAFT_LADY_BANDIT_GUARD_V1,
    SPACECRAFT_LADY_BANDIT_GUARD_2V2_V1,
    SPACECRAFT_SUN_BLOCKING_V1,
    SPACECRAFT_INSPECTION_V1,
    lq_feedback_nash_costs,
    lq_reference_cost_error,
    lq_reference_evaluator,
    LQ_GENERAL_SUM_V1,
    LQ_SYMMETRIC_V1,
    CaseMetadata,
    CASE_METADATA,
    register_metadata!,
    case_metadata,
    cases_in_family

end

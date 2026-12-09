# Render a PNG and a GIF for every solvable benchmark case.
#
#   julia --project=<env with DifferentialGamesBenchmarks, DifferentialGamesBaseSolvers, CairoMakie> scripts/render_gallery.jl [outdir] [solver]
#
# `solver` is `ALGAMES` (default) or `FALCON` (needs the FALCON package). An optional third argument is a regex on the case name
# (e.g. `Hairpin|Communication`). One case failing to solve does not stop the rest.
using DifferentialGamesBenchmarks, DifferentialGamesBase, DifferentialGamesBaseSolvers, CairoMakie

outdir = isempty(ARGS) ? "gallery" : ARGS[1]
solver_name = length(ARGS) >= 2 ? ARGS[2] : "ALGAMES"
mkpath(outdir)
mksolver = if solver_name == "FALCON"
    @eval using FALCON
    () -> Base.invokelatest(DifferentialGamesBaseSolvers.falcon; max_iterations = 300, ϵ_opt = 2e-2)
else
    () -> ALGAMES()
end

# Every registered case; cases without a registered visualizer fall back to the generic position plot.
pattern = length(ARGS) >= 3 ? Regex(ARGS[3]) : r""
ids = [id for id in keys(CASE_REGISTRY) if occursin(pattern, string(id))]
sort!(ids; by = string)
for id in ids
    case = lookup_case(id)
    name = replace(string(id), "." => "_")
    try
        g = game(case)
        solver = (g isa DifferentialGamesBase.GameProblem && DifferentialGamesBase.is_lq_game(g)) ? FNELQ() : mksolver()
        sol = DifferentialGamesBase.solve(g, solver; verbose = false)
        save(joinpath(outdir, name * ".png"), gameplot(case, sol))
        animate(joinpath(outdir, name * ".gif"), case, sol)
        println("ok   ", name, "  converged=", sol.converged)
    catch e
        println("FAIL ", name, "  ", first(sprint(showerror, e), 120))
    end
end

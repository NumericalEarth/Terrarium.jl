# Tables of the ERA5-Land time step check (run_era5_snow_timestep_check.jl): each run against a reference run,
# usually the run at 60 s.
#
# Usage (from the repository root, with the instantiated experiments/diagnostics environment):
#
#     julia --project=experiments/diagnostics experiments/diagnostics/snow/tabulate_era5_snow_timestep_check.jl <reference.jld2> <run.jld2>... [--output <table.md>]
#
# The table goes to standard output and to <table.md>, by default experiments/diagnostics/snow/plots/era5_snow_timestep_check.md.
#
# Each run is compared with the reference at its own record times (hourly for steps of 1 h or less, at every step
# otherwise). Two tables are written:
#
#   snow        at every site with snow in the reference at any record time: the minimum snow temperature over the
#               records with snow, of the run and of the reference; the RMS difference of the snow temperature; the
#               final snow water equivalent (SWE), of the run and of the reference
#   surface     at every site: the RMS differences of the ground heat flux, the skin temperature, and the temperature
#               of the uppermost soil cell, and the change of the sign-alternation rate of the ground heat flux, i.e.
#               the fraction of consecutive increments that change sign, minus that of the reference at the same
#               record times; a step-to-step oscillation raises it towards one, a smooth error leaves it near zero

using JLD2
using Printf

output_index = findfirst(==("--output"), ARGS)
outfile = isnothing(output_index) ? joinpath(@__DIR__, "plots", "era5_snow_timestep_check.md") : ARGS[output_index + 1]
files = isnothing(output_index) ? ARGS : ARGS[setdiff(eachindex(ARGS), (output_index, output_index + 1))]
length(files) >= 2 || error("expected a reference run and at least one run to compare")
mkpath(dirname(abspath(outfile)))

reference = load(first(files))
runs = load.(files[2:end])
site_names = reference["site_names"]
ref = reference["series"]

rms(x) = sqrt(sum(abs2, x) / length(x))
snow_minimum(temperature, swe) = any(>(0), swe) ? minimum(temperature[swe .> 0]) : NaN
function alternation_rate(x)
    increments = diff(x)
    changes = count(i -> increments[i] * increments[i + 1] < 0, 1:(length(increments) - 1))
    return changes / (length(increments) - 1)
end

snow_sites = [i for i in eachindex(site_names) if any(>(0), ref["snow_water_equivalent"][i, :])]

io = IOBuffer()
@printf(io, "# ERA5-Land time step check against Δt = %d s\n\n", reference["Δt"])
@printf(io, "%d days from 1 January 2024. Snow sites: %s.\n\n", reference["days"], join(site_names[snow_sites], ", "))

println(io, "## Snow\n")
println(io, "| Δt (s) | site | min T_snow (°C) | min T_snow, ref. (°C) | RMS ΔT_snow (K) | final SWE (mm) | final SWE, ref. (mm) |")
println(io, "|---:|---|---:|---:|---:|---:|---:|")
for run in runs
    site_names == run["site_names"] || error("runs with different sites")
    series = run["series"]
    records = [findfirst(==(t), reference["times"]) for t in run["times"]]
    for i in snow_sites
        T, T_ref = series["snow_temperature"][i, :], ref["snow_temperature"][i, records]
        W, W_ref = series["snow_water_equivalent"][i, :], ref["snow_water_equivalent"][i, records]
        @printf(
            io, "| %d | %s | %.2f | %.2f | %.2f | %.2f | %.2f |\n",
            run["Δt"], site_names[i], snow_minimum(T, W), snow_minimum(ref["snow_temperature"][i, :], ref["snow_water_equivalent"][i, :]),
            rms(T .- T_ref), 1000 * W[end], 1000 * W_ref[end]
        )
    end
end

println(io, "\n## Surface\n")
println(io, "| Δt (s) | site | RMS ΔG (W/m²) | RMS ΔT_skin (K) | RMS ΔT_soil,top (K) | Δ alternation rate of G |")
println(io, "|---:|---|---:|---:|---:|---:|")
for run in runs
    series = run["series"]
    records = [findfirst(==(t), reference["times"]) for t in run["times"]]
    for i in eachindex(site_names)
        G, G_ref = series["ground_heat_flux"][i, :], ref["ground_heat_flux"][i, records]
        @printf(
            io, "| %d | %s | %.1f | %.2f | %.2f | %+.2f |\n",
            run["Δt"], site_names[i], rms(G .- G_ref),
            rms(series["skin_temperature"][i, :] .- ref["skin_temperature"][i, records]),
            rms(series["soil_temperature_top"][i, :] .- ref["soil_temperature_top"][i, records]),
            alternation_rate(G) - alternation_rate(G_ref)
        )
    end
end

println(io, "\nWall-clock time of the time loop: ", join([@sprintf("%d s at Δt = %d s", r["elapsed"], r["Δt"]) for r in (reference, runs...)], ", "), ".")

table = String(take!(io))
write(outfile, table)
print(table)

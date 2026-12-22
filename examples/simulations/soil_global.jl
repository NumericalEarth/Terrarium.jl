# # [Global soil simulation](@id soil_global)
# Here we extend the single column soil [example](@ref soil_heat_column)
# to do global scale simulations, accelerated by GPU (if available). The soil is heterogeneous,
# with a multi-layer stratigraphy whose texture (sand/silt/clay fractions) is prescribed from the
# [SoilGrids 2.0](https://soilgrids.org) dataset, accessed via
# [NumericalEarth.jl](https://github.com/NumericalEarth/NumericalEarth.jl).
#
# A key concept demonstrated here are *namespaced input variables*: each soil horizon of
# the [`SoilStratigraphy`](@ref) declares its own `sand_fraction`, `silt_fraction`, `clay_fraction`,
# and `thickness` input variables inside a namespace named after the horizon. Input sources are matched
# to these variables via namespaced names such as `:horizon1 => :sand_fraction`.

using Terrarium

using ArgParse
using CUDA
using Rasters, NCDatasets

using CairoMakie, GeoMakie

import RingGrids

import DisplayAs #hide

# NumericalEarth.jl provides the `SoilGrids2` dataset together with download and
# preprocessing machinery, and, through its Terrarium extension, the method that turns it into
# Terrarium input sources.
using NumericalEarth.SoilGrids: SoilGrids2, Clenshaw10km

@info "Current working directory: $(pwd())" #hide

# The horizontal resolution of the model grid can be set from the command line via the number of
# latitude rings per hemisphere of the full Gaussian grid, e.g. `--nlat-half 48`. The command-line
# options are only parsed when the script is run directly; otherwise (e.g. when it is `include`d) the
# defaults are used.
settings = ArgParseSettings()
@add_arg_table! settings begin
    "--nlat-half"
    help = "number of latitude rings per hemisphere of the full Gaussian model grid (72 ≈ 1°)"
    arg_type = Int
    default = 72
end
run_as_script = abspath(PROGRAM_FILE) == @__FILE__
cli_args = run_as_script ? ARGS : String[]
nlat_half = parse_args(cli_args, settings)["nlat-half"]

# First we check if GPU is available and choose the architecture correspondingly.
arch = CUDA.functional() ? GPU() : CPU()
@info "Setting up simulation on $arch" #hide

# Next, we load a land-sea mask at the chosen resolution (~1° by default). The mask is a full Gaussian grid, as defined by the
# [FullGaussianGrid](@extref RingGrids.FullGaussianGrid) from RingGrids.jl. Irrespective of the architecture
# used for simulation, the land-sea mask is kept on the CPU for easy scalar indexing, which is by default not
# allowed for GPU arrays (see [here](https://cuda.juliagpu.org/stable/usage/workflow/#UsageWorkflowScalar)).
NF = Float32
land_sea_frac_native = RingGrids.Field(arch, ERA5LandInvariants(), "lsm"; NF)
ring_grid = on_architecture(arch, RingGrids.FullGaussianGrid(nlat_half))
land_sea_frac = RingGrids.interpolate(ring_grid, land_sea_frac_native)
fig = heatmap(land_sea_frac)
DisplayAs.PNG(fig) #hide

# Then we set up a masked [`ColumnRingGrid`](@ref) with 30 exponentially spaced soil layers,
# selecting only grid points with >50% land cover:
land_mask = land_sea_frac .> 0.5
land_mask_cpu = on_architecture(CPU(), land_mask)
grid = ColumnRingGrid(arch, NF, ExponentialSpacing(N = 30), land_mask.grid, land_mask)
grid_lon, grid_lat = RingGrids.get_lonlats(grid.rings) # in radians, on CPU
grid_latd = rad2deg.(grid_lat) # latitude in degrees, as expected by `LatitudinalClimatology`

# Remember from the documentation section on [grids](@ref Grids), that the `x`-axis of the Oceananigans [`RectilinearGrid`](@extref Oceananigans.Grids.RectilinearGrid)
# corresponds to a single index following the ring order (for more details, see the [corresponding section in the
# RingGrids.jl documentation](https://speedyweather.github.io/SpeedyWeatherDocumentation/stable/ringgrids/#Indexing-Fields)).

# ## Loading soil texture from SoilGrids 2.0
# SoilGrids 2.0 provides global predictions of soil properties on a ~10 km grid for the six
# standard [GlobalSoilMap](https://www.isric.org/projects/globalsoilmap) depth intervals
# (0-5, 5-15, 15-30, 30-60, 60-100, and 100-200 cm). Sand, silt, and clay are mass fractions
# of the fine earth (< 2 mm) component reported in g/kg following the USDA particle-size
# classification (clay < 2 µm, silt 2-50 µm, sand 50-2000 µm); see the
# [GlobalSoilMap specifications (2015)](https://www.isric.org/sites/default/files/GlobalSoilMap_specifications_december_2015_2.pdf)
# for the full reference. NumericalEarth.jl downloads the data on first use (~several hundred
# MB, cached afterwards), converts the fractions to the unit interval, and returns Oceananigans
# `Field`s with the vertical axis ordered from the deepest layer (k=1, 100-200 cm) to the
# surface layer (k=6, 0-5 cm). `InputSources(SoilGrids2(grid_type = Clenshaw10km), grid)` regrids each horizon onto our
# ring grid and normalizes the texture fractions of each horizon to sum to one.
soilgrids_inputs = InputSources(SoilGrids2(grid_type = Clenshaw10km), grid)

fig = heatmap(RingGrids.Field(on_architecture(CPU(), soilgrids_inputs.sources[2].field), grid)[:, 1])
DisplayAs.PNG(fig) #hide

# ## Heterogeneous soil stratigraphy
# We now construct a six-layer `SoilStratigraphy` using the `SoilGridsStratigraphy` convenience constructor.
# We leave the (unused) hydrology at its default (dry) state.
porosity = SoilPorositySURFEX(NF)
strat = SoilGridsStratigraphy(NF; porosity)
soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, NoFlow()), strat)

# ## Initial and boundary conditions
# To make the simulation a bit more interesting, we will use spatially periodic initial and boundary conditions.
# The climatology will be determined by latitude with a maximum of 20 °C at the equator and minimum of -20°C at
# the poles, as provided by [`LatitudinalClimatology`](@ref):
climatology = LatitudinalClimatology(NF)

fig = heatmap(RingGrids.Field(climatology.(grid_latd), grid.rings))
DisplayAs.PNG(fig) #hide

# The initial temperature profiles are linear in depth, as given by [`QuasiThermalSteadyState`](@ref).
# Its surface temperature `T₀` accepts spatially varying values, so we pass the climatology directly;
# with a geothermal heat flux of 0.05 W/m² and a bulk thermal conductivity of 1 W/m/K, this yields a
# geothermal gradient of 0.05 K/m.
# Now we create our [`SoilModel`](@ref) with this initializer:
energy_initializer = QuasiThermalSteadyState(NF; T₀ = climatology, Qgeo = NF(0.05))
initializer = SoilInitializer(NF; energy = energy_initializer, hydrology = DefaultInitializer(NF))
model = SoilModel(grid; soil, initializer, timestepper = ForwardEuler(NF))

# We will impose a periodic temperature boundary condition at the surface to represent the daily cycle.
# We can specify it directly as a continuous function thanks to the power of `Oceananigans` `Field`s.
# However, we will need to use an enclosing function here to i) copy the vector of latitudes onto the
# device specified by `arch`, and ii) ensure that the compiler is able to infer the correct type of the
# coordinate values in the boundary condition function `periodic_bc`, which returns a temperature value
# based on the coordinate `x` of the `RectiLinearGrid` and the time `t` (s). The climatology struct
# is passed in as an argument and captured by the closure; it is a plain `isbits` value, so this is
# safe on the GPU (capturing the global `climatology` directly would not compile into a GPU kernel).
function get_temperature_bc(lon::AbstractVector, latd::AbstractVector, climatology, amplitude = 10.0)
    ## make sure coordinate arrays are on the same device
    lon_device = on_architecture(arch, NF.(lon))
    lat_device = on_architecture(arch, NF.(latd))
    ## function matching the expected signature for boundary conditions on a column-based grid
    function periodic_bc(x::NF, t::NF) where {NF}
        ## x coordinate is just the grid cell index
        lonₓ = lon_device[round(Int, x)]
        latₓ = lat_device[round(Int, x)]
        ## use climatology at latₓ (degrees) as the mean of BC
        T₀ = climatology(latₓ)
        seconds_per_day = NF(24 * 3600)
        ## shift BC by longitude in radians to (roughly) mimic the global daily cycle
        T = T₀ + NF(amplitude) * sin(2π * t / seconds_per_day - lonₓ)
        return T
    end
    return periodic_bc
end

lon_masked = grid_lon[land_mask_cpu]
latd_masked = grid_latd[land_mask_cpu] # mask out non-land points
bc = PrescribedSurfaceTemperature(:T_ub, get_temperature_bc(lon_masked, latd_masked, climatology))

# We are finally ready to initialize our model with the above boundary conditions; the SoilGrids
# input sources are matched to the namespaced input variables of the prescribed soil horizons:
integrator = initialize(model; inputs = soilgrids_inputs, boundary_conditions = bc)

# We can verify that the SoilGrids texture has been correctly assigned to the first horizon:
sand1 = RingGrids.Field(arch, interior(integrator.state.namespaces.horizon1.sand_fraction), grid)
fig = heatmap(sand1[:, 1, 1], title = "Sand fraction of the uppermost horizon")
DisplayAs.PNG(fig) #hide

# Let's also plot the initial surface temperature state to see what it looks like:
T_surface_initial = RingGrids.Field(arch, interior(integrator.state.ground_temperature), grid)
fig = heatmap(T_surface_initial[:, 1, 1], title = "Temperature of uppermost soil layer", colorrange = (-20, 20))
DisplayAs.PNG(fig) #hide

# ## Running the simulation
# We will do a quick check, advancing the simulation by one timestep with the default time step of the timestepper:
timestep!(integrator)
@time timestep!(integrator)

# We can also wrap the `integrator` in an Oceananigans `Simulation`, which can be used to add
# callbacks and save outputs. Here we attach a `JLD2Writer` that saves the soil temperature
# field every hour over a 10-day simulation.
using Oceananigans: JLD2Writer, TimeInterval, prettytime
using JLD2

# The output file is large (~100 MB at the default resolution), so we write it to a temporary directory.
output_dir = mkpath(tempname())
output_file = joinpath(output_dir, "soil_global.jld2")

simulation = Simulation(integrator; Δt = 300.0, stop_time = 10 * 24 * 3600.0)
simulation.output_writers[:temperature] = JLD2Writer(
    integrator,
    (; temperature = integrator.state.temperature);
    filename = output_file,
    schedule = TimeInterval(3600),
    overwrite_files = true,
)

@time run!(simulation)

# Now we can plot the resulting soil (surface) temperature map using RingGrids + GeoMakie:
T_surface = RingGrids.Field(arch, interior(integrator.state.ground_temperature), grid)
fig = heatmap(T_surface[:, 1, 1], title = "Temperature of uppermost soil layer", colorrange = (-20, 20))
DisplayAs.PNG(fig) #hide

# ## Visualizing the change in soil temperature
# We read the saved temperature back as a `FieldTimeSeries` and, at the 25 cm soil layer, compute
# the change relative to the first saved output (`Ts[1]`). A divergent blue-white-red colormap
# centered at zero isolates the texture-dependent thermal response. First, the change at the final time:
Ts = FieldTimeSeries(output_file, "temperature")
k = size(Ts, 3) - 3 # vertical index of the 25 cm soil layer

soil_temperature_change(t) = RingGrids.Field(CPU(), interior(Ts[t])[:, 1, :] .- interior(Ts[1])[:, 1, :], grid)

fig = heatmap(soil_temperature_change(length(Ts.times))[:, k], title = "Change in 25 cm soil temperature (vs. initial)", colorrange = (-5, 5), colormap = :bwr)
DisplayAs.PNG(fig) #hide

# Finally, we animate the full evolution of the change over the 10-day simulation. Makie cannot
# convert an `Observable`-wrapped `RingGrids.Field` directly, so we extract the longitude/latitude
# axes once and animate the plain `Matrix` of each frame.
ΔT₁ = soil_temperature_change(1)[:, k]
lond = RingGrids.get_lond(ΔT₁)
latd = RingGrids.get_latd(ΔT₁)

let n_t = Observable(1)
    data = @lift Matrix(soil_temperature_change($n_t)[:, k])
    plot_title = @lift "Change in 25 cm soil temperature at t = " * prettytime(Ts.times[$n_t])
    fig = Figure(size = (1000, 500))
    ax = Axis(fig[1, 1], title = plot_title, xlabel = "Longitude", ylabel = "Latitude")
    hm = heatmap!(ax, lond, latd, data, colorrange = (-5, 5), colormap = :bwr)
    Colorbar(fig[1, 2], hm, label = "ΔT (°C)")
    Makie.record(fig, joinpath(@__DIR__, "soil_temperature_change.mp4"), 1:length(Ts.times), framerate = 8) do i
        n_t[] = i
    end
end

# ![Soil temperature change animation](soil_temperature_change.mp4)

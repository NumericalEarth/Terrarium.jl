"""
    $TYPEDEF

Fully-coupled land model integrating atmosphere, surface energy balance, surface hydrology,
vegetation, and soil processes.

Properties:
$(TYPEDFIELDS)
"""
@parameterized @kwdef mutable struct LandModel{
        NF,
        GridType <: AbstractLandGrid{NF},
        Vegetation <: Optional{AbstractVegetation{NF}},
        Soil <: AbstractSoil{NF},
        Snow <: Optional{AbstractSnow{NF}},
        SEB <: AbstractSurfaceEnergyBalance,
        Hydrology <: AbstractSurfaceHydrology,
        Atmosphere <: AbstractAtmosphere,
        Initializer <: AbstractInitializer,
        Timestepper <: AbstractTimeStepper{NF},
    } <: AbstractLandModel{NF, GridType}
    "Spatial discretization"
    grid::GridType

    "Vegetation processes"
    @component vegetation::Vegetation = PrognosticVegetation(eltype(grid))

    "Soil processes"
    @component soil::Soil = default_soil(grid, vegetation)

    "Snow processes"
    @component snow::Snow = SingleLayerSnow(eltype(grid))

    "Surface energy balance"
    @component surface_energy_balance::SEB = default_surface_energy_balance(grid, vegetation, soil)

    "Surface hydrology scheme"
    @component surface_hydrology::Hydrology = default_surface_hydrology(grid, vegetation, soil)

    "Near-surface atmospheric conditions"
    @component atmosphere::Atmosphere = PrescribedAtmosphere(eltype(grid))

    "Physical constants"
    @component constants::PhysicalConstants{NF} = PhysicalConstants(eltype(grid))

    "State variable initializer"
    @component initializer::Initializer = DefaultInitializer(eltype(grid))

    "Time stepper: a single `AbstractTimeStepper` (e.g. `ForwardEuler`, `Heun`) or an `IMEX` (default)"
    @component timestepper::Timestepper = default_timestepper(LandModel, eltype(grid))
end

"""
    $SIGNATURES

Construct a [`LandModel`](@ref) from the given `grid` with the model's multi-domain
[`LandGrid`](@ref) constructed via [`create_land_grid`](@ref).
"""
LandModel(grid::AbstractGrid; kwargs...) = LandModel(create_land_grid(grid); kwargs...)
LandModel(grid::AbstractLandGrid; kwargs...) = LandModel(; grid, kwargs...)

function StateVariables(
        model::LandModel{NF};
        clock = Clock(time = zero(NF)),
        fields = (;),
        boundary_conditions = (;),
        input_variables = ()
    ) where {NF}
    grid = get_grid(model)
    interface_vars = interface_variables(model)
    # Snow adds a blended `soil_heat_flux` coupling auxiliary to the state when present
    vars = Variables(variables(model)..., interface_vars..., input_variables...)
    # Initialize BC fields for coupling
    ground_heat_flux = initialize(vars.ground_heat_flux, grid, clock, fields, boundary_conditions)
    infiltration = initialize(vars.infiltration, grid, clock, fields, boundary_conditions)
    # Initialize soil heat flux
    soil_heat_flux = if isnothing(model.snow)
        ground_heat_flux
    else
        initialize(vars.soil_heat_flux, grid, clock, fields, boundary_conditions)
    end
    soil_heat_flux_bc = SoilHeatFlux(soil_heat_flux)
    # Note that saturation_water_ice is dimensionless (VWC/porosity), so the physical infiltration
    # flux (m/s of water depth) must be normalized by the top-layer porosity before it can be used
    # as a flux boundary condition on saturation_water_ice. This is a discrete-form boundary
    # condition (see `saturation_infiltration_bc`) evaluated fresh against the live state at every
    # step, rather than a value/operation captured now — the full state (including the per-horizon
    # field namespace `porosity_top` needs) does not exist yet at this point in construction.
    infiltration_bc = InfiltrationFlux(get_stratigraphy(model.soil), get_biogeochemistry(model.soil))
    bcs = merge_boundary_conditions(boundary_conditions, soil_heat_flux_bc, infiltration_bc)
    # With snow, the snowpack's boundary fluxes `snow_surface_heat_flux` (f·Q_top, from the snow-covered surface
    # tile) and `snow_basal_heat_flux` (f·Q_base) are grid-cell means distinct from both `ground_heat_flux` and the
    # blended `soil_heat_flux` (see `solve_surface_energy_balance!` and `compute_snow_interface_fluxes!`); they are
    # snow inputs, allocated automatically.
    # Merge user-defined fields with BC fields
    fields = merge((; ground_heat_flux, infiltration, soil_heat_flux), fields)
    return StateVariables(vars, grid; clock, timestepper = get_timestepper(model), model, boundary_conditions = bcs, fields)
end

"""
    $TYPEDSIGNATURES

Collect the variables of all processes of the [`LandModel`](@ref), followed by those of its initializer.
Unlike the default for `AbstractModel`s, the surface energy balance and the surface hydrology declare their
variables together with the snow component (see the two-argument [`variables`](@ref) of the
[`SurfaceEnergyBalance`](@ref)), which splits the surface into snow-free and snow-covered tiles when snow is
present.
"""
function variables(model::LandModel)
    # Same components and order as `processes(model)`; `variables(nothing)` is empty for absent components
    return tuplejoin(
        variables(model.vegetation),
        variables(model.soil),
        variables(model.snow),
        variables(model.surface_energy_balance, model.snow),
        variables(model.surface_hydrology, model.snow),
        variables(model.atmosphere),
        variables(get_initializer(model)),
    )
end

interface_variables(::LandModel) = (
    auxiliary(:soil_heat_flux, Ground(Top()); units = u"W/m^2", desc = "Blended heat flux (W/m^2 of grid cell) out of the soil top: snow-covered fraction times the snow-base flux plus bare fraction times the ground heat flux"),
)

function initialize!(state, model::LandModel)
    initialize!(state, model, model.initializer)
    grid = get_grid(model)
    initialize!(state, grid, model.surface_hydrology)
    # TODO: change when refactoring model/process types
    initialize!(state, grid, model.vegetation, model.constants, model.atmosphere)
    initialize!(state, grid, model.soil, model.constants)
    # Initialize the snow (invclosure: T, W -> E) after the soil; no-op without snow (`nothing`)
    initialize!(state, grid, model.snow, model.constants)
    # Initialize the SEB after the soil so that ground_temperature is available; with snow, this also
    # seeds the skin temperatures of the surface tiles
    initialize!(state, grid, model.surface_energy_balance, model.snow)
    return nothing
end

function compute_auxiliary!(state, model::LandModel)
    grid = get_grid(model)
    compute_auxiliary!(state, grid, model.atmosphere)
    compute_auxiliary!(state, grid, model.soil, model.constants)
    compute_auxiliary!(state, grid, model.snow, model.constants, timestepping(model.timestepper, state, model.snow))
    compute_auxiliary!(state, grid, model.vegetation, model.constants, model.atmosphere, model.soil)
    compute_auxiliary!(state, grid, model.surface_hydrology, model.constants, model.atmosphere, model.soil, model.vegetation, model.snow)
    compute_auxiliary!(state, grid, model.surface_energy_balance, model.soil, model.vegetation, model.snow)
    return nothing
end

function compute_boundary_conditions!(state, model::LandModel)
    grid = get_grid(model)
    # Compute surface energy fluxes by solving the SEB
    solve_surface_energy_balance!(state, grid, model.surface_energy_balance, model.constants, model.atmosphere, model.surface_hydrology, model.snow)
    # Diagnose the snow↔soil coupling fluxes (soil-top heat blend and snow-base flux) after the SEB, which stores
    # the snow-top flux and the sublimation; no-op without snow
    compute_snow_interface_fluxes!(state, grid, model.snow, model.surface_energy_balance, model.soil, model.constants)
    # Now that the soil/snow atmosphere and snow-ground fluxes are updated, we can compute the soil BCs
    compute_boundary_conditions!(state, grid, model.soil)
    return nothing
end

function compute_tendencies!(state, model::LandModel)
    grid = get_grid(model)
    compute_tendencies!(state, grid, model.surface_hydrology)
    # Pass the surface hydrology (evapotranspiration sink in the soil water tendency) and the timestepper
    # (resolves which soil variables are integrated implicitly)
    compute_tendencies!(state, grid, model.soil, model.constants, model.surface_hydrology, model.timestepper)
    # Snow tendencies after surface hydrology, with the common timestepping class of the snow variables;
    # no-op without snow (`nothing`)
    compute_tendencies!(state, grid, model.snow, model.constants, model.atmosphere, timestepping(model.timestepper, state, model.snow))
    compute_tendencies!(state, grid, model.vegetation, model.constants, model.atmosphere)
    return nothing
end

function closure!(state, model::LandModel)
    grid = get_grid(model)
    enforce_snow_constraints!(state, grid, model.snow)
    closure!(state, grid, model.soil, model.constants, model.surface_hydrology)
    closure!(state, grid, model.snow, model.constants)
    return nothing
end

function invclosure!(state, model::LandModel)
    grid = get_grid(model)
    invclosure!(state, grid, model.soil, model.constants, model.surface_hydrology)
    invclosure!(state, grid, model.snow, model.constants)
    return nothing
end

# Time stepping

# IMEX by default: implicit soil heat conduction, Richards flow, snow meltwater drainage, and snow heat conduction,
# explicit everything else, Δt = 15 min (to be revised by the ERA5-Land check of the implicit snow heat conduction).
default_timestepper(::Type{<:LandModel}, ::Type{NF}) where {NF} = IMEX(ForwardEuler(NF; Δt = 900), BackwardEuler(NF))

# Under an IMEX timestepper, soil heat conduction is implicit by default, and so is soil water flow if it
# follows the Richards equation (see `default_timestepping`).
timestepping(::AbstractVariable{:internal_energy}, ::LandModel, ::AbstractIMEX) = Implicit()
timestepping(::AbstractVariable{:saturation_water_ice}, model::LandModel, ::AbstractIMEX) = default_timestepping(get_hydrology(model.soil))
# The snow meltwater drainage and the snow heat conduction are implicit under an IMEX timestepper.
timestepping(::AbstractVariable{:snow_water_equivalent}, ::LandModel, ::AbstractIMEX) = Implicit()
timestepping(::AbstractVariable{:snow_energy}, ::LandModel, ::AbstractIMEX) = Implicit()

# Forward the implicit operator query and the solver hooks to the coupled soil, which maps each variable to
# the process that owns it, and to the snow for its variables.

function implicit_operator(model::LandModel, state, names::Tuple{Vararg{Symbol}})
    grid = get_grid(model)
    owned_by_snow = isnothing(model.snow) ? () : map(varname, prognostic_variables(variables(model.snow)))
    snow_names = filter(in(owned_by_snow), names)
    soil_names = filter(!in(owned_by_snow), names)
    soil_operators = implicit_operator(model.soil, state, grid, soil_names).operators
    # the snow variables form one `BlockOperator`, solved before the soil, which then receives the correction of
    # the snow basal flux in its explicit stage
    snow_operators = isempty(snow_names) ? (;) : (snow = implicit_operator(model.snow, state, grid, snow_names),)
    return SplitOperator(merge(snow_operators, soil_operators))
end

function linearize!(operator::AbstractLinearOperator, rhs, state, model::LandModel, explicit_stage, Δt, iteration::Iteration)
    linearize!(operator, rhs, state, get_grid(model), model.soil, model.constants, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_update!(state, model::LandModel, operator::AbstractLinearOperator, explicit_stage, Δt, iteration::Iteration)
    implicit_update!(state, get_grid(model), model.soil, operator, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_closure!(state, model::LandModel, iteration::Iteration)
    implicit_closure!(state, get_grid(model), model.soil, model.constants, model.surface_hydrology, iteration)
    return nothing
end

function linearize!(operator::AbstractLinearOperator, rhs, state, model::LandModel, explicit_stage, Δt, iteration::Iteration{:snow_water_equivalent})
    linearize!(operator, rhs, state, get_grid(model), model.snow, model.constants, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_update!(state, model::LandModel, operator::AbstractLinearOperator, explicit_stage, Δt, iteration::Iteration{:snow_water_equivalent})
    implicit_update!(state, get_grid(model), model.snow, model.constants, operator, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_closure!(state, model::LandModel, iteration::Iteration{:snow_water_equivalent})
    closure!(state, get_grid(model), model.snow, model.constants)
    return nothing
end

# The implicit snow heat conduction couples the snow to the soil; the snow-top flux of the surface energy
# balance is explicit.
function linearize!(operator::AbstractLinearOperator, rhs, state, model::LandModel, explicit_stage, Δt, iteration::Iteration{:snow_energy})
    linearize!(operator, rhs, state, get_grid(model), model.snow, model.soil, model.constants, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_update!(state, model::LandModel, operator::AbstractLinearOperator, explicit_stage, Δt, iteration::Iteration{:snow_energy})
    implicit_update!(state, get_grid(model), model.snow, model.soil, model.constants, operator, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_closure!(state, model::LandModel, iteration::Iteration{:snow_energy})
    closure!(state, get_grid(model), model.snow, model.constants)
    return nothing
end


# Default soil types
default_soil(grid::AbstractLandGrid, vegetation) = SoilEnergyWaterCarbon(eltype(grid))

# Default SEB
default_surface_energy_balance(grid::AbstractLandGrid, vegetation, soil) = SurfaceEnergyBalance(eltype(grid))

# Default surface hydrology
default_surface_hydrology(grid::AbstractLandGrid, ::AbstractVegetation, soil) = SurfaceHydrology(eltype(grid))
function default_surface_hydrology(grid::AbstractLandGrid, ::Nothing, soil)
    return SurfaceHydrology(
        eltype(grid),
        evapotranspiration = BareGroundEvaporation(eltype(grid)),
        canopy_interception = NoCanopyInterception(eltype(grid))
    )
end

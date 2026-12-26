"""
    $TYPEDEF

Minimal standalone model of a single-layer snowpack, intended for unit and differentiability testing.
Couples an [`AbstractSnow`](@ref) process with a prescribed atmosphere providing precipitation and air
temperature. The surface and basal heat fluxes (`snow_surface_heat_flux`, `snow_basal_heat_flux`) and the
`sublimation` rate are prescribed input fields; in a coupled land model these are supplied by the
surface energy balance and the snow→soil conduction. Like the snow state, these fluxes are grid-cell means,
i.e. already scaled by the snow cover fraction `f` (`f·Q_top` at the top and `f·Q_base` at the base in the coupled model).

Properties:
$(TYPEDFIELDS)
"""
@parameterized @kwdef mutable struct SnowModel{
        NF,
        GridType <: AbstractGrid,
        Snow <: AbstractSnow,
        Atmosphere <: AbstractAtmosphere,
        Initializer <: AbstractInitializer,
        Timestepper <: AbstractTimeStepper,
    } <: AbstractSnowModel{NF, GridType}
    "Spatial grid type"
    grid::GridType

    "Snow processes"
    @component snow::Snow = SingleLayerSnow(eltype(grid))

    "Near-surface atmospheric conditions"
    @component atmosphere::Atmosphere = PrescribedAtmosphere(eltype(grid))

    "Physical constants"
    @component constants::PhysicalConstants{NF} = PhysicalConstants(eltype(grid))

    "State variable initializer"
    @component initializer::Initializer = DefaultInitializer(eltype(grid))

    "Time stepper: a single `AbstractTimeStepper` (e.g. `ForwardEuler`, `Heun`) or an `IMEX`"
    @component timestepper::Timestepper = default_timestepper(eltype(grid))
end

# Model interface methods

function initialize!(state, model::SnowModel)
    # run model/field initializers, then the snow process initializer (invclosure: T, W -> E)
    initialize!(state, model, model.initializer)
    initialize!(state, model.grid, model.snow, model.constants)
    return nothing
end

function compute_auxiliary!(state, model::SnowModel)
    compute_auxiliary!(state, model.grid, model.snow, model.constants, timestepping(model.timestepper, state, model.snow))
    return nothing
end

function compute_tendencies!(state, model::SnowModel)
    compute_tendencies!(state, model.grid, model.snow, model.constants, model.atmosphere, timestepping(model.timestepper, state, model.snow))
    return nothing
end

# Closures

function closure!(state, model::SnowModel)
    enforce_snow_constraints!(state, model.grid, model.snow)
    closure!(state, model.grid, get_closure(model.snow), model.snow, model.constants)
    return nothing
end

function invclosure!(state, model::SnowModel)
    invclosure!(state, model.grid, get_closure(model.snow), model.snow, model.constants)
    return nothing
end

# Time stepping

# The snow meltwater drainage and heat conduction are implicit under an IMEX timestepper; the snow variables
# always share one class (see `timestepping(timestepper, state, snow)`).
timestepping(::AbstractVariable{:snow_water_equivalent}, ::SnowModel, ::AbstractIMEX) = Implicit()
timestepping(::AbstractVariable{:snow_energy}, ::SnowModel, ::AbstractIMEX) = Implicit()

# Forward the implicit operator query and the solver hooks to the snow.

# The snow variables form one `BlockOperator`.
function implicit_operator(model::SnowModel, state, names::Tuple{Vararg{Symbol}})
    return SplitOperator((snow = implicit_operator(model.snow, state, model.grid, names),))
end

function linearize!(operator::AbstractLinearOperator, rhs, state, model::SnowModel, explicit_stage, Δt, iteration::Iteration)
    linearize!(operator, rhs, state, model.grid, model.snow, model.constants, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_update!(state, model::SnowModel, operator::AbstractLinearOperator, explicit_stage, Δt, iteration::Iteration)
    implicit_update!(state, model.grid, model.snow, model.constants, operator, explicit_stage, Δt, iteration)
    return nothing
end

# Without a soil, the implicit snow heat conduction applies the prescribed basal heat flux.
function linearize!(operator::AbstractLinearOperator, rhs, state, model::SnowModel, explicit_stage, Δt, iteration::Iteration{:snow_energy})
    linearize!(operator, rhs, state, model.grid, model.snow, nothing, model.constants, explicit_stage, Δt, iteration)
    return nothing
end

function implicit_update!(state, model::SnowModel, operator::AbstractLinearOperator, explicit_stage, Δt, iteration::Iteration{:snow_energy})
    implicit_update!(state, model.grid, model.snow, nothing, model.constants, operator, explicit_stage, Δt, iteration)
    return nothing
end

# the snow closure has no once-per-step effects, so every iteration applies the regular closure
function implicit_closure!(state, model::SnowModel, iteration::Iteration)
    closure!(state, model.grid, model.snow, model.constants)
    return nothing
end

"""
    $TYPEDSIGNATURES

Enforce the constraints on the snow state that are not part of its tendencies: clip negative snow water
equivalent to zero and remove the energy of a pack without snow. Called by `closure!` of models with snow
before the snow closure, so that the closure sees an admissible state.

The clipping does not conserve mass; the water it adds to a pack that was overdrawn by an explicit step
is not taken from anywhere.
"""
function enforce_snow_constraints!(state, grid, snow::AbstractSnow)
    # TODO: Rewrite to ensure mass conservation
    (; snow_water_equivalent, snow_energy) = state
    out = (; snow_water_equivalent, snow_energy)
    launch!(grid, XY, enforce_snow_constraints_kernel!, out, snow)
    return nothing
end

# no constraints without snow
enforce_snow_constraints!(state, grid, ::Nothing) = nothing

@kernel inbounds = true function enforce_snow_constraints_kernel!(out, grid, snow::AbstractSnow{NF}) where {NF}
    i, j = @index(Global, NTuple)
    out.snow_water_equivalent[i, j, end] = max(out.snow_water_equivalent[i, j], zero(NF))
    out.snow_energy[i, j, end] = out.snow_energy[i, j] * (out.snow_water_equivalent[i, j] > zero(NF))
end

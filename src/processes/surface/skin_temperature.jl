# Prescribed skin temperature

"""
    $TYPEDEF

Simple scheme for prescribed skin temperatures from input variables.

Properties:
$FIELDS
"""
@parameterized @kwdef struct PrescribedSkinTemperature{NF} <: AbstractSkinTemperature{NF}
    "Assumed thermal conductivity at the surface"
    @param κₛ::NF = 1.0 (units = u"W/m/K", bounds = Positive)
end

PrescribedSkinTemperature(::Type{NF}; kwargs...) where {NF} = PrescribedSkinTemperature{NF}(; kwargs...)

## Top-level interface methods

variables(::PrescribedSkinTemperature) = (
    input(:skin_temperature, Surface(XY()), units = u"°C", desc = "Longwave emission temperature of the land surface in °C"),
)

@inline compute_auxiliary!(state, grid, ::PrescribedSkinTemperature, args...) = nothing

@inline compute_tendencies!(state, grid, ::PrescribedSkinTemperature, args...) = nothing

## Kernel functions

@propagate_inbounds compute_skin_temperature(i, j, grid, fields, skinT::PrescribedSkinTemperature) = fields.skin_temperature[i, j]

# The skin temperature is prescribed (an input field), so there is no implicit solve: the fused
# surface-energy-balance kernel just evaluates the fluxes from the prescribed skin temperature. With snow,
# both tiles share the prescribed (root) skin temperature, and the melting-point limit does not apply.
@propagate_inbounds solve_skin_temperature!(out, i, j, grid, fields, ::AbstractSurfaceTile, ::PrescribedSkinTemperature, args...) = nothing

# Implicit skin temperature

"""
    $TYPEDEF

Scheme for an implicit skin temperature `Tₛ` satisfying the surface energy balance

    R_net(Tₛ) + H(Tₛ) + LE(Tₛ) = G(Tₛ)

where `R_net` is the net radiation budget, `H` is the sensible heat flux, `LE` is the latent heat flux,
and `G` is the conductive heat flux from the skin into the medium below it (all positive upward). On the
snow-free surface (superscript `sf`), `G = Gˢᶠ = 2κₛ(T_g − Tₛ)/Δz_g` conducts into the uppermost ground
layer of temperature `T_g` and thickness `Δz_g`, and `LE` is the evaporation and transpiration latent flux.
On the snow-covered surface (superscript `sn`), `G = Gˢⁿ = 2κ_snow(T_snow − Tₛ)/d_snow` conducts through half
the bulk snow depth `d_snow` into the snowpack of temperature `T_snow`, and `LE` is the sublimation latent
flux (see the methods of [`thermal_interface`](@ref) for [`SnowFree`](@ref) and [`SnowCovered`](@ref)).

The skin temperature is found as the root of `Tₛ − Tₛ*(Tₛ)`, where `Tₛ*` inverts the (linear)
conduction relation for the demanded flux `G₀ = R_net + H + LE` (see [`compute_skin_temperature`](@ref)).

With a snow component, the snow-free and snow-covered tiles are solved separately, each for its own skin
temperature (see [`solve_skin_temperature!`](@ref)). The snow-covered skin temperature is limited to the
melting point, `Tₛˢⁿ = min(T̂ₛˢⁿ, 0 °C)`, where `T̂ₛˢⁿ` is the unconstrained root of its energy balance.

Automatic differentiation differentiates the executed solver iterations, not the implicit function of the root.
The derivatives therefore approach the implicit derivatives only when the solve iterates from a seed away from
the root; a solve seeded at its own root (e.g. a repeated solve under unchanged forcing) takes no iteration, and
its derivative is that at a fixed skin temperature. The melting-point limit has a kink at 0 °C, where the
one-sided derivative of the active branch is returned.

Properties:
$FIELDS
"""
@parameterized struct ImplicitSkinTemperature{NF, Solver} <: AbstractSkinTemperature{NF}
    "Assumed thermal conductivity at the surface"
    @param κₛ::NF (units = u"W/m/K", bounds = Positive)

    "Numerical solver for the implicit skin temperature"
    solver::Solver
end

ImplicitSkinTemperature(::Type{NF}; κₛ::NF = NF(1.0), solver = default_skin_temperature_solver(NF)) where {NF} = ImplicitSkinTemperature{NF, typeof(solver)}(κₛ, solver)

"""
    $TYPEDSIGNATURES

Construct the default solver for the implicit skin temperature: a Newton root-finder
([`RootSolver`](@ref) backed by RootSolvers.jl) with a small iteration budget.
"""
function default_skin_temperature_solver(::Type{NF}) where {NF}
    # Default to a Newton root-finder (via RootSolvers.jl) with a small iteration budget
    return RootSolver(NF; max_iterations = 10)
end

"""
    $TYPEDSIGNATURES

Return the conduction target `(T, κ, d)` below the skin of the snow-free `tile`, i.e. of the snow-free ground:
the `ground_temperature` `T_g` of the uppermost ground layer, the assumed surface conductivity `κₛ`, and the
thickness `Δz_g` of the uppermost ground layer, through whose upper half the skin conducts. This is the
conduction target of the grid cell without snow and of the snow-free tile with snow; the trailing arguments
(`constants` and `snow`) are not used.
"""
@propagate_inbounds function thermal_interface(i, j, grid, fields, ::SnowFree, skinT::ImplicitSkinTemperature, args...)
    ground_grid = ground_domain(grid)
    Δz_g = Δzᵃᵃᶜ(i, j, ground_grid.Nz, ground_grid)
    T_g = fields.ground_temperature[i, j]
    κ_g = skinT.κₛ
    return (T_g, κ_g, Δz_g)
end

"""
    $TYPEDSIGNATURES

Return the conduction target `(T, κ, d)` below the skin of the snow-covered `tile`, i.e. of the snowpack: the
(bulk) snow temperature `T_snow`, the snow thermal conductivity `κ_snow` recovered from the density scheme,
and the snow depth `d_snow` floored at [`min_snow_conduction_thickness`](@ref), half of which the skin conducts
through. It does not depend on the skin temperature scheme `skinT`.
"""
@propagate_inbounds function thermal_interface(
        i, j, grid, fields,
        ::SnowCovered,
        ::AbstractSkinTemperature,
        constants::PhysicalConstants,
        snow::AbstractSnow
    )
    ρ_snow = compute_snow_density(i, j, grid, fields, snow.density)
    κ_snow = compute_thermal_conductivity(snow, constants.material, ρ_snow)
    T_snow = snow_temperature(i, j, grid, fields, snow)
    d_min = min_snow_conduction_thickness(i, j, grid, fields, snow)
    d_snow = max(snow_depth(i, j, grid, fields, snow), d_min)
    return (T_snow, κ_snow, d_snow)
end

## Top-level interface methods

variables(::ImplicitSkinTemperature) = (
    auxiliary(:skin_temperature, Surface(XY()), units = u"°C", desc = "Longwave emission temperature of the land surface in °C"),
    input(:ground_temperature, Ground(Top(z = Center())), units = u"°C", desc = "Temperature of the uppermost ground or soil grid cell in °C"),
)

"""
    $TYPEDSIGNATURES

Seed the auxiliary `skin_temperature` with the current `ground_temperature` so the implicit
nonlinear solve starts from a physically sensible guess close to the root. The field persists
across time steps, so each subsequent solve starts from the previous solution.
"""
function initialize!(state, grid, ::ImplicitSkinTemperature, args...)
    set!(state.skin_temperature, state.ground_temperature)
    return nothing
end

"""
    $TYPEDSIGNATURES

With snow, seed the skin temperatures of the grid cell and of both surface tiles so that the first tile
solves start from a physically sensible guess: the grid-cell `skin_temperature` and that of the snow-free
tile (namespace `snow_free`) from the current `ground_temperature`, and that of the snow-covered tile
(namespace `snow`) from the snow temperature limited to the melting point, `min(T_snow, 0 °C)` (see
[`compute_initial_skin_temperature!`](@ref)). The snow component must be initialized first.
"""
function initialize!(state, grid, skinT::ImplicitSkinTemperature, snow::AbstractSnow)
    set!(state.skin_temperature, state.ground_temperature)
    set!(state.snow_free.skin_temperature, state.ground_temperature)
    out = auxiliary_fields(state, SnowCovered(), skinT)
    fields = get_fields(state, snow)
    launch!(grid, XY, initialize_skin_temperature_kernel!, out, fields, SnowCovered(), skinT, snow)
    return nothing
end

## Kernel functions

"""
    $TYPEDSIGNATURES

Store the initial guess of the skin temperature of the snow-covered `tile` in `out.skin_temperature`: the
snow temperature limited to the melting point, `Tₛˢⁿ = min(T_snow, 0 °C)`.
"""
@propagate_inbounds function compute_initial_skin_temperature!(
        out, i, j, grid, fields,
        ::SnowCovered,
        ::ImplicitSkinTemperature{NF},
        snow::AbstractSnow
    ) where {NF}
    # Melting point of the snow surface (°C)
    T_melt = zero(NF)
    T_snow = snow_temperature(i, j, grid, fields, snow)
    Ts = min(T_snow, T_melt)
    out.skin_temperature[i, j, end] = Ts
    return nothing
end

"""
    $TYPEDSIGNATURES

Invert the (linear) conduction relation of the surface `tile` for the implicit skin temperature `Tₛ` given
the atmosphere-side demanded flux `G₀` (see [`compute_ground_heat_flux_demand`](@ref)),

    Tₛ = T − G₀·d/(2κ)

where `T`, `κ`, and `d` are the conduction target of the tile (see [`thermal_interface`](@ref)): the
uppermost ground layer on the snow-free tile ([`SnowFree`](@ref)), which is also the whole grid cell in
configurations without snow, and the snowpack on the snow-covered tile ([`SnowCovered`](@ref)), which requires
a snow component (`snow`, following `constants` in `args`). The inverse does not depend on the snow-covered
area fraction.
"""
@propagate_inbounds function compute_skin_temperature(
        i, j, grid, fields,
        tile::AbstractSurfaceTile,
        skinT::ImplicitSkinTemperature,
        seb::AbstractSurfaceEnergyBalance,
        constants::PhysicalConstants,
        args...
    )
    ghf = get_ground_heat_flux(seb)
    G₀ = compute_ground_heat_flux_demand(i, j, grid, fields, ghf, seb)
    T, κ, d = thermal_interface(i, j, grid, fields, tile, skinT, constants, args...)
    Tₛ = T - G₀ * d / (2 * κ)
    return Tₛ
end

"""
    $TYPEDSIGNATURES

Grid-cell skin temperature without snow, i.e. the inverse of the snow-free tile ([`SnowFree`](@ref)).
"""
@propagate_inbounds compute_skin_temperature(
    i, j, grid, fields,
    skinT::ImplicitSkinTemperature,
    seb::AbstractSurfaceEnergyBalance,
    constants::PhysicalConstants,
    args...
) = compute_skin_temperature(i, j, grid, fields, SnowFree(), skinT, seb, constants, nothing)

"""
    $TYPEDSIGNATURES

Surface-energy-balance residual of the surface `tile` at grid cell `i, j`, in temperature space:
`Tₛ_prev − Tₛ_implicit`, where `Tₛ_prev` is the current skin temperature of the tile and `Tₛ_implicit` the
exact conduction-side inverse of the tile (see the methods of [`compute_skin_temperature`](@ref) for
[`SnowFree`](@ref) and [`SnowCovered`](@ref)) for the atmosphere-side demanded flux supplied by the ground
heat flux sub-process (see [`compute_ground_heat_flux_demand`](@ref)). For [`DiagnosedGroundHeatFlux`](@ref),
the demand is `G₀ = R_net(Tₛ_prev) + H(Tₛ_prev) + LE(Tₛ_prev)` with the radiative and turbulent fluxes of the
tile (see [`compute_surface_energy_fluxes!`](@ref)), so the residual vanishes where

    R_net(Tₛ) + H(Tₛ) + LE(Tₛ) = G(Tₛ)

with the ground conduction `Gˢᶠ` on the snow-free tile and the snow conduction `Gˢⁿ` on the snow-covered
tile. The fields `out` and `fields` must be those of the tile (see [`get_fields`](@ref) and
[`auxiliary_fields`](@ref) with a tile marker), or of the grid cell without snow.
"""
@propagate_inbounds function compute_skin_temperature_residual!(
        out, i, j, grid, fields,
        tile::AbstractSurfaceTile,
        skinT::ImplicitSkinTemperature,
        seb::AbstractSurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology} = nothing,
        snow::Optional{AbstractSnow} = nothing
    )
    # Compute the fluxes of the tile at the current Tₛ (with a diagnosed ground heat flux this includes the
    # explicit conductive flux of the tile, stored into its `ground_heat_flux`)
    compute_surface_energy_fluxes!(out, i, j, grid, fields, tile, seb, constants, atmos, hydrology, snow)
    # Invert the conduction relation of the tile for the demanded flux
    Ts_implicit = compute_skin_temperature(i, j, grid, fields, tile, skinT, seb, constants, snow)
    Ts_prev = out.skin_temperature[i, j, end]
    return Ts_prev - Ts_implicit
end

"""
    $TYPEDSIGNATURES

Surface-energy-balance residual of the surface `tile` at grid cell `i, j` from the stored state of the tile:
`Tₛ − Tₛ_implicit`, where `Tₛ` is the stored skin temperature of the tile and `Tₛ_implicit` the
conduction-side inverse (see [`compute_skin_temperature`](@ref)) for the demand formed from the stored
radiative and turbulent fluxes of the tile. Unlike [`compute_skin_temperature_residual!`](@ref), the fluxes are
not recomputed, so this is a diagnostic of a completed solve. On the snow-covered tile, where the solved root
is limited to the melting point, the residual equals `Q_melt·d_snow/(2κ_snow) ≤ 0` with the surface-melt
surplus `Q_melt = Q_top − Gˢⁿ` (see [`thermal_interface`](@ref) and [`compute_snow_melt_energy_flux!`](@ref)).
"""
@propagate_inbounds function compute_skin_temperature_residual(
        i, j, grid, fields,
        tile::AbstractSurfaceTile,
        skinT::ImplicitSkinTemperature,
        seb::AbstractSurfaceEnergyBalance,
        constants::PhysicalConstants,
        snow::Optional{AbstractSnow}
    )
    Ts_implicit = compute_skin_temperature(i, j, grid, fields, tile, skinT, seb, constants, snow)
    Ts = fields.skin_temperature[i, j, end]
    return Ts - Ts_implicit
end

"""
    $TYPEDSIGNATURES

Run a full nonlinear solve to determine the `skin_temperature` of the snow-free `tile` (or of the grid cell
without snow) at grid cell `i, j` that solves its surface energy balance (see
[`compute_skin_temperature_residual!`](@ref)). The solve starts from the current value of the
`skin_temperature` field, i.e. the solution of the previous time step, and iterates in Kelvin while the field
stays in °C.
"""
@propagate_inbounds function solve_skin_temperature!(
        out, i, j, grid, fields,
        tile::SnowFree,
        skinT::ImplicitSkinTemperature,
        seb::AbstractSurfaceEnergyBalance,
        constants::PhysicalConstants,
        args...
    )
    # Iterate in Kelvin (offset by the melting point of water) while the field stays in °C: step-bounded
    # solvers such as the default `RootSolver`, whose Newton steps are limited to 20·(|x| + √eps) about the
    # iterate x, could otherwise not move away from a skin temperature at exactly 0 °C, where a melting snow
    # surface sits; in Kelvin, the iterate is never near zero.
    T₀ = constants.thermodynamics.temperature_water_freeze
    objective = ObjectiveFunction(compute_skin_temperature_residual!, :skin_temperature; offset = T₀)
    solve!(out, (i, j), grid, fields, objective, skinT.solver, tile, skinT, seb, constants, args...)
    Ts = out.skin_temperature[i, j, end]
    return Ts
end

"""
    $TYPEDSIGNATURES

Solve the surface energy balance of the snow-covered `tile` at grid cell `i, j` and limit its skin
temperature to the melting point,

    Tₛˢⁿ = min(T̂ₛˢⁿ, 0 °C)

where `T̂ₛˢⁿ` is the unconstrained root of [`compute_skin_temperature_residual!`](@ref) with the snow
conduction relation. The limited temperature is stored in the `skin_temperature` of the tile.

The solve is seeded from the previous limited solution `Tₛˢⁿ_prev ≤ 0 °C`, which sits at exactly 0 °C
while the snow surface melts; the solve iterates in Kelvin (see the method for [`SnowFree`](@ref)), so
the solver can leave that seed. Note that the residual has a kink in its derivative near 0 °C, where the
saturation humidity switches between ice and liquid water; both branches agree in value.
"""
@propagate_inbounds function solve_skin_temperature!(
        out, i, j, grid, fields,
        tile::SnowCovered,
        skinT::ImplicitSkinTemperature{NF},
        seb::AbstractSurfaceEnergyBalance,
        constants::PhysicalConstants,
        args...
    ) where {NF}
    # Melting point of the snow surface (°C)
    T_melt = zero(NF)
    # Seed the solve from the previous limited skin temperature of the tile
    Ts_prev = out.skin_temperature[i, j, end]
    Ts_seed = min(Ts_prev, T_melt)
    out.skin_temperature[i, j, end] = Ts_seed
    # Iterate in Kelvin, as for the snow-free tile
    T₀ = constants.thermodynamics.temperature_water_freeze
    objective = ObjectiveFunction(compute_skin_temperature_residual!, :skin_temperature; offset = T₀)
    solve!(out, (i, j), grid, fields, objective, skinT.solver, tile, skinT, seb, constants, args...)
    # Limit the unconstrained root to the melting point
    Ts_unconstrained = out.skin_temperature[i, j, end]
    Ts = min(Ts_unconstrained, T_melt)
    out.skin_temperature[i, j, end] = Ts
    return Ts
end

# Kernels

@kernel inbounds = true function initialize_skin_temperature_kernel!(
        out, grid, fields,
        tile::SnowCovered,
        skinT::ImplicitSkinTemperature,
        snow::AbstractSnow
    )
    i, j = @index(Global, NTuple)
    compute_initial_skin_temperature!(out, i, j, grid, fields, tile, skinT, snow)
end

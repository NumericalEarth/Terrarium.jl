"""
    $TYPEDEF

Canopy evapotranspiration scheme from PALADYN ([willeitPALADYNV10Comprehensive2016; Eq. (5)](@cite)) 
that includes a canopy evaporation term based on the saturation fraction of canopy water defined by the
canopy hydrology scheme.

```math
E_{\\text{ground}} = \\beta \\frac{\\Delta q}{r_a + r_e}
```
```math
E_{\\text{can}} = f_{\\text{can}} \\frac{\\Delta q}{r_a}
```
```math
T_{\\text{can}} = \\frac{\\Delta q}{r_a + r_s}
```

Properties:
$FIELDS

# References
* [willeitPALADYNV10Comprehensive2016](@cite) Willeit and Ganopolski, Geoscientific Model Development (2016)
"""
@parameterized @kwdef struct PALADYNCanopyEvapotranspiration{NF, GR <: AbstractGroundEvaporationResistanceFactor} <: AbstractEvapotranspiration{NF}
    "Drag coefficient for the transfer of heat and water between the ground and canopy"
    @param C_can::NF (bounds = Positive,)

    "Parameterization for ground resistance to evaporation/sublimation"
    @component ground_resistance::GR
end

function PALADYNCanopyEvapotranspiration(
        ::Type{NF};
        C_can = NF(0.006),
        ground_resistance = SoilMoistureResistanceFactor(NF)
    ) where {NF}
    return PALADYNCanopyEvapotranspiration{NF, typeof(ground_resistance)}(C_can, ground_resistance)
end

"""
    $TYPEDSIGNATURES

Compute the ground evaporation conductance from the given resistance factor β and aerodynamic resistances.
"""
@inline function ground_evaporation_conductance(::PALADYNCanopyEvapotranspiration, β, rₐ, rₐ_can)
    g_gnd = β / (rₐ + rₐ_can)
    return g_gnd
end

"""
    $TYPEDSIGNATURES

Compute the transpiration vapor conductance [m/s] from aerodynamic resistance `rₐ` and stomatal
conductance `g_stm`. The transpiration flux is this conductance times the humidity gradient.
"""
@inline function transpiration_conductance(::PALADYNCanopyEvapotranspiration{NF}, rₐ, g_stm) where {NF}
    # From the general formula for conductances in series:
    # g_total = g_1 * g_2 / (g_1 + g_2)
    # substituting g_1 = 1 / r_1
    g_trp = g_stm / (1 + g_stm * rₐ)
    return g_trp
end

"""
    $TYPEDSIGNATURES

Compute the canopy evaporation vapor conductance [m/s] from the current canopy saturation fraction `f_can`
and aerodynamic resistance `rₐ`.
"""
@inline function canopy_evaporation_conductance(::PALADYNCanopyEvapotranspiration, f_can, rₐ)
    g_can = f_can / rₐ
    return g_can
end

# Top-level interface methods

variables(evapotranspiration::PALADYNCanopyEvapotranspiration{NF}) where {NF} = (
    # Ground evaporation resistance factor β, the only vapor conductance factor that depends on the soil; it does not differ between tiles
    auxiliary(:ground_evaporation_resistance_factor, Ground(XY()); desc = "Ground evaporation resistance factor"),
    # Grid-cell values of the fluxes of the snow-free tile
    variables(SnowFree(), evapotranspiration)...,
    input(:skin_temperature, Surface(XY()); units = u"°C", desc = "Skin temperature"),
    input(:ground_temperature, Ground(Top(z = Center())); default = NF(1), units = u"°C", desc = "Ground surface temperature"),
    # Factors of the vapor conductances, evaluated with the aerodynamic resistance at the skin temperature
    input(:canopy_water_conductance, Canopy(XY()); units = u"m/s", desc = "Canopy conductance for water vapor"),
    input(:leaf_area_index, Canopy(XY()); units = u"m^2/m^2", desc = "Leaf Area Index"),
    input(:stem_area_index, Canopy(XY()); units = u"m^2/m^2", desc = "Stem Area Index"),
)

"""
    $TYPEDSIGNATURES

Variables of the PALADYN canopy evapotranspiration on the snow-free surface `tile`: the partitioned humidity
fluxes per unit snow-free area. The ground evaporation resistance factor does not differ between tiles and
stays at the root.
"""
variables(::SnowFree, ::PALADYNCanopyEvapotranspiration) = (
    # Partitioned humidity fluxes (skin-driven terms refreshed from the converged skin temperature by the finalize pass)
    auxiliary(:evaporation_canopy, Canopy(XY()); desc = "Canopy evaporation flux in meters liquid water height", units = u"m/s"),
    auxiliary(:evaporation_ground, Ground(XY()), units = u"m/s", desc = "Ground evaporation flux in meters liquid water height"),
    auxiliary(:transpiration, Canopy(XY()), units = u"m/s", desc = "Transpiration evaporation flux in meters liquid water height"),
)

"""
    $TYPEDSIGNATURES

Total evapotranspiration flux (m/s liquid water) stored in `fields`: the sum of ground evaporation,
transpiration, and canopy evaporation.
"""
@propagate_inbounds function total_evapotranspiration_flux(i, j, grid, fields, ::PALADYNCanopyEvapotranspiration)
    E_gnd = fields.evaporation_ground[i, j, end]
    E_trp = fields.transpiration[i, j, end]
    E_can = fields.evaporation_canopy[i, j, end]
    # Total flux E = E_gnd + E_trp + E_can
    E = E_gnd + E_trp + E_can
    return E
end

@propagate_inbounds function ground_evapotranspiration_flux(i, j, grid, fields, ::PALADYNCanopyEvapotranspiration)
    E_gnd = fields.evaporation_ground[i, j]
    E_trp = fields.transpiration[i, j]
    ET = E_gnd + E_trp
    return ET
end

"""
    $TYPEDSIGNATURES

Compute the kinematic surface humidity flux [m/s] from the current skin temperature in `fields`, with the
vapor conductances evaluated at that skin temperature (see [`compute_evapotranspiration_conductances`](@ref)).
"""
@propagate_inbounds function compute_surface_humidity_flux(
        i, j, grid, fields,
        evtr::PALADYNCanopyEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    Qh_gnd, Qh_trp, Qh_can = compute_surface_humidity_fluxes(i, j, grid, fields, evtr, interception, constants, atmos)
    Qh = Qh_gnd + Qh_trp + Qh_can
    return Qh
end

""" $TYPEDSIGNATURES """
function compute_auxiliary!(
        state, grid,
        evapotranspiration::PALADYNCanopyEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::AbstractSoil,
        vegetation::AbstractVegetation,
        args...
    )
    out = auxiliary_fields(state, evapotranspiration)
    fields = get_fields(state, evapotranspiration, interception, atmos, soil, vegetation; except = out)
    launch!(grid, XY, compute_auxiliary_kernel!, out, fields, evapotranspiration, interception, constants, atmos, soil, vegetation)
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the canopy evapotranspiration on the snow-free surface `tile`: the ground evaporation resistance
factor is stored at the root and the fluxes in the namespace of the tile (see [`auxiliary_fields`](@ref)),
per unit snow-free area, and evaluated at the skin temperature of the tile (see [`get_fields`](@ref)). The snow-covered tile sublimates instead (see
[`compute_sublimation!`](@ref)).
"""
function compute_auxiliary!(
        state, grid,
        tile::SnowFree,
        evapotranspiration::PALADYNCanopyEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::AbstractSoil,
        vegetation::AbstractVegetation
    )
    out = auxiliary_fields(state, tile, evapotranspiration)
    fields = get_fields(state, tile, evapotranspiration, interception, atmos, soil, vegetation; except = out)
    launch!(grid, XY, compute_auxiliary_kernel!, out, fields, evapotranspiration, interception, constants, atmos, soil, vegetation)
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the sublimation of the snow-covered surface `tile` for the canopy evapotranspiration scheme: the
`sublimation` rate per unit snow-covered area is stored in the `snow` namespace (see
[`auxiliary_fields`](@ref) and [`compute_sublimation!`](@ref)), evaluated at the skin temperature of the tile
(see [`get_fields`](@ref)). Snow is assumed to bury the vegetation and the snow surface is saturated, so the
sublimation does not (yet) depend on the canopy, the `soil`, or the `vegetation`; the tiled surface energy
balance recomputes the rate at the solved skin temperature of the tile.
"""
function compute_auxiliary!(
        state, grid,
        tile::SnowCovered,
        evapotranspiration::PALADYNCanopyEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::AbstractSoil,
        vegetation::AbstractVegetation
    )
    out = auxiliary_fields(state, tile, evapotranspiration)
    fields = get_fields(state, tile, evapotranspiration, atmos; except = out)
    launch!(grid, XY, compute_sublimation_kernel!, out, fields, constants, atmos)
    return nothing
end

# Kernel functions

"""
    $TYPEDSIGNATURES

Compute the vapor conductances `g_gnd`, `g_trp`, and `g_can` (ground evaporation, transpiration, and canopy
evaporation) at grid cell `i, j` for the given scheme `evapotranspiration`, from the factors in `fields` and
the aerodynamic resistances at the skin temperature in `fields`. The conductances are not stored: they depend
on the skin temperature through the aerodynamic resistance `rₐ` and are therefore evaluated wherever they are
used, so that the humidity fluxes see the same `rₐ` as the sensible heat flux within the skin temperature
solve. The factors are the ground evaporation resistance factor `β` (stored, since it depends on the soil), the
canopy saturation fraction `f_can` (see [`saturation_canopy_water`](@ref)), the canopy conductance
`g_stm` for water vapor, and the aerodynamic resistance `rₐ_can` between the ground and canopy.
"""
@propagate_inbounds function compute_evapotranspiration_conductances(
        i, j, grid, fields,
        evapotranspiration::PALADYNCanopyEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    # Factors that do not depend on the aerodynamic resistance at the skin temperature
    β = fields.ground_evaporation_resistance_factor[i, j, 1]
    g_stm = fields.canopy_water_conductance[i, j, 1] # stomatal conductance (assumed to be defined by vegetation)
    f_can = saturation_canopy_water(i, j, grid, fields, interception)
    rₐ_can = aerodynamic_resistance(i, j, grid, fields, atmos, evapotranspiration) # aerodynamic resistance between ground and canopy

    # Aerodynamic resistance at the skin temperature in `fields`
    rₐ = aerodynamic_resistance(i, j, grid, fields, constants, atmos)

    # Vapor conductances at the skin temperature in `fields`
    g_gnd = ground_evaporation_conductance(evapotranspiration, β, rₐ, rₐ_can)
    g_can = canopy_evaporation_conductance(evapotranspiration, f_can, rₐ)
    g_trp = transpiration_conductance(evapotranspiration, rₐ, g_stm)
    return g_gnd, g_trp, g_can
end

"""
    $TYPEDSIGNATURES

Compute and store the ground evaporation resistance factor `β` at grid cell `i, j` in
`out.ground_evaporation_resistance_factor`. It is the only quantity of the vapor conductances that needs
the `soil` and is therefore not available in the skin temperature solve.
"""
@propagate_inbounds function compute_ground_evaporation_resistance_factor!(
        out, i, j, grid, fields,
        evapotranspiration::PALADYNCanopyEvapotranspiration,
        soil::AbstractSoil
    )
    β = ground_evaporation_resistance_factor(i, j, grid, fields, evapotranspiration.ground_resistance, soil)
    out.ground_evaporation_resistance_factor[i, j, end] = β
    return out
end

"""
    $TYPEDEF

Compute unscaled `transpiration`, `evaporation_ground`, and `evaporation_canopy` fluxes on `grid` at the
skin temperature in `fields`, with conductances evaluated at that skin temperature (see
[`compute_evapotranspiration_conductances`](@ref)). Following the implementation of PALADYN, `Qh_can` is clamped to be strictly positive (no canopy dew formation).

The humidity difference of the ground evaporation is blended with the canopy cover fraction `f_v` (see
[`canopy_cover_fraction`](@ref)),

    Δq_g = f_v Δq(T_g) + (1 − f_v) Δq(Tₛ),

with the ground temperature `T_g` under the canopy and the skin temperature `Tₛ` where there is none, so that without
canopy (`f_v = 0`) the ground evaporation is that of [`BareGroundEvaporation`](@ref). PALADYN uses `Δq(T_g)` throughout;
with `Δq(T_g)` fixed during the skin temperature solve, the ground evaporation without canopy grows with the conductance
at the skin temperature and has no counterpart that limits it.
"""
@propagate_inbounds function compute_surface_humidity_fluxes(
        i, j, grid, fields,
        evapotranspiration::PALADYNCanopyEvapotranspiration{NF},
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    ) where {NF}
    # Get inputs
    Ts = fields.skin_temperature[i, j] # skin temperature (top of canopy)
    Tg = fields.ground_temperature[i, j] # ground temperature (top snow/soil layer)

    # Vapor conductances at the skin temperature
    g_gnd, g_trp, g_can = compute_evapotranspiration_conductances(i, j, grid, fields, evapotranspiration, interception, constants, atmos)

    # Compute specific humidity differences
    Δqs = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Ts) # humidity difference between canopy and atmosphere
    Δqg_can = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Tg) # humidity difference between ground and canopy
    # Blend the ground humidity difference with the canopy cover: at the ground temperature under the canopy and at the
    # skin temperature, as for bare ground, where there is none
    f_v = canopy_cover_fraction(i, j, grid, fields, evapotranspiration)
    Δqg = f_v * Δqg_can + (1 - f_v) * Δqs

    # Compute the kinematic surface humidity fluxes for each component; negative values of Δq result in deposition
    Qh_gnd = humidity_flux(evapotranspiration, Δqg, g_gnd)
    Qh_can = humidity_flux(evapotranspiration, Δqs, g_can)
    # We clamp transpiration to be nonnegative since presently foliar/stomatal uptake is not represented
    Qh_trp = max(humidity_flux(evapotranspiration, Δqs, g_trp), zero(NF))
    return Qh_gnd, Qh_trp, Qh_can
end

"""
    $TYPEDSIGNATURES

Compute `transpiration`, `evaporation_ground`, and `evaporation_canopy` fluxes on `grid`
for the given scheme `evapotranspiration` and process dependencies, at the skin temperature in `fields`. The fluxes are per unit area of the
surface they are evaluated on (the grid cell without snow, or the snow-free tile with snow); with snow,
the grid-cell means `(1 − f_snow)·E` are formed by the surface tile aggregation (see
[`compute_grid_evapotranspiration!`](@ref)).
"""
@propagate_inbounds function compute_evapotranspiration_fluxes!(
        out, i, j, grid, fields,
        evapotranspiration::PALADYNCanopyEvapotranspiration{NF},
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    ) where {NF}
    # Compute humidity fluxes
    Qh_gnd, Qh_trp, Qh_can = compute_surface_humidity_fluxes(i, j, grid, fields, evapotranspiration, interception, constants, atmos)

    # Get air/water densities
    ρ_a = air_density(i, j, grid, fields, atmos, constants)
    ρ_w = constants.material.density_water
    r = ρ_a / ρ_w # ratio of air to water density [-]

    # Convert to liquid water fluxes
    out.evaporation_ground[i, j, end] = Qh_gnd * r
    out.transpiration[i, j, end] = Qh_trp * r
    out.evaporation_canopy[i, j, end] = Qh_can * r
    return out
end

"""
    $TYPEDSIGNATURES

Compute the aerodynamic resistance between the ground and canopy as a function of LAI and SAI. The leaf and
stem area index are inputs of `evapotranspiration` (see [`variables`](@ref)), so this resistance does not need
the vegetation process.
"""
@propagate_inbounds function aerodynamic_resistance(
        i, j, grid, fields,
        atmos::AbstractAtmosphere,
        evapotranspiration::PALADYNCanopyEvapotranspiration{NF}
    ) where {NF}
    @inbounds let
        Vₐ = windspeed(i, j, grid, fields, atmos)
        C = evapotranspiration.C_can  # drag coefficient for the canopy
        f_v = canopy_cover_fraction(i, j, grid, fields, evapotranspiration)
        rₐ_can = f_v / (C * Vₐ)
        return rₐ_can
    end
end

"""
    $TYPEDSIGNATURES

Canopy cover fraction `f_v = 1 − exp(−LAI − SAI)` at grid cell `i, j`, from the leaf and stem area index in `fields`
(negative values are treated as zero). It weights the ground-to-canopy aerodynamic resistance (see
[`aerodynamic_resistance`](@ref)) and the humidity difference of the ground evaporation (see
[`compute_surface_humidity_fluxes`](@ref)).
"""
@propagate_inbounds function canopy_cover_fraction(
        i, j, grid, fields,
        ::PALADYNCanopyEvapotranspiration{NF}
    ) where {NF}
    LAI = max(fields.leaf_area_index[i, j], zero(NF))
    SAI = max(fields.stem_area_index[i, j], zero(NF))
    f_v = 1 - exp(-LAI - SAI)
    return f_v
end

"""
    $TYPEDSIGNATURES

Store the grid-cell means `(1 − f)·Eˢᶠ` of the evapotranspiration fluxes of the snow-free tile
(`fields.snow_free`) in the root fields `out`, for the snow-covered area fraction `f` of `snow` (see the
generic method of this function).
"""
@propagate_inbounds function compute_grid_evapotranspiration!(out, i, j, grid, fields, ::PALADYNCanopyEvapotranspiration, snow::AbstractSnow)
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # Per-area fluxes of the snow-free tile
    E_gnd = fields.snow_free.evaporation_ground[i, j, end]
    E_trp = fields.snow_free.transpiration[i, j, end]
    E_can = fields.snow_free.evaporation_canopy[i, j, end]
    # Grid-cell means (1 − f)·Eˢᶠ
    out.evaporation_ground[i, j, end] = (1 - f) * E_gnd
    out.transpiration[i, j, end] = (1 - f) * E_trp
    out.evaporation_canopy[i, j, end] = (1 - f) * E_can
    return nothing
end

# Kernels

@kernel inbounds = true function compute_auxiliary_kernel!(
        out, grid, fields,
        evapotranspiration::PALADYNCanopyEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::AbstractSoil,
        vegetation::AbstractVegetation,
        args...
    )
    i, j = @index(Global, NTuple)
    # First compute the ground evaporation resistance factor, which needs the soil
    compute_ground_evaporation_resistance_factor!(out, i, j, grid, fields, evapotranspiration, soil)
    # TODO: Annoyingly, we need to explicitly add this to `fields`; need a better solution to this problem
    fields = merge(fields, (; ground_evaporation_resistance_factor = out.ground_evaporation_resistance_factor))
    # Compute ET fluxes with the conductances evaluated at the skin temperature
    compute_evapotranspiration_fluxes!(out, i, j, grid, fields, evapotranspiration, interception, constants, atmos)
end

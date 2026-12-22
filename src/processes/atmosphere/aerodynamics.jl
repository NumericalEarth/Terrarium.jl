"""
    $TYPEDEF

Dummy implementation of aerodynamics that simply returns constant values for all drag coefficients.
"""
@parameterized @kwdef struct ConstantAerodynamics{NF} <: AbstractAerodynamics{NF}
    "Drag coefficient for heat transfer"
    @param Cₕ::NF = 1.2e-3 (bounds = Positive,)
end

ConstantAerodynamics(::Type{NF}; kwargs...) where {NF} = ConstantAerodynamics{NF}(; kwargs...)

"""
    drag_coefficient(i, j, grid, fields, aero::AbstractAerodynamics, constants::PhysicalConstants, atmos::AbstractAtmosphere)

Compute the bulk drag coefficient for heat and moisture transfer at grid cell `i, j`.
"""
@inline drag_coefficient(i, j, grid, fields, aero::ConstantAerodynamics, constants::PhysicalConstants, atmos::AbstractAtmosphere) = aero.Cₕ

"""
    $TYPEDSIGNATURES

Compute the aerodynamic resistance `rₐ = 1 / (Cₕ Vₐ)` (s/m) at grid cell `i, j` from the drag coefficient `Cₕ`
of the aerodynamics scheme `aero` (see [`drag_coefficient`](@ref)) and the wind speed `Vₐ`. Aerodynamics
schemes that provide the resistance directly override this method.
"""
@propagate_inbounds function compute_aerodynamic_resistance(
        i, j, grid, fields,
        aero::AbstractAerodynamics,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
    )
    Cₕ = drag_coefficient(i, j, grid, fields, aero, constants, atmos)
    Vₐ = windspeed(i, j, grid, fields, atmos)
    rₐ = 1 / (Cₕ * Vₐ)
    return rₐ
end

"""
    $TYPEDEF

Aerodynamics scheme in which the aerodynamic resistance `rₐ` (s/m) is an input field, e.g. set by a coupler
from the surface-layer scheme of an atmosphere model, or read from data. The resistance is the same for all
surface tiles and independent of the skin temperature. There is no lower bound on the input: a zero resistance
gives infinite fluxes, so every land point must be filled.

The input `aerodynamic_resistance` defaults to the resistance of [`ConstantAerodynamics`](@ref) with its
default drag coefficient at the default `windspeed` input of 0.1 m/s, so that both schemes give the same
fluxes with default inputs. This is a consistency choice and not a physically motivated value.
"""
struct PrescribedAerodynamicResistance{NF} <: AbstractAerodynamics{NF} end

PrescribedAerodynamicResistance(::Type{NF}) where {NF} = PrescribedAerodynamicResistance{NF}()

"""
    $TYPEDSIGNATURES

Input variables of `PrescribedAerodynamicResistance`: the aerodynamic resistance to heat and vapor transfer.
"""
variables(::PrescribedAerodynamicResistance{NF}) where {NF} = (
    input(:aerodynamic_resistance, Atmosphere(XY()), default = NF(1 / (1.2e-3 * 0.1)), units = u"s/m", desc = "Aerodynamic resistance to heat and vapor transfer"),
)

"""
    $TYPEDSIGNATURES

Return the prescribed aerodynamic resistance `rₐ` (s/m) at grid cell `i, j`.
"""
@propagate_inbounds compute_aerodynamic_resistance(
    i, j, grid, fields,
    aero::PrescribedAerodynamicResistance,
    constants::PhysicalConstants,
    atmos::AbstractAtmosphere
) = fields.aerodynamic_resistance[i, j, 1]

"""
    $TYPEDSIGNATURES

Return the drag coefficient `Cₕ = 1 / (rₐ Vₐ)` implied by the prescribed aerodynamic resistance `rₐ` and the
wind speed `Vₐ` at grid cell `i, j`.
"""
@propagate_inbounds function drag_coefficient(
        i, j, grid, fields,
        aero::PrescribedAerodynamicResistance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
    )
    rₐ = fields.aerodynamic_resistance[i, j, 1]
    Vₐ = windspeed(i, j, grid, fields, atmos)
    Cₕ = 1 / (rₐ * Vₐ)
    return Cₕ
end

"""
    $TYPEDEF

Aerodynamics scheme that computes the heat exchange coefficient from a log-law neutral exchange coefficient
`Cₕₙ` and a stability correction based on the bulk Richardson number `Ri` between the reference height and the
skin of the surface,

```math
Ri = \\frac{g z_m (\\theta_{va} - \\theta_{vs})}{\\theta_{va} V_a^2}, \\qquad
C_h = \\max(C_{h,\\min}, C_{hn} F(Ri)), \\qquad
r_a = \\frac{1}{C_h V_a}
```

with the gravitational acceleration `g`, the effective height `zₘ` above the displacement height (see
[`compute_roughness_lengths`](@ref)), the virtual potential temperatures of the air and the skin `θ_va` and `θ_vs`
(see [`compute_bulk_richardson_number`](@ref)), and the wind speed `Vₐ`. The
neutral coefficient comes from the `surface_roughness` (see [`compute_neutral_exchange_coefficient`](@ref)) and
the stability factor `F` from the `stability_function` (see [`PiecewiseStabilityFunction`](@ref)). With the defaults,
the scheme follows PALADYN ([willeitPALADYNV10Comprehensive2016](@cite)) and CLIMBER-X ([willeitEarthSystemModel2022](@cite)):
the unstable function is Eq. (28) of PALADYN and there is no stable correction. The reference height is that of the atmosphere
in both `Ri` and `Cₕₙ` (note that CLIMBER-X uses 100 m in `Ri` and 50 m in `Cₕₙ`), less the displacement height of
the `surface_roughness`; PALADYN and CLIMBER-X use dry temperatures in `Ri`. The exchange coefficient is
bounded below by the `minimum_exchange_coefficient` `Cₕ,min` (default `1e-5`, the `drag_min` of SpeedyWeather.jl's
`BulkRichardsonDrag`), which keeps the aerodynamic resistance finite when the stability factor vanishes, e.g. with
[`QuadraticCutoffStableFunction`](@ref) beyond its critical Richardson number.

Properties:
$FIELDS

# References
* [willeitPALADYNV10Comprehensive2016](@cite) Willeit and Ganopolski, Geoscientific Model Development (2016)
* [willeitEarthSystemModel2022](@cite) Willeit et al., Geoscientific Model Development (2022)
"""
@parameterized @kwdef struct BulkRichardsonAerodynamics{
        NF,
        SR <: AbstractSurfaceRoughness{NF},
        SF <: AbstractStabilityFunction{NF},
    } <: AbstractAerodynamics{NF}
    "Surface roughness providing the roughness lengths for the neutral exchange coefficient"
    @component surface_roughness::SR

    "Stability function providing the stability factor of the exchange coefficient"
    @component stability_function::SF

    "Minimum of the heat exchange coefficient (dimensionless)"
    @param minimum_exchange_coefficient::NF = 1.0e-5 (bounds = Nonnegative,)
end

function BulkRichardsonAerodynamics(
        ::Type{NF};
        surface_roughness::AbstractSurfaceRoughness = ConstantSurfaceRoughness(NF),
        stability_function::AbstractStabilityFunction = PiecewiseStabilityFunction(NF),
        minimum_exchange_coefficient = 1.0e-5,
    ) where {NF}
    return BulkRichardsonAerodynamics{NF, typeof(surface_roughness), typeof(stability_function)}(
        surface_roughness, stability_function, NF(minimum_exchange_coefficient),
    )
end

variables(aero::BulkRichardsonAerodynamics) = variables(aero.surface_roughness)

"""
    $TYPEDSIGNATURES

Compute the bulk Richardson number at grid cell `i, j`,

    Ri = g zₘ (θ_va − θ_vs) / (θ_va Vₐ²),

with the effective height `zₘ` above the displacement height (see [`compute_roughness_lengths`](@ref)), the wind speed
`Vₐ`, and the virtual potential temperatures of the air and the skin,

    θ_va = Tₐᴷ (1 + ε qₐ),    θ_vs = Tₛᴷ (1 + ε q_sat(Tₛ)),

computed with `Thermodynamics.virtual_temperature`, where `ε = R_v/R_d − 1`, `qₐ` is the specific humidity of the
air, and `q_sat(Tₛ)` the saturation specific humidity at the skin temperature. The air temperature input is taken as
a potential temperature referenced to the surface, and the skin is at the surface, so these are virtual potential
temperatures referenced to the surface. `Ri` is positive for a stable stratification. The surface is assumed to be
saturated, which overestimates the buoyancy over dry surfaces; at equal skin and air temperatures, `Ri < 0` under
unsaturated air.
"""
@propagate_inbounds function compute_bulk_richardson_number(
        i, j, grid, fields,
        aero::BulkRichardsonAerodynamics,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
    )
    c = constants.thermodynamics
    g = constants.universal.gravitational_acceleration
    z_ref = reference_height(atmos)
    (; zₘ) = compute_roughness_lengths(i, j, grid, fields, aero.surface_roughness, z_ref)
    Tₐ = air_temperature(i, j, grid, fields, atmos)
    Tₛ = fields.skin_temperature[i, j, 1]
    Tₐᴷ = celsius_to_kelvin(c, Tₐ)
    Tₛᴷ = celsius_to_kelvin(c, Tₛ)
    qₐ = specific_humidity(i, j, grid, fields, atmos)
    Δqₛ = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Tₛ)
    qₛ = qₐ + Δqₛ
    θ_va = Thermodynamics.virtual_temperature(c, Tₐᴷ, qₐ)
    θ_vs = Thermodynamics.virtual_temperature(c, Tₛᴷ, qₛ)
    Vₐ = windspeed(i, j, grid, fields, atmos)
    Ri = g * zₘ * (θ_va - θ_vs) / (θ_va * Vₐ^2)
    return Ri
end

"""
    $TYPEDSIGNATURES

Compute the heat exchange coefficient `Cₕ = max(Cₕ_min, Cₕₙ F)` of [`BulkRichardsonAerodynamics`](@ref) at grid
cell `i, j` from the neutral exchange coefficient `Cₕₙ`, the stability factor `F` of the `stability_function` for
the bulk Richardson number at the skin temperature of `fields`, and the `minimum_exchange_coefficient` `Cₕ_min`.
"""
@propagate_inbounds function drag_coefficient(
        i, j, grid, fields,
        aero::BulkRichardsonAerodynamics,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
    )
    z_ref = reference_height(atmos)
    κ = constants.universal.von_karman_constant
    (; z₀ₘ, zₘ) = compute_roughness_lengths(i, j, grid, fields, aero.surface_roughness, z_ref)
    Cₕ_min = aero.minimum_exchange_coefficient
    Cₕₙ = compute_neutral_exchange_coefficient(i, j, grid, fields, aero.surface_roughness, constants, z_ref)
    Ri = compute_bulk_richardson_number(i, j, grid, fields, aero, constants, atmos)
    F = stability_factor(aero.stability_function, Ri, Cₕₙ, zₘ, z₀ₘ, κ)
    Cₕ = max(Cₕ_min, Cₕₙ * F)
    return Cₕ
end

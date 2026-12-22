"""
    $TYPEDEF

Surface roughness with constant aerodynamic roughness lengths for momentum and heat. The defaults are
the values that CLIMBER-X ([willeitEarthSystemModel2022](@cite)) uses for bare soil: a momentum roughness
length of 0.01 m (`z0m_bare`) and a heat roughness length that is `exp(-2)` times the momentum roughness
length, which CLIMBER-X applies to non-vegetated surfaces (`climber-x` commit `8914c70`, `nml/lnd_par.nml`
and `src/lnd/surface_par_lnd.f90`; not checked against the publication). The `displacement_height` `d`
(default 0) is subtracted from the reference height of the atmosphere (see
[`compute_roughness_lengths`](@ref)); it is a plain field rather than a calibration parameter.

Properties:
$FIELDS

# References
* [willeitEarthSystemModel2022](@cite) Willeit et al., Geoscientific Model Development (2022)
"""
@parameterized @kwdef struct ConstantSurfaceRoughness{NF} <: AbstractSurfaceRoughness{NF}
    "Aerodynamic roughness length for momentum (m)"
    @param momentum_roughness_length::NF = 0.01 (bounds = Positive,)

    "Aerodynamic roughness length for heat (m)"
    @param heat_roughness_length::NF = 0.01 * exp(-2) (bounds = Positive,)

    "Displacement height (m) subtracted from the reference height of the atmosphere"
    displacement_height::NF = 0
end

ConstantSurfaceRoughness(::Type{NF}; kwargs...) where {NF} = ConstantSurfaceRoughness{NF}(; kwargs...)

variables(::ConstantSurfaceRoughness) = ()

"""
    $TYPEDSIGNATURES

Return the aerodynamic roughness length for momentum (m) at grid cell `i, j`.
"""
@inline momentum_roughness_length(i, j, grid, fields, roughness::ConstantSurfaceRoughness) = roughness.momentum_roughness_length

"""
    $TYPEDSIGNATURES

Return the aerodynamic roughness length for heat (m) at grid cell `i, j`.
"""
@inline heat_roughness_length(i, j, grid, fields, roughness::ConstantSurfaceRoughness) = roughness.heat_roughness_length

"""
    $TYPEDSIGNATURES

Return the displacement height (m) at grid cell `i, j`.
"""
@inline displacement_height(i, j, grid, fields, roughness::ConstantSurfaceRoughness) = roughness.displacement_height

"""
    $TYPEDEF

Surface roughness with the aerodynamic roughness lengths for momentum and heat given as input fields,
e.g. from a roughness map or from the land roughness of an atmosphere model. The defaults of the inputs are
those of [`ConstantSurfaceRoughness`](@ref). Input values that are not positive (e.g. zeros in masked cells) are
replaced by `minimum_roughness_length`, since a zero roughness length gives an infinite logarithm in the neutral
exchange coefficient and NaN adjoints. The `displacement_height` (default 0) is a constant plain field, as for
[`ConstantSurfaceRoughness`](@ref), rather than an input or a calibration parameter.

Properties:
$FIELDS
"""
@parameterized @kwdef struct PrescribedSurfaceRoughness{NF} <: AbstractSurfaceRoughness{NF}
    "Roughness length (m) used in place of input roughness lengths that are not positive"
    @param minimum_roughness_length::NF = 1.0e-5 (bounds = Positive,)

    "Displacement height (m) subtracted from the reference height of the atmosphere"
    displacement_height::NF = 0
end

PrescribedSurfaceRoughness(::Type{NF}; kwargs...) where {NF} = PrescribedSurfaceRoughness{NF}(; kwargs...)

"""
    $TYPEDSIGNATURES

Input variables of the `PrescribedSurfaceRoughness`: the roughness lengths for momentum and heat.
"""
variables(::PrescribedSurfaceRoughness{NF}) where {NF} = (
    input(:momentum_roughness_length, Surface(XY()), default = NF(0.01), units = u"m", desc = "Aerodynamic roughness length for momentum"),
    input(:heat_roughness_length, Surface(XY()), default = NF(0.01 * exp(-2)), units = u"m", desc = "Aerodynamic roughness length for heat"),
)

@propagate_inbounds function momentum_roughness_length(i, j, grid, fields, roughness::PrescribedSurfaceRoughness)
    z₀ₘ = fields.momentum_roughness_length[i, j, 1]
    return ifelse(z₀ₘ > zero(z₀ₘ), z₀ₘ, roughness.minimum_roughness_length)
end

@propagate_inbounds function heat_roughness_length(i, j, grid, fields, roughness::PrescribedSurfaceRoughness)
    z₀ₕ = fields.heat_roughness_length[i, j, 1]
    return ifelse(z₀ₕ > zero(z₀ₕ), z₀ₕ, roughness.minimum_roughness_length)
end

@inline displacement_height(i, j, grid, fields, roughness::PrescribedSurfaceRoughness) = roughness.displacement_height

"""
    $TYPEDSIGNATURES

Compute the roughness lengths and heights at grid cell `i, j` for the reference height `z_ref` (m) and return them as a
named tuple `(; z₀ₘ, z₀ₕ, d, zₘ, zₕ)`: the roughness lengths for momentum `z₀ₘ` and heat `z₀ₕ` (m), the displacement
height `d` (m), and the effective heights above the displacement height

    zₓ = max(z_ref − d, 10 z₀ₓ)

(m). The cap at ten roughness lengths, used by the neutral transfer coefficient of SpeedyWeather's `BulkRichardsonDrag`,
keeps the logarithms of the neutral exchange coefficient positive for any roughness and displacement height. The
displacement height is meant for forcing given at a height above the ground, e.g. at a flux tower over a canopy; where
the reference height is already measured above `z₀ + d`, as for the lowest level of an atmosphere model, `d` should be 0.
"""
@propagate_inbounds function compute_roughness_lengths(
        i, j, grid, fields,
        roughness::AbstractSurfaceRoughness,
        z_ref,
    )
    z₀ₘ = momentum_roughness_length(i, j, grid, fields, roughness)
    z₀ₕ = heat_roughness_length(i, j, grid, fields, roughness)
    d = displacement_height(i, j, grid, fields, roughness)
    z = z_ref - d
    zₘ = max(z, 10 * z₀ₘ)
    zₕ = max(z, 10 * z₀ₕ)
    return (; z₀ₘ, z₀ₕ, d, zₘ, zₕ)
end

"""
    $TYPEDSIGNATURES

Compute the neutral exchange coefficient for heat at grid cell `i, j` for the reference height `z_ref` (m),

```math
C_{hn} = \\frac{\\kappa^2}{\\ln(z_m / z_{0m}) \\ln(z_h / z_{0h})}
```

with the von Kármán constant `κ`, the roughness lengths for momentum `z₀ₘ` and heat `z₀ₕ`, and the effective heights
`zₘ` and `zₕ` above the displacement height (see [`compute_roughness_lengths`](@ref)).
"""
@propagate_inbounds function compute_neutral_exchange_coefficient(
        i, j, grid, fields,
        roughness::AbstractSurfaceRoughness,
        constants::PhysicalConstants,
        z_ref,
    )
    κ = constants.universal.von_karman_constant
    (; z₀ₘ, z₀ₕ, zₘ, zₕ) = compute_roughness_lengths(i, j, grid, fields, roughness, z_ref)
    Lₘ = log(zₘ / z₀ₘ)
    Lₕ = log(zₕ / z₀ₕ)
    Cₕₙ = κ^2 / (Lₘ * Lₕ)
    return Cₕₙ
end

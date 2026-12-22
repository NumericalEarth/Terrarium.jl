"""
    $TYPEDEF

Surface roughness with constant aerodynamic roughness lengths for momentum and heat. The defaults are
the values that CLIMBER-X ([willeitEarthSystemModel2022](@cite)) uses for bare soil: a momentum roughness
length of 0.01 m (`z0m_bare`) and a heat roughness length that is `exp(-2)` times the momentum roughness
length, which CLIMBER-X applies to non-vegetated surfaces (`climber-x` commit `8914c70`, `nml/lnd_par.nml`
and `src/lnd/surface_par_lnd.f90`; not checked against the publication).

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
    $TYPEDEF

Surface roughness with the aerodynamic roughness lengths for momentum and heat given as input fields,
e.g. from a roughness map or from the land roughness of an atmosphere model. The defaults of the inputs are
those of [`ConstantSurfaceRoughness`](@ref). Input values that are not positive (e.g. zeros in masked cells) are
replaced by `minimum_roughness_length`, since a zero roughness length gives an infinite logarithm in the neutral
exchange coefficient and NaN adjoints.

Properties:
$FIELDS
"""
@parameterized @kwdef struct PrescribedSurfaceRoughness{NF} <: AbstractSurfaceRoughness{NF}
    "Roughness length (m) used in place of input roughness lengths that are not positive"
    @param minimum_roughness_length::NF = 1.0e-5 (bounds = Positive,)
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

"""
    $TYPEDSIGNATURES

Compute the neutral exchange coefficient for heat at grid cell `i, j` for the reference height `z_ref` (m),

```math
C_{hn} = \\frac{\\kappa^2}{\\ln(z_m / z_{0m}) \\ln(z_h / z_{0h})}
```

with the von Kármán constant `κ` and the roughness lengths for momentum `z₀ₘ` and heat `z₀ₕ`. The
heights are `zₓ = max(z_ref, 10 z₀ₓ)`, the cap used by the neutral transfer coefficient of SpeedyWeather's
`BulkRichardsonDrag`, which keeps the logarithms positive for any roughness. No displacement height is used.
"""
@propagate_inbounds function compute_neutral_exchange_coefficient(
        i, j, grid, fields,
        roughness::AbstractSurfaceRoughness,
        constants::PhysicalConstants,
        z_ref,
    )
    κ = constants.universal.von_karman_constant
    z₀ₘ = momentum_roughness_length(i, j, grid, fields, roughness)
    z₀ₕ = heat_roughness_length(i, j, grid, fields, roughness)
    zₘ = max(z_ref, 10 * z₀ₘ)
    zₕ = max(z_ref, 10 * z₀ₕ)
    Lₘ = log(zₘ / z₀ₘ)
    Lₕ = log(zₕ / z₀ₕ)
    Cₕₙ = κ^2 / (Lₘ * Lₕ)
    return Cₕₙ
end

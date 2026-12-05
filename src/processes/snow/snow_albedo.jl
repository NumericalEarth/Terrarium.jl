"""$TYPEDSIGNATURES"""
@propagate_inbounds compute_albedo(i, j, grid, fields, snow::AbstractSnow) = compute_albedo(i, j, grid, fields, snow.albedo)
@propagate_inbounds compute_albedo(i, j, grid, fields, snow::Nothing) = zero(eltype(grid))

"""$TYPEDSIGNATURES"""
@propagate_inbounds compute_emissivity(i, j, grid, fields, snow::AbstractSnow) = compute_emissivity(i, j, grid, fields, snow.albedo)
@propagate_inbounds compute_emissivity(i, j, grid, fields, snow::Nothing) = zero(eltype(grid))

"""
    $TYPEDEF

Basic constant albedo scheme for snow that treats both albedo and emissivity as both spatially and temporally constants.
The default emissivity is that of freshly fallen snow, taken from [westermannCryoGrid3Simulating2016](@cite).

!!! note
    The default albedo of 0.7 is below the fresh-snow value of 0.8 from [westermannCryoGrid3Simulating2016](@cite).
    It is an effective value for aged and melting snow, which this constant scheme does not represent, and an
    interim measure against the snow–albedo feedback: in coupled SpeedyWeather runs with a fresh-snow albedo,
    snow that survives into early summer kept the surface and the near-surface air below freezing, and snow
    persisted through the summer and accumulated year over year at high northern latitudes. It should be
    revisited once snow albedo aging is implemented.

# References

* [westermannCryoGrid3Simulating2016](@cite) Westermann et al. Geosci. Model Dev. 9, 523–546 (2016)
"""
@parameterized @kwdef struct ConstantSnowAlbedo{NF} <: AbstractSnowAlbedo{NF}
    "Effective albedo of snow"
    @param snow_albedo::NF = 0.7 (bounds = UnitInterval,)

    "Emissivity of (fresh) snow"
    @param snow_emissivity::NF = 0.99 (bounds = UnitInterval,)
end

ConstantSnowAlbedo(::Type{NF}; kwargs...) where {NF} = ConstantSnowAlbedo{NF}(; kwargs...)

"""$TYPEDSIGNATURES"""
@inline compute_albedo(i, j, grid, fields, albedo::ConstantSnowAlbedo) = albedo.snow_albedo

"""$TYPEDSIGNATURES"""
@inline compute_emissivity(i, j, grid, fields, albedo::ConstantSnowAlbedo) = albedo.snow_emissivity

# TODO: Add time-varying snow albedo

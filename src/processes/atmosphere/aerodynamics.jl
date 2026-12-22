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
    drag_coefficient(i, j, grid, fields, aero::AbstractAerodynamics)

Compute the bulk drag coefficient for heat and moisture transfer at grid cell `i, j`.
"""
@inline drag_coefficient(i, j, grid, fields, aero::ConstantAerodynamics) = aero.Cₕ

"""
    $TYPEDEF

Aerodynamics with the bulk drag coefficient for heat and moisture transfer prescribed as an input variable, as when an
external coupler computes it.
"""
struct PrescribedAerodynamics{NF} <: AbstractAerodynamics{NF} end

PrescribedAerodynamics(::Type{NF}) where {NF} = PrescribedAerodynamics{NF}()

variables(::PrescribedAerodynamics{NF}) where {NF} = (
    input(:drag_coefficient, Atmosphere(XY()), default = NF(1.2e-3), desc = "Bulk drag coefficient for heat and moisture transfer [-]"),
)

@propagate_inbounds drag_coefficient(i, j, grid, fields, ::PrescribedAerodynamics) = fields.drag_coefficient[i, j]

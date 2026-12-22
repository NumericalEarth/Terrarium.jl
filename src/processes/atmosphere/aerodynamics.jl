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

Aerodynamics with the aerodynamic resistance to heat and vapor transfer prescribed as an input variable, as when an
external coupler computes it.
"""
struct PrescribedAerodynamicResistance{NF} <: AbstractAerodynamics{NF} end

PrescribedAerodynamicResistance(::Type{NF}) where {NF} = PrescribedAerodynamicResistance{NF}()

variables(::PrescribedAerodynamicResistance{NF}) where {NF} = (
    input(:aerodynamic_resistance, Atmosphere(XY()), default = NF(1 / (1.2e-3 * 0.1)), units = u"s/m", desc = "Aerodynamic resistance to heat and vapor transfer"),
)

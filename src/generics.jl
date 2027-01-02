const BoolType = Union{StaticBool, Bool, Val{true}, Val{false}}
const InputType = Tuple{<:AbstractArray, Tuple{<:AbstractArray}}
const FeedbackInputType = Tuple{
    Tuple{<:AbstractArray, <:AbstractArray}, Tuple{<:AbstractArray},
}
const IntegerType = Union{Integer, StaticInt}

__quote_keys(t) = Expr(:tuple, (QuoteNode(s) for s in t)...)

function __reject_unsupported_feedback(model_name::AbstractString, kwargs)
    if haskey(kwargs, :use_feedback) && known(static(kwargs[:use_feedback]))
        throw(
            ArgumentError(
                "$model_name does not support output feedback (`use_feedback=true`)"
            )
        )
    end
    return nothing
end

"""
    AbstractReservoirComputer{Fields} <: AbstractLuxContainerLayer{Fields}

Developer interface for a Lux-compatible reservoir-computing container.

## Type parameters

- `Fields`: the `Tuple` of container field names reported to Lux. Reservoir
  containers use `(:reservoir, :state_modifiers, :readout)`.

## Required fields

Subtypes using the generic ReservoirComputing implementation must provide:

- `reservoir`: a Lux-compatible layer that produces reservoir features.
- `state_modifiers`: a `Tuple` of Lux-compatible layers applied in order to
  those features. Use `()` when no modifiers are required.
- `readout`: a Lux-compatible layer that maps features to model outputs.

## Extension contract

Implement the fields above and the ordinary Lux layer call contract. The
generic `LuxCore.initialparameters`, `LuxCore.initialstates`, function-call,
and [`collectstates`](@ref) methods then compose the three components. Each
component must accept its matching parameter and state entry and return
`(output, updated_state)` through `LuxCore.apply`.

Ordinary `state_modifiers` receive the current feature array. An [`Extend`](@ref)
modifier additionally receives the input to the model, or the input to the current
layer of a deep model, and prepends that input to the wrapped modifier's output.
High-level model constructors account for this extra width automatically when the
operation wrapped by `Extend` preserves the feature width. Pass `readout_in_dims`
when a custom modifier changes the feature width in another way.
Parameter and state containers returned by the Lux generic functions have the
named fields `reservoir`, `state_modifiers`, and `readout` in that order.

## Example

```julia
struct MyReservoirComputer <: AbstractReservoirComputer{
        (:reservoir, :state_modifiers, :readout)}
    reservoir
    state_modifiers
    readout
end
```

Use [`ReservoirComputer`](@ref) unless a new model type needs its own
construction or presentation API.
"""
abstract type AbstractReservoirComputer{Fields} <: AbstractLuxContainerLayer{Fields} end

function Base.getproperty(rc::AbstractReservoirComputer, name::Symbol)
    if name === :states_modifiers
        Base.depwarn(
            "`states_modifiers` is deprecated; use `state_modifiers` instead.",
            :states_modifiers,
        )
        return getfield(rc, :state_modifiers)
    end
    return getfield(rc, name)
end

### from Lux's extended ops

function safe_getproperty(x, ::Union{Val{v}, StaticSymbol{v}}) where {v}
    return v in Base.propertynames(x) ? Base.getproperty(x, v) : nothing
end
@generated function safe_getproperty(
        x::NamedTuple{names}, ::Union{
            Val{v}, StaticSymbol{v},
        }
    ) where {
        names, v,
    }
    return v in names ? :(x.$v) : :(nothing)
end

__cell_out_dims(cell) = cell.out_dims

function dense_bias(
        generic_mat::AbstractMatrix,
        generic_vec::AbstractVecOrMat,
        bias::AbstractVector
    )
    return generic_mat * generic_vec .+ bias
end

function dense_bias(
        generic_mat::AbstractMatrix,
        generic_vec::AbstractVecOrMat, ::Nothing
    )
    return generic_mat * generic_vec
end

function dense_bias(
        weight::Matrix{T}, input::Matrix{T}, ::Nothing
    ) where {T <: Union{Float32, Float64}}
    size(input, 2) == 1 || return weight * input
    return reshape(weight * vec(input), size(weight, 1), 1)
end

function dense_bias(
        weight::Matrix{T}, input::Matrix{T}, bias::Vector{T}
    ) where {T <: Union{Float32, Float64}}
    return dense_bias(weight, input, nothing) .+ bias
end

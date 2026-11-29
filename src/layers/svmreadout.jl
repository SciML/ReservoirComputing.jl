"""
    SVMReadout(in_dims => out_dims; include_collect=true)

Readout layer based on support vector machines. Requires LIBSVM.jl.

Load LIBSVM.jl with `import LIBSVM` rather than `using LIBSVM`: LIBSVM exports its own
`predict`, which makes ReservoirComputing's [`predict`](@ref) ambiguous when both
packages are brought in with `using`. The SVR hyperparameters belong to the LIBSVM
objective passed to [`train`](@ref), not to `SVMReadout`.

## Arguments

  - `in_dims`: Input/feature dimension (e.g., reservoir size).
  - `out_dims`: Output dimension (e.g., number of targets).

## Keyword arguments

  - `include_collect`: If `true` (default), training collects features immediately
    before this layer (as if a [`Collect()`](@ref) were inserted right before it).

## Example

```julia
import LIBSVM

model = ReservoirComputer(StatefulLayer(ESNCell(3 => 100)), SVMReadout(100 => 5))
ps, st = setup(rng, model)
ps, st = train(model, input_data, target_data, ps, st;
    objective = LIBSVM.EpsilonSVR(cost = 10.0))
```
"""
@concrete struct SVMReadout <: AbstractReservoirTrainableLayer
    in_dims <: IntegerType
    out_dims <: IntegerType
    include_collect <: StaticBool
end

function Base.show(io::IO, ro::SVMReadout)
    print(io, "SVMReadout($(ro.in_dims) => $(ro.out_dims)")
    ic = known(getproperty(ro, Val(:include_collect)))
    ic === false && print(io, ", include_collect=false")
    return print(io, ")")
end

function SVMReadout(mapping::Pair{<:IntegerType, <:IntegerType}; kwargs...)
    return SVMReadout(first(mapping), last(mapping); kwargs...)
end

function SVMReadout(
        in_dims::IntegerType, out_dims::IntegerType;
        include_collect::BoolType = True()
    )
    return SVMReadout(in_dims, out_dims, static(include_collect))
end

initialparameters(::AbstractRNG, ::SVMReadout) = NamedTuple()
parameterlength(::SVMReadout) = 0
statelength(::SVMReadout) = 0
outputsize(ro::SVMReadout, _, ::AbstractRNG) = (ro.out_dims,)

function __require_svmreadout_models(parameters)
    (parameters isa NamedTuple && haskey(parameters, :models)) || throw(
        ArgumentError(
            "SVMReadout has no fitted models; train it with a LIBSVM objective " *
                "(e.g. `LIBSVM.EpsilonSVR()`) first."
        )
    )
    return parameters
end

# NOTE: forward for SVMReadout will be defined in the LIBSVM extension,
# because it calls LIBSVM.predict.

function __svmreadout_include_collect(ro::SVMReadout)
    ic = known(getproperty(ro, Val(:include_collect)))
    return ic === nothing ? false : ic
end

function wrap_functions_in_chain_call(ro::SVMReadout)
    return __svmreadout_include_collect(ro) ? (Collect(), ro) : ro
end

function addreadout!(rc::ReservoirChain, models, ps::NamedTuple, st::NamedTuple)
    propertynames(rc.layers) == propertynames(ps) || throw(
        ArgumentError(
            "parameter keys $(propertynames(ps)) must match ReservoirChain layer keys " *
                "$(propertynames(rc.layers))"
        )
    )
    new_vals = map(Base.OneTo(length(propertynames(rc.layers)))) do i
        layer = getfield(rc.layers, i)
        if layer isa SVMReadout
            model_count = models isa AbstractVector ? length(models) : 1
            model_count == layer.out_dims || throw(
                DimensionMismatch(
                    "SVMReadout expects $(layer.out_dims) fitted models, got $model_count."
                )
            )
            merge(getfield(ps, i), (models = models,))
        else
            getfield(ps, i)
        end
    end
    new_ps = NamedTuple{propertynames(rc.layers)}(Tuple(new_vals))
    return new_ps, st
end

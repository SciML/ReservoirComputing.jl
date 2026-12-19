@doc raw"""
    HybridESN(km, km_dims, in_dims, res_dims, out_dims, [activation];
        state_modifiers=(), readout_activation=identity,
        include_collect=true, readout_in_dims=nothing, kwargs...)

Hybrid Echo State Network [Pathak2018](@cite).

`HybridESN` composes:
  1) a knowledge model `km` producing auxiliary features from the input,
  2) a stateful [`ESNCell`](@ref) that receives the concatenated input
     `[km(x(t)); x(t)]`,
  3) zero or more `state_modifiers` applied to the reservoir state, and
  4) a [`LinearReadout`](@ref) mapping the combined features `[km(x(t)); h*(t)]`
     to the output.

## Arguments

- `km`: Knowledge model applied to the input (e.g. a physical model, neural
    submodule, or differentiable function). A Lux layer is used as is; any other
    callable is wrapped in a `WrappedFunction`.
- `km_dims`: Output dimension of the knowledge model `km`.
- `in_dims`: Input dimension.
- `res_dims`: Reservoir (hidden state) dimension.
- `out_dims`: Output dimension.
- `activation`: Reservoir activation (for [`ESNCell`](@ref)). Default: `tanh`.

## Keyword arguments

- `leak_coefficient`: Leak rate `α ∈ (0,1]`. Default: `1.0`.
- `init_reservoir`: Initializer for `W_res`. Default: [`rand_sparse`](@ref).
- `init_input`: Initializer for `W_in`. Default: [`scaled_rand`](@ref).
- `init_bias`: Initializer for reservoir bias (used if `use_bias=true`).
    Default: `zeros32`.
- `init_state`: Initializer used when an external state is not provided.
    Default: `randn32`.
- `use_bias`: Whether the reservoir uses a bias term. Default: `false`.
- `state_modifiers`: A layer or collection of layers applied to the reservoir
    state before the readout. Accepts a single layer, an `AbstractVector`, or a
    `Tuple`. Default: empty `()`.
- `readout_in_dims`: Total readout input width for a custom dimension-changing
    modifier. `nothing` infers the width for `Extend`. Default: `nothing`.
- `readout_activation`: Activation for the linear readout. Default: `identity`.
- `include_collect`: Whether the readout should include collection mode.
    Default: `true`.

## Inputs

- `x :: AbstractArray (in_dims, batch)`

## Returns

- Output `y :: (out_dims, batch)`.
- Updated layer state (NamedTuple).

## Parameters

- `knowledge_model` — parameters of the knowledge model `km`.
- `reservoir` — parameters of the internal [`ESNCell`](@ref), including:
    - `input_matrix :: (res_dims × (in_dims + km_dims))` — `W_in`
    - `reservoir_matrix :: (res_dims × res_dims)` — `W_res`
    - `bias :: (res_dims,)` — present only if `use_bias=true`
- `state_modifiers` — a `Tuple` with parameters for each modifier layer (may be empty).
- `readout` — parameters of [`LinearReadout`](@ref), typically:
    - `weight :: (out_dims × (res_dims + km_dims))` — `W_out`
    - `bias :: (out_dims,)` — `b_out` (if the readout uses bias)

> Exact field names for modifiers/readout follow their respective layer
> definitions.

## States

Created by `initialstates(rng, hesn)`:

- `knowledge_model` — states for the internal knowledge model.
- `reservoir` — states for the internal [`ESNCell`](@ref).
- `state_modifiers` — a `Tuple` with states for each modifier layer.
- `readout` — states for [`LinearReadout`](@ref).
"""
@concrete struct HybridESN <: AbstractEchoStateNetwork{
        (
            :reservoir, :knowledge_model, :state_modifiers, :readout,
        ),
    }
    reservoir
    knowledge_model
    state_modifiers
    readout
end

function HybridESN(
        km,
        km_dims::IntegerType, in_dims::IntegerType,
        res_dims::IntegerType, out_dims::IntegerType,
        activation = tanh;
        state_modifiers = (),
        readout_activation = identity,
        include_collect::BoolType = True(),
        readout_in_dims = nothing,
        kwargs...
    )
    __reject_unsupported_feedback("HybridESN", kwargs)
    esn_inp_size = in_dims + km_dims
    reservoir = StatefulLayer(ESNCell(esn_inp_size => res_dims, activation; kwargs...))
    mods_tuple = state_modifiers isa Tuple || state_modifiers isa AbstractVector ?
        Tuple(state_modifiers) : (state_modifiers,)
    mods = __wrap_layers(mods_tuple)
    inferred_res_dims = __resolve_readout_in_dims(
        nothing, mods, Int(res_dims), Int(in_dims)
    )
    ro_dims = if readout_in_dims === nothing
        inferred_res_dims + Int(km_dims)
    else
        __resolve_readout_in_dims(readout_in_dims, (), 0, 0)
    end
    ro = LinearReadout(
        ro_dims => out_dims, readout_activation;
        include_collect = static(include_collect)
    )
    km_layer = km isa AbstractLuxLayer ? km : WrappedFunction(km)
    return HybridESN(reservoir, km_layer, mods, ro)
end

function initialparameters(rng::AbstractRNG, hesn::HybridESN)
    ps_reservoir = initialparameters(rng, hesn.reservoir)
    ps_km = initialparameters(rng, hesn.knowledge_model)
    ps_mods = map(l -> initialparameters(rng, l), hesn.state_modifiers) |> Tuple
    ps_ro = initialparameters(rng, hesn.readout)
    return (
        reservoir = ps_reservoir, knowledge_model = ps_km,
        state_modifiers = ps_mods, readout = ps_ro,
    )
end

function initialstates(rng::AbstractRNG, hesn::HybridESN)
    st_reservoir = initialstates(rng, hesn.reservoir)
    st_km = initialstates(rng, hesn.knowledge_model)
    st_mods = map(l -> initialstates(rng, l), hesn.state_modifiers) |> Tuple
    st_ro = initialstates(rng, hesn.readout)
    return (
        reservoir = st_reservoir, knowledge_model = st_km,
        state_modifiers = st_mods, readout = st_ro,
    )
end

function __partial_apply(hesn::HybridESN, inp, ps, st)
    k_t, st_km = hesn.knowledge_model(inp, ps.knowledge_model, st.knowledge_model)
    xin = vcat(k_t, inp)
    r, st_reservoir = apply(hesn.reservoir, xin, ps.reservoir, st.reservoir)
    rstar, st_mods = __apply_state_modifiers(
        hesn.state_modifiers, r, inp, ps.state_modifiers, st.state_modifiers
    )
    feats = vcat(k_t, rstar)
    return feats,
        (reservoir = st_reservoir, knowledge_model = st_km, state_modifiers = st_mods)
end

function (hesn::HybridESN)(inp, ps, st)
    feats, new_st = __partial_apply(hesn, inp, ps, st)
    y, st_ro = apply(hesn.readout, feats, ps.readout, st.readout)
    return y, merge(new_st, (readout = st_ro,))
end

function Base.show(io::IO, esn::HybridESN)
    print(io, "HybridESN(\n")

    print(io, "    reservoir = ")
    show(io, esn.reservoir)
    print(io, ",\n")

    print(io, "    knowledge_model = ")
    show(io, esn.knowledge_model)
    print(io, ",\n")

    print(io, "    state_modifiers = ")
    if isempty(esn.state_modifiers)
        print(io, "()")
    else
        print(io, "(")
        for (i, m) in enumerate(esn.state_modifiers)
            i > 1 && print(io, ", ")
            show(io, m)
        end
        print(io, ")")
    end
    print(io, ",\n")

    print(io, "    readout = ")
    show(io, esn.readout)
    print(io, "\n)")

    return
end

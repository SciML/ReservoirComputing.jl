@doc raw"""
    ESN(in_dims, res_dims, out_dims, activation=tanh;
        leak_coefficient=1.0, init_reservoir=rand_sparse, init_input=scaled_rand,
        init_bias=zeros32, init_state=randn32, use_bias=false,
        use_feedback=false, feedback_dims=out_dims, init_feedback=scaled_rand,
        state_modifiers=(), readout_activation=identity, readout_in_dims=nothing)

Echo State Network [Jaeger2004](@cite).

`ESN` composes:
  1) a stateful [`ESNCell`](@ref) (reservoir),
  2) zero or more `state_modifiers` applied to the reservoir state, and
  3) a [`LinearReadout`](@ref) mapping reservoir features to outputs.

## Equations

```math
\begin{aligned}
    \mathbf{x}(t) &= (1-\alpha)\, \mathbf{x}(t-1) + \alpha\, \phi\!\left(
        \mathbf{W}_{\text{in}}\, \mathbf{u}(t) + \mathbf{W}_r\, \mathbf{x}(t-1)
        + \mathbf{W}_{\mathrm{fb}}\, \mathbf{y}(t-1)
        + \mathbf{b} \right) \\
    \mathbf{z}(t) &= \mathrm{Mods}\!\left(\mathbf{x}(t)\right) \\
    \mathbf{y}(t) &= \rho\!\left(
        \mathbf{W}_{\text{out}}\, \mathbf{z}(t)
        + \mathbf{b}_{\text{out}} \right)
\end{aligned}
```

The ``\mathbf{W}_{\mathrm{fb}}\mathbf{y}(t-1)`` term is included only when
`use_feedback=true`. Train with teacher forcing; [`predict`](@ref) then feeds
the previous model output back through `W_fb`.

## Arguments

  - `in_dims`: Input dimension.
  - `res_dims`: Reservoir (hidden state) dimension.
  - `out_dims`: Output dimension.
  - `activation`: Reservoir activation (for [`ESNCell`](@ref)). Default: `tanh`.

## Keyword arguments

Reservoir (passed to [`ESNCell`](@ref)):

  - leak_coefficient: Leak rate `α ∈ (0,1]`. Can be a scalar (uniform leak)
    or a vector of size `out_dims` (heterogeneous leak rates). Default: `1.0`.
  - `init_reservoir`: Initializer for `W_res`. Default: [`rand_sparse`](@ref).
  - `init_input`: Initializer for `W_in`. Default: [`scaled_rand`](@ref).
  - `init_bias`: Initializer for reservoir bias (used if `use_bias=true`).
    Default: `zeros32`.
  - `init_state`: Initializer used when an external state is not provided.
    Default: `randn32`.
  - `use_bias`: Whether the reservoir uses a bias term. Default: `false`.
  - `use_feedback`: Whether the reservoir uses output feedback `W_fb`.
    Default: `false`. When `true`, `feedback_dims` must equal `out_dims`.
  - `feedback_dims`: Width of the feedback signal. Must equal `out_dims`.
    Default: `out_dims`.
  - `init_feedback`: Initializer for `W_fb`. Used only if `use_feedback=true`.
    Default: [`scaled_rand`](@ref).

Composition:

  - `state_modifiers`: A layer or collection of layers applied to the reservoir
    state before the readout. Accepts a single layer, an `AbstractVector`, or a
    `Tuple`. Default: empty `()`.
  - `readout_in_dims`: Readout input width for a custom dimension-changing
    modifier. `nothing` infers the width for `Extend`. Default: `nothing`.
  - `readout_activation`: Activation for the linear readout. Default: `identity`.

## Inputs

  - `x :: AbstractArray (in_dims, batch)` when `use_feedback=false`.
  - `(x, y_prev)` when `use_feedback=true`, with
    `y_prev :: AbstractArray (out_dims, batch)`. Each driving column in `x`
    needs a corresponding feedback column in `y_prev`.

## Returns

  - Output `y :: (out_dims, batch)`.
  - Updated layer state (NamedTuple).

## Parameters

  - `reservoir` — parameters of the internal [`ESNCell`](@ref), including:
      - `input_matrix :: (res_dims × in_dims)` — `W_in`
      - `reservoir_matrix :: (res_dims × res_dims)` — `W_res`
      - `bias :: (res_dims,)` — present only if `use_bias=true`
      - `feedback_matrix :: (res_dims × out_dims)` — `W_fb`,
        present only if `use_feedback=true`
  - `state_modifiers` — a `Tuple` with parameters for each modifier layer (may be empty).
  - `readout` — parameters of [`LinearReadout`](@ref), typically:
      - `weight :: (out_dims × res_dims)` — `W_out`
      - `bias :: (out_dims,)` — `b_out` (if the readout uses bias)

> Exact field names for modifiers/readout follow their respective layer
> definitions.

## States

  - `reservoir` — states for the internal [`ESNCell`](@ref) (e.g. `rng` used to sample initial hidden states).
  - `state_modifiers` — a `Tuple` with states for each modifier layer.
  - `readout` — states for [`LinearReadout`](@ref).

"""
@concrete struct ESN <:
    AbstractEchoStateNetwork{(:reservoir, :state_modifiers, :readout)}
    reservoir
    state_modifiers
    readout
end

__supports_output_feedback(::ESN) = true

function collectstates(
        rc::ESN,
        (train_data, teacher_data)::Tuple{<:AbstractMatrix, <:AbstractMatrix},
        ps, st::NamedTuple
    )
    return __collectstates_feedback(rc, train_data, teacher_data, ps, st)
end

function predict(
        rc::ESN,
        (input_data, teacher_data)::Tuple{<:AbstractMatrix, <:AbstractMatrix},
        ps, st
    )
    return __predict_feedback_teacher(rc, input_data, teacher_data, ps, st)
end

function __collection_data(rc::ESN, train_data::AbstractMatrix, target_data)
    return __has_output_feedback(rc) ? (train_data, __shift_teacher(target_data)) :
        train_data
end

function ESN(
        in_dims::IntegerType, res_dims::IntegerType,
        out_dims::IntegerType, activation = tanh;
        readout_activation = identity,
        state_modifiers = (),
        readout_in_dims = nothing,
        use_feedback::BoolType = False(),
        feedback_dims::IntegerType = out_dims,
        kwargs...
    )
    Int(feedback_dims) == Int(out_dims) || throw(
        ArgumentError(
            "feedback_dims must equal out_dims=$out_dims in an ESN, got $feedback_dims"
        )
    )
    cell = StatefulLayer(
        ESNCell(
            in_dims => res_dims, activation; use_feedback,
            feedback_dims = known(static(use_feedback)) ? out_dims : 0, kwargs...
        )
    )
    mods_tuple = state_modifiers isa Tuple || state_modifiers isa AbstractVector ?
        Tuple(state_modifiers) : (state_modifiers,)
    mods = __wrap_layers(mods_tuple)
    ro_dims = __resolve_readout_in_dims(readout_in_dims, mods, Int(res_dims), Int(in_dims))
    ro = LinearReadout(ro_dims => out_dims, readout_activation)
    return ESN(cell, mods, ro)
end

function Base.show(io::IO, esn::ESN)
    print(io, "ESN(\n")

    print(io, "    reservoir = ")
    show(io, esn.reservoir)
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

@doc raw"""
    InputDelayESN(in_dims, res_dims, out_dims, activation=tanh;
                  num_delays=1, stride=1, leak_coefficient=1.0,
                  init_reservoir=rand_sparse, init_input=scaled_rand,
                  init_bias=zeros32, init_state=randn32, use_bias=false,
                  state_modifiers=(), readout_activation=identity,
                  readout_in_dims=nothing)

Echo State Network with input delays [Fleddermann2025](@cite).

`InputDelayESN` composes:
  1) an internal [`DelayLayer`](@ref) applied to the input signal to build
     tapped-delay features,
  2) a stateful [`ESNCell`](@ref) (reservoir) receiving the augmented input,
  3) zero or more `state_modifiers` applied to the reservoir state, and
  4) a [`LinearReadout`](@ref) mapping the modified reservoir state to outputs.

At each time step, the input `u(t)` is expanded into a delay-coordinate
vector that stacks the current and `num_delays` past inputs. This augmented
signal is then used to update the reservoir state `x(t)`.

## Equations

```math
\begin{aligned}
    \mathbf{u}_{\mathrm{d}}(t) &= \begin{bmatrix} \mathbf{u}(t) \\
    \mathbf{u}(t-s) \\
    \vdots \\
    \mathbf{u}\!\bigl(t-Ds\bigr) \end{bmatrix},
        \qquad D=\text{num\_delays},\ \ s=\text{stride}, \\
    \mathbf{x}(t) &= (1-\alpha)\, \mathbf{x}(t-1) + \alpha\, \phi\!\left(
        \mathbf{W}_{\text{in}}\, \mathbf{u}_{\mathrm{d}}(t) + \mathbf{W}_r\,
        \mathbf{x}(t-1) + \mathbf{b} \right), \\
    \mathbf{z}(t) &= \mathrm{Mods}\!\left(\mathbf{x}(t)\right), \\
    \mathbf{y}(t) &= \rho\!\left(\mathbf{W}_{\text{out}}\,
        \mathbf{z}(t) + \mathbf{b}_{\text{out}} \right)
\end{aligned}
```

## Arguments

  - `in_dims`: Input dimension.
  - `res_dims`: Reservoir (hidden state) dimension.
  - `out_dims`: Output dimension.
  - `activation`: Reservoir activation (for [`ESNCell`](@ref)). Default:
    `tanh`.

## Keyword arguments

Reservoir (passed to [`ESNCell`](@ref)):

  - `leak_coefficient`: Leak rate in `(0, 1]`. Default: `1.0`.
  - `init_reservoir`: Initializer for `W_res`. Default: [`rand_sparse`](@ref).
  - `init_input`: Initializer for `W_in`. Default: [`scaled_rand`](@ref).
  - `init_bias`: Initializer for reservoir bias (used iff `use_bias=true`).
    Default: `zeros32`.
  - `init_state`: Initializer used when an external state is not provided.
    Default: `randn32`.
  - `use_bias`: Whether the reservoir uses a bias term. Default: `false`.

Delay expansion (on input):

  - `num_delays`: Number of past input states to include in the tapped-delay
    vector. The `DelayLayer` output has `(num_delays + 1) * in_dims` entries.
    Default: `1`.
  - `stride`: Delay stride in layer calls. The delay buffer is updated only
    when the internal clock is a multiple of `stride`. Default: `1`.

Composition:

  - `state_modifiers`: A layer or collection of layers applied to the
    reservoir state before the readout. These run **after** the internal
    `DelayLayer`. Accepts a single layer, an `AbstractVector`, or a `Tuple`.
    Default: empty `()`.
  - `readout_activation`: Activation for the linear readout. Default:
    `identity`.

## Inputs

  - `x :: AbstractArray (in_dims, batch)`

## Returns

  - Output `y :: (out_dims, batch)`.
  - Updated layer state (NamedTuple).

## Parameters

  - `input_delay` — parameters for the internal [`DelayLayer`](@ref).
  - `reservoir` — parameters of the internal [`ESNCell`](@ref), including:
      - `input_matrix :: (res_dims × ((num_delays + 1) * in_dims))` — `W_in`
      - `reservoir_matrix :: (res_dims × res_dims)` — `W_res`
      - `bias :: (res_dims,)` — present only if `use_bias=true`
  - `state_modifiers` — a `Tuple` with parameters for the user-provided
    modifier layers (may be empty).
  - `readout` — parameters of [`LinearReadout`](@ref), typically:
      - `weight :: (out_dims × res_dims)` — `W_out`
      - `bias :: (out_dims,)` — `b_out` (if the readout uses bias)

## States

  - `input_delay` — state for the internal [`DelayLayer`](@ref) (its
    delay buffer and clock).
  - `reservoir` — states for the internal [`ESNCell`](@ref) (e.g. `rng`).
  - `state_modifiers` — states for the user-provided modifier layers.
  - `readout` — states for [`LinearReadout`](@ref) (typically empty).
"""
@concrete struct InputDelayESN <:
    AbstractEchoStateNetwork{
        (
            :input_delay, :reservoir, :state_modifiers,
            :readout,
        ),
    }
    input_delay
    reservoir
    state_modifiers
    readout
end

function InputDelayESN(
        in_dims::IntegerType,
        res_dims::Int, out_dims::IntegerType, activation = tanh;
        num_delays::Int = 2, stride::Int = 1, readout_activation = identity,
        state_modifiers = (), readout_in_dims = nothing, kwargs...
    )
    __reject_unsupported_feedback("InputDelayESN", kwargs)
    input_mods = DelayLayer(in_dims; num_delays = num_delays, stride = stride)
    augmented_in_dims = in_dims * (num_delays + 1)
    cell = StatefulLayer(ESNCell(augmented_in_dims => res_dims, activation; kwargs...))
    mods_tuple = state_modifiers isa Tuple || state_modifiers isa AbstractVector ?
        Tuple(state_modifiers) : (state_modifiers,)
    st_mods = __wrap_layers(mods_tuple)
    ro_dims = __resolve_readout_in_dims(readout_in_dims, st_mods, res_dims, Int(in_dims))
    ro = LinearReadout(ro_dims => out_dims, readout_activation)
    return InputDelayESN(input_mods, cell, st_mods, ro)
end

function Base.show(io::IO, esn::InputDelayESN)
    print(io, "InputDelayESN(\n")

    print(io, "    input_delay = ")
    show(io, esn.input_delay)
    print(io, ",\n")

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

@doc raw"""
    StateDelayESN(in_dims, res_dims, out_dims, activation=tanh;
             num_delays=1, stride=1, leak_coefficient=1.0,
             init_reservoir=rand_sparse, init_input=scaled_rand,
             init_bias=zeros32, init_state=randn32, use_bias=false,
             state_modifiers=(), readout_activation=identity,
             readout_in_dims=nothing)

Echo State Network with state delays [Fleddermann2025](@cite).

`StateDelayESN` composes:
  1) a stateful [`ESNCell`](@ref) (reservoir),
  2) a [`DelayLayer`](@ref) applied to the reservoir state to build
     tapped-delay features,
  3) zero or more additional `state_modifiers` applied after the delay, and
  4) a [`LinearReadout`](@ref) mapping delayed reservoir features to outputs.

At each time step, the reservoir produces a state vector `h(t)` of length
`res_dims`. The `DelayLayer` then constructs a feature vector that stacks
`h(t)` together with `num_delays` past states, spaced according to `stride`,
before passing it on to any further modifiers and the readout.

## Equations

```math
\begin{aligned}
    \mathbf{x}(t) &= (1-\alpha)\, \mathbf{x}(t-1) + \alpha\, \phi\!\left(
        \mathbf{W}_{\text{in}}\, \mathbf{u}(t) + \mathbf{W}_r\, \mathbf{x}(t-1)
        + \mathbf{b} \right), \\
    \mathbf{x}_{\mathrm{d}}(t) &= \begin{bmatrix} \mathbf{x}(t) \\
    \mathbf{x}(t-s) \\
    \vdots \\
    \mathbf{x}\!\bigl(t-Ds\bigr) \end{bmatrix},
        \qquad D=\text{num\_delays},\ \ s=\text{stride}, \\
    \mathbf{z}(t) &= \psi\!\left(\mathrm{Mods}\!\left(
        \mathbf{x}_{\mathrm{d}}(t)\right)\right), \\
        \mathbf{y}(t) &= \rho\!\left(\mathbf{W}_{\text{out}}\,
        \mathbf{z}(t) + \mathbf{b}_{\text{out}} \right)
\end{aligned}
```

## Arguments

  - `in_dims`: Input dimension.
  - `res_dims`: Reservoir (hidden state) dimension.
  - `out_dims`: Output dimension.
  - `activation`: Reservoir activation (for [`ESNCell`](@ref)). Default: `tanh`.

## Keyword arguments

Reservoir (passed to [`ESNCell`](@ref)):

  - `leak_coefficient`: Leak rate in `(0, 1]`. Default: `1.0`.
  - `init_reservoir`: Initializer for `W_res`. Default: [`rand_sparse`](@ref).
  - `init_input`: Initializer for `W_in`. Default: [`scaled_rand`](@ref).
  - `init_bias`: Initializer for reservoir bias (used iff `use_bias=true`).
    Default: `zeros32`.
  - `init_state`: Initializer used when an external state is not provided.
    Default: `randn32`.
  - `use_bias`: Whether the reservoir uses a bias term. Default: `false`.

Delay expansion:

  - `num_delays`: Number of past reservoir states to include in the tapped-delay
    vector. The `DelayLayer` output has `(num_delays + 1) * res_dims` entries
    (current state plus `num_delays` past states). Default: `1`.
  - `stride`: Delay stride in layer calls. The delay buffer is updated only when
    the internal clock is a multiple of `stride`. Default: `1`.

Composition:

  - `state_modifiers`: A layer or collection of layers applied to the delayed
    reservoir features before the readout. These run **after** the internal
    `DelayLayer`. Accepts a single layer, an `AbstractVector`, or a `Tuple`.
    Default: empty `()`.
  - `readout_activation`: Activation for the linear readout. Default: `identity`.

## Inputs

  - `x :: AbstractArray (in_dims, batch)`

## Returns

  - Output `y :: (out_dims, batch)`.
  - Updated layer state (NamedTuple).

## Parameters

  - `reservoir` — parameters of the internal [`ESNCell`](@ref), including:
      - `input_matrix :: (res_dims × in_dims)` — `W_in`
      - `reservoir_matrix :: (res_dims × res_dims)` — `W_res`
      - `bias :: (res_dims,)` — present only if `use_bias=true`
  - `state_modifiers` — a `Tuple` with parameters for:
      1. the internal [`DelayLayer`](@ref), and
      2. any user-provided modifier layers (may be empty).
  - `readout` — parameters of [`LinearReadout`](@ref), typically:
      - `weight :: (out_dims × ((num_delays + 1) * res_dims))` — `W_out`
      - `bias :: (out_dims,)` — `b_out` (if the readout uses bias)

> Exact field names for modifiers/readout follow their respective layer
> definitions.

## States

  - `reservoir` — states for the internal [`ESNCell`](@ref) (e.g. `rng` used to
    sample initial hidden states).
  - `state_modifiers` — a `Tuple` with states for the internal `DelayLayer`
    (its delay buffer and clock) and each additional modifier layer.
  - `readout` — states for [`LinearReadout`](@ref) (typically empty).
"""
@concrete struct StateDelayESN <:
    AbstractEchoStateNetwork{(:reservoir, :state_modifiers, :readout)}
    reservoir
    state_modifiers
    readout
end

function StateDelayESN(
        in_dims::IntegerType, res_dims::Int, out_dims::IntegerType, activation = tanh;
        num_delays::Int = 2, stride::Int = 1, readout_activation = identity,
        state_modifiers = (), readout_in_dims = nothing, kwargs...
    )
    __reject_unsupported_feedback("StateDelayESN", kwargs)
    cell = StatefulLayer(ESNCell(in_dims => res_dims, activation; kwargs...))
    delay = DelayLayer(res_dims; num_delays = num_delays, stride = stride)
    mods_tuple = state_modifiers isa Tuple || state_modifiers isa AbstractVector ?
        (delay, state_modifiers...) : (delay, state_modifiers)
    mods = __wrap_layers(mods_tuple)
    ro_in_dims = __resolve_readout_in_dims(readout_in_dims, mods, res_dims, Int(in_dims))
    ro = LinearReadout(ro_in_dims => out_dims, readout_activation)

    return StateDelayESN(cell, mods, ro)
end

function Base.show(io::IO, esn::StateDelayESN)
    print(io, "StateDelayESN(\n")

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

@doc raw"""
    DelayESN(in_dims, res_dims, out_dims, activation=tanh;
                 num_input_delays=1, input_stride=1,
                 num_state_delays=1, state_stride=1,
                 leak_coefficient=1.0, init_reservoir=rand_sparse,
                 init_input=scaled_rand, init_bias=zeros32,
                 init_state=randn32, use_bias=false,
                 state_modifiers=(), readout_activation=identity,
                 readout_in_dims=nothing)

Echo State Network with both input and state delays [Fleddermann2025](@cite).

`DelayESN` composes:
  1) an internal [`DelayLayer`](@ref) applied to the input signal,
  2) a stateful [`ESNCell`](@ref) (reservoir) receiving the augmented input,
  3) a second internal [`DelayLayer`](@ref) applied to the reservoir state,
  4) zero or more additional `state_modifiers` applied after the state
     delay, and
  5) a [`LinearReadout`](@ref) mapping the final feature vector to outputs.

At each time step, the input `u(t)` is expanded into a delay-coordinate
vector `u_d(t)`. This drives the reservoir to produce state `x(t)`. Finally,
`x(t)` is expanded into a state delay-coordinate vector `x_d(t)` before
passing to modifiers and readout.

## Equations

```math
\begin{aligned}
    \mathbf{u}_{\mathrm{d}}(t) &= \begin{bmatrix} \mathbf{u}(t) \\
    \mathbf{u}(t-s_{in}) \\
    \vdots \\
    \mathbf{u}\!\bigl(t-D_{in}s_{in}\bigr) \end{bmatrix},
        \qquad D_{in}=\text{num\_input\_delays},\ \
        s_{in}=\text{input\_stride}, \\
    \mathbf{x}(t) &= (1-\alpha)\, \mathbf{x}(t-1) + \alpha\, \phi\!\left(
        \mathbf{W}_{\text{in}}\, \mathbf{u}_{\mathrm{d}}(t) +
        \mathbf{W}_r\, \mathbf{x}(t-1) + \mathbf{b} \right), \\
    \mathbf{x}_{\mathrm{d}}(t) &= \begin{bmatrix} \mathbf{x}(t) \\
    \mathbf{x}(t-s_{st}) \\
    \vdots \\
    \mathbf{x}\!\bigl(t-D_{st}s_{st}\bigr) \end{bmatrix},
        \qquad D_{st}=\text{num\_state\_delays},\ \
        s_{st}=\text{state\_stride}, \\
    \mathbf{z}(t) &= \mathrm{Mods}\!\left(
        \mathbf{x}_{\mathrm{d}}(t)\right), \\
    \mathbf{y}(t) &= \rho\!\left(\mathbf{W}_{\text{out}}\,
        \mathbf{z}(t) + \mathbf{b}_{\text{out}} \right)
\end{aligned}
```

## Arguments

  - `in_dims`: Input dimension.
  - `res_dims`: Reservoir (hidden state) dimension.
  - `out_dims`: Output dimension.
  - `activation`: Reservoir activation (for [`ESNCell`](@ref)).
    Default: `tanh`.

## Keyword arguments

Reservoir (passed to [`ESNCell`](@ref)):

  - `leak_coefficient`: Leak rate in `(0, 1]`. Default: `1.0`.
  - `init_reservoir`: Initializer for `W_res`. Default: [`rand_sparse`](@ref).
  - `init_input`: Initializer for `W_in`. Default: [`scaled_rand`](@ref).
  - `init_bias`: Initializer for reservoir bias (used iff `use_bias=true`).
    Default: `zeros32`.
  - `init_state`: Initializer used when an external state is not provided.
    Default: `randn32`.
  - `use_bias`: Whether the reservoir uses a bias term. Default: `false`.

Input delay expansion:

  - `num_input_delays`: Number of past input steps to include. The effective
    input to the reservoir has size `(num_input_delays + 1) * in_dims`.
    Default: `1`.
  - `input_stride`: Stride for the input delay buffer. Default: `1`.

State delay expansion:

  - `num_state_delays`: Number of past reservoir states to include. The
    readout receives a vector of size `(num_state_delays + 1) * res_dims`.
    Default: `1`.
  - `state_stride`: Stride for the state delay buffer. Default: `1`.

Composition:

  - `state_modifiers`: A layer or collection of layers applied to the
    delayed reservoir features before the readout. These run **after** the
    internal state [`DelayLayer`](@ref). Accepts a single layer, an
    `AbstractVector`, or a `Tuple`. Default: empty `()`.
  - `readout_activation`: Activation for the linear readout.
    Default: `identity`.

## Inputs

  - `x :: AbstractArray (in_dims, batch)`

## Returns

  - Output `y :: (out_dims, batch)`.
  - Updated layer state (NamedTuple).

## Parameters

  - `input_delay` — parameters for the input [`DelayLayer`](@ref).
  - `reservoir` — parameters of the internal [`ESNCell`](@ref), including:
      - `input_matrix :: (res_dims × ((num_input_delays + 1) * in_dims))`
        — `W_in`
      - `reservoir_matrix :: (res_dims × res_dims)` — `W_res`
      - `bias :: (res_dims,)` — present only if `use_bias=true`
  - `state_modifiers` — a `Tuple` with parameters for:
      1. the internal state [`DelayLayer`](@ref), and
      2. any user-provided modifier layers (may be empty).
  - `readout` — parameters of [`LinearReadout`](@ref), typically:
      - `weight :: (out_dims × ((num_state_delays + 1) * res_dims))`
        — `W_out`
      - `bias :: (out_dims,)` — `b_out` (if the readout uses bias)

## States

  - `input_delay` — state for the input [`DelayLayer`](@ref) (buffer and
    clock).
  - `reservoir` — states for the internal [`ESNCell`](@ref) (e.g. `rng`
    used to sample initial hidden states).
  - `state_modifiers` — a `Tuple` with states for the internal state
    [`DelayLayer`](@ref) (its delay buffer and clock) and each additional
    modifier layer.
  - `readout` — states for [`LinearReadout`](@ref) (typically empty).
"""
@concrete struct DelayESN <:
    AbstractEchoStateNetwork{
        (
            :input_delay, :reservoir,
            :state_modifiers, :readout,
        ),
    }
    input_delay
    reservoir
    state_modifiers
    readout
end

function DelayESN(
        in_dims::IntegerType,
        res_dims::Int, out_dims::IntegerType, activation = tanh;
        num_input_delays::Int = 1, input_stride::Int = 1, num_state_delays::Int = 1,
        state_stride::Int = 1, readout_activation = identity, state_modifiers = (),
        readout_in_dims = nothing, kwargs...
    )

    __reject_unsupported_feedback("DelayESN", kwargs)
    input_delay = DelayLayer(in_dims; num_delays = num_input_delays, stride = input_stride)
    augmented_in_dims = in_dims * (num_input_delays + 1)

    cell = StatefulLayer(ESNCell(augmented_in_dims => res_dims, activation; kwargs...))
    state_delay = DelayLayer(res_dims; num_delays = num_state_delays, stride = state_stride)
    mods_tuple = state_modifiers isa Tuple || state_modifiers isa AbstractVector ?
        (state_delay, state_modifiers...) : (state_delay, state_modifiers)
    st_mods = __wrap_layers(mods_tuple)
    ro_dims = __resolve_readout_in_dims(readout_in_dims, st_mods, res_dims, Int(in_dims))
    ro = LinearReadout(ro_dims => out_dims, readout_activation)
    return DelayESN(input_delay, cell, st_mods, ro)
end

function Base.show(io::IO, esn::DelayESN)
    print(io, "DelayESN(\n")

    print(io, "    input_delay = ")
    show(io, esn.input_delay)
    print(io, ",\n")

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

# `InputDelayESN`/`DelayESN` carry an extra `input_delay` field that must run
# *before* the reservoir. The generic `AbstractReservoirComputer` machinery in
# `reservoircomputer.jl` only knows about `(:reservoir, :state_modifiers,
# :readout)`, so these models need their own parameter/state setup and their
# own `__partial_apply`. The generic forward call and `collectstates` both route
# through `__partial_apply`, so overriding it here is enough to make them work.
const __INPUT_DELAYED_ESN = Union{InputDelayESN, DelayESN}

function initialparameters(rng::AbstractRNG, esn::__INPUT_DELAYED_ESN)
    return (
        input_delay = initialparameters(rng, esn.input_delay),
        reservoir = initialparameters(rng, esn.reservoir),
        state_modifiers = map(l -> initialparameters(rng, l), esn.state_modifiers) |>
            Tuple,
        readout = initialparameters(rng, esn.readout),
    )
end

function initialstates(rng::AbstractRNG, esn::__INPUT_DELAYED_ESN)
    return (
        input_delay = initialstates(rng, esn.input_delay),
        reservoir = initialstates(rng, esn.reservoir),
        state_modifiers = map(l -> initialstates(rng, l), esn.state_modifiers) |> Tuple,
        readout = initialstates(rng, esn.readout),
    )
end

function __partial_apply(esn::__INPUT_DELAYED_ESN, inp, ps, st)
    inp_delayed, st_input_delay = apply(
        esn.input_delay, inp, ps.input_delay, st.input_delay
    )
    res_state, st_res = apply(esn.reservoir, inp_delayed, ps.reservoir, st.reservoir)
    out, st_mods = __apply_state_modifiers(
        esn.state_modifiers, res_state, inp, ps.state_modifiers, st.state_modifiers
    )
    return out,
        (input_delay = st_input_delay, reservoir = st_res, state_modifiers = st_mods)
end

@doc raw"""
    ResESNCell(in_dims => out_dims, [activation];
        use_bias=False(), init_bias=zeros32,
        init_reservoir=rand_sparse, init_input=scaled_rand,
        init_state=randn32, init_orthogonal=orthogonal,
        alpha=1.0, beta=1.0)

Residual Echo State Network (ResESN) cell [Ceni2024](@cite).

Unlike [`ES2NCell`](@ref), where the skip and nonlinear weights are coupled as
`(1-β)` and `β`, ResESN decouples them into two independent scalars `α` and `β`.

## Equations

```math
\begin{aligned}
    \mathbf{x}(t) &= \alpha\, \mathbf{O}\, \mathbf{x}(t-1) +
        \beta\, \phi\!\left(\mathbf{W}_{\text{in}} \mathbf{u}(t) +
        \mathbf{W}_r \mathbf{x}(t-1) + \mathbf{b} \right)
\end{aligned}
```

## Arguments

    - `in_dims`: Input dimension.
    - `out_dims`: Reservoir (hidden state) dimension.
    - `activation`: Activation function. Default: `tanh_fast`.

## Keyword arguments

  - `use_bias`: Whether to include a bias term. Default: `false`.
  - `init_bias`: Initializer for the bias. Used only if `use_bias=true`.
    Default is `zeros32`.
  - `init_reservoir`: Initializer for the reservoir matrix `W_res`.
    Default is [`rand_sparse`](@ref).
  - `init_orthogonal`: Initializer for the orthogonal matrix `O`.
    Default is `orthogonal`.
  - `init_input`: Initializer for the input matrix `W_in`.
    Default is [`scaled_rand`](@ref).
  - `init_state`: Initializer for the hidden state when an external
    state is not provided. Default is `randn32`.
  - `alpha`: Residual skip weight `α`. Default: `1.0`.
  - `beta`: Nonlinear transform weight `β`. Default: `1.0`.

## Inputs

  - **Case 1:** `x :: AbstractArray (in_dims, batch)`
    A fresh state is created via `init_state`; the call is forwarded to Case 2.
  - **Case 2:** `(x, (h,))` where `h :: AbstractArray (out_dims, batch)`
    Computes the update and returns the new state.

In both cases, the forward returns `((h_new, (h_new,)), st_out)` where `st_out`
contains any updated internal state.

## Returns

  - Output/hidden state `h_new :: out_dims` and state tuple `(h_new,)`.
  - Updated layer state (NamedTuple).

## Parameters

  - `input_matrix :: (out_dims × in_dims)` — `W_in`
  - `reservoir_matrix :: (out_dims × out_dims)` — `W_res`
  - `orthogonal_matrix :: (out_dims × out_dims)` — `O`
  - `bias :: (out_dims,)` — present only if `use_bias=true`

## States

Created by `initialstates(rng, esn)`:

  - `rng`: a replicated RNG used to sample initial hidden states when needed.
"""
@concrete struct ResESNCell <: AbstractEchoStateNetworkCell
    activation
    in_dims <: IntegerType
    out_dims <: IntegerType
    init_bias
    init_reservoir
    init_input
    init_orthogonal
    init_state
    alpha
    beta
    use_bias <: StaticBool
end

function ResESNCell(
        (in_dims, out_dims)::Pair{<:IntegerType, <:IntegerType},
        activation = tanh_fast; use_bias::BoolType = False(), init_bias = zeros32,
        init_reservoir = rand_sparse, init_input = scaled_rand,
        init_state = randn32, init_orthogonal = orthogonal,
        alpha::Real = 1.0, beta::Real = 1.0
    )
    return ResESNCell(
        activation, in_dims, out_dims, init_bias, init_reservoir,
        init_input, init_orthogonal, init_state, alpha, beta, static(use_bias)
    )
end

function initialparameters(rng::AbstractRNG, esn::ResESNCell)
    ps = (
        input_matrix = esn.init_input(rng, esn.out_dims, esn.in_dims),
        reservoir_matrix = esn.init_reservoir(rng, esn.out_dims, esn.out_dims),
        orthogonal_matrix = esn.init_orthogonal(rng, esn.out_dims, esn.out_dims),
    )
    if has_bias(esn)
        ps = merge(ps, (bias = esn.init_bias(rng, esn.out_dims),))
    end
    return ps
end

__resesn_signed_type(::Type{T}) where {T <: Unsigned} = widen(signed(T))
__resesn_signed_type(::Type{T}) where {T} = T

function __resesn_signed_operand(::Type{T}, value::Integer) where {T}
    return convert(__resesn_signed_type(promote_type(T, typeof(value))), value)
end

__resesn_signed_operand(::Type, value) = value

__resesn_unsigned_dot_type(weights, values) = Union{}

function __resesn_unsigned_dot_type(
        weights::AbstractMatrix{W}, values::AbstractArray{V}
    ) where {W <: Unsigned, V <: Unsigned}
    if !isconcretetype(W) || !isconcretetype(V)
        return Union{}
    end
    # Reserve bits for every term in the dot product and for the sign of the update.
    product_bits = 8 * (sizeof(W) + sizeof(V))
    sum_bits = Sys.WORD_SIZE - leading_zeros(max(size(weights, 2) - 1, 0))
    required_bits = product_bits + sum_bits + 1
    for T in (Int32, Int64, Int128)
        if required_bits <= 8 * sizeof(T)
            return T
        end
    end
    return BigInt
end

function (esn::ResESNCell)((inp, (hidden_state,))::InputType, ps, st::NamedTuple)
    operands = (inp, hidden_state, ps.input_matrix, ps.reservoir_matrix, ps.orthogonal_matrix)
    coefficients = (esn.alpha, esn.beta)
    T = __cell_eltype(coefficients, operands...)
    bias = safe_getproperty(ps, Val(:bias))
    if T <: Integer && (esn.alpha < 0 || esn.beta < 0)
        arithmetic_operands = bias === nothing ? operands : (operands..., bias)
        operand_types = map(eltype, arithmetic_operands)
        if any(t -> t <: Signed, operand_types) && any(t -> t <: Unsigned, operand_types)
            integer_types = map(t -> t <: Integer ? __concrete_eltype_or_bottom(t) : Union{}, operand_types)
            unsigned_dot_types = (
                __resesn_unsigned_dot_type(ps.input_matrix, inp),
                __resesn_unsigned_dot_type(ps.reservoir_matrix, hidden_state),
                __resesn_unsigned_dot_type(ps.orthogonal_matrix, hidden_state),
            )
            product_type = __resesn_signed_type(promote_type(integer_types..., unsigned_dot_types...))
            T = T <: Unsigned ? product_type : T
            # Widen integer products on every step while preserving fractional operand values.
            inp = __resesn_signed_operand.(product_type, inp)
            hidden_state = __resesn_signed_operand.(product_type, hidden_state)
        end
    end
    t_alpha = T(esn.alpha)
    t_beta = T(esn.beta)
    win_inp = dense_bias(ps.input_matrix, inp, nothing)
    w_state = dense_bias(ps.reservoir_matrix, hidden_state, bias)
    candidate_h = esn.activation.(win_inp .+ w_state)
    # Parenthesise the matmul so we scale the O(n) result vector,
    # not the O(n²) matrix — avoids a full-matrix temporary.
    h_new = t_alpha .* (ps.orthogonal_matrix * hidden_state) .+
        t_beta .* candidate_h
    return (h_new, (h_new,)), st
end

function Base.show(io::IO, esn::ResESNCell)
    print(io, "ResESNCell($(esn.in_dims) => $(esn.out_dims)")
    esn.activation === tanh_fast || print(io, ", ", esn.activation)
    if esn.alpha != eltype(esn.alpha)(1.0)
        print(io, ", alpha=$(esn.alpha)")
    end
    if esn.beta != eltype(esn.beta)(1.0)
        print(io, ", beta=$(esn.beta)")
    end
    has_bias(esn) && print(io, ", use_bias=true")
    return print(io, ")")
end

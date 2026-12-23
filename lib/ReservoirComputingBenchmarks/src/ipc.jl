@doc raw"""
    ipc(input, states; max_delay=10, max_degree=3, max_total_degree=nothing, cross_terms=true, train_ratio=0.8, reg=1.0)

Compute the Information Processing Capacity of a reservoir following
Dambre et al. (2012).

The IPC decomposes the computational capacity of a reservoir into contributions
from orthonormal Legendre polynomial basis functions:

```math
z_l(t) = \prod_i \tilde{P}_{d_i}\!\bigl(u(t - \tau_i)\bigr)
```

where ``\tilde{P}_n(x) = P_n(x)\sqrt{(2n+1)/2}`` is the normalized Legendre
polynomial of degree ``n``. For each basis function, a ridge regression readout
is fit on the training split and scored on the held-out split with the
normalized squared-error capacity:

```math
C_l = 1 - \frac{\sum_t (z_l(t) - \hat{z}_l(t))^2}{\sum_t z_l(t)^2}
```

Held-out estimates can be negative when a readout generalizes worse than the
zero predictor. An identically zero basis target returns `0` with a warning.
Under the population assumptions of Dambre et al. (2012), the total capacity
is bounded above by `theoretical_max = n_features`; finite held-out totals may
differ.

## Arguments

  - `input::AbstractVector`: input signal of length `T` (should be i.i.d.
    uniform in ``[-1, 1]``).
  - `states::AbstractMatrix`: reservoir state matrix of size `(n_features, T)`.

## Keyword Arguments

  - `max_delay::Int=10`: maximum delay ``\tau`` for basis functions.
  - `max_degree::Int=3`: maximum polynomial degree per variable.
  - `max_total_degree::Union{Int,Nothing}=nothing`: maximum sum of degrees
    in cross-terms. Defaults to `max_degree`.
  - `cross_terms::Bool=true`: include two-variable product basis functions.
  - `train_ratio::Real=0.8`: fraction of valid data used for training. The
    held-out split must contain at least 3 samples.
  - `reg::Real=1.0`: non-negative ridge regression regularization coefficient.
    With `reg = 0`, redundant features give the minimum-norm least-squares readout.

## Returns

A `NamedTuple` with fields:

  - `total::Real`: sum of per-basis capacities.
  - `linear::Real`: capacity from degree-1 (linear memory) terms.
  - `nonlinear::Real`: capacity from degree ``\geq 2`` terms.
  - `by_degree::Dict{Int,<:Real}`: capacity aggregated by total polynomial
    degree.
  - `by_delay::Dict{Int,<:Real}`: capacity aggregated by delay (single-variable
    terms only).
  - `basis_capacities::Vector{NamedTuple}`: per-basis-function results with
    fields `terms`, `degree`, `capacity`.
  - `theoretical_max::Int`: population upper bound ``N`` (number of reservoir
    features).

Capacity element types are derived from
`float(promote_type(eltype(input), eltype(states), typeof(reg)))`.

## References

  - Dambre, J., Verstraeten, D., Schrauwen, B. & Massar, S. (2012).
    "Information processing capacity of dynamical systems."
    *Scientific Reports*, 2, 514.
"""
function ipc(
        input::AbstractVector,
        states::AbstractMatrix;
        max_delay::Int = 10,
        max_degree::Int = 3,
        max_total_degree::Union{Int, Nothing} = nothing,
        cross_terms::Bool = true,
        train_ratio::Real = 0.8,
        reg::Real = 1.0,
    )
    n_steps = length(input)
    n_features = size(states, 1)
    size(states, 2) == n_steps || throw(
        DimensionMismatch(
            "states must have $n_steps columns (time steps), got $(size(states, 2))"
        )
    )
    _require_finite(input, "input")
    _require_finite(states, "states")
    max_delay >= 1 || throw(ArgumentError("max_delay must be >= 1, got $max_delay"))
    max_degree >= 1 ||
        throw(ArgumentError("max_degree must be >= 1, got $max_degree"))
    max_delay < n_steps || throw(
        ArgumentError("max_delay ($max_delay) must be less than signal length ($n_steps)")
    )

    max_sum_degree = something(max_total_degree, max_degree)
    max_sum_degree >= 1 ||
        throw(ArgumentError("max_total_degree must be >= 1, got $max_sum_degree"))

    work_type = float(promote_type(eltype(input), eltype(states), typeof(reg)))

    poly_cache = Matrix{Vector{work_type}}(undef, max_delay, max_degree)
    for delay in 1:max_delay
        delayed = @view input[(max_delay + 1 - delay):(n_steps - delay)]
        for degree in 1:max_degree
            poly_cache[delay, degree] = work_type[
                _normalized_legendre(degree, convert(work_type, value)) for
                    value in delayed
            ]
        end
    end

    basis_functions = _enumerate_basis_functions(
        max_delay, max_degree, max_sum_degree, cross_terms
    )

    valid = (max_delay + 1):n_steps
    n_valid = length(valid)
    design_matrix = Matrix{work_type}(undef, n_valid, n_features)
    copyto!(design_matrix, view(states, :, valid)')

    train_idx, test_idx = _train_test_split(n_valid, train_ratio; min_test = 3)
    design_train = view(design_matrix, train_idx, :)
    design_test = view(design_matrix, test_idx, :)
    n_test = length(test_idx)

    ridge = _ridge_factor(design_train; reg = convert(work_type, reg))

    results = Vector{
        NamedTuple{
            (:terms, :degree, :capacity),
            Tuple{Vector{Tuple{Int, Int}}, Int, work_type},
        },
    }()
    sizehint!(results, length(basis_functions))
    by_degree = Dict{Int, work_type}()
    by_delay = Dict{Int, work_type}()

    target = Vector{work_type}(undef, n_valid)
    prediction = Vector{work_type}(undef, n_test)

    @inbounds for terms in basis_functions
        total_degree = sum(degree for (_, degree) in terms)

        fill!(target, one(work_type))
        for (delay, degree) in terms
            target .*= poly_cache[delay, degree]
        end

        target_train = view(target, train_idx)
        target_test = view(target, test_idx)

        weights = _ridge_solve!(ridge, target_train)
        mul!(prediction, design_test, weights)

        cap = _ipc_capacity(target_test, prediction)

        push!(results, (terms = terms, degree = total_degree, capacity = cap))
        by_degree[total_degree] = get(by_degree, total_degree, zero(work_type)) + cap

        if length(terms) == 1
            delay = terms[1][1]
            by_delay[delay] = get(by_delay, delay, zero(work_type)) + cap
        end
    end

    total_cap = isempty(results) ? zero(work_type) : sum(entry.capacity for entry in results)
    linear_cap = get(by_degree, 1, zero(work_type))
    nonlinear_cap = total_cap - linear_cap

    return (
        total = total_cap,
        linear = linear_cap,
        nonlinear = nonlinear_cap,
        by_degree = by_degree,
        by_delay = by_delay,
        basis_capacities = results,
        theoretical_max = n_features,
    )
end

@inline function _legendre(degree::Int, value::Real)
    degree >= 0 ||
        throw(ArgumentError("Legendre polynomial degree must be non-negative, got $degree"))
    work_type = float(typeof(value))
    value_w = convert(work_type, value)
    degree == 0 && return one(work_type)
    degree == 1 && return value_w
    prev_poly, curr_poly = one(work_type), value_w
    @inbounds for idx in 1:(degree - 1)
        next_poly = (
            work_type(2 * idx + 1) * value_w * curr_poly - work_type(idx) * prev_poly
        ) / work_type(idx + 1)
        prev_poly, curr_poly = curr_poly, next_poly
    end
    return curr_poly
end

@inline function _normalized_legendre(degree::Int, value::Real)
    work_type = float(typeof(value))
    return _legendre(degree, value) * sqrt(work_type(2 * degree + 1) / work_type(2))
end

function _enumerate_basis_functions(
        max_delay::Int, max_degree::Int, max_total_degree::Int, cross_terms::Bool
    )
    basis = Vector{Vector{Tuple{Int, Int}}}()

    @inbounds for delay in 1:max_delay
        for degree in 1:max_degree
            push!(basis, [(delay, degree)])
        end
    end

    if cross_terms
        @inbounds for first_delay in 1:max_delay
            for second_delay in (first_delay + 1):max_delay
                for first_degree in 1:max_degree
                    for second_degree in 1:max_degree
                        first_degree + second_degree <= max_total_degree || continue
                        push!(
                            basis,
                            [(first_delay, first_degree), (second_delay, second_degree)],
                        )
                    end
                end
            end
        end
    end

    return basis
end

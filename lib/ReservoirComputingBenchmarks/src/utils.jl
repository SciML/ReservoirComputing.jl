struct _RidgeFactor{T <: AbstractFloat}
    factor::Cholesky{T, Matrix{T}}
    rhs_buf::Vector{T}
    weight_buf::Vector{T}
end

function _require_finite(values::AbstractArray, name::AbstractString)
    all(isfinite, values) ||
        throw(ArgumentError("$name must contain only finite values"))
    return nothing
end

function _require_matching_vectors(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(
        DimensionMismatch(
            "y_true has length $(length(y_true)), y_pred has length $(length(y_pred))"
        )
    )
    isempty(y_true) && throw(ArgumentError("Input vectors must be non-empty"))
    return nothing
end

function _ridge_factor(design_matrix::AbstractMatrix; reg::Real = 1.0)
    isfinite(reg) && reg >= 0 || throw(
        ArgumentError("Regularization coefficient must be finite and >= 0, got $reg")
    )
    work_type = float(promote_type(eltype(design_matrix), typeof(reg)))
    n_features = size(design_matrix, 2)
    n_features >= 1 || throw(
        ArgumentError("states must have at least 1 feature row, got $n_features")
    )
    reg_val = convert(work_type, reg)
    design_work = convert(Matrix{work_type}, design_matrix)
    gram = Matrix{work_type}(undef, n_features, n_features)
    mul!(gram, design_work', design_work)
    @inbounds for idx in 1:n_features
        gram[idx, idx] += reg_val
    end
    factor = try
        cholesky!(Symmetric(gram, :U))
    catch err
        err isa PosDefException || rethrow(err)
        throw(
            ArgumentError(
                "Cholesky factorization failed: X'X + reg * I is not positive definite. " *
                    "Increase reg or provide full-rank features."
            )
        )
    end
    rhs_buf = Vector{work_type}(undef, n_features)
    weight_buf = Vector{work_type}(undef, n_features)
    return _RidgeFactor(factor, rhs_buf, weight_buf)
end

function _ridge_solve!(
        ridge::_RidgeFactor{T},
        design_matrix::AbstractMatrix{T},
        target::AbstractVector{T},
    ) where {T <: AbstractFloat}
    mul!(ridge.rhs_buf, design_matrix', target)
    ldiv!(ridge.weight_buf, ridge.factor, ridge.rhs_buf)
    return ridge.weight_buf
end

function _ridge_solve(
        ridge::_RidgeFactor{T},
        design_matrix::AbstractMatrix{T},
        target::AbstractVector{T},
    ) where {T <: AbstractFloat}
    mul!(ridge.rhs_buf, design_matrix', target)
    return ridge.factor \ ridge.rhs_buf
end

function _ridge_regression(
        design_matrix::AbstractMatrix, target::AbstractVector; reg::Real = 1.0
    )
    isfinite(reg) && reg >= 0 || throw(
        ArgumentError("Regularization coefficient must be finite and >= 0, got $reg")
    )
    work_type = float(promote_type(eltype(design_matrix), eltype(target), typeof(reg)))
    design_work = convert(Matrix{work_type}, design_matrix)
    target_work = convert(Vector{work_type}, target)
    ridge = _ridge_factor(design_work; reg = convert(work_type, reg))
    return _ridge_solve(ridge, design_work, target_work)
end

function _squared_correlation(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    n_samples = length(y_true)
    n_samples >= 3 || throw(
        ArgumentError("Squared correlation requires at least 3 samples, got $n_samples")
    )
    _require_finite(y_true, "y_true")
    _require_finite(y_pred, "y_pred")
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    first_true = work_type(first(y_true))
    first_pred = work_type(first(y_pred))
    if all(val -> work_type(val) == first_true, y_true) ||
            all(val -> work_type(val) == first_pred, y_pred)
        @warn "Squared correlation is 0 for constant target or prediction."
        return zero(work_type)
    end
    mag_true = maximum(val -> abs(work_type(val)), y_true)
    mag_pred = maximum(val -> abs(work_type(val)), y_pred)
    if iszero(mag_true) || iszero(mag_pred)
        @warn "Squared correlation is 0 for constant target or prediction."
        return zero(work_type)
    end
    mean_true = sum(val -> work_type(val) / mag_true, y_true) / n_samples
    mean_pred = sum(val -> work_type(val) / mag_pred, y_pred) / n_samples
    scale_true = maximum(val -> abs(work_type(val) / mag_true - mean_true), y_true)
    scale_pred = maximum(val -> abs(work_type(val) / mag_pred - mean_pred), y_pred)
    if iszero(scale_true) || iszero(scale_pred)
        @warn "Squared correlation is 0 for constant target or prediction."
        return zero(work_type)
    end
    cross_sum = zero(work_type)
    true_sq = zero(work_type)
    pred_sq = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        true_dev = (work_type(y_true[idx]) / mag_true - mean_true) / scale_true
        pred_dev = (work_type(y_pred[idx]) / mag_pred - mean_pred) / scale_pred
        cross_sum += true_dev * pred_dev
        true_sq += true_dev * true_dev
        pred_sq += pred_dev * pred_dev
    end
    return clamp(
        (cross_sum * cross_sum) / (true_sq * pred_sq), zero(work_type), one(work_type)
    )
end

function _ipc_capacity(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    _require_finite(y_true, "y_true")
    _require_finite(y_pred, "y_pred")
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    scale = maximum(val -> abs(work_type(val)), y_true)
    if iszero(scale)
        @warn "IPC capacity is 0 for an identically zero basis target."
        return zero(work_type)
    end
    sse_scaled = zero(work_type)
    energy_scaled = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        true_scaled = work_type(y_true[idx]) / scale
        diff_scaled = (work_type(y_true[idx]) - work_type(y_pred[idx])) / scale
        sse_scaled += diff_scaled * diff_scaled
        energy_scaled += true_scaled * true_scaled
    end
    return one(work_type) - sse_scaled / energy_scaled
end

function _nmse(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    if !all(isfinite, y_true) || !all(isfinite, y_pred)
        return work_type(NaN)
    end
    n_samples = length(y_true)
    if n_samples < 2
        @warn "NMSE is undefined for fewer than 2 samples."
        return work_type(NaN)
    end
    first_true = work_type(first(y_true))
    if all(val -> work_type(val) == first_true, y_true)
        @warn "NMSE: target variance is zero. NMSE is undefined for constant targets."
        return work_type(NaN)
    end
    mag = maximum(val -> abs(work_type(val)), y_true)
    if iszero(mag)
        @warn "NMSE: target variance is zero. NMSE is undefined for constant targets."
        return work_type(NaN)
    end
    mean_scaled = sum(val -> work_type(val) / mag, y_true) / n_samples
    rel_scale = maximum(val -> abs(work_type(val) / mag - mean_scaled), y_true)
    if iszero(rel_scale)
        @warn "NMSE: target variance is zero. NMSE is undefined for constant targets."
        return work_type(NaN)
    end
    sse_scaled = zero(work_type)
    var_scaled = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        true_scaled = work_type(y_true[idx]) / mag
        pred_scaled = work_type(y_pred[idx]) / mag
        diff_scaled = (true_scaled - pred_scaled) / rel_scale
        dev_scaled = (true_scaled - mean_scaled) / rel_scale
        sse_scaled += diff_scaled * diff_scaled
        var_scaled += dev_scaled * dev_scaled
    end
    return (sse_scaled / n_samples) / (var_scaled / (n_samples - 1))
end

function _train_test_split(n_samples::Int, train_ratio::Real; min_test::Int = 1)
    isfinite(train_ratio) && 0 < train_ratio < 1 ||
        throw(ArgumentError("train_ratio must be in (0, 1), got $train_ratio"))
    split = floor(Int, n_samples * train_ratio)
    split >= 1 || throw(
        ArgumentError(
            "Training set is empty (n=$n_samples, train_ratio=$train_ratio). Provide more data."
        )
    )
    n_samples - split >= min_test || throw(
        ArgumentError(
            "Test set needs at least $min_test samples, got $(n_samples - split) " *
                "(n=$n_samples, train_ratio=$train_ratio). Reduce train_ratio or provide more data."
        )
    )
    return 1:split, (split + 1):n_samples
end

function _normalize(
        values::AbstractVector,
        target_lo::Real,
        target_hi::Real;
        input_bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
    )
    source_lo, source_hi = if input_bounds === nothing
        extrema(values)
    else
        bounds_lo, bounds_hi = input_bounds
        isfinite(bounds_lo) && isfinite(bounds_hi) && bounds_lo <= bounds_hi || throw(
            ArgumentError(
                "input_bounds must be finite with lower <= upper, got $input_bounds"
            )
        )
        bounds_lo, bounds_hi
    end
    work_type = float(
        promote_type(
            eltype(values),
            typeof(target_lo),
            typeof(target_hi),
            typeof(source_lo),
            typeof(source_hi),
        )
    )
    target_lo_c = convert(work_type, target_lo)
    target_hi_c = convert(work_type, target_hi)
    source_lo_c = convert(work_type, source_lo)
    source_hi_c = convert(work_type, source_hi)
    if source_lo_c == source_hi_c
        return fill(target_lo_c, length(values))
    end
    scale = (target_hi_c - target_lo_c) / (source_hi_c - source_lo_c)
    return @. (work_type(values) - source_lo_c) * scale + target_lo_c
end

@doc raw"""
    nmse(y_true, y_pred)

Normalized Mean Squared Error: ``\text{mean}((y_\text{true} - y_\text{pred})^2) / \text{var}(y_\text{true})``.

Computed in scale-invariant floating-point arithmetic. Returns `NaN` with a
warning when `y_true` is constant or has fewer than 2 samples, and `NaN`
without a warning when either input contains nonfinite values.
"""
function nmse(y_true::AbstractVector, y_pred::AbstractVector)
    return _nmse(y_true, y_pred)
end

@doc raw"""
    rnmse(y_true, y_pred)

Root Normalized Mean Squared Error: ``\sqrt{\text{nmse}(y_\text{true}, y_\text{pred})}``.

Returns `NaN` when [`nmse`](@ref) returns `NaN`, and `0` if numerical rounding
produces a negative value.
"""
function rnmse(y_true::AbstractVector, y_pred::AbstractVector)
    nmse_val = nmse(y_true, y_pred)
    isnan(nmse_val) && return nmse_val
    return nmse_val < 0 ? zero(nmse_val) : sqrt(nmse_val)
end

@doc raw"""
    mse(y_true, y_pred)

Mean Squared Error: ``\text{mean}((y_\text{true} - y_\text{pred})^2)``.

Accumulates squared residuals in floating-point arithmetic derived from the
input element types. Throws `DimensionMismatch` on unequal lengths and
`ArgumentError` on empty vectors.
"""
function mse(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    total = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        diff = work_type(y_true[idx]) - work_type(y_pred[idx])
        total += diff * diff
    end
    return total / length(y_true)
end

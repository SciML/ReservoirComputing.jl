@doc raw"""
    predict(rc, steps::Integer, ps, st; initialdata)
    predict(rc, data::AbstractMatrix, ps, st; initial_feedback=nothing)

Run the model either in (1) closed-loop (auto-regressive) mode for a fixed number
of steps, or in (2) teacher-forced (point-by-point) mode over a given input
sequence.

## 1) Auto-regressive rollout

**Behavior**

- Rolls the model forward for `steps` time steps.
- At each step, the model’s output becomes the next input.

### Arguments

- `rc`: The reservoir chain / model.
- `steps`: Number of time steps to generate.
- `ps`: Model parameters.
- `st`: Model states.

### Keyword Arguments

- `initialdata`: Column vector used as the first input. Required keyword argument.

### Returns

- `output`: Generated outputs of shape `(out_dims, steps)`.
- `st`: Final model state after `steps` steps.

### Throws

- `ArgumentError`: If `steps < 1`.
- `DimensionMismatch`: If a model output cannot be fed back as the next input.


## 2) Teacher-forced / point-by-point

- Feeds each column of `data` as input; the model state is threaded across time,
  and an output is produced for each input column.
- For [`ESN`](@ref) and [`ReservoirComputer`](@ref) with output feedback
  (`use_feedback=true`), previous model outputs are fed back through `W_fb`. Pass
  `(data, teacher_data)` to teacher-force that feedback instead.

### Arguments

- `rc`: The reservoir chain / model.
- `data`: Input sequence of shape `(in_dims, T)` (columns are time), or
  `(data, teacher_data)` when forcing output feedback.
- `ps`: Model parameters.
- `st`: Model states.

### Keyword Arguments

- `initial_feedback`: Output fed back at the first column, for models with output
  feedback. Pass the last target or last prediction to continue a sequence.
  Default: zeros.

### Returns

- `output`: Outputs for each input column, shape `(out_dims, T)`.
- `st`: Updated final model states.
"""
function predict(
        rc::AbstractLuxLayer,
        steps::Integer, ps, st; initialdata::AbstractVector
    )
    return __autoregressive_predict(rc, steps, ps, st, initialdata)
end

function __require_closed_loop_dimension(output, input_length::Integer, step::Integer)
    output_length = length(output)
    output_length == input_length || throw(
        DimensionMismatch(
            "autoregressive predict requires each output to have length $input_length " *
                "so it can be used as the next input; step $step produced length " *
                "$output_length"
        )
    )
    return nothing
end

function __autoregressive_predict(rc, steps::Integer, ps, st, initialdata::AbstractVector)
    steps ≥ 1 || throw(ArgumentError("steps must be ≥ 1, got $steps"))
    input_length = length(initialdata)
    current_output, st = apply(rc, initialdata, ps, st)
    __require_closed_loop_dimension(current_output, input_length, 1)

    outputs = similar(current_output, length(current_output), steps)
    outputs[:, 1] .= current_output
    for step in 2:steps
        current_output, st = apply(rc, current_output, ps, st)
        __require_closed_loop_dimension(current_output, input_length, step)
        outputs[:, step] .= current_output
    end
    return outputs, st
end

function __teacher_forced_predict(rc, data::AbstractMatrix, input_cols, ps, st)
    __require_nonempty_data(data, "predict")
    first_col, cursor = iterate(input_cols)
    current_output, st = apply(rc, first_col, ps, st)
    outputs = similar(current_output, length(current_output), size(data, 2))
    outputs[:, 1] .= current_output
    for (idx, input_col) in enumerate(Iterators.rest(input_cols, cursor))
        current_output, st = apply(rc, input_col, ps, st)
        outputs[:, idx + 1] .= current_output
    end
    return outputs, st
end

function predict(rc::AbstractLuxLayer, data::AbstractMatrix, ps, st)
    input_cols = (data[:, t] for t in axes(data, 2))
    return __teacher_forced_predict(rc, data, input_cols, ps, st)
end

function predict(
        rc::AbstractReservoirComputer, steps::Integer, ps, st;
        initialdata::AbstractVector
    )
    res = hasfield(typeof(rc), :reservoir) ? rc.reservoir : nothing
    return __predict(res, rc, steps, ps, st; initialdata = initialdata)
end

function predict(
        rc::AbstractReservoirComputer, data::AbstractMatrix, ps, st;
        initial_feedback::Union{Nothing, AbstractVector} = nothing
    )
    __has_output_feedback(rc) &&
        return __driven_feedback_predict(rc, data, ps, st, initial_feedback)
    initial_feedback === nothing || throw(
        ArgumentError("initial_feedback requires a model with output feedback")
    )
    res = hasfield(typeof(rc), :reservoir) ? rc.reservoir : nothing
    return __predict(res, rc, data, ps, st)
end

function __require_feedback_output_dimension(output, feedback_dims::Integer, step::Integer)
    output_length = length(output)
    output_length == feedback_dims || throw(
        DimensionMismatch(
            "output feedback requires each output to have length $feedback_dims " *
                "to match feedback_dims; step $step produced length $output_length"
        )
    )
    return nothing
end

function __initial_feedback(::Nothing, data::AbstractMatrix, feedback_dims::Integer)
    return fill!(similar(data, feedback_dims), zero(eltype(data)))
end

function __initial_feedback(
        initial_feedback::AbstractVector, ::AbstractMatrix, feedback_dims::Integer
    )
    length(initial_feedback) == feedback_dims || throw(
        DimensionMismatch(
            "initial_feedback has length $(length(initial_feedback)), expected " *
                "feedback_dims=$feedback_dims"
        )
    )
    return initial_feedback
end

function __predict_feedback_teacher(rc, input_data, teacher_data, ps, st)
    __validate_feedback_data(rc, input_data, teacher_data, "predict")
    return __teacher_forced_predict(
        rc, input_data, zip(eachcol(input_data), eachcol(teacher_data)), ps, st
    )
end

function __driven_feedback_predict(rc, data::AbstractMatrix, ps, st, initial_feedback)
    __require_nonempty_data(data, "predict")
    feedback_dims = Int(__reservoir_cell(rc).feedback_dims)
    feedback = __initial_feedback(initial_feedback, data, feedback_dims)
    input_cols = eachcol(data)
    current_output, st = apply(rc, (first(input_cols), feedback), ps, st)
    __require_feedback_output_dimension(current_output, feedback_dims, 1)
    outputs = similar(current_output, length(current_output), size(data, 2))
    outputs[:, 1] .= current_output
    for (idx, input_col) in Iterators.drop(enumerate(input_cols), 1)
        current_output, st = apply(rc, (input_col, vec(current_output)), ps, st)
        __require_feedback_output_dimension(current_output, feedback_dims, idx)
        outputs[:, idx] .= current_output
    end
    return outputs, st
end

function predict(
        rc::ReservoirComputer,
        (input_data, teacher_data)::Tuple{<:AbstractMatrix, <:AbstractMatrix},
        ps, st
    )
    return __predict_feedback_teacher(rc, input_data, teacher_data, ps, st)
end

function predict(
        ::ReservoirChain, ::Tuple{<:AbstractMatrix, <:AbstractMatrix}, _, _
    )
    throw(
        ArgumentError(
            "ReservoirChain does not support output feedback; use ESN or ReservoirComputer"
        )
    )
end

function __predict(
        ::AbstractSciMLProblemReservoir,
        ::AbstractReservoirComputer, ::Integer, ::Any, ::Any;
        initialdata::AbstractVector
    )
    return error(
        "Autoregressive `predict(rc, steps, ps, st; initialdata)` for a " *
            "`SciMLProblemReservoir` requires the `RCODEReservoirExt` extension. " *
            "Load `DataInterpolations` (plus an OrdinaryDiffEq " *
            "solver package — `OrdinaryDiffEqTsit5`, `OrdinaryDiffEq`, …) to enable it."
    )
end

function __predict(
        ::AbstractSciMLProblemReservoir,
        ::AbstractReservoirComputer, ::AbstractMatrix, ::Any, ::Any
    )
    return error(
        "Teacher-forced `predict(rc, data, ps, st)` for a " *
            "`SciMLProblemReservoir` requires the `RCODEReservoirExt` extension. " *
            "Load `DataInterpolations` (plus an OrdinaryDiffEq " *
            "solver package — `OrdinaryDiffEqTsit5`, `OrdinaryDiffEq`, …) to enable it."
    )
end

function __predict(
        ::Any, rc::AbstractReservoirComputer, steps::Integer, ps, st;
        initialdata::AbstractVector
    )
    __has_output_feedback(rc) && throw(
        ArgumentError(
            "autoregressive predict is not defined for models with output " *
                "feedback; use predict(rc, data, ps, st) with a driving input"
        )
    )
    return __autoregressive_predict(rc, steps, ps, st, initialdata)
end

function __predict(::Any, rc::AbstractReservoirComputer, data::AbstractMatrix, ps, st)
    return __teacher_forced_predict(rc, data, eachcol(data), ps, st)
end

# Training Reservoir Computing Models

Training an RC model means fitting the readout. The default objective is ridge
regression; other linear and SVM objectives are available through extensions.

## Ridge regression

```@example training
using ReservoirComputing
using LuxCore: setup
using Random
Random.seed!(42)
rng = MersenneTwister(42)

input_data = rand(Float32, 3, 100)
target_data = rand(Float32, 5, 100)

model = ESN(3, 100, 5)
ps, st = setup(rng, model)
ps, st = train(model, input_data, target_data, ps, st;
    objective = RidgeRegression(),
    solver = QRFactorization())
```

`objective` chooses what to fit (here ridge). `solver` chooses how to solve it;
omitting `solver` uses `QRFactorization()`, the QR algorithm of
[LinearSolve.jl](https://docs.sciml.ai/LinearSolve/stable/solvers/solvers/), which
ReservoirComputing reexports.

```@example training
ps, st = train(model, input_data, target_data, ps, st;
    objective = RidgeRegression())
```

## Changing the ridge solver

Other [LinearSolve.jl](https://github.com/SciML/LinearSolve.jl) algorithms:

```@example training
using LinearSolve

ps, st = train(model, input_data, target_data, ps, st;
    objective = RidgeRegression(),
    solver = SVDFactorization())
```

Legacy built-in path:

```@example training
ps, st = train(model, input_data, target_data, ps, st;
    objective = RidgeRegression(),
    solver = QRSolver())
```

See LinearSolve's
[solver list](https://docs.sciml.ai/LinearSolve/stable/solvers/solvers/).

## Other linear objectives

[MLJLinearModels.jl](https://github.com/JuliaAI/MLJLinearModels.jl) provides
additional regressors (lasso, elastic net, …).

!!! warn

    MLJLinearModels currently supports `Float64` only.

```@example training
using MLJLinearModels

ps, st = train(model, input_data, target_data, ps, st;
    objective = LassoRegression(fit_intercept = false),
    solver = ProxGrad())
```

See MLJLinearModels
[models](https://juliaai.github.io/MLJLinearModels.jl/stable/models/) and
[solvers](https://juliaai.github.io/MLJLinearModels.jl/stable/solvers/). Not
every solver works with every model. MLJ also exports a type named
`RidgeRegression`; write `MLJLinearModels.RidgeRegression` when both packages
are loaded.

!!! note

    Only regressors with `fit_intercept=false` are supported for now.

## Extending readout fitting

Package extensions can support another training objective by defining:

```julia
ReservoirComputing.__fit_readout(
    objective::MyObjective,
    states::AbstractMatrix,
    target_data::AbstractMatrix;
    solver = nothing,
    kwargs...,
)
```

The columns of `states` and `target_data` are aligned training samples. A
matrix-valued result must have size `(n_outputs, n_features)` and is installed
in the first trainable layer of the chain: a standard linear readout, or a
custom [`ReservoirComputing.AbstractReservoirTrainableLayer`](@ref) whose parameters
have a `weight` matrix of that size. If the first trainable layer is a standard
linear readout, later linear readouts also receive the matrix when it matches
their incoming feature count and output dimension. Downstream SVM readouts
must already have fitted models when the backend returns a matrix.

Backends that return another fitted object must also implement
`ReservoirComputing.addreadout!` for compatible model and readout types.

The model-level [`train`](@ref) function omits the `solver` keyword when the
user supplies `solver=nothing`; otherwise it forwards the solver together with
any additional keywords. Extension methods should reject unsupported solvers
and keywords with an `ArgumentError`.

`__fit_readout` and `addreadout!` are internal package extension hooks. Their
signatures and behavior may change before version 1.0.

## Support Vector Regression

ReservoirComputing.jl also allows users to train RC models with support vector regression
through [LIBSVM.jl](https://github.com/JuliaML/LIBSVM.jl). However, the majority of builtin
models in the library uses a [`LinearReadout`](@ref) by default, which can only be trained with
linear regression. In  order to use support vector regression, one needs to build a model
with [`SVMReadout`](@ref). Load LIBSVM.jl with `import LIBSVM` rather than `using LIBSVM`:
LIBSVM exports its own `predict`, which makes ReservoirComputing's [`predict`](@ref)
ambiguous when both packages are brought in with `using`.

```@example training
import LIBSVM

model = ReservoirComputer(
    StatefulLayer(ESNCell(3=>100)),
    SVMReadout(100=>5)
)

ps, st = setup(rng, model)
```

We can now train our new `model` similarly to before:

```@example training
ps, st = train(model, input_data, target_data, ps, st;
    objective = LIBSVM.EpsilonSVR())
```

The SVR hyperparameters belong to the LIBSVM objective passed to `train`, for example
`LIBSVM.EpsilonSVR(cost = 10.0, epsilon = 0.01)`; `SVMReadout` itself takes only the
dimensions and `include_collect`.

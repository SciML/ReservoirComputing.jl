using Test
using Random
using ReservoirComputing
using LuxCore: setup
import LuxCore
using LinearAlgebra: I
using ConcreteStructs: @concrete
using MLJLinearModels
using LIBSVM

# Model-level `train` with optional training backends (#473).

@testset "train model-level: MLJ ridge" begin
    rng = MersenneTwister(11)
    in_dims, res_dims, out_dims = 3, 12, 2
    n_steps = 40
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = randn(rng, Float64, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)

    regressor = MLJLinearModels.RidgeRegression(1.0e-3; fit_intercept = false)
    ps_trained, st_trained = train(
        model, train_data, target_data, ps, st;
        objective = regressor,
    )

    @test haskey(ps_trained.readout, :weight)
    @test size(ps_trained.readout.weight) == (out_dims, res_dims)
    @test all(isfinite, ps_trained.readout.weight)

    prediction, _ = model(train_data[:, end], ps_trained, st_trained)
    @test size(prediction) == (out_dims, 1)
    @test all(isfinite, prediction)
end

@testset "train model-level: MLJ fit_intercept=true rejected" begin
    rng = MersenneTwister(13)
    in_dims, res_dims, out_dims = 2, 12, 1
    n_steps = 30
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = randn(rng, Float64, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)

    regressor = MLJLinearModels.RidgeRegression(1.0e-2; fit_intercept = true)
    @test_throws ArgumentError train(
        model, train_data, target_data, ps, st;
        objective = regressor,
    )
end

@testset "train model-level: MLJ washout and return_states" begin
    rng = MersenneTwister(17)
    in_dims, res_dims, out_dims = 3, 12, 2
    n_steps = 35
    washout = 5
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = randn(rng, Float64, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)

    regressor = LassoRegression(1.0e-2; fit_intercept = false)
    (ps_trained, _), states = train(
        model, train_data, target_data, ps, st;
        objective = regressor,
        washout = washout,
        return_states = true,
    )

    @test size(states) == (res_dims, n_steps - washout)
    @test size(ps_trained.readout.weight) == (out_dims, res_dims)
    @test all(isfinite, ps_trained.readout.weight)
end

@testset "train model-level: negative washout is rejected by MLJ and LIBSVM" begin
    rng = MersenneTwister(31)
    X = randn(rng, Float64, 2, 40)
    Y = randn(rng, Float64, 1, 40)
    esn = ESN(2, 12, 1)
    ps, st = setup(rng, esn)
    @test_throws ArgumentError train(
        esn, X, Y, ps, st;
        objective = MLJLinearModels.RidgeRegression(1.0e-3; fit_intercept = false),
        washout = -1,
    )
    svesm = SVESM(2, 12, 1, tanh)
    ps2, st2 = setup(rng, svesm)
    @test_throws ArgumentError train(
        svesm, X, Y, ps2, st2; objective = NuSVR(), washout = -1
    )
end

@testset "train model-level: MLJ solver kwarg reaches fit" begin
    rng = MersenneTwister(19)
    in_dims, res_dims, out_dims = 2, 12, 1
    n_steps = 40
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = randn(rng, Float64, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)

    regressor = LassoRegression(1.0e-2; fit_intercept = false)
    ps_trained, _ = train(
        model, train_data, target_data, ps, st;
        objective = regressor,
        solver = ProxGrad(),
    )

    @test size(ps_trained.readout.weight) == (out_dims, res_dims)
    @test all(isfinite, ps_trained.readout.weight)
end

@testset "train model-level: LIBSVM single-output SVESM" begin
    rng = MersenneTwister(23)
    in_dims, res_dims, out_dims = 1, 20, 1
    n_steps = 80
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = sin.(cumsum(train_data; dims = 2))

    model = SVESM(in_dims, res_dims, out_dims, tanh)
    ps, st = setup(rng, model)

    svr = EpsilonSVR(cost = 10.0, epsilon = 0.01)
    ps_trained, st_trained = train(
        model, train_data, target_data, ps, st;
        objective = svr,
    )

    @test haskey(ps_trained.readout, :models)
    prediction, _ = model(train_data[:, end], ps_trained, st_trained)
    @test length(prediction) == out_dims
    @test all(isfinite, prediction)
end

@testset "train model-level: LIBSVM multi-output and washout" begin
    rng = MersenneTwister(29)
    in_dims, res_dims, out_dims = 2, 16, 2
    n_steps = 60
    washout = 4
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = vcat(sum(train_data; dims = 1), prod(train_data; dims = 1))

    model = SVESM(in_dims, res_dims, out_dims, tanh)
    ps, st = setup(rng, model)

    svr = NuSVR()
    (ps_trained, _), states = train(
        model, train_data, target_data, ps, st;
        objective = svr,
        washout = washout,
        return_states = true,
    )

    @test size(states) == (res_dims, n_steps - washout)
    @test haskey(ps_trained.readout, :models)
    @test ps_trained.readout.models isa AbstractVector
    @test length(ps_trained.readout.models) == out_dims
end

@testset "train model-level: LIBSVM rejects LinearSolve solver kwarg" begin
    rng = MersenneTwister(31)
    in_dims, res_dims, out_dims = 1, 16, 1
    n_steps = 50
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = randn(rng, Float64, out_dims, n_steps)

    model = SVESM(in_dims, res_dims, out_dims, tanh)
    ps, st = setup(rng, model)

    svr = EpsilonSVR()
    @test_throws ArgumentError train(
        model, train_data, target_data, ps, st;
        objective = svr,
        solver = QRFactorization(),
    )
end

@testset "train model-level: LIBSVM solver=nothing is fine" begin
    rng = MersenneTwister(37)
    in_dims, res_dims, out_dims = 1, 16, 1
    n_steps = 50
    train_data = randn(rng, Float64, in_dims, n_steps)
    target_data = randn(rng, Float64, out_dims, n_steps)

    model = SVESM(in_dims, res_dims, out_dims, tanh)
    ps, st = setup(rng, model)

    svr = EpsilonSVR()
    ps_trained, _ = train(
        model, train_data, target_data, ps, st;
        objective = svr,
        solver = nothing,
    )
    @test haskey(ps_trained.readout, :models)
end

@testset "objective-level MLJ train remains available during deprecation" begin
    states = Float64[
        1 2 3 4 5
        2 1 0 -1 -2
        1 1 1 1 1
    ]
    targets = Float64[
        2 4 6 8 10
        1 0 -1 -2 -3
    ]
    regressor = MLJLinearModels.LinearRegression(fit_intercept = false)

    expected = ReservoirComputing.__fit_readout(regressor, states, targets)
    result = @test_deprecated train(regressor, states, targets)
    @test result ≈ expected
end

@testset "objective-level LIBSVM train remains available during deprecation" begin
    rng = MersenneTwister(41)
    states = randn(rng, Float64, 2, 30)
    targets = reshape(2 .* states[1, :] .- states[2, :], 1, :)

    fitted_model = @test_deprecated train(NuSVR(), states, targets; solver = nothing)
    prediction = LIBSVM.predict(fitted_model, permutedims(states))
    @test length(prediction) == size(states, 2)
    @test all(isfinite, prediction)
end

@concrete struct CustomSVMMatrixReadout <: ReservoirComputing.AbstractReservoirTrainableLayer end

function LuxCore.initialparameters(::AbstractRNG, ::CustomSVMMatrixReadout)
    return (; weight = Matrix{Float64}(I, 2, 2))
end

LuxCore.initialstates(::AbstractRNG, ::CustomSVMMatrixReadout) = NamedTuple()
(::CustomSVMMatrixReadout)(x, ps, st) = ps.weight * x, st

@testset "train model-level: custom readouts with LIBSVM" begin
    @testset "train model-level: LIBSVM validates downstream model counts" begin
        rng = MersenneTwister(43)
        x = [1.0 0.0 -1.0 0.0; 0.0 1.0 0.0 -1.0]
        rc = ReservoirChain(CustomSVMMatrixReadout(), SVMReadout(2 => 2))
        ps, st = setup(rng, rc)
        @test_throws DimensionMismatch train(
            rc, x, x[1:1, :], ps, st; objective = EpsilonSVR()
        )
        @test_throws DimensionMismatch train(
            rc, x, vcat(x, x[1:1, :]), ps, st; objective = EpsilonSVR()
        )
        ps2, st2 = train(rc, x, x, ps, st; objective = EpsilonSVR())
        @test length(first(rc(x[:, end], ps2, st2))) == 2
        @test ps2.layer_1 === ps.layer_1

        scalar_rc = ReservoirChain(CustomSVMMatrixReadout(), SVMReadout(2 => 1))
        scalar_ps, scalar_st = setup(rng, scalar_rc)
        scalar_ps2, scalar_st2 = train(
            scalar_rc, x, x[1:1, :], scalar_ps, scalar_st; objective = EpsilonSVR()
        )
        @test length(first(scalar_rc(x[:, end], scalar_ps2, scalar_st2))) == 1

        mixed_rc = ReservoirChain(
            CustomSVMMatrixReadout(), SVMReadout(2 => 2), SVMReadout(2 => 1)
        )
        mixed_ps, mixed_st = setup(rng, mixed_rc)
        @test_throws DimensionMismatch train(
            mixed_rc, x, x, mixed_ps, mixed_st; objective = EpsilonSVR()
        )
    end

    @testset "train model-level: ridge preserves prefit downstream LIBSVM" begin
        rng = MersenneTwister(47)
        x = [1.0 0.0 -1.0 0.0; 0.0 1.0 0.0 -1.0]
        target = [2.0 0.0; 0.0 3.0]
        svm = ReservoirChain(SVMReadout(2 => 2))
        svm_ps, svm_st = setup(rng, svm)
        fitted_ps, _ = train(svm, x, x, svm_ps, svm_st; objective = EpsilonSVR())
        @test_throws ArgumentError train(svm, x, x, svm_ps, svm_st)

        rc = ReservoirChain(CustomSVMMatrixReadout(), SVMReadout(2 => 2))
        ps, st = setup(rng, rc)
        @test_throws ArgumentError train(rc, x, target * x, ps, st)
        ps = merge(ps, (; layer_3 = last(fitted_ps)))
        @test length(first(rc(x[:, end], ps, st))) == 2
        ps2, st2 = train(rc, x, target * x, ps, st)
        @test ps2.layer_1.weight ≈ target
        @test ps2.layer_3 === ps.layer_3
        @test ps2.layer_3.models === ps.layer_3.models
        @test length(first(rc(x[:, end], ps2, st2))) == 2
    end
end

@testset "ridge requires fitted downstream SVM models after a linear readout" begin
    rng = MersenneTwister(42)
    x = [1.0 0.0 -1.0 0.0; 0.0 1.0 0.0 -1.0]
    weight = [2.0 0.0; 0.0 3.0]
    held_out = [0.25, -0.75]
    rc = ReservoirChain(LinearReadout(2 => 2), SVMReadout(2 => 2))
    ps, st = setup(rng, rc)
    @test_throws ArgumentError train(rc, x, weight * x, ps, st)

    svm = ReservoirChain(SVMReadout(2 => 2))
    svm_ps, svm_st = setup(rng, svm)
    objective = EpsilonSVR(kernel = LIBSVM.Kernel.Linear, epsilon = 0.0, tolerance = 1.0e-8)
    fitted_ps, _ = train(svm, x, x, svm_ps, svm_st; objective)
    ps = merge(ps, (; layer_4 = last(fitted_ps)))

    ps2, st2 = train(rc, x, weight * x, ps, st)
    @test ps2.layer_2.weight ≈ weight
    @test last(ps2).models === last(fitted_ps).models
    @test first(rc(held_out, ps2, st2)) ≈ weight * held_out
end

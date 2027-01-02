using Test
using Random
using LinearAlgebra
using ReservoirComputing
using LuxCore: setup

@testset "addreadout! validates parameter structure" begin
    rng = MersenneTwister(901)

    model = ESN(2, 4, 1)
    invalid_ps = (; reservoir = NamedTuple(), state_modifiers = ())
    @test_throws ArgumentError ReservoirComputing.addreadout!(
        model, zeros(Float32, 1, 4), invalid_ps, NamedTuple()
    )

    chain = ReservoirChain(Collect(), LinearReadout(2 => 1))
    chain_ps, chain_st = setup(rng, chain)
    invalid_chain_ps = NamedTuple{(:layer_1,)}((chain_ps.layer_1,))
    @test_throws ArgumentError ReservoirComputing.addreadout!(
        chain, zeros(Float32, 1, 2), invalid_chain_ps, chain_st
    )
end

@testset "train model-level smoke" begin
    rng = MersenneTwister(42)
    in_dims, res_dims, out_dims = 3, 12, 2
    n_steps = 35
    train_data = randn(rng, Float32, in_dims, n_steps)
    target_data = randn(rng, Float32, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)

    ps_new, st_new = train(
        model, train_data, target_data, ps, st;
        objective = RidgeRegression(1.0e-3),
    )

    @test size(ps_new.readout.weight) == (out_dims, res_dims)
    @test all(isfinite, ps_new.readout.weight)
end

@testset "train model-level: objective and solver kwargs" begin
    rng = MersenneTwister(7)
    in_dims, res_dims, out_dims = 3, 10, 2
    n_steps = 30
    train_data = randn(rng, Float32, in_dims, n_steps)
    target_data = randn(rng, Float32, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)
    regularization = 1.0e-3

    ps_default, _ = train(
        model, train_data, target_data, ps, st;
        objective = RidgeRegression(regularization),
    )
    ps_ls, _ = train(
        model, train_data, target_data, ps, st;
        objective = RidgeRegression(regularization),
        solver = QRFactorization(),
    )
    ps_legacy, _ = train(
        model, train_data, target_data, ps, st;
        objective = RidgeRegression(regularization),
        solver = QRSolver(),
    )

    @test ps_default.readout.weight == ps_ls.readout.weight
    @test size(ps_ls.readout.weight) == (out_dims, res_dims)
    @test ps_default.readout.weight ≈ ps_legacy.readout.weight rtol = 1.0e-3
end

@testset "train model-level: washout and return_states" begin
    rng = MersenneTwister(11)
    in_dims, res_dims, out_dims = 3, 12, 2
    n_steps = 25
    washout = 4
    train_data = randn(rng, Float32, in_dims, n_steps)
    target_data = randn(rng, Float32, out_dims, n_steps)

    model = ESN(in_dims, res_dims, out_dims)
    ps, st = setup(rng, model)

    (ps_trained, st_trained), states = train(
        model, train_data, target_data, ps, st;
        objective = RidgeRegression(1.0e-4),
        washout = washout,
        return_states = true,
    )

    @test size(states) == (res_dims, n_steps - washout)
    @test size(ps_trained.readout.weight) == (out_dims, res_dims)
    @test all(isfinite, ps_trained.readout.weight)
end

@testset "train feature-level: solver nothing equals QRFactorization" begin
    rng = MersenneTwister(23)
    n_features, n_samples, n_outputs = 5, 40, 2
    states = randn(rng, Float64, n_features, n_samples)
    targets = randn(rng, Float64, n_outputs, n_samples)
    regularization = 1.0e-2

    weights_default = ReservoirComputing.__fit_readout(
        RidgeRegression(regularization), states, targets
    )
    weights_nothing = ReservoirComputing.__fit_readout(
        RidgeRegression(regularization), states, targets; solver = nothing
    )
    weights_ls = ReservoirComputing.__fit_readout(
        RidgeRegression(regularization), states, targets; solver = QRFactorization()
    )

    @test weights_default == weights_nothing
    @test weights_default == weights_ls
    @test size(weights_default) == (n_outputs, n_features)
end

@testset "ESN output feedback: train, collectstates, predict" begin
    rng = MersenneTwister(42)
    eye32(m, n) = Matrix{Float32}(I, m, n)
    init_eye = (rng, m, n) -> eye32(m, n)
    init_zero = (rng, m, n) -> zeros(Float32, m, n)
    init_state0(rng, m, batch_size) =
        batch_size == 1 ? zeros(Float32, m) : zeros(Float32, m, batch_size)

    model = ESN(
        3, 3, 3, identity;
        use_feedback = true,
        use_bias = false,
        leak_coefficient = 1.0,
        init_input = init_eye,
        init_reservoir = init_zero,
        init_feedback = init_eye,
        init_state = init_state0,
    )
    ps, st = setup(rng, model)
    @test size(ps.reservoir.feedback_matrix) == (3, 3)
    ps = merge(ps, (readout = (; weight = eye32(3, 3)),))

    input_data = Float32[1 0 0; 0 1 0; 0 0 1]
    teacher_zero = zeros(Float32, 3, 3)
    teacher_shift = Float32[0 1 0; 0 0 1; 0 0 0]

    @test_throws ArgumentError collectstates(model, input_data, ps, st)
    states_tf, _ = collectstates(model, (input_data, teacher_zero), ps, st)
    @test states_tf ≈ input_data

    driven_out, _ = predict(model, input_data, ps, st)
    @test driven_out ≈ Float32[1 1 1; 0 1 1; 0 0 1]

    forced_out, _ = predict(model, (input_data, teacher_zero), ps, st)
    @test forced_out ≈ input_data

    @test_throws ArgumentError predict(model, 3, ps, st; initialdata = input_data[:, 1])

    ps_auto, _ = train(
        model, input_data, input_data, ps, st;
        objective = RidgeRegression(0.0),
    )
    ps_explicit, _ = train(
        model, (input_data, teacher_shift), input_data, ps, st;
        objective = RidgeRegression(0.0),
    )
    @test ps_auto.readout.weight ≈ ps_explicit.readout.weight

    (ps_wo, _), states_wo = train(
        model, input_data, input_data, ps, st;
        objective = RidgeRegression(0.0), washout = 1, return_states = true,
    )
    @test size(states_wo) == (3, 2)
    @test size(ps_wo.readout.weight) == (3, 3)

    plain = ESN(3, 12, 2)
    ps_plain, st_plain = setup(MersenneTwister(42), plain)
    @test_throws ArgumentError train(
        plain, (input_data, teacher_zero), randn(Float32, 2, 3), ps_plain, st_plain
    )
    @test_throws ArgumentError predict(
        plain, (input_data, teacher_zero), ps_plain, st_plain
    )
end

@testset "ESN output feedback: continuing a driven prediction" begin
    ones_init(rng, dims...) = ones(Float32, dims...)
    zeros_init(rng, dims...) = zeros(Float32, dims...)
    model = ESN(
        1, 1, 1, identity;
        use_feedback = true, init_input = ones_init, init_feedback = ones_init,
        init_reservoir = zeros_init, init_state = zeros_init,
    )
    ps, st = setup(MersenneTwister(0), model)
    ps = merge(ps, (readout = (; weight = ones(Float32, 1, 1)),))
    input_data = ones(Float32, 1, 4)

    full, _ = predict(model, input_data, ps, st)
    @test full == Float32[1 2 3 4]
    head, st_head = predict(model, input_data[:, 1:2], ps, st)
    tail, _ = predict(model, input_data[:, 3:4], ps, st_head; initial_feedback = head[:, end])
    @test hcat(head, tail) == full

    targets = Float32[1 2 3 4]
    ps_trained, st_trained = train(model, input_data, targets, ps, st)
    continued, _ = predict(
        model, input_data, ps_trained, st_trained; initial_feedback = targets[:, end]
    )
    @test continued ≈ Float32[5 6 7 8]

    @test_throws DimensionMismatch predict(
        model, input_data, ps, st; initial_feedback = zeros(Float32, 2)
    )
    plain = ESN(1, 5, 1)
    ps_plain, st_plain = setup(MersenneTwister(0), plain)
    @test_throws ArgumentError predict(
        plain, input_data, ps_plain, st_plain; initial_feedback = zeros(Float32, 1)
    )
end

@testset "output feedback with modifiers, Float64, and ReservoirComputer" begin
    rng = MersenneTwister(19)
    inputs64 = randn(rng, Float64, 2, 20)
    targets64 = randn(rng, Float64, 2, 20)
    model_ext = ESN(
        2, 8, 2;
        use_feedback = true,
        state_modifiers = (Extend(Collect()), NLAT2),
        init_reservoir = rand_sparse(Float64; radius = 0.5),
        init_input = scaled_rand(Float64),
        init_feedback = scaled_rand(Float64),
    )
    ps_ext, st_ext = setup(rng, model_ext)
    ps_ext, st_ext = train(
        model_ext, inputs64, targets64, ps_ext, st_ext;
        objective = RidgeRegression(1.0e-4),
    )
    pred_ext, _ = predict(
        model_ext, inputs64[:, 1:5], ps_ext, st_ext; initial_feedback = targets64[:, end]
    )
    @test eltype(pred_ext) === Float64
    @test size(pred_ext) == (2, 5)
    @test all(isfinite, pred_ext)

    rc_mismatch = ReservoirComputer(
        StatefulLayer(ESNCell(2 => 6; use_feedback = true, feedback_dims = 3)),
        LinearReadout(6 => 2),
    )
    ps_rc, st_rc = setup(rng, rc_mismatch)
    inputs32 = randn(rng, Float32, 2, 5)
    @test_throws "feedback_dims" predict(rc_mismatch, inputs32, ps_rc, st_rc)
    @test_throws DimensionMismatch predict(
        rc_mismatch, (inputs32, zeros(Float32, 2, 5)), ps_rc, st_rc
    )
end

@testset "output feedback is limited to models that supply it" begin
    @test_throws ArgumentError ESN(3, 20, 2; use_feedback = true, feedback_dims = 7)

    chain = ReservoirChain(
        StatefulLayer(ESNCell(3 => 20; use_feedback = true, feedback_dims = 2)),
        LinearReadout(20 => 2)
    )
    ps, st = setup(MersenneTwister(0), chain)
    inputs = rand(Float32, 3, 30)
    targets = rand(Float32, 2, 30)
    @test_throws "ReservoirChain does not support" train(chain, inputs, targets, ps, st)
    @test_throws "ReservoirChain does not support" predict(chain, inputs, ps, st)
    @test_throws "ReservoirChain does not support" train(chain, (inputs, targets), targets, ps, st)
    @test_throws "ReservoirChain does not support" collectstates(chain, (inputs, targets), ps, st)
    @test_throws "ReservoirChain does not support" predict(chain, (inputs, targets), ps, st)

    @test_throws ArgumentError HybridESN(identity, 2, 3, 8, 2; use_feedback = true, feedback_dims = 2)
    @test_throws ArgumentError InputDelayESN(2, 8, 2; use_feedback = true, feedback_dims = 2)
    @test_throws ArgumentError StateDelayESN(2, 8, 2; use_feedback = true, feedback_dims = 2)
    @test_throws ArgumentError DelayESN(2, 8, 2; use_feedback = true, feedback_dims = 2)
    @test_throws ArgumentError SVESM(2, 8, 2; use_feedback = true, feedback_dims = 2)
    @test_throws ArgumentError LocalInformationFlow(ESNCell, 2 => 8, 2; use_feedback = true, feedback_dims = 2)
    @test_throws ArgumentError LIFESN(2, 8, 2; use_feedback = true, feedback_dims = 2)
end

@testset "ReservoirComputer accepts reservoir-defined inputs" begin
    rc = ReservoirComputer(
        ReservoirChain(x -> Float32[x]), LinearReadout(1 => 1; include_collect = false)
    )
    ps, st = setup(MersenneTwister(0), rc)
    ps = merge(ps, (readout = (; weight = ones(Float32, 1, 1)),))
    @test first(rc(2.0f0, ps, st)) == Float32[2]
end

@testset "train rejects targets with wrong number of rows" begin
    rng = MersenneTwister(77)
    X = randn(rng, Float32, 2, 30)
    Y = randn(rng, Float32, 2, 30)
    esn = ESN(2, 10, 2)
    ps, st = setup(rng, esn)
    @test_throws DimensionMismatch train(esn, X, Y[1:1, :], ps, st)
    @test_throws DimensionMismatch train(esn, X, vcat(Y, Y), ps, st)
    ps2, _ = train(esn, X, Y, ps, st)
    @test size(ps2.readout.weight) == (2, 10)

    chain = ReservoirChain(StatefulLayer(ESNCell(2 => 10)), LinearReadout(10 => 2))
    cps, cst = setup(rng, chain)
    @test_throws DimensionMismatch train(chain, X, Y[1:1, :], cps, cst)
    cps2, _ = train(chain, X, Y, cps, cst)
    @test size(last(cps2).weight) == (2, 10)
end

@testset "train on a Conceptor checks target rows" begin
    rng = MersenneTwister(78)
    X = rand(rng, Float32, 1, 30)
    Y = rand(rng, Float32, 1, 30)
    c = Conceptor(ESN(1, 10, 1))
    ps, st = setup(rng, c)
    ps2, _ = train(c, X, Y, ps, st)
    @test size(ps2.model.readout.weight) == (1, 10)
    @test_throws DimensionMismatch train(c, X, vcat(Y, Y), ps, st)
end

@testset "QRFactorization is LinearSolve's and is not ambiguous with it" begin
    user_module = Module()
    Core.eval(user_module, :(using ReservoirComputing, LinearSolve))
    linearsolve_qr = Core.eval(user_module, :(LinearSolve.QRFactorization))

    @test ReservoirComputing.QRFactorization === linearsolve_qr
    @test Core.eval(user_module, :(QRFactorization())) isa linearsolve_qr
end

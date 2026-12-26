begin
    using Test
    using Random
    using ReservoirComputing
    using Static
    using LuxCore
    import LuxCore: initialparameters, initialstates, setup
    using WeightInitializers: zeros32
    using LinearAlgebra

    @testset "LinearReadout" begin
        rng = MersenneTwister(123)

        @testset "constructors & flags" begin
            ro = LinearReadout(5 => 3)
            @test ro.in_dims == 5
            @test ro.out_dims == 3
            @test ro.activation === identity
            @test ReservoirComputing.has_bias(ro) == false

            ro_b = LinearReadout(5, 3; use_bias = True(), include_collect = False())
            @test ReservoirComputing.has_bias(ro_b) == true
            ic = ReservoirComputing.getproperty(ro_b, Val(:include_collect))
            @test ic === false || ic === False()
        end

        @testset "initialparameters shapes & determinism" begin
            ro_nb = LinearReadout(4 => 2; use_bias = False())
            ps1 = initialparameters(rng, ro_nb)
            @test keys(ps1) == (:weight,)
            @test size(ps1.weight) == (2, 4)

            rng2 = MersenneTwister(123)
            ps2 = initialparameters(rng2, ro_nb)
            @test ps1.weight == ps2.weight

            ro_b = LinearReadout(4 => 2; use_bias = True())
            psb = initialparameters(rng, ro_b)
            @test keys(psb) == (:weight, :bias)
            @test size(psb.weight) == (2, 4)
            @test size(psb.bias) == (2,)
        end

        @testset "parameterlength/statelength/outputsize" begin
            ro_nb = LinearReadout(7 => 5; use_bias = False())
            @test LuxCore.parameterlength(ro_nb) == 5 * 7
            @test LuxCore.statelength(ro_nb) == 0
            @test LuxCore.outputsize(ro_nb, nothing, rng) == (5,)

            ro_b = LinearReadout(7 => 5; use_bias = True())
            @test LuxCore.parameterlength(ro_b) == 5 * 7 + 5
            @test ReservoirComputing.parameterlength === LuxCore.parameterlength
        end

        @testset "forward pass: vector, no-bias, identity" begin
            ro = LinearReadout(3 => 3; use_bias = False())
            ps = (weight = Matrix{Float32}(I, 3, 3),)
            x = Float32[0.2, -0.5, 1.0]
            y, st = ro(x, ps, NamedTuple())
            @test y == x
            @test st === NamedTuple()
        end

        @testset "forward pass: vector with bias" begin
            ro = LinearReadout(3 => 2; use_bias = True())
            ps = (weight = Float32[1 0 0; 0 1 0], bias = Float32[0.5, -1.0])
            x = Float32[2, 3, 4]
            y, _ = ro(x, ps, NamedTuple())
            @test y ≈ Float32[2.5, 2.0]
        end

        @testset "forward pass: matrix (batch), activation" begin
            ro = LinearReadout(2 => 2, tanh; use_bias = False())
            ps = (weight = Float32[1 0; 0 2],)
            X = Float32[
                0.0 1.0 -1.0;
                0.5 0.5 0.5
            ]
            Y, _ = ro(X, ps, NamedTuple())
            @test size(Y) == (2, 3)
            @test Y[:, 1] ≈ tanh.(ps.weight * X[:, 1])
            @test Y[:, 3] ≈ tanh.(ps.weight * X[:, 3])
        end

        @testset "dimension mismatch error" begin
            ro = LinearReadout(4 => 2)
            ps = (weight = rand(Float32, 2, 4),)
            badx = rand(Float32, 3)
            @test_throws DimensionMismatch ro(badx, ps, NamedTuple())
        end

        @testset "show" begin
            @test sprint(show, LinearReadout(5 => 3)) == "LinearReadout(5 => 3)"
            @test sprint(show, LinearReadout(5 => 3, tanh)) == "LinearReadout(5 => 3, tanh)"
            ro = LinearReadout(5 => 3; use_bias = True(), include_collect = False())
            @test sprint(show, ro) ==
                "LinearReadout(5 => 3, use_bias=true, include_collect=false)"
        end

        @testset "include_collect causes Collect() insertion" begin
            try
                rc = ReservoirChain(LinearReadout(4 => 2; include_collect = True()))
                L = rc.layers
                first_layer = getfield(L, 1)
                @test first_layer isa Collect
            catch e
                @info "Skipping Collect insertion test (no auto-wrap for LinearReadout?)" exception =
                    (e, catch_backtrace())
            end
        end
    end

    @testset "Collect & collectstates" begin
        rng = MersenneTwister(0)

        F_id = ReservoirComputing.WrappedFunction(x -> x)
        F_2x = ReservoirComputing.WrappedFunction(x -> 2 .* x)
        ro = LinearReadout(3 => 1; include_collect = false)

        @testset "single Collect == features at collect point" begin
            rc = ReservoirChain(F_id, Collect(), ro)
            ps, st = setup(rng, rc)
            X = rand(rng, 3, 5)
            states, st2 = collectstates(rc, X, ps, st)
            @test size(states) == size(X)
            @test eltype(states) == eltype(X)
            @test states ≈ X
            @test propertynames(st2) == propertynames(st)
        end

        @testset "no Collect => features from last non-trainable layer" begin
            rc = ReservoirChain(F_2x, ro)
            ps, st = setup(rng, rc)
            X = rand(rng, 3, 7)
            states, _ = collectstates(rc, X, ps, st)
            @test states ≈ 2 .* X
        end

        @testset "multiple Collect => vertical stack (vcat) of features" begin
            rc = ReservoirChain(F_id, Collect(), F_2x, Collect(), ro)
            ps, st = setup(rng, rc)
            X = rand(rng, 3, 4)
            states, _ = collectstates(rc, X, ps, st)
            @test size(states) == (3 + 3, size(X, 2))
            @test states[1:3, :] ≈ X
            @test states[4:6, :] ≈ 2 .* X
        end

        @testset "vector input overload" begin
            rc = ReservoirChain(F_id, Collect(), ro)
            ps, st = setup(rng, rc)
            x = rand(rng, 3)
            states, _ = collectstates(rc, x, ps, st)
            @test size(states) == (3, 1)
            @test states[:, 1] ≈ x
        end

        @testset "integer data yields float features" begin
            rc = ReservoirChain(StatefulLayer(ESNCell(2 => 5)), LinearReadout(5 => 2))
            ps, st = setup(rng, rc)
            X = rand(rng, 1:3, 2, 10)
            states, _ = collectstates(rc, X, ps, st)
            @test eltype(states) == Float32
            @test size(states) == (5, 10)
            states_f, _ = collectstates(rc, Float32.(X), ps, st)
            @test states == states_f
        end

        @testset "later columns wider than the first are kept" begin
            narrow_then_wide(x) = isinteger(x[1]) ? Int.(x) : x
            rc = ReservoirChain(narrow_then_wide, Collect())
            ps, st = setup(rng, rc)
            states, _ = collectstates(rc, [1.0 1.25], ps, st)
            @test states == [1.0 1.25]
            single_then_double(x) = isinteger(x[1]) ? Float32.(x) : x
            rc = ReservoirChain(single_then_double, Collect())
            ps, st = setup(rng, rc)
            states, _ = collectstates(rc, [1.0 1.0000000000000002], ps, st)
            @test states[1, 2] == 1.0000000000000002
            @test states[1, 1] == 1.0
        end

        @testset "docstring is attached to the chain method" begin
            doc = string(@doc collectstates)
            @test occursin("Run the sequence", doc)
            @test !occursin(
                "Run the sequence", string(@doc ReservoirComputing.__chain_collect_step)
            )
        end

        @testset "st threading preserved" begin
            rc = ReservoirChain(F_id, Collect(), ro)
            ps, st = setup(rng, rc)
            X = rand(rng, 3, 2)
            _, st2 = collectstates(rc, X, ps, st)
            @test propertynames(st2) == propertynames(st)
            for name in propertynames(st)
                @test haskey(st2, name)
            end
        end
    end

    @testset "DelayLayer" begin
        @testset "show" begin
            @test sprint(show, DelayLayer(3)) == "DelayLayer(3)"
            @test sprint(show, DelayLayer(3; num_delays = 4, stride = 2)) ==
                "DelayLayer(3; num_delays=4, stride=2)"
            @test sprint(show, DelayLayer(3; stride = 2)) == "DelayLayer(3; stride=2)"
        end

        rng = MersenneTwister(123)

        @testset "constructor & init_delay expansion" begin
            dl = DelayLayer(3; num_delays = 2, init_delay = zeros32)
            @test dl.in_dims == 3
            @test dl.num_delays == 2
            @test dl.stride == 1
            @test dl.init_delay isa NTuple{2}
            @test all(fn === zeros32 for fn in dl.init_delay)

            init1(rng, d, b) = fill(Float32(1), d, b)
            init2(rng, d, b) = fill(Float32(2), d, b)
            dl2 = DelayLayer(3; num_delays = 2, init_delay = (init1, init2))
            @test dl2.init_delay === (init1, init2)
        end

        @testset "constructor validation" begin
            @test_throws ArgumentError DelayLayer(3; stride = 0)
            @test_throws ArgumentError DelayLayer(3; stride = -2)
            @test_throws ArgumentError DelayLayer(3; num_delays = -1)
            @test DelayLayer(3; num_delays = 0).num_delays == 0
            @test_throws ArgumentError NGRC(2, 2; num_delays = 2, stride = 0)
            @test_throws ArgumentError InputDelayESN(2, 10, 2; stride = 0)
            @test_throws ArgumentError StateDelayESN(2, 10, 2; stride = 0)
            @test_throws ArgumentError DelayESN(2, 10, 2; input_stride = 0)
            @test_throws ArgumentError DelayESN(2, 10, 2; state_stride = 0)
        end

        @testset "initialstates & init_delay_history" begin
            init1(rng, d, b) = fill(Float32(1), d, b)
            init2(rng, d, b) = fill(Float32(2), d, b)
            dl = DelayLayer(2; num_delays = 2, stride = 2, init_delay = (init1, init2))

            ps = initialparameters(rng, dl)
            st = initialstates(rng, dl)

            x = rand(rng, Float32, 2)
            y, st2 = dl(x, ps, st)

            @test size(st2.history) == (2, 4)
            @test st2.clock == 1
            @test st2.history[:, 1] == x
            @test st2.history[:, 2] == fill(Float32(1), 2)
            @test st2.history[:, 3] == fill(Float32(1), 2)
            @test st2.history[:, 4] == fill(Float32(2), 2)
            @test length(y) == 2 * (dl.num_delays + 1)
        end

        @testset "temporal behavior: num_delays=2, stride=1" begin
            dl = DelayLayer(1; num_delays = 2, stride = 1, init_delay = zeros32)
            ps = initialparameters(rng, dl)
            st = initialstates(rng, dl)

            inputs = [Float32(t) for t in 1:5]
            outputs = Vector{Vector{Float32}}()

            for x in inputs
                xvec = Float32[x]          # (1,)
                y, st = dl(xvec, ps, st)
                push!(outputs, vec(y))
            end

            @test outputs[1] ≈ Float32[1, 0, 0]
            @test outputs[2] ≈ Float32[2, 1, 0]
            @test outputs[3] ≈ Float32[3, 2, 1]
            @test outputs[4] ≈ Float32[4, 3, 2]
            @test outputs[5] ≈ Float32[5, 4, 3]
        end

        @testset "stride > 1 behavior" begin
            dl = DelayLayer(1; num_delays = 2, stride = 2, init_delay = zeros32)
            ps = initialparameters(rng, dl)
            st = initialstates(rng, dl)

            inputs = [Float32(t) for t in 1:6]
            hists = Vector{Vector{Float32}}()
            outputs = Vector{Vector{Float32}}()

            for x in inputs
                xvec = Float32[x]
                push!(hists, st.history === nothing ? Float32[] : vec(st.history))
                y, st = dl(xvec, ps, st)
                push!(outputs, vec(y))
            end

            @test outputs[1] ≈ Float32[1, 0, 0]
            @test outputs[2] ≈ Float32[2, 0, 0]
            @test outputs[3] ≈ Float32[3, 1, 0]
            @test outputs[4] ≈ Float32[4, 2, 0]
            @test outputs[5] ≈ Float32[5, 3, 1]
            @test outputs[6] ≈ Float32[6, 4, 2]
        end

        @testset "stride > 1 gives constant lags" begin
            for stride in (2, 3), num_delays in (1, 2, 3)
                dl = DelayLayer(2; num_delays = num_delays, stride = stride)
                ps = initialparameters(rng, dl)
                st = initialstates(rng, dl)
                xs = [Float32[t, -t] for t in 1:12]
                for t in eachindex(xs)
                    y, st = dl(xs[t], ps, st)
                    expected = reduce(
                        vcat,
                        [
                            t - k * stride >= 1 ? xs[t - k * stride] : zeros(Float32, 2)
                                for k in 0:num_delays
                        ]
                    )
                    @test y == expected
                end
            end
        end

        @testset "history with an unexpected size is rejected" begin
            dl = DelayLayer(1; num_delays = 2, stride = 2)
            ps = initialparameters(rng, dl)
            old_layout = (history = Float32[4 2], clock = 4, rng = rng)
            @test_throws DimensionMismatch dl(Float32[5], ps, old_layout)
            wrong_rows = (history = zeros(Float32, 2, 4), clock = 4, rng = rng)
            @test_throws DimensionMismatch dl(Float32[5], ps, wrong_rows)
            right_size = (history = Float32[4 3 2 1], clock = 4, rng = rng)
            y, st_new = dl(Float32[5], ps, right_size)
            @test y == Float32[5, 3, 1]
            @test size(st_new.history) == (1, 4)
            for stride in (1, 3)
                dl0 = DelayLayer(2; num_delays = 0, stride = stride)
                st0 = initialstates(rng, dl0)
                y0, st1 = dl0(Float32[1, 2], initialparameters(rng, dl0), st0)
                y1, _ = dl0(Float32[3, 4], initialparameters(rng, dl0), st1)
                @test y0 == Float32[1, 2]
                @test y1 == Float32[3, 4]
            end
        end

        @testset "dimension mismatch assertion" begin
            dl = DelayLayer(3; num_delays = 2)
            ps = initialparameters(rng, dl)
            st = initialstates(rng, dl)

            badx = rand(rng, Float32, 2)
            @test_throws DimensionMismatch dl(badx, ps, st)
        end

        @testset "a call does not modify the history of its input state" begin
            dl = DelayLayer(2; num_delays = 2, stride = 1, init_delay = zeros32)
            ps = initialparameters(rng, dl)

            history = Float32[1 2; 3 4]
            st = (history = history, clock = 0, rng = rng)
            y, st_new = dl(Float32[5, 6], ps, st)

            @test history == Float32[1 2; 3 4]
            @test st.history === history
            @test y == Float32[5, 6, 1, 3, 2, 4]
            @test st_new.history == Float32[5 1; 6 3]
            @test st_new.history !== history
            @test st_new.clock == 1

            y_again, st_again = dl(Float32[5, 6], ps, st)
            @test y_again == y
            @test st_again.history == st_new.history
        end

        @testset "states returned by earlier calls keep their history" begin
            dl = DelayLayer(1; num_delays = 2, stride = 1, init_delay = zeros32)
            ps = initialparameters(rng, dl)
            st0 = initialstates(rng, dl)

            _, st1 = dl(Float32[1], ps, st0)
            _, st2 = dl(Float32[2], ps, st1)
            _, st3 = dl(Float32[3], ps, st2)

            @test st1.history == Float32[1 0]
            @test st2.history == Float32[2 1]
            @test st3.history == Float32[3 2]

            y_a, _ = dl(Float32[9], ps, st1)
            y_b, _ = dl(Float32[9], ps, st1)
            @test y_a == y_b == Float32[9, 1, 0]
            @test st1.history == Float32[1 0]
        end

        @testset "single-column matrix input" begin
            dl = DelayLayer(2; num_delays = 1, stride = 1, init_delay = zeros32)
            ps = initialparameters(rng, dl)
            st0 = initialstates(rng, dl)

            y1, st1 = dl(Float32[1; 2;;], ps, st0)
            y2, st2 = dl(Float32[3; 4;;], ps, st1)

            @test y1 == Float32[1; 2; 0; 0;;]
            @test y2 == Float32[3; 4; 1; 2;;]
            @test st1.history == Float32[1; 2;;]
            @test st2.history == Float32[3; 4;;]
        end

        @testset "initialization does not advance the RNG of the input state" begin
            for make_rng in (Random.default_rng, () -> Xoshiro(3), () -> MersenneTwister(3))
                dl = DelayLayer(2; num_delays = 2, init_delay = randn32)
                caller_rng = make_rng()
                caller_before = copy(caller_rng)
                st = initialstates(caller_rng, dl)
                rng_before = copy(st.rng)

                @test copy(caller_rng) == caller_before
                @test st.rng !== caller_rng

                y_1, st_1 = dl(Float32[1, 2], NamedTuple(), st)
                y_2, st_2 = dl(Float32[1, 2], NamedTuple(), st)

                @test st.rng == rng_before
                @test st.history === nothing
                @test any(!iszero, y_1[3:end])
                @test y_1 == y_2
                @test st_1.history == st_2.history
                @test st_1.rng !== st.rng

                _, st_3 = dl(Float32[3, 4], NamedTuple(), st_1)
                @test st_3.rng === st_1.rng
            end
        end
    end

    @testset "NonlinearFeaturesLayer" begin
        @testset "show" begin
            @test sprint(show, NonlinearFeaturesLayer(abs)) ==
                "NonlinearFeaturesLayer(features=(abs))"
            @test sprint(show, NonlinearFeaturesLayer(abs; include_input = false)) ==
                "NonlinearFeaturesLayer(features=(abs), include_input=false)"
        end

        rng = MersenneTwister(123)

        @testset "constructor & flags" begin
            sq = x -> x .^ 2
            cb = x -> x .^ 3

            nfl = NonlinearFeaturesLayer(sq, cb; include_input = true)
            @test length(nfl.features) == 2
            ii = ReservoirComputing.known(nfl.include_input)
            @test ii === true

            nfl2 = NonlinearFeaturesLayer(sq; include_input = false)
            @test length(nfl2.features) == 1
            ii2 = ReservoirComputing.known(nfl2.include_input)
            @test ii2 === false

            nfl_id = NonlinearFeaturesLayer(; include_input = true)
            @test length(nfl_id.features) == 0
            ii_id = ReservoirComputing.known(nfl_id.include_input)
            @test ii_id === true
        end

        @testset "matrix input applies features per column" begin
            kr = x -> kron(x, x)
            nfl = NonlinearFeaturesLayer(kr, x -> x .^ 2)
            X = rand(MersenneTwister(1), Float32, 3, 4)
            Y, _ = nfl(X, NamedTuple(), NamedTuple())
            @test size(Y) == (3 + 9 + 3, 4)
            for j in 1:4
                @test Y[:, j] == first(nfl(X[:, j], NamedTuple(), NamedTuple()))
            end
            Y1, _ = nfl(X[:, 1:1], NamedTuple(), NamedTuple())
            @test Y1 == Y[:, 1:1]
        end

        @testset "inside a ReservoirChain after a reservoir cell" begin
            chain = ReservoirChain(
                StatefulLayer(ESNCell(3 => 5)),
                NonlinearFeaturesLayer(x -> x .^ 2),
                LinearReadout(10 => 2)
            )
            ps, st = setup(MersenneTwister(2), chain)
            X = rand(MersenneTwister(3), Float32, 3, 12)
            states, _ = collectstates(chain, X, ps, st)
            @test size(states) == (10, 12)
            (ps_t, st_t) = train(chain, X, X[1:2, :], ps, st; objective = RidgeRegression(Float32, 1.0f-6))
            out, _ = predict(chain, X, ps_t, st_t)
            @test size(out) == (2, 12)
        end

        @testset "initialparameters / initialstates" begin
            sq = x -> x .^ 2
            nfl = NonlinearFeaturesLayer(sq; include_input = true)

            ps = initialparameters(rng, nfl)
            st = initialstates(rng, nfl)

            @test ps == NamedTuple()
            @test st == NamedTuple()
        end

        @testset "forward: include_input=true" begin
            sq = x -> x .^ 2
            cb = x -> x .^ 3
            nfl = NonlinearFeaturesLayer(sq, cb; include_input = true)

            ps = initialparameters(rng, nfl)
            st = initialstates(rng, nfl)

            x = Float32[1, 2, 3]

            y, st2 = nfl(x, ps, st)

            @test length(y) == 3 * 3
            @test y[1:3] == x
            @test y[4:6] == x .^ 2
            @test y[7:9] == x .^ 3

            @test st2 === st
        end

        @testset "forward: include_input=false" begin
            sq = x -> x .^ 2
            cb = x -> x .^ 3
            nfl = NonlinearFeaturesLayer(sq, cb; include_input = false)

            ps = initialparameters(rng, nfl)
            st = initialstates(rng, nfl)

            x = Float32[1, 2, 3]

            y, _ = nfl(x, ps, st)

            @test length(y) == 2 * 3
            @test y[1:3] == x .^ 2
            @test y[4:6] == x .^ 3
        end

        @testset "identity case: no features, include_input=true" begin
            nfl = NonlinearFeaturesLayer(; include_input = true)
            ps = initialparameters(rng, nfl)
            st = initialstates(rng, nfl)

            x = rand(rng, Float32, 4)

            y, _ = nfl(x, ps, st)

            @test y == x
        end
    end

end

@testset "generic predict passes owned column copies" begin
    data = Float64[3 1 2; 1 3 1; 2 2 3]
    original = copy(data)
    chain = ReservoirChain(sort!)
    ps, st = setup(MersenneTwister(1), chain)
    out, _ = predict(chain, data, ps, st)
    @test data == original
    @test out == mapreduce(sort, hcat, eachcol(original))

    onlyvector(x::Vector) = 2 .* x
    chain_v = ReservoirChain(onlyvector)
    ps_v, st_v = setup(MersenneTwister(1), chain_v)
    out_v, _ = predict(chain_v, data, ps_v, st_v)
    @test out_v == 2 .* original
end

struct ColumnReadMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
    reads::Vector{Int}
end
Base.size(a::ColumnReadMatrix) = size(a.data)
function Base.getindex(a::ColumnReadMatrix, ::Colon, j::Int)
    push!(a.reads, j)
    return a.data[:, j]
end

@testset "generic predict reads each column once" begin
    chain = ReservoirChain(identity)
    ps, st = setup(MersenneTwister(1), chain)
    for n in (1, 3)
        data = reshape(collect(1.0:(3 * n)), 3, n)
        tracked = ColumnReadMatrix(data, Int[])
        out, _ = predict(chain, tracked, ps, st)
        @test out == data
        @test tracked.reads == collect(1:n)
    end
end

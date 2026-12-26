begin
    using Test
    using ReservoirComputing

    @testset "tanh_fast" begin
        tanh_fast = ReservoirComputing.tanh_fast

        @testset "accuracy against tanh" begin
            # Reference values come from `Base.tanh` evaluated in higher precision.
            for x in range(-12.0f0, 12.0f0; length = 2001)
                @test isapprox(tanh_fast(x), Float32(tanh(Float64(x))); atol = 2.0f-6)
            end
            for x in range(-40.0, 40.0; length = 4001)
                @test isapprox(tanh_fast(x), tanh(x); atol = 1.0e-12)
            end
        end

        @testset "types and saturation" begin
            @test tanh_fast(0.5f0) isa Float32
            @test tanh_fast(0.5) isa Float64
            @test tanh_fast(0.5f0 + 0.0f0im) == tanh(0.5f0 + 0.0f0im)
            @test tanh_fast(Float16(0.5)) == tanh(Float16(0.5))
            @test tanh_fast(1.0f3) == 1.0f0
            @test tanh_fast(-1.0f3) == -1.0f0
            @test tanh_fast(1.0e3) == 1.0
            @test tanh_fast(-1.0e3) == -1.0
            @test tanh_fast(0.0f0) == 0.0f0
        end

        @testset "default cell activation" begin
            @test ESNCell(3 => 4).activation === tanh_fast
        end
    end
end

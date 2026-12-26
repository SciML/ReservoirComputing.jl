# `tanh_fast` is the default activation of the reservoir cells. It used to be imported from
# NNlib.jl, which pulls KernelAbstractions.jl, GPUCompiler.jl and LLVM.jl into every
# `using ReservoirComputing` for this single function. The methods below use the same
# coefficients and algorithm as NNlib.jl (MIT license, https://github.com/FluxML/NNlib.jl):
# `Float32` results are identical to NNlib's, `Float64` results differ by at most 1 ulp
# because NNlib evaluates `exp` through its own helper.
"""
    tanh_fast(x)

Faster approximation of `tanh`, accurate to roughly `1e-6` for `Float32` and `1e-15` for
`Float64` arguments. Other number types fall back to `Base.tanh`.
"""
@inline function tanh_fast(x::Float32)
    x2 = abs2(x)
    n = evalpoly(x2, (1.0f0, 0.1346604f0, 0.0035974074f0, 2.2332108f-5, 1.587199f-8))
    d = evalpoly(x2, (1.0f0, 0.4679937f0, 0.026262015f0, 0.0003453992f0, 8.7767893f-7))
    return ifelse(x2 < 66.0f0, x * (n / d), sign(x))
end

@inline function tanh_fast(x::Float64)
    exp2x = @fastmath exp(x + x)
    y = (exp2x - 1) / (exp2x + 1)
    x2 = x * x
    ypoly = x * evalpoly(
        x2,
        (
            1.0, -0.33333333333324583, 0.13333333325511604, -0.05396823125794372,
            0.02186660872609521, -0.008697141630499953,
        )
    )
    return ifelse(x2 > 900.0, sign(x), ifelse(x2 < 0.017, ypoly, y))
end

tanh_fast(x::Number) = Base.tanh(x)

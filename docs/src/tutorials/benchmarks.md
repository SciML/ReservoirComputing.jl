# Benchmarking a reservoir

`ReservoirComputingBenchmarks` measures how much a reservoir remembers and how well
it transforms its input. It is a separate package in this repository; see the
[installation note](../api/benchmarks.md#Installation) before running this tutorial.

## Benchmarking a model

Load it together with ReservoirComputing.jl and pass the model, its parameters, and
its states. Each benchmark drives the model with a random input and fits its own
readout, so the model does not need to be trained first:

```@example benchmarks
using Random
using ReservoirComputing
using ReservoirComputingBenchmarks

rng = MersenneTwister(42)
model = ESN(1, 50, 1)
ps, st = setup(rng, model)

mc = memory_capacity(model, ps, st; T = 1000, max_delay = 40, reg = 1.0e-4, rng)
mc.total
```

`mc.delays` holds the capacity for each delay. It is close to 1 while the reservoir
still remembers the input, and falls towards 0 as the memory fades:

```@example benchmarks
round.(mc.delays[[1, 10, 20, 30, 40]]; digits = 2)
```

Pass `input` to use your own signal, for example to run several benchmarks on the
same data:

```@example benchmarks
signal = 2 .* rand(rng, 1000) .- 1

squares = nonlinear_memory(model, ps, st; input = signal, max_delay = 40, reg = 1.0e-4)
sine = sin_approximation(model, ps, st; input = signal, reg = 1.0e-4)

(squares = squares.total, sine = sine.score)
```

`squares.total` is a capacity like `mc.total`, here for recalling the square of past
inputs, so higher is better. `sine.score` is a normalized error: 0 is a perfect fit,
and 1 is no better than always predicting the mean.

## Benchmarking a state matrix

The benchmarks also accept an input signal and a `(n_features, T)` matrix of states.
This form does not need ReservoirComputing.jl, so it works with states from any
simulation or physical device. Here the states are a simple delay line:

```@example benchmarks
states = zeros(5, 1000)
for delay in 1:5
    states[delay, (delay + 1):end] = signal[1:(end - delay)]
end

delay_line = memory_capacity(signal, states; max_delay = 10, reg = 1.0e-4)
round.(delay_line.delays; digits = 2)
```

The delay line recalls its five stored steps perfectly and nothing beyond them.
See the [benchmarks API](../api/benchmarks.md) for every benchmark and option.

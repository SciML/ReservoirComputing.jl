# Benchmarks

`ReservoirComputingBenchmarks` lives under `lib/ReservoirComputingBenchmarks` and
provides model-agnostic reservoir computing benchmarks with zero external
dependencies. Loading `ReservoirComputing` alongside it enables
`(model, ps, st)` dispatch via the public [`collectstates`](@ref) interface.

## Installation

Until registered separately, develop the local subpackage from this repository:

```julia
using Pkg
Pkg.develop(path = "lib/ReservoirComputingBenchmarks")
```

## Usage

Array-based interface (no `ReservoirComputing` dependency):

```julia
using ReservoirComputingBenchmarks

input = rand(1000) .* 2 .- 1
states = randn(50, 1000)
mc = memory_capacity(input, states; max_delay = 10, reg = 1.0e-4)
```

Model interface (when `ReservoirComputing` is loaded):

```julia
using ReservoirComputing, ReservoirComputingBenchmarks, Random

rng = MersenneTwister(42)
model = ESN(1, 50, 1)
ps, st = setup(rng, model)
mc = memory_capacity(model, ps, st; T = 1000, max_delay = 10, reg = 1.0e-4, rng)
```

## Capacity Benchmarks

```@docs
ReservoirComputingBenchmarks.memory_capacity
ReservoirComputingBenchmarks.nonlinear_memory
ReservoirComputingBenchmarks.ipc
```

## Transformation and NARMA Benchmarks

```@docs
ReservoirComputingBenchmarks.nonlinear_transformation
ReservoirComputingBenchmarks.sin_approximation
ReservoirComputingBenchmarks.generate_narma
ReservoirComputingBenchmarks.narma
```

## Rank Benchmarks

```@docs
ReservoirComputingBenchmarks.kernel_rank
ReservoirComputingBenchmarks.generalization_rank
```

## Error Metrics

```@docs
ReservoirComputingBenchmarks.mse
ReservoirComputingBenchmarks.nmse
ReservoirComputingBenchmarks.rnmse
```

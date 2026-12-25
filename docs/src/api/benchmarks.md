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

See [Benchmarking a reservoir](../tutorials/benchmarks.md) for worked examples.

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

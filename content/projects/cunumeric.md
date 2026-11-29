---
card:
  name: cuNumeric.jl
  image: /assets/images/cunumeric.png
  org: Northwestern University
  order: 1
---

# cuNumeric.jl [![GitHub](https://github.githubassets.com/favicons/favicon.svg)](https://github.com/JuliaLegate/cuNumeric.jl)

## Collaborators

- **Carnegie Mellon University**\
  Ethan Meitz
- **Los Alamos National Laboratory**\
  Pat McCormick
- **NVIDIA**\
  Wonchan Lee

---

[JuliaCon 2025](/pages/presentations.html#juliacon) · Paper under review: *cuNumeric.jl: Automated Performant Multi-GPU Numerical Computing for Julia*

cuNumeric.jl is a Julia package that lets existing code run on multiple GPUs without modification, even code written with no parallel or GPU execution in mind.

* **Drop-in array type.** `NDArray` implements Julia's `AbstractArray` interface, so existing libraries (e.g., Krylov.jl, OrdinaryDiffEq.jl) dispatch onto multi-GPU execution unchanged.
* **Automatic distribution.** Legate partitions data, schedules tasks, and manages communication across devices.
* **Language-level optimization.** Julia macros fuse eligible array operations and elide temporaries, cutting kernel launches and memory traffic without changing the compiler or runtime.

## Legate
cuNumeric.jl is built on the cuPyNumeric C++ API and the Legate runtime. Legate provides data and task management abstractions for implementing complex library APIs. Most of that work has targeted Python (cuPyNumeric, Legate Sparse, Legate Dataframe). We bring this infrastructure to the Julia ecosystem.

All Legate libraries share a common data representation and task management, so different libraries can add to the same task graph. Each array operation becomes one or more tasks with CPU and GPU variants, and Legate maps them across the available devices.

![ ](/assets/images/projects/cunumeric/stack.png){.wide}

## Benchmarks
All results are on 1–8 NVIDIA H200 GPUs on a single node. Lower times are better. Code and configurations are in the [benchmarking repository](https://github.com/JuliaLegate/benchmarking); see the [docs](https://julialegate.github.io/cuNumeric.jl/stable/benchmarks/results) for details.

### Composes with existing libraries
cuNumeric.jl achieves high performance and strong weak scaling while remaining composable with unmodified Krylov.jl CG and OrdinaryDiffEq.jl heat-diffusion solvers, approaching CUDA.jl performance at larger problem sizes. In single-GPU Krylov.jl CG, Dagger.jl and cuNumeric.jl closely track CUDA.jl but incur more overhead at small problem sizes. For OrdinaryDiffEq.jl, Dagger.jl is roughly an order of magnitude slower than cuNumeric.jl because it synchronizes scalars to the host.

![ ](/assets/images/projects/cunumeric/benchmarks/composability.svg)

### Weak scaling
cuNumeric.jl performs well across seven benchmarks (GEMM, Monte Carlo, Gray-Scott, HPC-CG, and NAS EP, FT, and MG), with a geometric-mean speedup of 5.8× over cuPyNumeric, 2.4× over Dagger.jl, and parity with JACC.jl despite JACC.jl's lower-level API. CUDA.jl is included as a single-GPU baseline.

![ ](/assets/images/projects/cunumeric/benchmarks/grid_time.svg)

### Low complexity
cuNumeric.jl has the highest average performance on 8 GPUs and the lowest average cyclomatic complexity compared with Dagger.jl and JACC.jl. Small markers are individual benchmarks; large markers are each library's center of mass. Performance is normalized to the best result for each benchmark. Because cuNumeric.jl and CUDA.jl both use Julia's array interface, their code is nearly identical, while JACC.jl's lower-level API increases verbosity.

![ ](/assets/images/projects/cunumeric/benchmarks/complexity_8gpu.svg)

### Kernel fusion
Operator fusion is necessary for high performance. Relative to the unfused variant, fusion gives an order-of-magnitude geometric-mean speedup for Gray-Scott and 5.5× for Monte Carlo across 1–8 GPUs. Fused cuNumeric.jl is competitive with ImplicitGlobalGrid.jl, a specialized multi-GPU stencil PDE solver, on Gray-Scott. Without fusion, cuNumeric.jl performs comparably to cuPyNumeric, which executes operator by operator.

![ ](/assets/images/projects/cunumeric/benchmarks/fusion_time.svg)

Fusion improves performance without hurting smaller problem sizes. On a single GPU, fusion reduces Gray-Scott iteration time at every size evaluated, while Monte Carlo sees no benefit at small sample sizes. As problems grow, the fused version matches or beats CUDA.jl, and the unfused version tracks cuPyNumeric.

![ ](/assets/images/projects/cunumeric/benchmarks/sweep_time.svg)

### `@accelerate`
Widening the scope of fusion reduces both launch overhead and memory pressure, improving Gray-Scott throughput by up to 67× over unfused code. The `@accelerate` macro supports four forms (`function`, `let`, `begin`, and expression) with different fusion scopes and object lifetimes. The `let` and `function` forms minimize live temporaries and garbage-collection overhead.

![ ](/assets/images/projects/cunumeric/benchmarks/grayscott_time_fused.svg)

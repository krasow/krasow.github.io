// Chat answers: cuNumeric.jl: the library, its results, and its press and talks.

import { monthYear, byId, bySlug } from '../../context.js';

// prettier-ignore
export default ({ collections, publications }) => {
  const cunumericPaper = bySlug(publications, 'cunumeric-jl');
  const nvidiaArticle = bySlug(collections.news, 'science-in-parallel');
  const juliaconTalk = byId(collections.presentations, 'JULIACON25');
  return [
    {
      topic: 'cuNumeric.jl GitHub repository',
      keywords: [],
      phrases: ['cunumeric github', 'cunumeric repo', 'cunumeric repository'],
      answer: 'The cuNumeric.jl repository is hosted by JuliaLegate on GitHub.',
      links: [{ label: 'GitHub', url: 'https://github.com/JuliaLegate/cuNumeric.jl/' }],
    },
    {
      topic: 'performance results',
      keywords: ['performance', 'fast', 'faster', 'speed', 'speedup', 'benchmark', 'benchmarks', 'benchmarking', 'results', 'scaling', 'scales', 'efficiency', 'optimization', 'compare', 'compares', 'comparison', 'cupynumeric', 'gemm', 'flops', 'h200', 'dagger', 'jacc', 'complexity'],
      phrases: ['performance engineering', 'scaled to', 'how many gpus', 'how fast'],
      answer: "cuNumeric.jl results on 1–8 NVIDIA H200 GPUs (single node): across seven benchmarks (GEMM, Monte Carlo, Gray-Scott, HPC-CG, and NAS EP, FT, and MG), it achieves geometric-mean speedups of 5.8× over cuPyNumeric and 2.4× over Dagger.jl, and matches JACC.jl despite JACC.jl's lower-level API, with the lowest average cyclomatic complexity of the three. Unmodified Krylov.jl and OrdinaryDiffEq.jl solvers weak-scale on cuNumeric.jl arrays and approach CUDA.jl at larger problem sizes. Kernel fusion is key: it gives an order-of-magnitude speedup on Gray-Scott and 5.5× on Monte Carlo over unfused code.",
      links: [{ label: 'Benchmark results', url: 'https://julialegate.github.io/cuNumeric.jl/stable/benchmarks/results' }],
      readMore: { command: 'open /home/projects/cunumeric' },
    },
    {
      topic: 'hardware',
      keywords: ['hardware', 'supercomputer', 'supercomputers', 'cluster', 'clusters', 'architecture', 'architectures', 'palmetto', 'a100', 'h200', 'dimm', 'dimms', 'amd', 'intel', 'dell'],
      phrases: ['hardware has he worked with', 'what gpus', 'gpus has he used', 'which gpus'],
      answer: "David has worked with NVIDIA GPUs (cuNumeric.jl, A100s and up to 8×H200), UPMEM Processing-in-Memory DIMMs (Legion PIM and PolymerPIM), CGRAs, and FPGAs. At Clemson he ran research on the Palmetto Cluster and helped build a competition cluster with Dell and Intel for the Student Cluster Competition.",
    },
    {
      topic: 'cuNumeric.jl',
      keywords: ['cunumeric', 'julia', 'gpu', 'gpus', 'arrays', 'ndarray', 'legate', 'nvidia', 'ipdps', 'documentation', 'docs', 'adoption'],
      phrases: ['what is cunumeric', 'about cunumeric', 'cunumeric relate', 'julia work', 'julia project', 'julia array project', 'gpu work', 'used by', 'use his work', 'uses his work', 'nvidia use', 'industry collaboration', 'with nvidia', 'what does he do with nvidia', 'at nvidia'],
      answer: `cuNumeric.jl, developed with collaborators at Carnegie Mellon University, Los Alamos National Laboratory, and NVIDIA, is a Julia array library that lets existing code run on multiple GPUs without modification, even code written with no parallel or GPU execution in mind. Its NDArray type implements Julia's AbstractArray interface, so existing libraries such as Krylov.jl and OrdinaryDiffEq.jl run on it unchanged, while the Legate ecosystem uses Legion underneath to organize deferred computations, manage data, and schedule work across resources such as NVIDIA GPUs.\n\nThe project grew out of an industry collaboration with NVIDIA, which the ${nvidiaArticle.data.venue} podcast covered in ${nvidiaArticle.date.getUTCFullYear()}.\n\nPaper: "${cunumericPaper.data.title}" (${cunumericPaper.data.venue}).`,
      links: [
        { label: 'GitHub', url: 'https://github.com/JuliaLegate/cuNumeric.jl/' },
        { label: 'Documentation', url: 'https://julialegate.github.io/cuNumeric.jl/stable/' },
        { label: `${nvidiaArticle.data.venue} podcast episode`, url: nvidiaArticle.data.url },
      ],
      readMore: { command: 'open /home/projects/cunumeric' },
    },
    {
      topic: 'cuNumeric.jl features',
      keywords: ['cunumeric', 'stencil', 'stencils', 'pde', 'pdes', 'einsum', 'linear algebra', 'matrix multiplication', 'monte carlo', 'features', 'api', 'supported', 'operations', 'accelerate', 'krylov', 'ordinarydiffeq', 'composable', 'composability', 'temporaries'],
      phrases: ['what can cunumeric do', 'cunumeric features', 'cunumeric api', 'what is the cunumeric api', 'what operations', 'how does cunumeric work', 'how does it work', 'partial differential equations', 'kernel fusion', 'operator fusion', 'existing libraries', 'what is accelerate', 'accelerate macro'],
      answer: "cuNumeric.jl's NDArray behaves like a Julia Array but can be split across the GPUs and nodes of a distributed system. Operations on NDArrays aren't run immediately: its C++ layer turns them into asynchronous tasks that Legion schedules and load-balances across the hardware, reusing distributed kernels from cuPyNumeric. Julia macros (including @accelerate) fuse eligible array operations and elide temporaries, cutting kernel launches and memory traffic without changing the compiler or runtime. Because NDArray implements Julia's AbstractArray interface, existing libraries such as Krylov.jl and OrdinaryDiffEq.jl can run on multiple GPUs unmodified. The API covers common linear algebra (matrix multiplication, einsum), many unary and binary operations, and stencil operations for solving partial differential equations; demos include a stencil PDE solver, Monte Carlo integration, and SGEMM.",
      links: [{ label: 'Documentation', url: 'https://julialegate.github.io/cuNumeric.jl/stable/' }],
      readMore: { command: 'open /home/projects/cunumeric' },
    },
    {
      topic: 'Science in Parallel feature',
      keywords: ['podcast', 'press', 'media', 'featured', 'coverage'],
      phrases: ['science in parallel', 'industry collaboration story', 'fellows forge', 'in the news', 'been featured'],
      answer: `The ${nvidiaArticle.data.venue} podcast featured David in the episode "${nvidiaArticle.data.title}" (${monthYear(nvidiaArticle.date)}). It tells how, in 2024, he and a fellow Ph.D. student walked up to NVIDIA's booth at the Supercomputing conference with an idea that became cuNumeric.jl, now in beta testing.`,
      links: [{ label: `${nvidiaArticle.data.venue} podcast episode`, url: nvidiaArticle.data.url }],
      readMore: { prompt: 'Would you like to open the episode? (y/n)', url: nvidiaArticle.data.url },
    },
    {
      topic: 'JuliaCon talk',
      keywords: ['juliacon'],
      phrases: ['juliacon talk', 'juliacon 2025', 'talk at juliacon', 'at juliacon', 'julia conference'],
      answer: `At ${juliaconTalk.data.venue} (${monthYear(juliaconTalk.date)}), David presented "${juliaconTalk.data.title}", covering the technology behind cuNumeric.jl, an overview of its API, and scaling results for a stencil PDE solver, Monte Carlo integration, and SGEMM.`,
      links: [
        { label: 'Slides', url: juliaconTalk.data.links.Slides },
        { label: 'Abstract', url: juliaconTalk.data.links.Abstract },
      ],
    },
    {
      topic: 'Legion runtime',
      keywords: ['legion', 'runtime'],
      phrases: ['what is legion', 'legion runtime', 'task based scheduler', 'data movement'],
      answer: "Legion is a task-based runtime for programming distributed, heterogeneous systems. It manages parallel work and data movement across different processors and accelerators. David's work connects to Legion in two ways: cuNumeric.jl uses the Legion-based Legate ecosystem to run array-oriented Julia applications across distributed systems and NVIDIA GPUs, while Legion PIM extends the runtime to support UPMEM Processing-in-Memory accelerators.",
      links: [
        { label: 'Legion', url: 'https://legion.stanford.edu/' },
        { label: 'cuNumeric.jl GitHub', url: 'https://github.com/JuliaLegate/cuNumeric.jl/' },
        { label: 'cuNumeric.jl documentation', url: 'https://julialegate.github.io/cuNumeric.jl/stable/' },
        { label: 'Legion PIM GitHub', url: 'https://github.com/PrescienceLab/upmem-legion' },
      ],
    },
    {
      topic: 'Julia language',
      keywords: ['julia'],
      phrases: ['julia language', 'julia programming language', 'why julia'],
      answer: "Julia is a high-level programming language built for fast numerical and scientific computing. Code is compiled just in time, and multiple dispatch picks a method by the types of all its arguments, so generic code written for one array type also runs on others. David builds on that in cuNumeric.jl, whose arrays let existing Julia libraries run across multiple GPUs.",
      links: [{ label: 'Julia', url: 'https://julialang.org/' }],
      readMore: { command: 'open /home/projects/cunumeric' },
    },
  ];
};

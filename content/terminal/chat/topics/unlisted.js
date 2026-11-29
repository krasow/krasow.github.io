// Chat answers: the catch-all for technologies the site does not list. Loaded last, so any more specific topic wins a tie.

import { andList } from '../context.js';

// prettier-ignore
export default ({ site, skills }) => [
  {
    topic: 'unlisted technologies',
    // Loses every tie: only answers when nothing more specific matches.
    catchAll: true,
    keywords: ['git', 'linux', 'unix', 'docker', 'kubernetes', 'k8s', 'cloud', 'aws', 'azure', 'gcp', 'slurm', 'openmp', 'openacc', 'java', 'javascript', 'typescript', 'rust', 'go', 'golang', 'fortran', 'numpy', 'cupy', 'hip', 'rocm', 'sycl', 'kokkos', 'raja', 'mlir', 'profiling', 'profiler', 'nsight', 'testing', 'tests', 'ci', 'sql', 'production'],
    phrases: ['production code', 'write tests', 'unit tests', 'cloud experience', 'cloud computing', 'experience with kubernetes', 'kubernetes experience', 'experience with docker'],
    answer: `David's site doesn't say whether he uses that specifically. The skills it lists are ${andList(skills)}, plus GPUs, Processing-in-Memory, CGRAs, and FPGAs. For anything else, ask him at ${site.email}.`,
  },
];

// Chat answers: Lossy compression research.

// prettier-ignore
export default ({ paperLink }) => [
  {
    topic: 'compression GitHub repository',
    keywords: [],
    phrases: ['compression github', 'compression repo', 'compression repository', 'github compression work'],
    answer: "David's correlation-compressibility work is available in the FTHPC Correlation_Compressibility repository.",
    links: [{ label: 'GitHub', url: 'https://github.com/FTHPC/Correlation_Compressibility' }],
  },
  {
    topic: 'lossy compression research',
    keywords: ['compression', 'lossy', 'prediction', 'scientific data', 'argonne', 'clemson', 'compressibility', 'drbsd', 'ijhpca', 'libpressio', 'sz', 'error bounded'],
    phrases: ['cluster paper', 'cluster 2023', 'lossy compression', 'compression work', 'compression papers', 'compressibility work', 'compression ratios'],
    answer: 'David began his research at Clemson in collaboration with Argonne National Laboratory, developing statistical methods to predict error-bounded lossy compression ratios for scientific data.\n\nRelated papers:',
    links: ['CLUSTER23', 'IJHPCA23', 'DRBSD21'].map(paperLink),
    readMore: { command: 'open /home/projects/compression' },
  },
];

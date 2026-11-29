// Chat answers: Processing-in-Memory: Legion PIM, PolymerPIM, and where that work happened.

import { monthYear, byId, bySlug } from '../../context.js';

// prettier-ignore
export default ({ collections, publications }) => {
  const polymerPaper = bySlug(publications, 'polymerpim');
  const polymerPoster = byId(collections.posters, 'CSGF26');
  return [
    {
      topic: 'Legion PIM GitHub repository',
      keywords: [],
      phrases: ['legion pim github', 'legion pim repo', 'legion pim repository', 'legion pims github', 'legion pims repo', 'legion pims repository'],
      answer: 'The Legion PIM repository is hosted by PrescienceLab on GitHub.',
      links: [{ label: 'GitHub', url: 'https://github.com/PrescienceLab/upmem-legion' }],
    },
    {
      topic: 'PolymerPIM',
      keywords: ['polymerpim', 'polymer', 'fusion', 'deferred', 'asplos'],
      phrases: ['deferred execution', 'vertical and horizontal fusion', 'what is polymerpim'],
      answer: `PolymerPIM is David's work on making Processing-in-Memory (PIM) systems both easy to program and fast, using deferred execution to enable vertical and horizontal fusion of PIM operations.\n\nPaper: "${polymerPaper.data.title}" (${polymerPaper.data.venue}).\nPoster: "${polymerPoster.data.title}", ${polymerPoster.data.venue} (${monthYear(polymerPoster.date)}).`,
      links: [{ label: 'Poster', url: polymerPoster.data.file }],
    },
    {
      topic: 'processing in memory',
      keywords: ['pim', 'pims', 'processing in memory', 'upmem', 'memory accelerator', 'legion', 'legionpim'],
      phrases: ['what is pim', 'what is processing in memory', 'pim work', 'pim accelerators', 'legion pim', 'upmem legion'],
      answer: "Processing-in-Memory (PIM) places compute capabilities in or near memory so data can be processed without repeatedly moving it to a traditional CPU or GPU. This can reduce the cost and bottleneck of data movement for memory-intensive workloads. David's Legion PIM work integrates UPMEM's PIM processors into the Legion runtime, using Legion to schedule tasks and manage data transfers while making the accelerators easier to program. His newer work, PolymerPIM, uses deferred execution to fuse PIM operations.",
      hint: 'Try asking about PolymerPIM.',
      links: [{ label: 'Legion PIM GitHub', url: 'https://github.com/PrescienceLab/upmem-legion' }],
      readMore: { command: 'open /home/projects/legionpim' },
    },
    {
      topic: 'Prescience Lab',
      keywords: ['prescience', 'prescience lab', 'lab', 'group', 'research group'],
      phrases: ['what lab', 'which lab'],
      answer: 'David is a member of the Prescience Lab at Northwestern University, advised by Peter Dinda.',
      links: [{ label: 'PrescienceLab on GitHub', url: 'https://github.com/PrescienceLab' }],
    },
    {
      topic: 'Los Alamos National Laboratory',
      keywords: ['lanl', 'los alamos', 'pat mccormick', 'laboratory', 'lab'],
      phrases: ['at lanl', 'lanl collaboration'],
      answer: 'In summer 2024, David was a visiting student at Los Alamos National Laboratory, adding UPMEM PIM support to the Legion runtime and researching automated mapping of application kernels onto distributed heterogeneous systems.',
    },
  ];
};

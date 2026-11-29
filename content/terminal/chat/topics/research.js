// Chat answers: Research themes and the smaller projects.

import { monthYear, bullets, byId } from '../context.js';

// prettier-ignore
export default ({ site, collections, publications, paperLink }) => {
  const constellationTalk = byId(collections.presentations, 'CONSTELLATION23');
  const village = byId(publications, 'VILLAGE25');
  const projects = collections.projects
    .filter((project) => project.data.card)
    .sort((a, b) => a.data.card.order - b.data.card.order);
  return [
    {
      topic: 'scheduling research',
      keywords: ['scheduling', 'scheduler', 'schedulers', 'resource scheduling', 'task scheduling'],
      phrases: ['scheduling work', 'scheduling research'],
      answer: 'Scheduling across distributed heterogeneous systems runs through David\'s work: cuNumeric.jl relies on the Legion-based Legate runtime to schedule Julia array operations across multiple GPUs, and his PIM work uses Legion to schedule tasks and data movement on UPMEM Processing-in-Memory accelerators.',
      readMore: {
        prompt: 'Would you like to see his related projects? (y/n)',
        command: 'ls /home/projects',
      },
    },
    {
      topic: 'projects',
      keywords: ['project', 'projects', 'portfolio'],
      phrases: ['what has he built'],
      answer: `David's projects:\n${bullets(projects.map((project) => `${project.data.card.name} — ${project.data.card.org}`))}`,
      command: 'ls /home/projects',
    },
    {
      topic: 'open source',
      keywords: ['open source', 'opensource', 'contribution', 'contributions', 'contributor', 'contributed'],
      phrases: ['open source projects', 'open source work'],
      answer: 'David develops cuNumeric.jl (JuliaLegate) and Legion PIM (PrescienceLab), and contributed to Libpressio, an Argonne compression library. His lossy compression research code is in the FTHPC Correlation_Compressibility repository.',
      links: [
        { label: 'cuNumeric.jl', url: 'https://github.com/JuliaLegate/cuNumeric.jl/' },
        { label: 'Legion PIM', url: 'https://github.com/PrescienceLab/upmem-legion' },
        { label: 'Libpressio', url: 'https://github.com/CODARcode/libpressio' },
        { label: 'Correlation_Compressibility', url: 'https://github.com/FTHPC/Correlation_Compressibility' },
        { label: 'GitHub profile', url: site.github },
      ],
    },
    {
      topic: 'AI and machine learning',
      keywords: ['machine learning', 'ml', 'ai', 'deep learning', 'pytorch', 'tensorflow', 'llm', 'llms', 'neural'],
      phrases: ['machine learning experience', 'ai experience'],
      answer: "David's site doesn't list machine learning work. His research asks how emerging AI-focused heterogeneous accelerators can support the workloads of HPC domain scientists.",
      hint: 'Ask about his research or skills.',
    },
    {
      topic: 'research interests',
      keywords: ['work', 'research', 'hpc', 'high performance computing', 'distributed', 'heterogeneous', 'accelerators', 'domain scientists', 'thesis', 'dissertation', 'passionate', 'passion', 'impact', 'impactful', 'interested', 'interests', 'excited', 'specialize', 'specializes', 'specialty', 'specialization', 'expertise', 'expert', 'focus'],
      phrases: ['phd thesis', 'distributed systems', 'he passionate about', 'he excited about', 'what interests him', 'what does he do', 'what does he study', 'area of cs', 'scientific workloads', 'emerging accelerators', 'intended users', 'accelerator research'],
      answer: 'David studies distributed heterogeneous computing, especially ways to make emerging accelerators practical for scientific workloads and the domain scientists who run them. His current work explores raising the level of abstraction for programming them, from multi-GPU systems to Processing-in-Memory (PIM).',
    },
    {
      topic: 'research motivation',
      keywords: ['motivation', 'motivated', 'motivates', 'moore'],
      phrases: ['why does he work', 'why does he study', 'why pim', 'why julia', 'why processing in memory', 'why heterogeneous', 'what motivates him', 'what motivates', 'what drives him', 'why does he care', 'what problem', 'trying to solve', 'moores law', 'research question', 'big picture', 'long term goal', 'research vision'],
      answer: "The end of Moore's law has led to new specialized architectures, and AI companies are driving today's accelerator boom. David's guiding question is how those emerging AI-focused heterogeneous accelerators can support the workloads of HPC domain scientists. Today, scientists often have to rewrite their code with specialized directives for each new device, so he builds higher-level abstractions that hide that work: Julia arrays that run across distributed GPUs (cuNumeric.jl) and runtime support that makes Processing-in-Memory easier to program (Legion PIM and PolymerPIM).",
      readMore: { command: 'cat /home/about.pg' },
    },
    {
      topic: 'Constellation Project',
      keywords: ['constellation', 'frictionless', 'database', 'databases', 'queries', 'sql'],
      phrases: ['constellation project', 'constellation workshop', 'tpc h', 'decision support', 'database queries'],
      answer: `David's research is part of the Constellation Project, which aims to enable frictionless heterogeneous parallelism. At the ${constellationTalk.data.venue} (${monthYear(constellationTalk.date)}) he presented "${constellationTalk.data.title}", which explored running decision-support queries (e.g., TPC-H) on UPMEM PIM and, as future work, targeting UPMEM through the Village toolchain.`,
      links: [
        { label: 'Constellation Project', url: 'https://constellation-project.net/' },
        { label: 'Slides', url: constellationTalk.data.links.Slides },
      ],
    },
    {
      topic: 'Village',
      keywords: ['village'],
      phrases: ['what is village', 'village toolchain', 'village report', 'village paper', 'village technical report'],
      answer: `"${village.data.title}" (${village.data.venue}, ${village.date.getUTCFullYear()}) comes from Peter Dinda's group; David is a co-author. His ${constellationTalk.data.venue} talk proposed targeting UPMEM PIM through the Village toolchain.`,
      links: [paperLink('VILLAGE25')],
    },
  ];
};

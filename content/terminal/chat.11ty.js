// The CLI's `chat` knowledge base (/terminal/data/chat.json). Answers are
// written here; facts (contact details, education, awards, papers, roles,
// skills) are pulled from content/ so the chat can't drift from the site.
// terminal/js/apps/chat.js validates the shape on load.

const monthYear = (date) =>
  date.toLocaleString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' });
const bullets = (lines) => lines.map((line) => `• ${line}`).join('\n');
const andList = (items) =>
  items.length < 3 ? items.join(' and ') : `${items.slice(0, -1).join(', ')}, and ${items.at(-1)}`;
const byId = (items, id) => {
  const item = items.find((entry) => entry.data.id === id);
  if (!item) throw new Error(`chat.11ty.js: no entry with id ${id}`);
  return item;
};
// Slug without the date prefix, which Eleventy only strips from full dates.
const bySlug = (items, slug) => {
  const item = items.find((entry) => entry.fileSlug.replace(/^\d{4}(?:-\d{2})?-/, '') === slug);
  if (!item) throw new Error(`chat.11ty.js: no entry named ${slug}`);
  return item;
};

export const data = {
  permalink: '/terminal/data/chat.json',
  eleventyExcludeFromCollections: true,
};

export function render({ site, collections }) {
  const cv = collections.cv[0].data;
  const skills = collections.all.find((page) => page.inputPath === './content/index.md').data
    .skills;
  const publications = [...collections.publications].reverse();
  const experience = [...collections.experience].reverse();
  const [, bachelors] = cv.education;
  const cunumericPaper = bySlug(publications, 'cunumeric-jl');
  const polymerPaper = bySlug(publications, 'polymerpim');
  const polymerPoster = byId(collections.posters, 'CSGF26');
  const nvidiaArticle = bySlug(collections.news, 'science-in-parallel');
  const talks = [...collections.presentations].reverse();
  const posters = [...collections.posters].reverse();
  const phdStart = cv.education[0].date.split(' ')[0];
  const csgf = cv.awards.find((award) =>
    award.title.includes('Computational Science Graduate Fellowship'),
  );
  const csgfNews = bySlug(collections.news, 'northwestern-csgf');
  const argonneNews = bySlug(collections.news, 'argonne-posters');
  const juliaconTalk = byId(collections.presentations, 'JULIACON25');
  const constellationTalk = byId(collections.presentations, 'CONSTELLATION23');
  const gradSchoolTalk = byId(collections.presentations, 'GRADSCHOOL22');
  const srcPoster = byId(collections.posters, 'SC22');
  const village = byId(publications, 'VILLAGE25');
  const firstPlace = cv.awards.find((award) => award.title.startsWith('First Place'));
  const summary = collections.snippets[0].templateContent.trim();
  const projects = collections.projects
    .filter((project) => project.data.card)
    .sort((a, b) => a.data.card.order - b.data.card.order);
  const firstAuthored = publications.filter((paper) =>
    paper.data.authors.startsWith(site.authorName),
  ).length;
  const skillWords = skills.map((skill) => skill.toLowerCase());
  const coauthors = [
    ...new Set(
      publications
        .flatMap((paper) => paper.data.authors.split(', '))
        .filter((name) => name !== site.authorName),
    ),
  ];
  const paperLine = (paper) =>
    `"${paper.data.title}" (${paper.data.venue}, ${paper.date.getUTCFullYear()})`;
  const firstPaper = publications.at(-1);
  const newest = (papers) =>
    papers.filter((paper) => paper.date.getUTCFullYear() === papers[0].date.getUTCFullYear());
  const latestPapers = newest(publications);
  // Accepted: not under submission and not a tech report.
  const latestAccepted = newest(
    publications.filter((paper) => !/^under review|technical report/i.test(paper.data.venue)),
  );
  const paperLink = (id) => {
    const paper = byId(publications, id);
    return { label: `${id} — ${paper.data.title}`, url: paper.data.links?.PDF ?? paper.data.url };
  };

  // One answer per co-author, matched by surname ("what does he do with Lee").
  // His advisors have their own answers; two-letter surnames are too ambiguous.
  const advisors = ['P. Dinda', 'J. C. Calhoun'];
  const coauthorEntries = coauthors
    .filter((name) => !advisors.includes(name))
    .map((name) => [name, name.split(' ').at(-1)])
    .filter(([, surname]) => surname.length > 2)
    .map(([name, surname]) => {
      const papers = publications.filter((paper) => paper.data.authors.split(', ').includes(name));
      return {
        topic: `co-author ${name}`,
        keywords: [surname.toLowerCase()],
        phrases: [
          `with ${surname}`,
          `who is ${surname}`,
          `what does he do with ${surname}`,
          `work with ${surname}`,
        ],
        answer: `${name} is a co-author with David on:`,
        links: papers.map((paper) => {
          const url = paper.data.links?.PDF ?? paper.data.url ?? paper.data.links?.Code;
          if (!url) throw new Error(`chat.11ty.js: no link for ${paper.inputPath}`);
          const venue = paper.data.short ?? paper.data.venue;
          const where = /\d{4}/.test(venue) ? venue : `${venue}, ${paper.date.getUTCFullYear()}`;
          return { label: `${paper.data.title} (${where})`, url };
        }),
      };
    });

  // prettier-ignore
  const entries = [
    {
      topic: 'cooked easter egg',
      keywords: [],
      phrases: ['am i cooked'],
      answer: 'Yes.',
    },
    {
      topic: 'name',
      keywords: ['name', 'named', 'called', 'full name', 'krasow', 'pronounce', 'pronunciation'],
      phrases: ['what should i call'],
      answer: `His name is ${site.name}.`,
    },
    {
      topic: 'current role and university',
      keywords: ['who', 'identity', 'bio', 'biography', 'introduce', 'phd candidate', 'northwestern', 'student', 'current', 'school', 'university', 'advisor', 'peter dinda', 'department'],
      phrases: ['about david', 'tell me about david', 'quick bio', 'learn more about him', 'find more', 'current position'],
      answer: 'David is a Computer Science Ph.D. candidate at Northwestern University, advised by Peter Dinda.',
      hint: 'Try asking about his work in Julia, lossy compression, or PIM.',
      readMore: { command: 'cat /home/about.pg' },
    },
    {
      topic: 'summary',
      keywords: ['summary', 'overview', 'pitch', 'strengths', 'strength', 'yourself', 'fit', 'qualified', 'qualifications'],
      phrases: ['why should we hire', 'why hire', 'good fit', 'tell me about yourself', 'elevator pitch', 'what makes him', 'qualified for', 'what is he good at', 'good candidate', 'strong candidate'],
      answer: summary,
      hint: 'Ask about his research, skills, or availability.',
      readMore: {
        prompt: 'Would you like to open his CV? (y/n)',
        command: 'open /home/cv.pg',
      },
    },
    {
      topic: 'Northwestern experience',
      keywords: ['peter dinda'],
      phrases: ['at northwestern', 'northwestern research', 'northwestern work', 'doing for phd', 'phd research', 'research is he doing', 'doctoral work', 'current project', 'current work', 'currently working', 'working on now', 'he working on', 'doing right now', 'doing now', 'up to these days', 'recent work', 'latest work', 'latest research'],
      answer: 'At Northwestern University, David is a Computer Science Ph.D. candidate advised by Peter Dinda. His work there includes cuNumeric.jl, for running Julia array programs across distributed GPU systems, and PolymerPIM, which uses deferred execution to make Processing-in-Memory systems both easy to program and fast.',
      hint: 'Try asking about cuNumeric.jl or PolymerPIM.',
    },
    {
      topic: 'Clemson experience',
      keywords: ['fthpc', 'jon calhoun'],
      phrases: ['at clemson', 'at argonne', 'clemson experience', 'clemson research', 'clemson work', 'undergraduate research', 'group undergraduate', 'cluster competition', 'student cluster', 'undergrad research', 'undergrad advisor', 'undergraduate advisor', 'advisor at clemson', 'clemson advisor', 'get into research', 'got into research', 'start doing research', 'first research', 'start research', 'started research', 'start his research', 'begin research', 'began research', 'research start', 'research career', 'first research experience', 'where did he start', 'how did he start', 'when did he start research'],
      answer: `At Clemson University, David earned a ${bachelors.title} and conducted undergraduate research with the FTHPC group under Jon Calhoun. He collaborated with Argonne National Laboratory on statistical methods for predicting error-bounded lossy compression ratios for scientific data. He also competed in the Student Cluster Competition at SC '21 and IndySCC at SC '22, building a cluster with Dell and Intel.`,
      readMore: {
        prompt: 'Would you like to read more about the compression project? (y/n)',
        command: 'open /home/projects/compression',
      },
    },
    {
      topic: 'graduation',
      keywords: ['graduation'],
      phrases: ['when does he graduate', 'when will he graduate', 'when is he graduating', 'expect to graduate', 'expected graduation', 'graduation date', 'when does he finish', 'when will he finish', 'when is he done', 'what year of his phd', 'what year is he', 'how far along', 'when did he start his phd', 'how long has he been'],
      answer: `David started his Ph.D. in Computer Science at Northwestern University in ${phdStart} and expects to graduate in ${site.expectedGraduation}.`,
      hint: 'Ask whether he is looking for a job or internship.',
    },
    {
      topic: 'education',
      keywords: ['education', 'school', 'go', 'attend', 'attended', 'graduate', 'graduated', 'study', 'studied', 'degree', 'degrees', 'major', 'undergrad', 'college', 'clemson', 'northwestern', 'bachelor', 'masters', 'doctorate', 'doctoral', 'computer engineering', 'computer science'],
      answer: `David's education:\n${bullets(cv.education.map((school) => `${school.title} — ${school.org} (${school.date})`))}`,
    },
    {
      topic: 'resume',
      keywords: ['resume', 'résumé'],
      answer: "David's resume is available as a PDF.",
      readMore: {
        prompt: 'Would you like to open his resume? (y/n)',
        command: 'open /home/resume.pdf',
      },
    },
    {
      topic: 'curriculum vitae',
      keywords: ['cv', 'curriculum vitae', 'vitae'],
      phrases: ['full cv'],
      answer: "David's full curriculum vitae is available on this site.",
      readMore: {
        prompt: 'Would you like to open his CV? (y/n)',
        command: 'open /home/cv.pg',
      },
    },
    {
      topic: 'programming background',
      keywords: ['programming', 'language', 'languages', 'skills', 'technical skills', 'technology', 'technologies', 'tools', 'compiler', 'compilers', 'cgra', 'cgras', 'fpga', 'fpgas', ...skillWords, 'software', 'engineer', 'developer', 'coding', 'code', 'systems programming'],
      phrases: ['technical strengths', 'software engineering', 'favorite language'],
      answer: `David's site lists these skills: ${skills.join(', ')}. Beyond GPUs, he has also worked with Processing-in-Memory (UPMEM PIM), CGRAs, and FPGAs.`,
      readMore: {
        prompt: 'Would you like to open his CV? (y/n)',
        command: 'open /home/cv.pg',
      },
    },
    {
      topic: 'experience and background',
      keywords: ['experience', 'background', 'career', 'professionally', 'employment', 'employer', 'workplace', 'history'],
      phrases: ['where has he worked', 'where did he work', 'places he worked', 'where was he a researcher', 'national laboratories', 'both argonne and los alamos', 'internship before', 'previous internships', 'past internships', 'prior internships', 'industry experience', 'years of experience', 'national lab', 'national labs', 'doe labs', 'interned at', 'how long was he', 'when was he at', 'worked in industry', 'worked at a startup', 'worked at a company'],
      answer: `David began his research career at Clemson University and worked with Argonne National Laboratory on lossy compression for scientific data. He is now a Computer Science Ph.D. candidate at Northwestern University, and in 2024 was a visiting student at Los Alamos National Laboratory.\n\nRoles:\n${bullets(experience.map((job) => `${job.data.title}, ${job.data.org} (${monthYear(job.date)} – ${job.data.end})`))}`,
      readMore: { command: 'cat /home/experience.pg' },
    },
    {
      topic: 'hiring availability',
      keywords: ['hire', 'hiring', 'available', 'availability', 'recruit', 'recruiting', 'job', 'jobs', 'internship', 'intern', 'full time', 'full-time', 'role', 'roles', 'position', 'positions', 'opportunity', 'opportunities', 'start', 'recruiter', 'recruiters', 'startup', 'opening', 'openings'],
      phrases: ['open to work', 'available to work', 'looking for work', 'looking for a job', 'when can he start', 'start date', 'what kind of roles', 'type of position', 'would he be interested', 'would you be interested', 'are you interested', 'interested in joining', 'interested in working', 'want to work', 'like to work', 'recruiter at', 'i am a recruiter', 'we are hiring'],
      answer: `David is looking for an internship for 2027. He expects to graduate in ${site.expectedGraduation} and plans to begin looking for full-time positions around that time.`,
      readMore: {
        prompt: 'Would you like to download his contact card? (y/n)',
        command: 'download /home/contact.vcf',
      },
    },
    {
      topic: 'logistics',
      keywords: ['relocate', 'relocation', 'relocating', 'move', 'remote', 'remotely', 'hybrid', 'onsite', 'visa', 'sponsorship', 'sponsor', 'citizen', 'citizenship', 'clearance', 'authorization', 'authorized', 'salary', 'compensation', 'pay', 'references', 'reference', 'gpa', 'grades', 'academia', 'industry', 'postdoc', 'independently', 'independent', 'approach', 'strengths and weaknesses', 'weakness', 'weaknesses'],
      phrases: ['work authorization', 'security clearance', 'salary expectations', 'open to hybrid work', 'open to remote work', 'hybrid work', 'remote work', 'industry or academia', 'academia or industry', 'consider a postdoc', 'approach problems', 'work independently', 'problem solving'],
      answer: `David's site doesn't cover that. He's happy to discuss it directly at ${site.email}.`,
      readMore: {
        prompt: 'Would you like to see his contact info? (y/n)',
        command: 'cat /home/contact.md',
      },
    },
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
      topic: 'communication',
      keywords: ['communicator', 'communication', 'communicate', 'communicates', 'presenter', 'writer', 'writing'],
      phrases: ['good communicator', 'communication skills', 'public speaking'],
      answer: `David has given ${talks.length} talks (including ${andList(talks.slice(0, 3).map((talk) => talk.data.venue))}), won ${firstPlace.title.replace(', ', ' in the ')} at ${firstPlace.org}, and has written ${publications.length} papers and reports. He also teaches and mentors students.`,
      readMore: { command: 'ls /home/presentations' },
    },
    {
      topic: 'teamwork and leadership',
      keywords: ['team', 'teams', 'teamwork', 'leadership', 'lead', 'led', 'collaborate', 'collaboration', 'collaborative', 'collaborator', 'collaborators', 'managed', 'manage', 'management', 'mentorship'],
      phrases: ['worked on a team', 'leadership experience', 'work well with others', 'works well with others', 'team player', 'managed a project', 'led a project'],
      answer: `David has competed on Clemson's Student Cluster Competition teams (SC '21 and IndySCC at SC '22), has collaborated with researchers at Argonne, Los Alamos National Laboratory, and NVIDIA, and teaches and mentors students:\n${bullets(cv.teaching.map((item) => `${item.title} — ${item.org} (${item.date})`))}`,
    },
    {
      topic: 'collaborators and co-authors',
      keywords: ['coauthor', 'coauthors', 'co-author', 'co-authors', 'collaborates'],
      phrases: ['who does he work with', 'who does he collaborate with', 'who has he worked with', 'collaborate with', 'co authors', 'co author'],
      answer: `David is advised by Peter Dinda at Northwestern and has collaborated with researchers at Argonne National Laboratory, Los Alamos National Laboratory, Carnegie Mellon University, and NVIDIA. His co-authors include ${andList(coauthors)}.`,
      command: 'ls /home/publications',
    },
    {
      topic: 'working with David',
      keywords: ['students', 'collaboration', 'collaborate'],
      phrases: ['work with him', 'work with david', 'taking students', 'mentor me', 'join his', 'collaborate with him', 'collaborate with david', 'research with him', 'research opportunities', 'can i work'],
      answer: `David is happy to hear from students and researchers interested in his work on programming distributed, heterogeneous systems. He has mentored master's and undergraduate researchers at Northwestern. Reach out at ${site.email} with a short note about what you'd like to work on.`,
      readMore: {
        prompt: 'Would you like to see his contact info? (y/n)',
        command: 'cat /home/contact.md',
      },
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
      keywords: ['work', 'research', 'hpc', 'high performance computing', 'distributed', 'heterogeneous', 'accelerators', 'domain scientists', 'thesis', 'dissertation', 'passionate', 'passion', 'interested', 'interests', 'excited', 'specialize', 'specializes', 'specialty', 'specialization', 'expertise', 'expert', 'focus'],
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
      phrases: ['performance engineering', 'scaled to', 'how many gpus'],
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
      phrases: ['what is cunumeric', 'cunumeric relate', 'julia work', 'julia project', 'julia array project', 'gpu work', 'used by', 'use his work', 'uses his work', 'nvidia use', 'industry collaboration', 'with nvidia', 'what does he do with nvidia', 'at nvidia'],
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
      phrases: ['juliacon talk', 'juliacon 2025', 'talk at juliacon', 'julia conference'],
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
    {
      topic: 'Department of Energy fellowship',
      keywords: ['doe', 'csgf', 'fellow', 'fellowship', 'computational science graduate fellowship', 'fund', 'funds', 'funded', 'funding', 'funder'],
      phrases: ['who funds', 'funds his', 'funding for his'],
      answer: `David is a recipient of the U.S. Department of Energy Computational Science Graduate Fellowship (DOE CSGF), awarded in ${csgf.date}. The fellowship supports Ph.D. students applying high-performance computing to research.`,
      links: [{ label: csgfNews.data.venue, url: csgfNews.data.url }],
    },
    {
      topic: 'awards',
      keywords: ['award', 'awards', 'honor', 'honors', 'prize', 'won', 'win', 'competition', 'accomplishment', 'accomplishments', 'achievement', 'achievements', 'proud', 'recognition'],
      answer: `David's awards and fellowships:\n${bullets(cv.awards.map((award) => `${award.title} — ${award.org} (${award.date})`))}`,
    },
    {
      topic: 'ACM Student Research Competition',
      keywords: ['src', 'acm', 'indyscc'],
      phrases: ['student research competition', 'acm src', 'sc22 award', 'won at sc22', 'win at sc22', 'best poster', 'first place'],
      answer: `At SC22, David won ${firstPlace.title.replace(', ', ' in the ')} with "${srcPoster.data.title}", which extended his statistical methods for predicting lossy compression ratios from 2D to 3D scientific data. His Clemson team also won Best Poster at IndySCC22.`,
      links: [
        { label: 'Poster', url: srcPoster.data.file },
        { label: argonneNews.data.title, url: argonneNews.data.url },
      ],
    },
    {
      topic: 'grad school advice',
      keywords: [],
      phrases: ['grad school', 'graduate school', 'apply to phd', 'applying to phd', 'phd application', 'phd applications', 'should i do a phd', 'choosing an advisor', 'grad school advice', 'talk about grad school', 'grad school talk'],
      answer: `David co-presented "${gradSchoolTalk.data.title}" at ${gradSchoolTalk.data.venue} (${monthYear(gradSchoolTalk.date)}), a talk and Q&A for undergraduates on the application process, choosing an advisor, and what graduate school can offer. Students considering a Ph.D. are welcome to reach out at ${site.email}.`,
      links: [{ label: 'Slides', url: gradSchoolTalk.data.links.Slides }],
    },
    {
      topic: 'teaching and mentoring',
      keywords: ['teaching', 'teach', 'taught', 'ta', 'teaching assistant', 'mentor', 'mentoring', 'mentored', 'course', 'class', 'operating systems'],
      phrases: ['who has he mentored', 'has he mentored', 'who did he mentor', 'classes has he taught'],
      answer: `David's teaching and mentoring:\n${bullets(cv.teaching.map((item) => `${item.title} — ${item.org} (${item.date})`))}`,
    },
    {
      topic: 'phone number',
      keywords: ['phone', 'number', 'telephone', 'mobile', 'call', 'text', 'texting', 'sms'],
      answer: `David's phone number is ${site.phone}.`,
      readMore: {
        prompt: 'Would you like to see more contact info? (y/n)',
        command: 'cat /home/contact.md',
      },
    },
    {
      topic: 'physical address',
      keywords: ['address', 'mailing address', 'physical address', 'street address'],
      answer: `David is based in ${site.location}. A street address is not publicly listed.`,
    },
    {
      topic: 'email address',
      keywords: ['email', 'email address', 'mail'],
      answer: `David's email address is ${site.email}.`,
      readMore: {
        prompt: 'Would you like to see more contact info? (y/n)',
        command: 'cat /home/contact.md',
      },
    },
    {
      topic: 'contact',
      keywords: ['contact', 'card', 'vcard', 'vcf', 'download', 'save', 'reach', 'location', 'located', 'live', 'lives', 'based', 'chicago', 'evanston', 'timezone'],
      phrases: ['contact card', 'download contact', 'save contact', 'recruiter reach', 'recruiter contact', 'best way to reach', 'reach him', 'get in touch', 'email and phone', 'phone and email', 'time zone', 'what timezone'],
      answer: `David is based in ${site.location} (US Central Time). You can reach him at ${site.email} or ${site.phone}, or run \`download contact.vcf\` to save his contact card.`,
      readMore: {
        prompt: 'Would you like to download his contact card? (y/n)',
        command: 'download /home/contact.vcf',
      },
    },
    {
      topic: 'meeting',
      keywords: ['meeting', 'meet', 'schedule', 'calendar', 'appointment', 'interview'],
      phrases: ['schedule a meeting', 'set up a call', 'book a time', 'set up a meeting', 'schedule a call'],
      answer: 'You can book a time with David on his calendar.',
      links: [{ label: 'Schedule a meeting', url: site.calendar }],
    },
    {
      topic: 'GitHub profile',
      keywords: ['github', 'github profile', 'github account', 'repositories', 'repos'],
      phrases: ['davids github', 'david github', 'his github', 'github profile', 'github account'],
      answer: "David's GitHub profile is @krasow, where you can find his public repositories and contributions.",
      links: [{ label: 'GitHub', url: site.github }],
    },
    {
      topic: 'LinkedIn',
      keywords: ['linkedin'],
      answer: "David's LinkedIn profile:",
      links: [{ label: 'LinkedIn', url: site.linkedin }],
    },
    {
      topic: 'Google Scholar',
      keywords: ['scholar', 'google scholar', 'citations', 'citation', 'h-index', 'hindex', 'index'],
      phrases: ['most cited', 'how many citations'],
      answer: "David's Google Scholar profile:",
      links: [
        { label: 'Google Scholar', url: site.scholar },
        { label: 'ORCID', url: site.orcid },
      ],
    },
    {
      topic: 'ORCID',
      keywords: ['orcid'],
      answer: `David's ORCID iD is ${site.orcid.split('/').at(-1)}.`,
      links: [{ label: 'ORCID', url: site.orcid }],
    },
    {
      topic: 'social media',
      keywords: ['twitter', 'bluesky', 'mastodon', 'instagram', 'social', 'socials', 'social media', 'blog', 'blogs', 'substack', 'medium'],
      answer: "David's site doesn't list Twitter/X or other social accounts. You can find him on LinkedIn, GitHub, Google Scholar, and ORCID.",
      links: [
        { label: 'LinkedIn', url: site.linkedin },
        { label: 'GitHub', url: site.github },
        { label: 'Google Scholar', url: site.scholar },
        { label: 'ORCID', url: site.orcid },
      ],
    },
    {
      topic: 'this site',
      keywords: ['website', 'eleventy', 'source code'],
      phrases: ['this site', 'this website', 'made this site', 'built this site', 'source code', 'made with ai', 'built with ai', 'personal website'],
      answer: "This is David's personal website, krasow.dev. It's built with Eleventy from Markdown, and this terminal was designed and built with help from AI tools. The source is on GitHub.",
      links: [{ label: 'Source on GitHub', url: 'https://github.com/krasow/krasow.github.io' }],
      readMore: { command: 'cat /home/ai-notice.md' },
    },
    {
      topic: 'personal',
      keywords: ['hobby', 'hobbies', 'fun', 'free time', 'personal', 'hometown', 'age', 'old', 'speak', 'spoken', 'pronouns'],
      phrases: ['where is he from', 'what does he do for fun', 'how old', 'languages does he speak', 'outside of work'],
      answer: `David's site focuses on his research and work, so it doesn't cover that. Feel free to ask him directly at ${site.email}.`,
    },
    {
      topic: 'greeting',
      keywords: ['hi', 'hello', 'hey', 'howdy'],
      answer: 'Hello! Ask me anything about David, or type `help` in chat mode for examples.',
    },
    {
      topic: 'thanks',
      keywords: ['thanks', 'thank', 'thx', 'appreciate'],
      answer: `You're welcome! You can reach David at ${site.email}.`,
    },
    {
      topic: 'about this chat',
      keywords: ['chatgpt', 'gpt', 'bot', 'chatbot', 'model', 'llm'],
      phrases: ['are you an ai', 'are you a bot', 'are you real', 'who are you', 'what are you', 'how do you work', 'what model', 'is this chatgpt', 'is this an llm', 'are you david'],
      answer: "I'm a small local model running in your browser, not an LLM: I match your question against answers written from the content of David's site. Your questions aren't sent anywhere. If I don't know something, email David at " + site.email + '.',
    },
    {
      topic: 'terminal help',
      keywords: ['commands', 'terminal', 'shell', 'game', 'games', 'snake', 'play', 'exit', 'quit', 'leave'],
      phrases: ['what commands', 'how do i use', 'how do i navigate', 'how do i exit', 'how do i leave', 'how do i quit', 'play a game', 'is there a game', 'easter egg', 'easter eggs'],
      answer: "This terminal is a small shell over David's site. Leave chat with `exit`, then try `ls` and `cd` to browse, `cat` or `open` to read pages, `grep` and pipes (`cat cv.pg | grep Argonne`) to search, `download contact.vcf` for his contact card, and `help` for everything else. There's also `snake`.",
    },
    {
      topic: 'what to ask',
      keywords: [],
      phrases: ['what can i ask', 'what can you do', 'what do you know', 'what should i ask', 'how does this work', 'tell me more', 'what else', 'anything else', 'more info', 'more details'],
      answer: 'Try asking about his research, skills, projects, publications, availability, or how to contact him. For example: "is he looking for an internship", "what languages does he know", or "how do I reach him".',
    },
    {
      topic: 'news and updates',
      keywords: ['news', 'update', 'updates', 'announcement', 'announcements', 'latest', 'recent'],
      answer: "Here are David's latest updates:",
      command: 'cat /home/news.pg',
    },
    {
      topic: 'first paper',
      keywords: [],
      phrases: ['first paper', 'first publication', 'earliest paper', 'oldest paper', 'first published'],
      answer: `David's first paper was ${paperLine(firstPaper)}, from his undergraduate research at Clemson with Argonne National Laboratory.`,
      links: [paperLink(firstPaper.data.id)],
    },
    {
      topic: 'latest accepted papers',
      keywords: [],
      phrases: ['latest accepted paper', 'latest accepted publication', 'recent accepted paper', 'recent accepted publication', 'latest published paper', 'recent published paper', 'latest peer reviewed', 'recent peer reviewed'],
      answer: `David's most recent accepted papers:\n${bullets(latestAccepted.map(paperLine))}`,
      links: latestAccepted.map((paper) => paperLink(paper.data.id)),
    },
    {
      topic: 'latest papers',
      keywords: [],
      phrases: ['latest paper', 'latest papers', 'newest paper', 'most recent paper', 'recent paper', 'recent papers', 'last paper', 'latest publication', 'newest publication', 'recent publication', 'recent publications', 'last publication', 'paper status', 'status of his papers', 'under review', 'papers accepted', 'paper accepted'],
      answer: `David's most recent papers:\n${bullets(latestPapers.map(paperLine))}`,
    },
    {
      topic: 'publications and papers',
      keywords: ['publication', 'publications', 'paper', 'papers', 'published', 'writing', 'list', 'submitted', 'review', 'read', 'pdf', 'pdfs', 'bibtex', 'bib', 'cite'],
      phrases: ['research papers', 'first author', 'first authored', 'read his papers', 'technical report', 'tech report', 'download his papers', 'his papers', 'where has he published', 'published at'],
      answer: `David's publications and technical reports:\n${bullets(publications.map((paper) => `${paper.data.title} — ${paper.data.venue} (${paper.date.getUTCFullYear()})`))}\n\nHe is first author on ${firstAuthored} of ${publications.length}. The published ones are in ~/publications:`,
      command: 'ls /home/publications',
    },
    {
      topic: 'latest talk',
      keywords: [],
      phrases: ['latest talk', 'most recent talk', 'recent talk', 'newest talk', 'last talk', 'latest presentation', 'most recent presentation'],
      answer: `David's most recent talk was "${talks[0].data.title}" at ${talks[0].data.venue} (${monthYear(talks[0].date)}).`,
      links: Object.entries(talks[0].data.links ?? {}).map(([label, url]) => ({ label, url })),
    },
    {
      topic: 'presentations and talks',
      keywords: ['presentation', 'presentations', 'talk', 'talks', 'slide', 'slides', 'lecture', 'lectures', 'presented', 'present', 'presenting', 'conference', 'conferences', 'spoke', 'speaker', 'speaking', 'supercomputing', 'sc', 'sc21', 'sc22'],
      phrases: ['research talks', 'conference slides', 'what conferences', 'conferences has he', 'conferences attended'],
      answer: `David's talks:\n${bullets(talks.map((talk) => `${talk.data.title} — ${talk.data.venue} (${monthYear(talk.date)})`))}\n\nSlides are in ~/presentations:`,
      command: 'ls /home/presentations',
    },
    {
      topic: 'posters',
      keywords: ['poster', 'posters', 'conference poster', 'research poster'],
      phrases: ['newest poster', 'latest poster', 'most recent poster', 'recent poster'],
      answer: `David's posters:\n${bullets(posters.map((poster) => `${poster.data.title} — ${poster.data.venue} (${monthYear(poster.date)})`))}\n\nPDFs are in ~/posters:`,
      command: 'ls /home/posters',
    },
    ...coauthorEntries,
    // Last, so ties go to the more specific topics above.
    {
      topic: 'unlisted technologies',
      keywords: ['git', 'linux', 'unix', 'docker', 'kubernetes', 'k8s', 'cloud', 'aws', 'azure', 'gcp', 'slurm', 'openmp', 'openacc', 'java', 'javascript', 'typescript', 'rust', 'go', 'golang', 'fortran', 'numpy', 'cupy', 'hip', 'rocm', 'sycl', 'kokkos', 'raja', 'mlir', 'profiling', 'profiler', 'nsight', 'testing', 'tests', 'ci', 'sql', 'production'],
      phrases: ['production code', 'write tests', 'unit tests', 'cloud experience', 'cloud computing', 'experience with kubernetes', 'kubernetes experience', 'experience with docker'],
      answer: `David's site doesn't say whether he uses that specifically. The skills it lists are ${andList(skills)}, plus GPUs, Processing-in-Memory, CGRAs, and FPGAs. For anything else, ask him at ${site.email}.`,
    },
  ];

  return `${JSON.stringify(
    {
      entries,
      fallback: `I don't know that from David's site. Try asking about his education, research, projects, skills, availability, publications, or contact information, or email him at ${site.email}.`,
    },
    null,
    2,
  )}\n`;
}

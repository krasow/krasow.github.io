// Chat answers: Papers, talks, posters, and one answer per co-author.

import { monthYear, bullets, paperLine } from '../context.js';

// One answer per co-author, matched by surname ("what does he do with Lee").
// His advisors have their own answers; two-letter surnames are too ambiguous.
const advisors = ['P. Dinda', 'J. C. Calhoun'];
const coauthorEntries = ({ publications, coauthors }) =>
  coauthors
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
          if (!url) throw new Error(`chat: no link for ${paper.inputPath}`);
          const venue = paper.data.short ?? paper.data.venue;
          const where = /\d{4}/.test(venue) ? venue : `${venue}, ${paper.date.getUTCFullYear()}`;
          return { label: `${paper.data.title} (${where})`, url };
        }),
      };
    });

// prettier-ignore
export default ({ site, publications, talks, posters, coauthors, paperLink }) => {
  const firstAuthored = publications.filter((paper) =>
    paper.data.authors.startsWith(site.authorName),
  ).length;
  const firstPaper = publications.at(-1);
  const newest = (papers) =>
    papers.filter((paper) => paper.date.getUTCFullYear() === papers[0].date.getUTCFullYear());
  const latestPapers = newest(publications);
  // Accepted: not under submission and not a tech report.
  const latestAccepted = newest(
    publications.filter((paper) => !/^under review|technical report/i.test(paper.data.venue)),
  );
  return [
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
    ...coauthorEntries({ publications, coauthors }),
  ];
};

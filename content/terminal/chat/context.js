// Shared lookups for the chat topics, built once per build from content/.

export const monthYear = (date) =>
  date.toLocaleString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' });
export const bullets = (lines) => lines.map((line) => `• ${line}`).join('\n');
export const andList = (items) =>
  items.length < 3 ? items.join(' and ') : `${items.slice(0, -1).join(', ')}, and ${items.at(-1)}`;
export const byId = (items, id) => {
  const item = items.find((entry) => entry.data.id === id);
  if (!item) throw new Error(`chat: no entry with id ${id}`);
  return item;
};
// Slug without the date prefix, which Eleventy only strips from full dates.
export const bySlug = (items, slug) => {
  const item = items.find((entry) => entry.fileSlug.replace(/^\d{4}(?:-\d{2})?-/, '') === slug);
  if (!item) throw new Error(`chat: no entry named ${slug}`);
  return item;
};

export function buildContext({ site, collections }) {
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
  return {
    site,
    collections,
    monthYear,
    bullets,
    andList,
    byId,
    bySlug,
    cv,
    skills,
    publications,
    experience,
    bachelors,
    cunumericPaper,
    polymerPaper,
    polymerPoster,
    nvidiaArticle,
    talks,
    posters,
    phdStart,
    csgf,
    csgfNews,
    argonneNews,
    juliaconTalk,
    constellationTalk,
    gradSchoolTalk,
    srcPoster,
    village,
    firstPlace,
    summary,
    projects,
    firstAuthored,
    skillWords,
    coauthors,
    paperLine,
    firstPaper,
    newest,
    latestPapers,
    latestAccepted,
    paperLink,
  };
}

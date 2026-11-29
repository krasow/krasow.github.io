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
export const paperLine = (paper) =>
  `"${paper.data.title}" (${paper.data.venue}, ${paper.date.getUTCFullYear()})`;

// What every topic receives. Lookups only one topic needs belong in that topic.
export function buildContext({ site, collections }) {
  const cv = collections.cv[0].data;
  const skills = collections.all.find((page) => page.inputPath === './content/index.md').data
    .skills;
  const publications = [...collections.publications].reverse();
  const talks = [...collections.presentations].reverse();
  const posters = [...collections.posters].reverse();
  const firstPlace = cv.awards.find((award) => award.title.startsWith('First Place'));
  const coauthors = [
    ...new Set(
      publications
        .flatMap((paper) => paper.data.authors.split(', '))
        .filter((name) => name !== site.authorName),
    ),
  ];
  const paperLink = (id) => {
    const paper = byId(publications, id);
    return { label: `${id} — ${paper.data.title}`, url: paper.data.links?.PDF ?? paper.data.url };
  };
  return {
    site,
    collections,
    cv,
    skills,
    publications,
    talks,
    posters,
    firstPlace,
    coauthors,
    paperLink,
  };
}

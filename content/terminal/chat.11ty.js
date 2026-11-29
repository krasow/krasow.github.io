// The CLI's `chat` knowledge base (/terminal/data/chat.json). Answers live in
// chat/topics/, laid out like a filesystem: one file per subject, grouped
// into folders, each folder with an index.js listing its contents. Facts
// (contact details, education, awards, papers, roles, skills) are pulled from
// content/ via chat/context.js so the chat can't drift from the site.
// terminal/js/apps/chat.js validates the shape on load.
//
// Order matters: when two answers score the same, the matcher keeps the one
// listed first, so each index.js lists specific topics before general ones,
// and `unlisted` comes last.

import topics from './chat/topics/index.js';
import { buildContext } from './chat/context.js';

export const data = {
  permalink: '/terminal/data/chat.json',
  eleventyExcludeFromCollections: true,
};

export function render({ site, collections }) {
  const entries = topics(buildContext({ site, collections }));
  return `${JSON.stringify(
    {
      entries,
      fallback: `I don't know that from David's site. Try asking about his education, research, projects, skills, availability, publications, or contact information, or email him at ${site.email}.`,
    },
    null,
    2,
  )}\n`;
}

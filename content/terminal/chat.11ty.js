// The CLI's `chat` knowledge base (/terminal/data/chat.json). Answers live in
// chat/topics/, laid out like a filesystem: every .js file under it, at any
// depth, is picked up automatically, so adding a topic means adding a file.
// Each one default-exports a function that takes the shared context and
// returns its answers. Facts (contact details, education, awards, papers,
// roles, skills) are pulled from content/ via chat/context.js so the chat
// can't drift from the site. terminal/js/apps/chat.js validates the shape on
// load.
//
// Order doesn't matter: the matcher breaks ties by relevance, not position.

import fs from 'node:fs/promises';
import { buildContext } from './chat/context.js';

const TOPICS = new URL('./chat/topics/', import.meta.url);

// Every topic file, sorted so the output is stable. The mtime query re-imports
// a file after it changes, so `eleventy --serve` picks up edits.
const loadTopics = async () => {
  const files = (await fs.readdir(TOPICS, { recursive: true }))
    .filter((file) => file.endsWith('.js'))
    .sort();
  return Promise.all(
    files.map(async (file) => {
      const url = new URL(file, TOPICS);
      const { mtimeMs } = await fs.stat(url);
      const topic = (await import(`${url}?v=${mtimeMs}`)).default;
      if (typeof topic !== 'function')
        throw new Error(`chat: ${file} must default-export a function returning answers`);
      return topic;
    }),
  );
};

export const data = {
  permalink: '/terminal/data/chat.json',
  eleventyExcludeFromCollections: true,
};

export async function render({ site, collections }) {
  const context = buildContext({ site, collections });
  const entries = (await loadTopics()).flatMap((topic) => topic(context));
  return `${JSON.stringify(
    {
      entries,
      fallback: `I don't know that from David's site. Try asking about his education, research, projects, skills, availability, publications, or contact information, or email him at ${site.email}.`,
    },
    null,
    2,
  )}\n`;
}

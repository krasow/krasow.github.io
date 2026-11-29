// All chat topics. Each folder has its own index.js listing what it contains.
// Listed in priority order: on a tie, the matcher keeps the earlier answer.
import about from './about/index.js';
import research from './research.js';
import projects from './projects/index.js';
import contact from './contact.js';
import meta from './meta.js';
import publications from './publications.js';
import unlisted from './unlisted.js';

const children = [about, research, projects, contact, meta, publications, unlisted];

export default (ctx) => children.flatMap((child) => child(ctx));

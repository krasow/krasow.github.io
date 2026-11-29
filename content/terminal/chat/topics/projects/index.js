// Projects: one file per project.
// Listed in priority order: on a tie, the matcher keeps the earlier answer.
import compression from './compression.js';
import cunumeric from './cunumeric.js';
import pim from './pim.js';

const children = [compression, cunumeric, pim];

export default (ctx) => children.flatMap((child) => child(ctx));

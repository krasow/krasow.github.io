// About David: who he is, how he works, and his recognition.
// Listed in priority order: on a tie, the matcher keeps the earlier answer.
import identity from './identity.js';
import career from './career.js';
import recognition from './recognition.js';

const children = [identity, career, recognition];

export default (ctx) => children.flatMap((child) => child(ctx));

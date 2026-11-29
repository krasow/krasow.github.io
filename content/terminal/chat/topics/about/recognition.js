// Chat answers: Fellowships and awards.

import { bullets, byId, bySlug } from '../../context.js';

// prettier-ignore
export default ({ collections, cv, firstPlace }) => {
  const csgf = cv.awards.find((award) =>
    award.title.includes('Computational Science Graduate Fellowship'),
  );
  const csgfNews = bySlug(collections.news, 'northwestern-csgf');
  const argonneNews = bySlug(collections.news, 'argonne-posters');
  const srcPoster = byId(collections.posters, 'SC22');
  return [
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
  ];
};

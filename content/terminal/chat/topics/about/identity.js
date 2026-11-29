// Chat answers: Who David is: name, role, summary, schooling, resume and CV.

import { bullets } from '../../context.js';

// prettier-ignore
export default ({ site, collections, cv }) => {
  const [, bachelors] = cv.education;
  const phdStart = cv.education[0].date.split(' ')[0];
  const summary = collections.snippets[0].templateContent.trim();
  return [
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
      phrases: ['about david', 'who is david', 'tell me about david', 'quick bio', 'learn more about him', 'find more', 'current position'],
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
  ];
};

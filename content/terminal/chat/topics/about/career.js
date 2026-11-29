// Chat answers: Skills, availability, and how he works with others.

import { monthYear, bullets, andList, byId } from '../../context.js';

// prettier-ignore
export default ({ site, collections, cv, skills, publications, talks, coauthors, firstPlace }) => {
  const experience = [...collections.experience].reverse();
  const gradSchoolTalk = byId(collections.presentations, 'GRADSCHOOL22');
  const skillWords = skills.map((skill) => skill.toLowerCase());
  return [
    {
      topic: 'programming background',
      keywords: ['programming', 'language', 'languages', 'skills', 'technical skills', 'technology', 'technologies', 'tools', 'compiler', 'compilers', 'cgra', 'cgras', 'fpga', 'fpgas', ...skillWords, 'software', 'engineer', 'developer', 'coding', 'code', 'systems programming'],
      phrases: ['technical strengths', 'software engineering', 'favorite language', 'know julia', 'cuda experience', 'programming experience'],
      answer: `David's site lists these skills: ${skills.join(', ')}. Beyond GPUs, he has also worked with Processing-in-Memory (UPMEM PIM), CGRAs, and FPGAs.`,
      readMore: {
        prompt: 'Would you like to open his CV? (y/n)',
        command: 'open /home/cv.pg',
      },
    },
    {
      topic: 'experience and background',
      keywords: ['experience', 'background', 'career', 'professionally', 'employment', 'employer', 'workplace', 'history'],
      phrases: ['where has he worked', 'where did he work', 'places he worked', 'where was he a researcher', 'national laboratories', 'both argonne and los alamos', 'internship before', 'previous internships', 'past internships', 'prior internships', 'industry experience', 'years of experience', 'national lab', 'national labs', 'doe labs', 'interned at', 'how long was he', 'when was he at', 'worked in industry', 'worked at a startup', 'worked at a company'],
      answer: `David began his research career at Clemson University and worked with Argonne National Laboratory on lossy compression for scientific data. He is now a Computer Science Ph.D. candidate at Northwestern University, and in 2024 was a visiting student at Los Alamos National Laboratory.\n\nRoles:\n${bullets(experience.map((job) => `${job.data.title}, ${job.data.org} (${monthYear(job.date)} – ${job.data.end})`))}`,
      readMore: { command: 'cat /home/experience.pg' },
    },
    {
      topic: 'hiring availability',
      keywords: ['hire', 'hiring', 'available', 'availability', 'recruit', 'recruiting', 'job', 'jobs', 'internship', 'intern', 'full time', 'full-time', 'role', 'roles', 'position', 'positions', 'opportunity', 'opportunities', 'start', 'recruiter', 'recruiters', 'startup', 'opening', 'openings'],
      phrases: ['open to work', 'available to work', 'want to work', 'looking for work', 'looking for a job', 'when can he start', 'start date', 'what kind of roles', 'type of position', 'would he be interested', 'would you be interested', 'are you interested', 'interested in joining', 'interested in working', 'want to work', 'like to work', 'recruiter at', 'i am a recruiter', 'we are hiring'],
      answer: `David is looking for an internship for 2027. He expects to graduate in ${site.expectedGraduation} and plans to begin looking for full-time positions around that time.`,
      readMore: {
        prompt: 'Would you like to download his contact card? (y/n)',
        command: 'download /home/contact.vcf',
      },
    },
    {
      topic: 'logistics',
      keywords: ['relocate', 'relocation', 'relocating', 'move', 'remote', 'remotely', 'hybrid', 'onsite', 'visa', 'sponsorship', 'sponsor', 'citizen', 'citizenship', 'clearance', 'authorization', 'authorized', 'salary', 'compensation', 'pay', 'references', 'reference', 'gpa', 'grades', 'academia', 'industry', 'postdoc', 'independently', 'independent', 'approach', 'weakness', 'weaknesses'],
      phrases: ['work authorization', 'security clearance', 'salary expectations', 'open to hybrid work', 'open to remote work', 'hybrid work', 'remote work', 'industry or academia', 'academia or industry', 'consider a postdoc', 'approach problems', 'work independently', 'problem solving', 'strengths and weaknesses'],
      answer: `David's site doesn't cover that. He's happy to discuss it directly at ${site.email}.`,
      readMore: {
        prompt: 'Would you like to see his contact info? (y/n)',
        command: 'cat /home/contact.md',
      },
    },
    {
      topic: 'communication',
      keywords: ['communicator', 'communication', 'communicate', 'communicates', 'presenter', 'writer', 'writing'],
      phrases: ['good communicator', 'communication skills', 'public speaking'],
      answer: `David has given ${talks.length} talks (including ${andList(talks.slice(0, 3).map((talk) => talk.data.venue))}), won ${firstPlace.title.replace(', ', ' in the ')} at ${firstPlace.org}, and has written ${publications.length} papers and reports. He also teaches and mentors students.`,
      readMore: { command: 'ls /home/presentations' },
    },
    {
      topic: 'teamwork and leadership',
      keywords: ['team', 'teams', 'teamwork', 'leadership', 'lead', 'led', 'collaborate', 'collaboration', 'collaborative', 'collaborator', 'collaborators', 'managed', 'manage', 'management', 'mentorship'],
      phrases: ['worked on a team', 'leadership experience', 'work well with others', 'works well with others', 'team player', 'managed a project', 'led a project'],
      answer: `David has competed on Clemson's Student Cluster Competition teams (SC '21 and IndySCC at SC '22), has collaborated with researchers at Argonne, Los Alamos National Laboratory, and NVIDIA, and teaches and mentors students:\n${bullets(cv.teaching.map((item) => `${item.title} — ${item.org} (${item.date})`))}`,
    },
    {
      topic: 'collaborators and co-authors',
      keywords: ['coauthor', 'coauthors', 'co-author', 'co-authors', 'collaborates'],
      phrases: ['who does he work with', 'who does he collaborate with', 'who has he worked with', 'collaborate with', 'co authors', 'co author'],
      answer: `David is advised by Peter Dinda at Northwestern and has collaborated with researchers at Argonne National Laboratory, Los Alamos National Laboratory, Carnegie Mellon University, and NVIDIA. His co-authors include ${andList(coauthors)}.`,
      command: 'ls /home/publications',
    },
    {
      topic: 'working with David',
      keywords: ['students', 'collaboration', 'collaborate'],
      phrases: ['work with him', 'work with david', 'taking students', 'mentor me', 'join his', 'collaborate with him', 'collaborate with david', 'research with him', 'research opportunities', 'can i work'],
      answer: `David is happy to hear from students and researchers interested in his work on programming distributed, heterogeneous systems. He has mentored master's and undergraduate researchers at Northwestern. Reach out at ${site.email} with a short note about what you'd like to work on.`,
      readMore: {
        prompt: 'Would you like to see his contact info? (y/n)',
        command: 'cat /home/contact.md',
      },
    },
    {
      topic: 'grad school advice',
      keywords: [],
      phrases: ['grad school', 'graduate school', 'apply to phd', 'applying to phd', 'phd application', 'phd applications', 'should i do a phd', 'choosing an advisor', 'grad school advice', 'talk about grad school', 'grad school talk'],
      answer: `David co-presented "${gradSchoolTalk.data.title}" at ${gradSchoolTalk.data.venue} (${monthYear(gradSchoolTalk.date)}), a talk and Q&A for undergraduates on the application process, choosing an advisor, and what graduate school can offer. Students considering a Ph.D. are welcome to reach out at ${site.email}.`,
      links: [{ label: 'Slides', url: gradSchoolTalk.data.links.Slides }],
    },
    {
      topic: 'teaching and mentoring',
      keywords: ['teaching', 'teach', 'taught', 'ta', 'teaching assistant', 'mentor', 'mentoring', 'mentored', 'course', 'class', 'operating systems'],
      phrases: ['who has he mentored', 'has he mentored', 'who did he mentor', 'classes has he taught'],
      answer: `David's teaching and mentoring:\n${bullets(cv.teaching.map((item) => `${item.title} — ${item.org} (${item.date})`))}`,
    },
  ];
};

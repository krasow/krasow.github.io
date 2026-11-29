// Chat answers: Contact details and profiles.

// prettier-ignore
export default ({ site }) => [
  {
    topic: 'phone number',
    keywords: ['phone', 'number', 'telephone', 'mobile', 'call', 'text', 'texting', 'sms'],
    answer: `David's phone number is ${site.phone}.`,
    readMore: {
      prompt: 'Would you like to see more contact info? (y/n)',
      command: 'cat /home/contact.md',
    },
  },
  {
    topic: 'physical address',
    keywords: ['address', 'mailing address', 'physical address', 'street address'],
    answer: `David is based in ${site.location}. A street address is not publicly listed.`,
  },
  {
    topic: 'email address',
    keywords: ['email', 'email address', 'mail'],
    answer: `David's email address is ${site.email}.`,
    readMore: {
      prompt: 'Would you like to see more contact info? (y/n)',
      command: 'cat /home/contact.md',
    },
  },
  {
    topic: 'contact',
    keywords: ['contact', 'card', 'vcard', 'vcf', 'download', 'save', 'reach', 'location', 'located', 'live', 'lives', 'based', 'chicago', 'evanston', 'timezone'],
    phrases: ['contact card', 'download contact', 'save contact', 'recruiter reach', 'recruiter contact', 'best way to reach', 'reach him', 'get in touch', 'email and phone', 'phone and email', 'time zone', 'what timezone'],
    answer: `David is based in ${site.location} (US Central Time). You can reach him at ${site.email} or ${site.phone}, or run \`download contact.vcf\` to save his contact card.`,
    readMore: {
      prompt: 'Would you like to download his contact card? (y/n)',
      command: 'download /home/contact.vcf',
    },
  },
  {
    topic: 'meeting',
    keywords: ['meeting', 'meet', 'schedule', 'calendar', 'appointment', 'interview'],
    phrases: ['schedule a meeting', 'set up a call', 'book a time', 'set up a meeting', 'schedule a call'],
    answer: 'You can book a time with David on his calendar.',
    links: [{ label: 'Schedule a meeting', url: site.calendar }],
  },
  {
    topic: 'GitHub profile',
    keywords: ['github', 'github profile', 'github account', 'repositories', 'repos'],
    phrases: ['davids github', 'david github', 'his github', 'github profile', 'github account'],
    answer: "David's GitHub profile is @krasow, where you can find his public repositories and contributions.",
    links: [{ label: 'GitHub', url: site.github }],
  },
  {
    topic: 'LinkedIn',
    keywords: ['linkedin'],
    answer: "David's LinkedIn profile:",
    links: [{ label: 'LinkedIn', url: site.linkedin }],
  },
  {
    topic: 'Google Scholar',
    keywords: ['scholar', 'google scholar', 'citations', 'citation', 'h-index', 'hindex', 'index'],
    phrases: ['most cited', 'how many citations'],
    answer: "David's Google Scholar profile:",
    links: [
      { label: 'Google Scholar', url: site.scholar },
      { label: 'ORCID', url: site.orcid },
    ],
  },
  {
    topic: 'ORCID',
    keywords: ['orcid'],
    answer: `David's ORCID iD is ${site.orcid.split('/').at(-1)}.`,
    links: [{ label: 'ORCID', url: site.orcid }],
  },
  {
    topic: 'social media',
    keywords: ['twitter', 'bluesky', 'mastodon', 'instagram', 'social', 'socials', 'social media', 'blog', 'blogs', 'substack', 'medium'],
    answer: "David's site doesn't list Twitter/X or other social accounts. You can find him on LinkedIn, GitHub, Google Scholar, and ORCID.",
    links: [
      { label: 'LinkedIn', url: site.linkedin },
      { label: 'GitHub', url: site.github },
      { label: 'Google Scholar', url: site.scholar },
      { label: 'ORCID', url: site.orcid },
    ],
  },
];

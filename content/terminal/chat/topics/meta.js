// Chat answers: Small talk, this site, and the chat itself.

// prettier-ignore
export default ({ site }) => [
  {
    topic: 'this site',
    keywords: ['website', 'eleventy', 'source code'],
    phrases: ['this site', 'this website', 'made this site', 'built this site', 'source code', 'made with ai', 'built with ai', 'personal website'],
    answer: "This is David's personal website, krasow.dev. It's built with Eleventy from Markdown, and this terminal was designed and built with help from AI tools. The source is on GitHub.",
    links: [{ label: 'Source on GitHub', url: 'https://github.com/krasow/krasow.github.io' }],
    readMore: { command: 'cat /home/ai-notice.md' },
  },
  {
    topic: 'personal',
    keywords: ['hobby', 'hobbies', 'fun', 'free time', 'personal', 'hometown', 'age', 'old', 'speak', 'spoken', 'pronouns'],
    phrases: ['where is he from', 'what does he do for fun', 'how old', 'languages does he speak', 'outside of work'],
    answer: `David's site focuses on his research and work, so it doesn't cover that. Feel free to ask him directly at ${site.email}.`,
  },
  {
    topic: 'greeting',
    keywords: ['hi', 'hello', 'hey', 'howdy'],
    answer: 'Hello! Ask me anything about David, or type `help` in chat mode for examples.',
  },
  {
    topic: 'thanks',
    keywords: ['thanks', 'thank', 'thx', 'appreciate'],
    answer: `You're welcome! You can reach David at ${site.email}.`,
  },
  {
    topic: 'about this chat',
    keywords: ['chatgpt', 'gpt', 'bot', 'chatbot', 'model', 'llm'],
    phrases: ['are you an ai', 'are you a bot', 'are you real', 'who are you', 'what are you', 'how do you work', 'what model', 'is this chatgpt', 'is this an llm', 'are you david'],
    answer: "I'm a small local model running in your browser, not an LLM: I match your question against answers written from the content of David's site. Your questions aren't sent anywhere. If I don't know something, email David at " + site.email + '.',
  },
  {
    topic: 'terminal help',
    keywords: ['commands', 'terminal', 'shell', 'game', 'games', 'snake', 'play', 'exit', 'quit', 'leave'],
    phrases: ['what commands', 'how do i use', 'how do i navigate', 'how do i exit', 'how do i leave', 'how do i quit', 'play a game', 'is there a game', 'easter egg', 'easter eggs'],
    answer: "This terminal is a small shell over David's site. Leave chat with `exit`, then try `ls` and `cd` to browse, `cat` or `open` to read pages, `grep` and pipes (`cat cv.pg | grep Argonne`) to search, `download contact.vcf` for his contact card, and `help` for everything else. There's also `snake`.",
  },
  {
    topic: 'what to ask',
    keywords: [],
    phrases: ['what can i ask', 'what can you do', 'what do you know', 'what should i ask', 'how does this work', 'tell me more', 'what else', 'anything else', 'more info', 'more details'],
    answer: 'Try asking about his research, skills, projects, publications, availability, or how to contact him. For example: "is he looking for an internship", "what languages does he know", or "how do I reach him".',
  },
  {
    topic: 'news and updates',
    keywords: ['news', 'update', 'updates', 'announcement', 'announcements', 'latest', 'recent'],
    answer: "Here are David's latest updates:",
    command: 'cat /home/news.pg',
  },
];

(() => {
  'use strict';

  const KNOWLEDGE_URL = '/terminal/data/chat.json';
  const MAX_KNOWLEDGE_BYTES = 512 * 1024;
  const DATA_COMMAND = /^(?:cat|download|ls|open) \/[A-Za-z0-9._/-]+$/;
  const SIDE_EFFECTING_COMMANDS = new Set(['download', 'open']);
  const validDataCommand = (command) => {
    if (typeof command !== 'string' || !DATA_COMMAND.test(command)) return false;
    const path = command.slice(command.indexOf(' ') + 1);
    return path
      .split('/')
      .every((part, index) => index === 0 || (part && part !== '.' && part !== '..'));
  };
  const validLink = (value) => {
    if (typeof value !== 'string' || value.includes('\\') || /[\u0000-\u001f\u007f]/.test(value))
      return false;
    if (value.startsWith('/') && !value.startsWith('//')) return true;
    try {
      const url = new URL(value);
      return url.protocol === 'https:' && !url.username && !url.password;
    } catch {
      return false;
    }
  };
  const validEntry = (entry) =>
    entry &&
    typeof entry === 'object' &&
    !Array.isArray(entry) &&
    typeof entry.answer === 'string' &&
    Array.isArray(entry.keywords) &&
    entry.keywords.every((word) => typeof word === 'string') &&
    (entry.phrases === undefined ||
      (Array.isArray(entry.phrases) &&
        entry.phrases.every((phrase) => typeof phrase === 'string'))) &&
    (entry.hint === undefined || typeof entry.hint === 'string') &&
    (entry.catchAll === undefined || typeof entry.catchAll === 'boolean') &&
    (entry.command === undefined || validDataCommand(entry.command)) &&
    (entry.readMore === undefined ||
      (entry.readMore &&
        typeof entry.readMore === 'object' &&
        // a terminal command to run, or a link to open, but not both
        (entry.readMore.url === undefined
          ? validDataCommand(entry.readMore.command)
          : entry.readMore.command === undefined && validLink(entry.readMore.url)) &&
        (entry.readMore.prompt === undefined || typeof entry.readMore.prompt === 'string'))) &&
    !(entry.command && entry.readMore) &&
    (entry.links === undefined ||
      (Array.isArray(entry.links) &&
        entry.links.every(
          (link) =>
            link &&
            typeof link === 'object' &&
            typeof link.label === 'string' &&
            validLink(link.url),
        )));
  // prettier-ignore
  const COMMON_WORDS = new Set([
    'a', 'about', 'an', 'and', 'area', 'at', 'came', 'can', 'david', 'did', 'do', 'does',
    'find', 'for', 'from', 'give', 'given', 'has', 'have', 'he', 'help', 'his', 'how', 'in',
    'into', 'is', 'kind', 'krasowska', 'me', 'tell', 'the', 'their', 'them', 'of', 'on',
    'they', 'this', 'to', 'was', 'what', 'when', 'where', 'which', 'with', 'you', 'your',
  ]);

  // Words too common in answer prose to say anything about its topic.
  // prettier-ignore
  const STOP_WORDS = new Set([...COMMON_WORDS,
    'all', 'also', 'am', 'any', 'are', 'as', 'be', 'been', 'being', 'both', 'but', 'by', 'could',
    'each', 'had', 'her', 'here', 'him', 'i', 'if', 'it', 'its', 'jl', 'just', 'like', 'many',
    'may', 'more', 'most', 'much', 'my', 'no', 'not', 'now', 'or', 'other', 'our', 'out', 'over',
    'own', 's', 'she', 'should', 'so', 'some', 'such', 'than', 'that', 'there', 'these', 'those',
    'through', 'today', 'too', 'up', 'very', 'we', 'were', 'who', 'whom', 'why', 'will', 'would', 'yes',
  ]);

  // Answers are ranked by BM25 relevance over their fields, each word counting
  // this many times: keywords dominate, answer prose adds a little.
  const FIELD_WEIGHTS = { topic: 5, keywords: 20, phrases: 1, answer: 1 };
  // How quickly repeats of a word stop adding relevance.
  const SATURATION = 3;
  // Below this, the question gets the fallback answer.
  const MIN_SCORE = 4;

  // "tell me more" and the like continue the previous answer instead of
  // starting a new topic.
  const FOLLOW_UP =
    /^(?:tell me more|more|more info|more details|go on|continue|read more|elaborate)\W*$/i;

  const wordsIn = (text) => text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  const normalizePhrase = (text) => wordsIn(text).join('');
  const normalizeReference = (word) => (['he', 'him'].includes(word) ? 'david' : word);
  // A plural also matches its singular ("internships" → "internship").
  const stem = (word) =>
    word.length > 3 && word.endsWith('s') && !word.endsWith('ss') && !COMMON_WORDS.has(word)
      ? word.slice(0, -1)
      : word;

  // Edits needed to turn a into b; swapping two adjacent letters counts as one
  // edit, so typos like "emial" still correct to "email".
  const editDistance = (a, b) => {
    let previous = null;
    let row = [...Array(b.length + 1).keys()];
    for (let i = 1; i <= a.length; i += 1) {
      const next = [i];
      for (let j = 1; j <= b.length; j += 1) {
        next[j] = Math.min(
          next[j - 1] + 1,
          row[j] + 1,
          row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1),
        );
        if (previous && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1])
          next[j] = Math.min(next[j], previous[j - 2] + 1);
      }
      previous = row;
      row = next;
    }
    return row[b.length];
  };

  class LocalChat {
    constructor(url = KNOWLEDGE_URL) {
      this.url = url;
      this.data = null;
    }

    async ask(question) {
      return (await this.askAll(question))[0];
    }

    // One answer per distinct topic in questions joined by "and" ("where is he
    // located and is he willing to relocate"), unless the whole question is
    // itself a phrase containing "and" ("email and phone").
    async askAll(question) {
      const data = await this.load();
      const whole = this.match(question, data);
      const parts = question.split(/\s+(?:and|&)\s+/i).filter((part) => part.trim());
      if (parts.length > 1 && !whole.andPhrase) {
        const answers = [
          ...new Set(
            parts
              .map((part) => this.match(part, data))
              .filter((match) => match.score)
              .map((match) => match.entry),
          ),
        ];
        if (answers.length > 1) return answers;
      }
      return [whole.score ? whole.entry : { answer: data.fallback }];
    }

    match(question, { entries, vocabulary, idf }) {
      const words = wordsIn(question)
        .map(normalizeReference)
        .map((word) => this.correct(word, vocabulary));
      const query = new Set(words.flatMap((word) => [word, stem(word)]));
      const terms = new Set(words.filter((word) => !STOP_WORDS.has(word)).map(stem));
      const normalized = normalizePhrase(question);
      const matchedPhrases = (entry) =>
        entry.phrases.filter(
          (phrase) =>
            normalized.includes(phrase.compact) || phrase.words.every((word) => query.has(word)),
        );
      // BM25: each question word adds more the rarer it is across answers and
      // the more prominently this answer uses it, with diminishing returns. A
      // matched phrase is an exact intent and outranks loose word matches; the
      // longer (more specific) the phrase, the more it counts.
      const score = (entry) => {
        let total = Math.max(0, ...matchedPhrases(entry).map((phrase) => 10 * phrase.words.length));
        for (const term of terms) {
          const tf = entry.terms.get(term);
          if (tf) total += (idf.get(term) * tf * (SATURATION + 1)) / (tf + SATURATION);
        }
        return total;
      };
      const scores = new Map(entries.map((entry) => [entry, Math.round(score(entry) * 1e6)]));
      // Ties go to a non-catch-all answer, then the topic name alphabetically,
      // never to whichever answer is listed first, so topic files can be loaded
      // in any order.
      const rank = (entry) => [scores.get(entry), entry.catchAll ? 0 : 1];
      const better = (a, b) => {
        const [ra, rb] = [rank(a), rank(b)];
        const i = ra.findIndex((value, index) => value !== rb[index]);
        if (i >= 0) return rb[i] > ra[i] ? b : a;
        return (b.topic ?? '') < (a.topic ?? '') ? b : a;
      };
      const entry = entries.reduce(better);
      return {
        entry,
        score: scores.get(entry) >= MIN_SCORE * 1e6 ? 1 : 0,
        andPhrase: matchedPhrases(entry).some((phrase) => phrase.words.includes('and')),
      };
    }

    async load() {
      if (!this.data)
        this.data = fetch(this.url, { cache: 'no-store' })
          .then(async (response) => {
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const text = await window.TerminalApp.responseText(response, MAX_KNOWLEDGE_BYTES);
            return JSON.parse(text);
          })
          .then(({ entries, fallback }) => {
            if (
              !Array.isArray(entries) ||
              !entries.length ||
              entries.length > 1_000 ||
              !entries.every(validEntry) ||
              typeof fallback !== 'string'
            )
              throw new Error('invalid knowledge data');
            const indexed = entries.map((entry) => {
              const fields = {
                topic: wordsIn(entry.topic ?? '').filter((word) => !COMMON_WORDS.has(word)),
                keywords: entry.keywords.flatMap(wordsIn).filter((word) => !COMMON_WORDS.has(word)),
                phrases: (entry.phrases ?? [])
                  .flatMap(wordsIn)
                  .filter((word) => !COMMON_WORDS.has(word)),
                // Bare numbers in prose (years, counts) say nothing about the topic.
                answer: wordsIn(entry.answer).filter(
                  (word) => !STOP_WORDS.has(word) && !/^\d+$/.test(word),
                ),
              };
              // Weighted count of each word across the fields.
              const terms = new Map();
              for (const [field, words] of Object.entries(fields))
                for (const word of words)
                  terms.set(stem(word), (terms.get(stem(word)) ?? 0) + FIELD_WEIGHTS[field]);
              return {
                ...entry,
                phrases: (entry.phrases ?? []).map((phrase) => ({
                  compact: normalizePhrase(phrase),
                  words: wordsIn(phrase).map(normalizeReference),
                })),
                terms,
                fieldWords: Object.values(fields).flat(),
              };
            });
            const documentFrequency = new Map();
            for (const entry of indexed)
              for (const term of entry.terms.keys())
                documentFrequency.set(term, (documentFrequency.get(term) ?? 0) + 1);
            const count = indexed.length;
            return {
              entries: indexed,
              fallback,
              idf: new Map(
                [...documentFrequency].map(([term, frequency]) => [
                  term,
                  Math.log(1 + (count - frequency + 0.5) / (frequency + 0.5)),
                ]),
              ),
              // Typos are corrected toward any word an answer uses.
              vocabulary: new Set(
                indexed.flatMap((entry) => [
                  ...entry.fieldWords,
                  ...entry.phrases.flatMap((phrase) => phrase.words),
                ]),
              ),
            };
          })
          .catch((error) => {
            this.data = null;
            throw error;
          });
      return this.data;
    }

    correct(word, vocabulary) {
      if (word.length < 4 || vocabulary.has(word) || COMMON_WORDS.has(word)) return word;
      const closest = [...vocabulary].reduce(
        (best, candidate) => {
          if (candidate.length < 4) return best;
          const distance = editDistance(word, candidate);
          // Equally close candidates resolve alphabetically, not by load order.
          const closer =
            distance < best.distance || (distance === best.distance && candidate < best.word);
          return closer ? { word: candidate, distance } : best;
        },
        { word, distance: 3 },
      );
      return closest.distance <= 1 ? closest.word : word;
    }
  }

  class ChatApp {
    constructor(terminal) {
      this.terminal = terminal;
      this.model = new LocalChat();
      this.session = false;
      this.mode = false;
      this.confirmation = null;
      this.last = null;
    }

    run(args) {
      if (args.length) this.ask(args.join(' '));
      else this.enter();
      return true;
    }

    async ask(question) {
      // Asking for more is the same as answering yes to the last answer's offer.
      const more = this.last?.readMore;
      if (more && FOLLOW_UP.test(question.trim())) {
        this.last = null;
        return this.readMore(more);
      }

      const thinking = document.createElement('p');
      thinking.className = 'ln hint';
      thinking.textContent = 'local model: thinking…';
      this.terminal.append(thinking);

      try {
        const results = await this.model.askAll(question);
        thinking.remove();
        // Only one y/n follow-up can be pending, so with several answers it
        // comes from the last one that offers one.
        const followUp = results.findLast((result) => result.readMore || result.command);
        this.last = results.length === 1 ? results[0] : null;
        for (const result of results) {
          this.terminal.write(result.answer, 'pth');
          if (result.hint && results.length === 1) this.terminal.write(result.hint, 'hint');
          result.links?.forEach(({ label, url }) => {
            const text = url.startsWith('/') ? `→ ${label}` : `→ ${label}: ${url}`;
            this.terminal.writeLink(url, text);
          });
          if (result.command) await this.dispatchDataCommand(result.command, result === followUp);
        }
        if (this.mode && followUp?.readMore) {
          this.confirmation = followUp.readMore;
          this.updatePrompt();
          this.terminal.write(
            followUp.readMore.prompt ?? 'Would you like to read more? (y/n)',
            'hint',
          );
        }
      } catch (error) {
        thinking.remove();
        this.terminal.write('chat: the local knowledge model could not be loaded', 'err');
      }
    }

    enter() {
      this.session = true;
      this.mode = true;
      this.updatePrompt();
      this.terminal.write('Ask me about David. Type `exit` to return to the terminal.', 'hint');
    }

    leave() {
      this.session = false;
      this.mode = false;
      this.confirmation = null;
      this.updatePrompt();
      this.terminal.write('leaving chat', 'hint');
    }

    handle(command) {
      const normalized = command.toLowerCase();
      if (this.confirm(normalized)) return;
      if (['exit', 'quit'].includes(normalized)) this.leave();
      else if (['help', '?'].includes(normalized)) this.showHelp();
      else if (['hello', 'hi', 'hey'].includes(normalized)) {
        this.terminal.write(
          'Hello! Ask me anything about David, or type `help` for examples.',
          'pth',
        );
      } else if (command === ']') this.toggle();
      else this.ask(command);
    }

    // Anything other than y/n dismisses the pending question and is handled
    // as new input, so a follow-up question doesn't have to answer it first.
    confirm(answer) {
      if (!this.confirmation) return false;
      const more = this.confirmation;
      this.confirmation = null;
      this.updatePrompt();
      if (!['y', 'yes', 'n', 'no'].includes(answer)) return false;
      if (['y', 'yes'].includes(answer)) this.readMore(more);
      return true;
    }

    readMore(more) {
      if (more.url === undefined) return this.runTerminalCommand(more.command);
      if (!validLink(more.url)) throw new Error('invalid knowledge link');
      return this.terminal.navigate(more.url);
    }

    handleBracket() {
      if (!this.session) return false;
      if (this.confirmation) {
        this.confirmation = null;
        this.terminal.write('Cancelled.', 'hint');
      }
      this.toggle();
      return true;
    }

    cancel() {
      if (this.confirmation) {
        this.confirmation = null;
        this.updatePrompt();
        this.terminal.write('Cancelled.', 'hint');
      } else if (this.mode) this.leave();
    }

    toggle() {
      this.mode = !this.mode;
      this.updatePrompt();
    }

    prompt(shellPrompt) {
      if (this.confirmation) return 'david:[y/n]>';
      return this.mode ? 'david:chat>' : shellPrompt;
    }

    updatePrompt() {
      this.terminal.ui.prompt.textContent = this.terminal.promptText();
    }

    runTerminalCommand(command) {
      if (!validDataCommand(command)) throw new Error('invalid knowledge command');
      this.terminal.echo(command, 'david:~$');
      const [name, ...args] = command.split(/\s+/);
      return this.terminal.commands.get(name)?.(args);
    }

    // Read-only commands (cat, ls) run right away; ones with side effects
    // (open, download) ask first, which only `canConfirm` answers may do.
    dispatchDataCommand(command, canConfirm = true) {
      const name = command.split(/\s+/, 1)[0];
      if (!SIDE_EFFECTING_COMMANDS.has(name)) return this.runTerminalCommand(command);
      if (!this.mode || !canConfirm) {
        this.terminal.write(`run \`${command}\` to continue`, 'hint');
        return;
      }
      this.confirmation = { command, prompt: `Run \`${command}\`? (y/n)` };
      this.updatePrompt();
      this.terminal.write(this.confirmation.prompt, 'hint');
    }

    showHelp() {
      this.terminal.write(
        [
          'Ask about David using natural language. For example:',
          '  what does he work on?',
          '  where did he study?',
          '  who is his advisor?',
          '  what publications does he have?',
          '  what is his work on PIM?',
          '  how can I contact him?',
          '',
          'Commands: help · ] toggle shell mode · exit · quit · Ctrl+C',
        ].join('\n'),
        'pth',
      );
    }
  }

  window.ChatApp = ChatApp;
})();

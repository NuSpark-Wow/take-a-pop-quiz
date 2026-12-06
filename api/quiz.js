// Take a Pop Quiz — question writer, fact-checker, answer judge and follow-up helper for Mr. Paul's quiz.
// Parts (POST JSON with "part"):
//   batch  { age, level, topic, count, avoid:[...], formats:[...] }
//            -> { questions:[{ format, q, q_plain, options, correct, answer, aliases, items, order_label, why, image, diagram, diagram_when, ai_image }] }
//   judge  { answer, aliases, q, guess }          -> { correct }
//   topic  { age, topic }                         -> { ok, topic, say, clarify, choices }
//   more   { age, topic, q, answer, why, ask }    -> { reply }  ("Ask Mr. Paul" follow-up questions)
// Env: ANTHROPIC_API_KEY (required), CLAUDE_MODEL (writer, default Sonnet), CLAUDE_CHECK_MODEL (quick jobs, default Haiku)
// Nothing about players is stored.

const MODEL = process.env.CLAUDE_MODEL || "claude-sonnet-5-5";
const FAST = process.env.CLAUDE_CHECK_MODEL || "claude-haiku-5-5";
const HOURLY_LIMIT = 150;
const hits = new Map();

const AGE = {
  kids: { who: "kids ages 5 to 10", style: "Very simple words and short sentences (early elementary reading level). Only things a young child learns in school or sees in everyday life. Warm and encouraging." },
  teens: { who: "teens ages 11 to 17", style: "Middle and high school level, the kind of thing taught in class. Clear and upbeat." },
  adults: { who: "adults (18+)", style: "Grown-up general knowledge, from 'I remember that from school' to 'huh, I never knew that.' Clear and friendly, a little witty." }
};
const LEVEL = {
  easy: "EASY: things most people in this age group know or learned early. Wrong choices are clearly wrong once you know the topic.",
  moderate: "MODERATE: a fair mix of familiar facts and a few that make you think. Wrong choices are believable.",
  hard: "HARD: deeper knowledge a curious, well-read person in this age group would know. Wrong choices are close and tempting, but there is still exactly one right answer."
};
const TOPICS = {
  "Animals": "animals: kinds of animals, habitats, babies, diets, record-holders, how they survive",
  "Science": "general science: matter, energy, forces, light and sound, plants, simple chemistry, famous experiments and scientists",
  "Math": "math: arithmetic, fractions, shapes, measurement, patterns, place value, word problems (for teens and adults also percents, simple algebra, geometry). Every answer must be exactly right; check the arithmetic twice",
  "Technology": "technology: inventions, computers, the internet, how everyday gadgets work, inventors",
  "Earth": "Earth science: weather, seasons, rocks and minerals, volcanoes, earthquakes, the water cycle, layers of the Earth. NOT countries or maps (that's Geography)",
  "Space": "space: the planets, the Moon, the Sun, stars, space missions and astronauts, gravity",
  "Ocean": "the ocean: sea life, tides, waves, coral reefs, the deep sea, ocean exploration",
  "Geography": "geography: continents, countries, capitals, U.S. states, rivers, mountains, maps and directions. NOT weather or rocks (that's Earth)",
  "US History": "U.S. history: founding, presidents, important documents, inventions and firsts, landmarks, how the country grew. Stay factual and balanced, nothing about current politics",
  "Art & Music": "art and music: famous artists and composers, art styles and periods, colors and the color wheel, musical instruments and their families, music terms, history of art and music. Ask about the people, styles, instruments and history; never quote song lyrics and never describe a specific copyrighted painting in detail",
  "Human Body": "the human body: organs, bones and muscles, the senses, the heart and blood, how the body works, healthy habits. No medical advice, nothing gross or scary",
  "Grammar": "grammar and language: parts of speech, punctuation, spelling, plurals, synonyms and antonyms, sentence types, commonly confused words"
};
const FORMATS = {
  choice: "MULTIPLE CHOICE: 4 options, exactly one right.",
  tf: "TRUE OR FALSE: a statement that is either completely true or clearly false. Make about half true and half false. A false statement changes one key detail of a real fact.",
  multi: "SELECT ALL THAT APPLY: exactly 6 options, of which 2, 3 or 4 are right (put the right ones in correct_list). Each option is clearly right or clearly wrong, never 'sort of'. The question says what to pick, e.g. 'Which of these are mammals?'",
  blank: "FILL IN THE BLANK: one sentence with ONE missing word or short phrase shown as ____ (four underscores), e.g. 'The largest planet in our solar system is ____.' The missing part has exactly one right answer (1-3 words or a number) and the sentence makes the answer clear to someone who knows it.",
  order: "PUT IN ORDER: exactly 4 items that have one undeniable correct order (smallest to biggest, oldest to newest, first to last step, closest to farthest). Say the order in order_label, e.g. 'Smallest to biggest'.",
  match: "MATCHING: exactly 4 pairs (left item -> its match), e.g. animal -> habitat, word -> meaning, state -> capital, instrument -> family. Every left item has exactly one right match and no right item could fit two left items. Keep each side short (1-5 words)."
};
const SAFE = "Everything must be family-friendly, true and checkable. Never about current politics, elections, religion debates, tragedies, violence, crime, drugs, or anything mean about groups of people. No private people. Topics are national or worldwide, never just one city or local area. Never quote song lyrics, poems or passages from books.";

// ---------- helpers ----------
async function anthropic(body) {
  const r = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "content-type": "application/json", "x-api-key": process.env.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01" },
    body: JSON.stringify(body)
  });
  if (!r.ok) { const t = await r.text().catch(() => ""); throw new Error("api_" + r.status + " " + t.slice(0, 200)); }
  return r.json();
}
async function callTool(system, tool, user, maxTokens, check, model) {
  const m = model || MODEL;
  const data = await anthropic({
    model: m, max_tokens: maxTokens, system,
    ...(/haiku/i.test(m) ? { thinking: { type: "disabled" } } : {}),
    tools: [tool], tool_choice: { type: "auto" },
    messages: [{ role: "user", content: user }]
  });
  if (data.stop_reason === "max_tokens") throw new Error("too_long");
  const block = (data.content || []).find(b => b.type === "tool_use");
  if (block && block.input && check(block.input)) return block.input;
  const txt = (data.content || []).filter(b => b.type === "text").map(b => b.text).join("");
  const s = txt.indexOf("{"), e = txt.lastIndexOf("}");
  if (s >= 0 && e > s) { const j = JSON.parse(txt.slice(s, e + 1)); if (check(j)) return j; }
  throw new Error("bad_shape");
}
async function tryTwice(fn, first, second) {
  try { return await fn(first || MODEL); } catch (e) { console.error("retry:", e.message); return await fn(second || MODEL); }
}
const clip = (s, n) => String(s == null ? "" : s).slice(0, n);
const ageOf = a => AGE[a] ? a : "adults";
const levelOf = l => LEVEL[l] ? l : "moderate";
const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
// only <b> survives (bold keywords); everything else is plain text
const safeHtml = (s, n) => clip(s, n || 1200).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/&lt;(\/?)b&gt;/g, "<$1b>");
function limited(req) {
  const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || "x";
  const now = Date.now(), hr = 3600e3;
  const list = (hits.get(ip) || []).filter(t => now - t < hr);
  list.push(now); hits.set(ip, list);
  if (hits.size > 5000) hits.clear();
  return list.length > HOURLY_LIMIT;
}
async function wikiImage(title) {
  if (!title) return null;
  try {
    const r = await fetch("https://en.wikipedia.org/api/rest_v1/page/summary/" + encodeURIComponent(String(title).replace(/ /g, "_")), {
      signal: AbortSignal.timeout(5000), headers: { "user-agent": "TakeAPopQuiz/1.0 (NuSpark educational quiz)" }
    });
    if (!r.ok) return null;
    const j = await r.json();
    if (j.type === "disambiguation") return null;
    const src = (j.originalimage && j.originalimage.width <= 1600 && j.originalimage.source) || (j.thumbnail && j.thumbnail.source) || null;
    if (!src || (/\.svg/i.test(src) && !/png$/i.test(src))) return null;
    return { src, link: (j.content_urls && j.content_urls.desktop && j.content_urls.desktop.page) || "" };
  } catch (e) { return null; }
}

// ---------- drawn diagrams: keep only plain drawing parts ----------
const SVG_TAGS = new Set(["svg", "g", "rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text", "tspan", "defs", "marker", "title"]);
const SVG_ATTRS = /^(viewbox|xmlns|x|y|x1|x2|y1|y2|cx|cy|r|rx|ry|width|height|d|points|fill|fill-opacity|stroke|stroke-width|stroke-dasharray|stroke-linecap|stroke-linejoin|stroke-opacity|opacity|transform|font-size|font-weight|font-family|text-anchor|dominant-baseline|marker-end|marker-start|markerwidth|markerheight|refx|refy|orient|id)$/i;
function cleanSvg(raw) {
  let s = String(raw || "").trim();
  if (!/^<svg[\s>]/i.test(s) || s.length > 9000) return "";
  s = s.replace(/<!--[\s\S]*?-->/g, "").replace(/<(script|style|foreignObject|image|a|use|iframe)[\s\S]*?<\/\1\s*>/gi, "");
  let bad = false;
  s = s.replace(/<(\/?)([a-zA-Z][\w:-]*)([^>]*?)(\/?)>/g, (m, close, name, attrs, self) => {
    const tag = name.toLowerCase();
    if (!SVG_TAGS.has(tag)) { bad = bad || tag === "script"; return ""; }
    if (close) return "</" + tag + ">";
    const keep = [];
    attrs.replace(/([\w:-]+)\s*=\s*("([^"]*)"|'([^']*)')/g, (mm, an, q, v1, v2) => {
      const v = v1 != null ? v1 : v2;
      if (!SVG_ATTRS.test(an) || /url\s*\(|javascript:|expression|[<>]/i.test(v)) {
        if (/^marker-(end|start)$/i.test(an) && /^url\(#[\w-]+\)$/.test(v)) keep.push(an + '="' + v + '"');
        return "";
      }
      keep.push(an + '="' + v.replace(/"/g, "&quot;") + '"');
      return "";
    });
    return "<" + tag + (keep.length ? " " + keep.join(" ") : "") + (self ? "/" : "") + ">";
  });
  if (bad || !/viewbox=/i.test(s.slice(0, 300))) return "";
  return s;
}

// ---------- write a batch of quiz questions ----------
const BATCH_TOOL = {
  name: "pop_quiz",
  description: "A batch of pop quiz questions.",
  input_schema: {
    type: "object",
    properties: {
      questions: {
        type: "array",
        items: {
          type: "object",
          properties: {
            format: { type: "string", enum: ["choice", "tf", "multi", "blank", "order", "match"] },
            q: { type: "string", description: "The question as the player sees it. tf: the statement to judge. blank: the sentence with ____ where the missing word goes. order: the instruction, e.g. 'Put these planets in order from the Sun.' match: the instruction, e.g. 'Match each animal to where it lives.'" },
            q_plain: { type: "string", description: "Only if the question needs its picture or diagram to make sense (e.g. 'Which animal is this?'): the same question reworded to work with NO picture. Otherwise ''." },
            options: { type: "array", items: { type: "string" }, description: "choice: exactly 4 short options. multi: exactly 6 short options. Otherwise []." },
            correct: { type: "string", description: "choice: the right option, written exactly as in options. tf: 'true' or 'false'. blank: the missing word(s). Otherwise ''." },
            correct_list: { type: "array", items: { type: "string" }, description: "multi only: the 2-4 right options, written exactly as in options. Otherwise []." },
            aliases: { type: "array", items: { type: "string" }, description: "blank only: 2-6 other accepted ways to write the answer (spellings, with/without 'the', numerals and words). Otherwise []." },
            pairs: { type: "array", items: { type: "object", properties: { left: { type: "string" }, right: { type: "string" } }, required: ["left", "right"] }, description: "match only: exactly 4 pairs. Otherwise []." },
            items: { type: "array", items: { type: "string" }, description: "order only: exactly 4 short items IN THE CORRECT ORDER. Otherwise []." },
            order_label: { type: "string", description: "order only: the direction, e.g. 'Oldest to newest'. Otherwise ''." },
            why: { type: "string", description: "'Here's why': 2-3 short sentences explaining the right answer in plain English, as a teacher would. For tf false statements, give the real fact. Include one plain-English definition of a key term, with that term in <b>bold</b> tags, and bold 1-2 other keywords." },
            deeper: { type: "string", description: "'Go deeper': TWO paragraphs separated by a blank line (\\n\\n), 2-3 sentences each, at the player's level. Paragraph 1 takes the idea one layer further (how or why it works). Paragraph 2 connects it to everyday life or tells a surprising 'who knew?' story. Bold 2-3 keywords with <b> and give a quick plain-English definition of at least one. Must be true and must not repeat 'why'." },
            hint: { type: "string", description: "ONE hint, 1 short sentence, that nudges toward the answer without giving it away or naming it (e.g. 'Think about what you sprinkle on french fries.'). For choice/multi it must not point at a letter or option by name." },
            wrong_notes: { type: "array", items: { type: "object", properties: { option: { type: "string" }, note: { type: "string" } }, required: ["option", "note"] }, description: "choice: one entry for EACH of the 3 wrong options. multi: one entry for EACH wrong option. option is written exactly as in options; note is 1 short sentence on why someone might pick it and why it's wrong. Otherwise []." },
            mistake_note: { type: "string", description: "tf: 1 short sentence on the trap in the statement (why someone might answer it wrong). blank, order, match: 1 short sentence on the most common mix-up. choice and multi: ''." },
            steps: { type: "array", items: { type: "string" }, description: "Worked solution, 2-5 short steps that show the work, like a teacher on the board. REQUIRED for every Math question and any question that needs a calculation; also good for order questions (why each comes next). Otherwise []." },
            solution_svg: { type: "string", description: "Only when a picture of the WORKED ANSWER helps (math especially: the fraction bar filled in, the number line with the jump, the shape with its measurements, the clock showing the time): a small clean SVG, same rules as diagram_svg. It may reveal the answer. Otherwise ''." },
            tempting: { type: "string", description: "The most tempting WRONG answer. choice: one of the wrong options, written exactly as in options. blank: a believable wrong answer someone might type. Otherwise ''." },
            picture: { type: "string", enum: ["none", "before", "after"], description: "'before' only when the question is ABOUT the picture (which animal/instrument/landmark is this?); 'after' when a photo helps the explanation; otherwise 'none'. Never pictures of real people." },
            wiki: { type: "string", description: "If picture is not 'none': the exact English Wikipedia article title whose lead photo shows the thing (e.g. 'Giraffe', 'Saturn', 'Violin'). Otherwise ''." },
            diagram_svg: { type: "string", description: "Only when a simple diagram truly helps (math shapes, fractions, number lines, a clock, planet order, parts of a cell, the water cycle, a compass rose, a bar graph): a small clean SVG, max ~2500 characters, with a viewBox (e.g. '0 0 400 260'), no width/height, flat friendly colors, labels with <text> font-size 14-18, no images, no scripts, no style tags. If it is shown BEFORE answering it must not reveal the answer. Otherwise ''." },
            diagram_when: { type: "string", enum: ["none", "before", "after"], description: "'before' if the diagram is part of the question (e.g. 'What fraction is shaded?'), 'after' if it belongs with the explanation, 'none' if no diagram." },
            ai_image: { type: "string", description: "A one-sentence description of a realistic photo that would help a learner picture the right answer (no people, no text in the picture), for an optional 'See a Realistic AI Image' button. '' for Math, Grammar and anything abstract." }
          },
          required: ["format", "q", "q_plain", "options", "correct", "correct_list", "aliases", "pairs", "items", "order_label", "why", "deeper", "hint", "wrong_notes", "mistake_note", "steps", "solution_svg", "tempting", "picture", "wiki", "diagram_svg", "diagram_when", "ai_image"]
        }
      }
    },
    required: ["questions"]
  }
};

// tidy formulas the writer missed: H2O -> H₂O, x^2 -> x²
const SUB = { 0: "₀", 1: "₁", 2: "₂", 3: "₃", 4: "₄", 5: "₅", 6: "₆", 7: "₇", 8: "₈", 9: "₉" }, SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const NOT_FORMULA = /^(MP3|MP4|B2B|B2C|COVID19|PS[1-5]|A[0-9]|F[0-9]+|G[0-9]|K9|R2D2|C3PO|U2|4K|3D|2D|DC|AC)$/;
const ELEMENT = /^(H|He|Li|Be|B|C|N|O|F|Ne|Na|Mg|Al|Si|P|S|Cl|Ar|K|Ca|Fe|Cu|Zn|Ag|Au|Hg|Pb|Sn|I|Br|Mn|Cr|Ni|Co|Ti|U|Ba|Sr|Pt)$/;
function fmt(s) {
  if (!s) return s;
  s = String(s).replace(/\^(-?\d+)/g, (m, d) => d.split("").map(c => SUP[c] || c).join(""));
  return s.replace(/\b(?:[A-Z][a-z]?\d*){1,6}\b/g, tok => {
    if (!/\d/.test(tok) || NOT_FORMULA.test(tok)) return tok;
    const parts = tok.match(/[A-Z][a-z]?\d*/g) || [];
    if (!parts.every(p => ELEMENT.test(p.replace(/\d+/, "")))) return tok;
    if (parts.length === 1 && !/^(H|O|N|Cl|F|Br|I)2$/.test(tok)) return tok;   // a lone "A1" style token is not a formula
    return tok.replace(/(\D)(\d+)/g, (m, a, d) => a + d.split("").map(c => SUB[c]).join(""));
  });
}
function tidyFormulas(q) {
  ["q", "q_plain", "correct", "why", "deeper", "mistake_note", "hint", "tempting", "order_label"].forEach(k => { if (typeof q[k] === "string") q[k] = fmt(q[k]); });
  ["options", "correct_list", "items", "steps"].forEach(k => { if (Array.isArray(q[k])) q[k] = q[k].map(x => typeof x === "string" ? fmt(x) : x); });
  if (Array.isArray(q.pairs)) q.pairs = q.pairs.map(p => p ? { left: fmt(p.left), right: fmt(p.right) } : p);
  if (Array.isArray(q.wrong_notes)) q.wrong_notes = q.wrong_notes.map(n => n ? { option: fmt(n.option), note: fmt(n.note) } : n);
  if (Array.isArray(q.aliases) && typeof q.correct === "string") { const plain = q.correct.replace(/[₀-₉]/g, c => String("₀₁₂₃₄₅₆₇₈₉".indexOf(c))); if (plain !== q.correct) q.aliases = q.aliases.concat([plain]); }
  return q;
}
function normalize(q) {
  q = tidyFormulas(q || {});
  const f = String(q.format || "").toLowerCase();
  const out = {
    format: f, q: clip(q.q, 320), q_plain: clip(q.q_plain, 320), why: safeHtml(q.why, 900),
    picture: ["before", "after"].includes(q.picture) ? q.picture : "none", wiki: clip(q.wiki, 120),
    diagram: "", diagram_when: "none", ai_image: clip(q.ai_image, 400),
    deeper: safeHtml(q.deeper, 1400).trim().replace(/\n\s*\n/g, "<br><br>").replace(/\n/g, " "), mistake: safeHtml(q.mistake_note, 300), hint: safeHtml(q.hint, 240),
    steps: (Array.isArray(q.steps) ? q.steps : []).map(s => safeHtml(s, 220)).filter(Boolean).slice(0, 6),
    solution: cleanSvg(q.solution_svg), tempting: clip(q.tempting, 80).trim(), notes: {}
  };
  (Array.isArray(q.wrong_notes) ? q.wrong_notes : []).forEach(n => { if (n && n.option && n.note) out.notes[String(n.option).trim().toLowerCase()] = safeHtml(n.note, 260); });
  if (!out.q || !out.why) return null;
  if (f === "choice") {
    const opts = (q.options || []).map(o => clip(o, 80)).filter(Boolean).slice(0, 4);
    const right = clip(q.correct, 80).trim().toLowerCase();
    if (opts.length !== 4 || new Set(opts.map(o => o.toLowerCase())).size !== 4) return null;
    const idx = opts.findIndex(o => o.trim().toLowerCase() === right);
    if (idx < 0) return null;
    const sh = shuffle(opts);
    out.options = sh; out.correct = sh.indexOf(opts[idx]); out.answer = opts[idx];
  } else if (f === "tf") {
    const c = String(q.correct || "").trim().toLowerCase();
    if (!["true", "false"].includes(c)) return null;
    out.correct = c === "true"; out.answer = c === "true" ? "Fact" : "Fiction";
  } else if (f === "blank") {
    const a = clip(q.correct, 60).trim();
    if (!a || a.split(/\s+/).length > 5 || !/_{3,}/.test(out.q)) return null;
    out.q = out.q.replace(/_{3,}/, "____"); if (/_{3,}/.test(out.q.replace("____", ""))) return null;
    out.answer = a; out.aliases = (q.aliases || []).map(x => clip(x, 60)).filter(Boolean).slice(0, 8);
  } else if (f === "multi") {
    const opts = (q.options || []).map(o => clip(o, 70)).filter(Boolean).slice(0, 6);
    const rights = new Set((q.correct_list || []).map(c => String(c).trim().toLowerCase()));
    if (opts.length !== 6 || new Set(opts.map(o => o.toLowerCase())).size !== 6) return null;
    const ok = opts.filter(o => rights.has(o.trim().toLowerCase()));
    if (ok.length < 2 || ok.length > 4 || ok.length !== rights.size) return null;
    out.options = shuffle(opts); out.correct = out.options.map((o, i) => ok.includes(o) ? i : -1).filter(i => i >= 0); out.answer = ok.join(", ");
  } else if (f === "match") {
    const pairs = (q.pairs || []).map(p => ({ left: clip(p && p.left, 60).trim(), right: clip(p && p.right, 60).trim() })).filter(p => p.left && p.right);
    if (pairs.length !== 4 || new Set(pairs.map(p => p.left.toLowerCase())).size !== 4 || new Set(pairs.map(p => p.right.toLowerCase())).size !== 4) return null;
    out.pairs = pairs; out.answer = pairs.map(p => p.left + " → " + p.right).join("; ");
  } else if (f === "order") {
    const items = (q.items || []).map(x => clip(x, 60)).filter(Boolean);
    if (items.length !== 4 || new Set(items.map(x => x.toLowerCase())).size !== 4) return null;
    out.items = items; out.order_label = clip(q.order_label || "In order", 60); out.answer = items.join(" → ");
  } else return null;
  const svg = cleanSvg(q.diagram_svg);
  if (svg && ["before", "after"].includes(q.diagram_when)) { out.diagram = svg; out.diagram_when = q.diagram_when; }
  if (q.diagram_when === "before" && !out.diagram && !out.q_plain) return null; // needs its diagram but it failed
  return out;
}

async function writeBatch(body) {
  const age = ageOf(body.age), level = levelOf(body.level);
  const count = Math.min(6, Math.max(3, parseInt(body.count, 10) || 5));
  const named = TOPICS[body.topic] ? body.topic : "";
  const custom = !named && body.topic && body.topic !== "Anything Goes" ? clip(body.topic, 60) : "";
  const avoid = (Array.isArray(body.avoid) ? body.avoid : []).map(a => clip(a, 80)).slice(-120);
  const formats = (Array.isArray(body.formats) ? body.formats : []).filter(f => FORMATS[f]).slice(0, 8);
  const plan = formats.length ? formats : shuffle(["choice", "tf", "multi", "blank", "order", "match"]).slice(0, count);
  const topicLine = named
    ? `TOPIC: ${named}. Cover ${TOPICS[named]}. Mix up the sub-topics so no two questions are about the same thing.`
    : custom
      ? `TOPIC: "${custom}" (the player's own topic). Every question must be about this topic.`
      : `TOPIC: ANYTHING GOES. Every question is from a DIFFERENT subject, picked from anywhere: science, nature, history, geography, words, food, sports, inventions, art, music, the human body, space, the ocean, everyday life.`;
  const ask = plan.length + 1; // one extra so the fact-check can drop a weak one
  const out = await tryTwice(m => callTool(
    `You write questions for "Take a Pop Quiz", a learning quiz hosted by Mr. Paul, a friendly teacher, for ${AGE[age].who}. ${AGE[age].style} ${LEVEL[level]} ${SAFE}
The quiz is for learning: after every answer the player sees "Here's why", a short plain-English explanation.
Question formats:
${Object.values(FORMATS).map(f => "- " + f).join("\n")}
Every question comes with teaching for both outcomes: 'why' (the core explanation everyone sees), 'deeper' (a bonus for players who got it right), wrong_notes or mistake_note (for players who got it wrong), and steps that show the work for anything with math. Write them like a warm teacher, at the player's level.
Formulas: write chemical formulas and math powers the proper way everywhere (question, options, answers, explanations): use Unicode subscripts and superscripts, e.g. H₂O, CO₂, CaCO₃, C₆H₁₂O₆, x², 10³, cm². For Fill in the Blank answers, also list the plain version (H2O) in aliases.
Accuracy matters most: use only facts you are certain of. Avoid "trick" wording and avoid facts that experts still argue about. If unsure, pick a different question.
Pictures: for Animals, Space, Ocean, Earth, Art & Music, Technology and Geography, about 1 in 3 questions should use a Wikipedia photo ('before' for "Which one is this?" questions, written as a multiple choice question; 'after' when it helps the explanation). Diagrams: for Math, Space, Science, Human Body, Earth and Geography, use a simple diagram in about 1 in 3 questions when it really helps.`,
    BATCH_TOOL,
    `${topicLine}
Write ${ask} questions using these formats, in this order: ${plan.concat([plan[0]]).join(", ")}.
Do NOT repeat or closely copy any of these questions already asked: ${avoid.join(" | ") || "none yet"}.`,
    16000, j => Array.isArray(j.questions) && j.questions.length >= Math.min(3, count), m), MODEL, MODEL);

  let qs = out.questions.map(normalize).filter(Boolean);

  // fact-check pass: a second reader drops anything wrong, ambiguous or unsafe
  try {
    const chk = await callTool(
      `You are a strict fact-checker for a family learning quiz for ${AGE[age].who}. ${SAFE} For each numbered question decide if it is OK: the marked answer is correct, there is only one right answer, the wording is clear, the explanation is true, and it suits the age group and level. For math, redo the arithmetic. When in doubt, mark it not OK.`,
      { name: "check", description: "Fact-check results", input_schema: { type: "object", properties: { bad: { type: "array", items: { type: "integer" }, description: "Numbers of the questions that are NOT OK" } }, required: ["bad"] } },
      qs.map((q, i) => {
        const shown = (q.format === "choice" || q.format === "multi") ? ` Options: ${q.options.join(" / ")}.` : q.format === "order" ? ` Correct order (${q.order_label}): ${q.items.join(", ")}.` : "";
        const ans = q.format === "tf" ? (q.correct ? "TRUE" : "FALSE") : q.answer;
        return `${i + 1}. [${q.format}] ${q.q}${shown}\n   Marked answer: ${ans}\n   Explanation: ${q.why.replace(/<\/?b>/g, "")}`;
      }).join("\n"),
      1200, j => Array.isArray(j.bad), FAST);
    const bad = new Set(chk.bad.map(n => n - 1));
    const kept = qs.filter((q, i) => !bad.has(i));
    if (kept.length >= Math.min(count, 3)) qs = kept;
  } catch (e) { console.error("check skipped:", e.message); }
  qs = qs.slice(0, count);

  // Wikipedia photos (never people); a question that needs its photo falls back to its no-picture wording
  await Promise.all(qs.map(async q => {
    q.image = q.picture !== "none" ? await wikiImage(q.wiki) : null;
    if (q.picture === "before" && !q.image) { if (q.q_plain) { q.q = q.q_plain; q.picture = "none"; } else q.drop = true; }
    if (q.diagram_when === "before" && !q.diagram && q.q_plain) q.q = q.q_plain;
    delete q.wiki; delete q.q_plain;
  }));
  return { questions: qs.filter(q => !q.drop) };
}

// ---------- a topic the player typed in: family-friendly check, plus a clarifying question if it's vague ----------
async function topic(body) {
  const age = ageOf(body.age), raw = clip(body.topic, 80);
  const out = await callTool(
    `You screen topics typed into "Take a Pop Quiz", a family learning quiz for ${AGE[age].who}. ${SAFE} A topic is OK if it is family-friendly for that age group and has plenty of well-known, checkable facts (an animal, a place, a sport, a science idea, an era, an invention, a food, a book series, a hobby). Not OK: adult, violent, hateful, current politics, a private person, or nonsense. If the topic is OK but could mean two quite different things (e.g. "Mercury": the planet or the element?), set clarify to a short friendly question and give 2-4 choices.`,
    { name: "topic_check", description: "Decide if a typed topic is OK for the quiz", input_schema: { type: "object", properties: {
      ok: { type: "boolean" },
      topic: { type: "string", description: "If ok: the topic cleaned up (fixed spelling, short, title case)" },
      clarify: { type: "string", description: "Only if the topic could mean very different things: one short question from Mr. Paul. Otherwise ''." },
      choices: { type: "array", items: { type: "string" }, description: "If clarify: 2-4 short topic choices. Otherwise []." },
      say: { type: "string", description: "If not ok: one friendly sentence from Mr. Paul suggesting a fun topic instead, without repeating the typed topic" }
    }, required: ["ok"] } },
    `Typed topic: ${raw}`, 400, j => typeof j.ok === "boolean", FAST);
  const choices = (out.choices || []).map(c => clip(c, 50)).filter(Boolean).slice(0, 4);
  return {
    ok: !!out.ok, topic: clip(out.topic || raw, 50),
    clarify: out.ok && out.clarify && choices.length >= 2 ? clip(out.clarify, 160) : "", choices: out.ok && out.clarify ? choices : [],
    say: clip(out.say || "Let's try a different topic. How about animals or space?", 200)
  };
}

// ---------- judging typed answers (only when the page's own spelling check isn't sure) ----------
async function judge(body) {
  const out = await callTool(
    `You judge typed answers in a family learning quiz. Be fair and friendly: accept misspellings, missing or extra 'the', numerals or words for numbers, last names alone for well-known people, and the same thing said another common way. Reject a different thing, something too vague, or a wrong person/place/number.`,
    { name: "verdict", description: "Is the typed answer correct?", input_schema: { type: "object", properties: { correct: { type: "boolean" } }, required: ["correct"] } },
    `Question: ${clip(body.q, 320)}\nCorrect answer: ${clip(body.answer, 80)} (also accepted: ${(body.aliases || []).map(a => clip(a, 60)).join(", ")})\nPlayer typed: ${clip(body.guess, 80)}`,
    200, j => typeof j.correct === "boolean", FAST);
  return { correct: out.correct };
}

// ---------- Ask Mr. Paul: follow-up questions about a quiz question ----------
async function more(body) {
  const age = ageOf(body.age);
  const data = await anthropic({
    model: MODEL, max_tokens: 1000,
    system: `You are Mr. Paul, a warm, patient teacher, answering a follow-up question from a quiz-taker (${AGE[age].who}). ${SAFE} Answer in 2 short paragraphs of plain English at their level. Put 2-3 key terms in <b>bold</b> with a quick plain-English definition. Only facts you are sure of; if something isn't known, say so. If the question is unclear, ask one short clarifying question instead of guessing. If it has nothing to do with the quiz, gently steer back.`,
    messages: [{ role: "user", content: `Quiz topic: ${clip(body.topic, 60) || "mixed"}\nQuestion: ${clip(body.q, 320)}\nRight answer: ${clip(body.answer, 120)}\nExplanation shown: ${clip(String(body.why || "").replace(/<\/?b>/g, ""), 2400)}\nThe player asks: ${clip(body.ask, 400)}` }]
  });
  const txt = (data.content || []).filter(b => b.type === "text").map(b => b.text).join("").trim();
  return { reply: safeHtml(txt, 2600).replace(/\n{2,}/g, "<br><br>").replace(/\n/g, "<br>") };
}

module.exports = async (req, res) => {
  if (!(await require("./_lwgate")(req, res, "pop-quiz"))) return;
  if (!allowedRequest(req)) return blockRequest(res);
  if (req.method === "GET") return res.json({ ok: true, anthropic_key_set: !!process.env.ANTHROPIC_API_KEY, gemini_key_set: !!process.env.GEMINI_API_KEY, model: MODEL, fast_model: FAST });
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });
  if (!process.env.ANTHROPIC_API_KEY) return res.status(500).json({ error: "missing_key", message: "The quiz isn't set up yet." });
  if (limited(req)) return res.status(429).json({ error: "slow_down", message: "That's a lot of quizzing! Take a short break and come back soon." });
  let body = req.body || {};
  if (typeof body === "string") { try { body = JSON.parse(body); } catch (e) { body = {}; } }
  try {
    if (body.part === "batch") return res.json(await writeBatch(body));
    if (body.part === "topic") return res.json(await topic(body));
    if (body.part === "judge") return res.json(await judge(body));
    if (body.part === "more") return res.json(await more(body));
    return res.status(400).json({ error: "unknown_part" });
  } catch (e) {
    console.error(e);
    return res.status(502).json({ error: "failed", message: "Mr. Paul dropped his quiz papers. Please try again." });
  }
};

// ---------- website lock ----------
// Only answer this tool's own pages and Paul's websites, so nobody else can run the tool on his credits.
// Add more sites in Vercel with an ALLOWED_SITES setting (comma separated); set LOCK_OFF to 1 to switch the lock off.
function allowedRequest(req) {
  if (String(process.env.LOCK_OFF || "") === "1") return true;
  const sites = ["nusparkpublishing.com", "nusparkmarketing.com", "nusparklearnwow.com"]
    .concat(String(process.env.ALLOWED_SITES || "").split(",").map(s => s.trim().toLowerCase().replace(/^https?:\/\//, "").replace(/\/.*$/, "")).filter(Boolean));
  const host = String(req.headers["x-forwarded-host"] || req.headers.host || "").toLowerCase().split(":")[0];
  const ok = u => {
    try {
      const h = new URL(u).hostname.toLowerCase();
      return h === host || h === "localhost" || h === "127.0.0.1" || sites.some(d => h === d || h.endsWith("." + d));
    } catch (e) { return false; }
  };
  const origin = req.headers.origin, ref = req.headers.referer || req.headers.referrer;
  if (origin && origin !== "null") return ok(origin);
  if (ref) return ok(ref);
  return req.method === "GET";
}
function blockRequest(res) {
  res.statusCode = 403;
  res.setHeader("content-type", "application/json");
  res.end(JSON.stringify({ error: "not_allowed", message: "This tool only works on NuSpark websites." }));
}

/*
 * What a text calls for : one cue, told by explicit marks only (a word, an emoji, the shape of the text), in French and in
 * English. A doubt is `null` : a plain gesture is never out of place, a laugh is.
 */

/* From the strongest. The words are compared without case, accents nor punctuation, whole. */
const CUES = [
  ["sad", ["triste", "deprime", "deprimee", "je pleure", "j ai pleure", "decede", "decedee", "deces", "enterrement", "condoleances", "j ai peur", "ca va pas", "ca ne va pas",
    "sad", "depressed", "crying", "passed away", "funeral", "condolences", "i m scared", "heartbroken"], /[😢😞😔💔]/u],
  ["laugh", ["mdr", "lol", "ptdr", "haha", "hahaha", "hihi", "hehe", "ahah", "ahaha", "mort de rire", "morte de rire", "lmao", "rofl"], /[😂🤣😆😹]/u],
  ["sorry", ["desole", "desolee", "pardon", "je m excuse", "toutes mes excuses", "sorry", "my apologies", "i apologize"], /[😓]/u],
  ["joy", ["bravo", "felicitations", "youpi", "hourra", "genial", "trop bien", "joyeux anniversaire", "joyeux noel", "bonne annee", "joyeuses fetes",
    "congratulations", "congrats", "well done", "hooray", "awesome", "happy birthday", "merry christmas", "happy new year"], /[🎉🥳🎊🎂🎄]/u],
  ["love", ["je t aime", "je t adore", "je vous adore", "gros bisous", "bisous", "calin", "i love you", "love you", "hugs"], /[❤💕💖💗💚💛💙💜🥰😍😘🤗]/u],
  ["thanks", ["merci", "avec plaisir", "de rien", "je t en prie", "thanks", "thank you", "you re welcome", "my pleasure"], /[🙏]/u],
  ["greeting", ["bonjour", "bonsoir", "salut", "coucou", "hello", "hi", "hey", "good morning", "good evening", "bonne nuit", "a bientot", "a demain", "au revoir",
    "good night", "goodbye", "see you", "bye"], /[👋]/u],
  ["surprise", ["oh la la", "incroyable", "wow", "waouh", "ca alors", "sans blague", "no way", "oh my", "unbelievable"], /[😮😲🤯😱]/u],
  ["doubt", ["je ne sais pas", "je sais pas", "je ne suis pas sure", "je ne suis pas certaine", "aucune idee", "difficile a dire", "ca depend",
    "i don t know", "i m not sure", "no idea", "hard to say", "it depends"], /[🤷🤔]/u],
  ["point", ["attention", "important", "n oublie pas", "n oubliez pas", "astuce", "conseil", "surtout", "careful", "don t forget", "keep in mind", "tip", "note that", "remember"], /[💡⚠☝]/u]
];
/* A greeting opens a text or closes it : a hello in the middle of a story is not one. */
const EDGE = 40;

const plain = (text) => " " + text.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/\u0153/g, "oe").replace(/[^a-z0-9]+/g, " ").trim() + " ";

/* The cue of `text` : one of CUES, code, list, question, or null. `whole` : it is a message, not a piece of an answer. */
export function readCue(text, whole = true) {
  if (!text) return null;
  const said = text.replace(/```[\s\S]*?(```|$)/g, " ").replace(/`[^`\n]*`/g, " ").replace(/^\s*>.*$/gm, " ");
  const words = plain(said);
  for (const [cue, list, emoji] of CUES) {
    if (emoji && emoji.test(said)) return cue;
    const edges = cue === "greeting" && words.length > 2 * EDGE ? [whole ? words.slice(0, EDGE) + " " : "", words.slice(-EDGE)] : [words];
    if (list.some((word) => edges.some((part) => part.includes(" " + word + " ")))) return cue;
  }
  if (/```/.test(text)) return "code";
  if ((said.match(/^\s*(?:[-*•]|\d+[.)])\s+\S/gm) || []).length > 1) return "list";
  return /\?\s*["\u00bb\u201d)*_]*\s*$/.test(said) ? "question" : null;
}

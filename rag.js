// Mini RAG — Retrieval-Augmented Generation in Node.js
// Pipeline: load -> chunk -> embed -> retrieve (similarity) -> augment -> generate
//
// Run:  node rag.js "Who is eligible for the wellness program?"

import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { pipeline } from '@xenova/transformers';
import Anthropic from '@anthropic-ai/sdk';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const KNOWLEDGE_DIR = path.join(__dirname, 'knowledge');
const TOP_K = 3; // how many chunks to retrieve

// ---------- 1. LOAD + CHUNK DOCUMENTS ----------
function loadChunks() {
  const files = fs.readdirSync(KNOWLEDGE_DIR).filter((f) => f.endsWith('.txt'));
  const chunks = [];
  for (const file of files) {
    const text = fs.readFileSync(path.join(KNOWLEDGE_DIR, file), 'utf8');
    // one chunk per paragraph (split on blank lines)
    const paragraphs = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
    for (const p of paragraphs) chunks.push({ source: file, text: p });
  }
  return chunks;
}

// cosine similarity — vectors are normalized, so this is just the dot product
function similarity(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

async function main() {
  const question =
    process.argv.slice(2).join(' ').trim() ||
    'What services does the wellness program offer?';

  console.log('\n📚 Loading knowledge base...');
  const chunks = loadChunks();
  console.log(`   ${chunks.length} chunks loaded from /knowledge`);

  console.log('🧠 Loading embedding model (first run downloads it, ~90MB)...');
  const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
  const embed = async (t) =>
    Array.from((await embedder(t, { pooling: 'mean', normalize: true })).data);

  // ---------- 2. EMBED EVERY CHUNK (build the index) ----------
  console.log(`🔢 Embedding ${chunks.length} chunks into vectors...`);
  for (const c of chunks) c.vector = await embed(c.text);

  // ---------- 3. EMBED THE QUESTION + RETRIEVE TOP-K ----------
  console.log(`🔎 Question: "${question}"`);
  const qVector = await embed(question);
  const ranked = chunks
    .map((c) => ({ ...c, score: similarity(qVector, c.vector) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, TOP_K);

  console.log(`\n   Top ${TOP_K} most relevant chunks:`);
  ranked.forEach((c, i) =>
    console.log(`   ${i + 1}. [${c.source}] score ${c.score.toFixed(3)} — ${c.text.slice(0, 64)}...`)
  );

  // ---------- 4. AUGMENT — build a grounded prompt ----------
  const context = ranked.map((c, i) => `[${i + 1}] (${c.source})\n${c.text}`).join('\n\n');
  const prompt =
    `Answer the question using ONLY the context below. ` +
    `If the answer is not in the context, say you don't know. ` +
    `Cite the [number] sources you used.\n\n` +
    `CONTEXT:\n${context}\n\nQUESTION: ${question}`;

  // ---------- 5. GENERATE with Claude ----------
  if (!process.env.ANTHROPIC_API_KEY) {
    console.log(
      '\n⚠️  No ANTHROPIC_API_KEY found — but retrieval works! ' +
        'Add your key to a .env file to get the final AI answer.\n'
    );
    return;
  }

  console.log('\n🤖 Asking Claude to answer from the retrieved context...\n');
  const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
  const msg = await anthropic.messages.create({
    model: 'claude-sonnet-4-6',
    max_tokens: 1024,
    messages: [{ role: 'user', content: prompt }],
  });
  console.log('💬 ANSWER:\n' + msg.content[0].text + '\n');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

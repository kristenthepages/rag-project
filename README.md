# Mini RAG — Retrieval-Augmented Generation in Node.js

A small but **complete** RAG system. It answers questions about your own documents by
finding the most relevant pieces and having an LLM (Claude) answer using only that context.

## What is RAG?

RAG = **Retrieval-Augmented Generation**. Instead of hoping an LLM already "knows" the answer,
you give it the right information at question time:

1. Store your documents as vectors (embeddings).
2. When a question comes in, find the most relevant document chunks.
3. Feed those chunks to the LLM as context.
4. The LLM answers grounded in **your** data — fewer hallucinations, and it can cite sources.

## How this project works (the 5 RAG steps)

1. **Load + chunk** — reads the `.txt` files in `/knowledge` and splits them into paragraphs.
2. **Embed** — turns each chunk into a vector using a local embedding model
   (`all-MiniLM-L6-v2` — free, runs on your machine, no extra API key).
3. **Retrieve** — embeds your question and finds the top 3 most similar chunks (cosine similarity).
4. **Augment** — builds a prompt that contains those retrieved chunks.
5. **Generate** — Claude answers using only the retrieved context and cites the sources.

## Run it

```bash
npm install
cp .env.example .env        # then paste your ANTHROPIC_API_KEY into .env
node rag.js "Who is eligible for the wellness program?"
```

Or just `node rag.js` to use the default question.

> No API key yet? It still runs steps 1–4 and shows the chunks it retrieved.
> Only the final Claude answer (step 5) needs the key.

## Use your own documents

Drop any `.txt` files into the `/knowledge` folder and ask questions about them.
That's it — it's now a RAG bot over **your** data (a product FAQ, policies, notes, anything).

## Interview talking points

- "I built a RAG pipeline in Node.js: **chunk → embed → vector-similarity retrieval → augmented prompt → LLM generation**."
- "I used a local sentence-transformer model (`all-MiniLM-L6-v2`) for embeddings and **Claude** for grounded generation."
- "Retrieval uses **cosine similarity** over normalized embeddings; I return the **top-k** chunks and have the model **cite sources** to reduce hallucination."
- "To scale it I'd swap the in-memory store for a **vector database** (e.g., Supabase pgvector or Pinecone) and add chunk overlap + re-ranking."

## Tech

Node.js · `@xenova/transformers` (embeddings) · `@anthropic-ai/sdk` (Claude) · cosine similarity

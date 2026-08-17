# VectorFlow JS

Ye VectorFlow ka JavaScript backend version hai. Isme C++ backend ki jagah `server.js` use hota hai.

## Run

VS Code me ye folder open karo:

```text
/Users/soumyanayak/Documents/VectorFlow-JS
```

Terminal me:

```bash
npm start
```

Browser me open karo:

```text
http://localhost:8080
```

## Ollama

Aapke paas Ollama downloaded hai, wahi use hoga.

Recommended models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

`nomic-embed-text` documents ko embeddings me convert karta hai. `llama3.2` Ask AI answers generate karta hai.

## Kya-kya hai

- JavaScript/Node.js backend
- HTML, CSS, JavaScript frontend
- HNSW search
- KD-Tree search
- Brute Force search
- Cosine, Euclidean, Manhattan distance
- Ollama based document embeddings
- Local RAG Ask AI
- Canvas PCA visualization

const http = require('http');
const fs = require('fs');
const path = require('path');
const { performance } = require('perf_hooks');

const PORT = Number(process.env.PORT || 8080);
const DIMS = 16;
const ROOT = __dirname;
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434';
const EMBED_MODEL = process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text';
const GEN_MODEL = process.env.OLLAMA_GEN_MODEL || 'llama3.2';

function euclidean(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-9 || nb < 1e-9) return 1;
  return 1 - dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function manhattan(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s;
}

function distFn(metric) {
  if (metric === 'euclidean') return euclidean;
  if (metric === 'manhattan') return manhattan;
  return cosine;
}

function parseVec(raw) {
  if (!raw) return [];
  return String(raw).split(',').map(Number).filter(Number.isFinite);
}

class BruteForce {
  constructor() { this.items = []; }
  insert(item) { this.items.push(item); }
  remove(id) { this.items = this.items.filter(v => v.id !== id); }
  knn(q, k, dist) {
    return this.items
      .map(v => ({ distance: dist(q, v.embedding), id: v.id }))
      .sort((a, b) => a.distance - b.distance)
      .slice(0, k);
  }
}

class KDNode {
  constructor(item) {
    this.item = item;
    this.left = null;
    this.right = null;
  }
}

class KDTree {
  constructor(dims) {
    this.root = null;
    this.dims = dims;
  }
  insert(item) {
    const insertAt = (node, depth) => {
      if (!node) return new KDNode(item);
      const axis = depth % this.dims;
      if (item.embedding[axis] < node.item.embedding[axis]) node.left = insertAt(node.left, depth + 1);
      else node.right = insertAt(node.right, depth + 1);
      return node;
    };
    this.root = insertAt(this.root, 0);
  }
  rebuild(items) {
    this.root = null;
    for (const item of items) this.insert(item);
  }
  knn(q, k, dist) {
    const heap = [];
    const push = (distance, id) => {
      heap.push({ distance, id });
      heap.sort((a, b) => b.distance - a.distance);
      if (heap.length > k) heap.shift();
    };
    const visit = (node, depth) => {
      if (!node) return;
      const distance = dist(q, node.item.embedding);
      if (heap.length < k || distance < heap[0].distance) push(distance, node.item.id);
      const axis = depth % this.dims;
      const diff = q[axis] - node.item.embedding[axis];
      const closer = diff < 0 ? node.left : node.right;
      const farther = diff < 0 ? node.right : node.left;
      visit(closer, depth + 1);
      if (heap.length < k || Math.abs(diff) < heap[0].distance) visit(farther, depth + 1);
    };
    visit(this.root, 0);
    return heap.sort((a, b) => a.distance - b.distance);
  }
}

class HNSW {
  constructor(m = 16, efBuild = 200) {
    this.M = m;
    this.M0 = 2 * m;
    this.efBuild = efBuild;
    this.mL = 1 / Math.log(m);
    this.graph = new Map();
    this.topLayer = -1;
    this.entryPoint = -1;
    this.seed = 42;
  }
  random() {
    this.seed = (1664525 * this.seed + 1013904223) >>> 0;
    return this.seed / 4294967296;
  }
  randLevel() {
    return Math.floor(-Math.log(Math.max(this.random(), 1e-9)) * this.mL);
  }
  searchLayer(q, ep, ef, layer, dist) {
    if (!this.graph.has(ep)) return [];
    const visited = new Set([ep]);
    const candidates = [{ distance: dist(q, this.graph.get(ep).item.embedding), id: ep }];
    const found = [...candidates];
    while (candidates.length) {
      candidates.sort((a, b) => a.distance - b.distance);
      const current = candidates.shift();
      found.sort((a, b) => b.distance - a.distance);
      if (found.length >= ef && current.distance > found[0].distance) break;
      const node = this.graph.get(current.id);
      if (!node || layer >= node.neighbors.length) continue;
      for (const nid of node.neighbors[layer]) {
        if (visited.has(nid) || !this.graph.has(nid)) continue;
        visited.add(nid);
        const nd = dist(q, this.graph.get(nid).item.embedding);
        if (found.length < ef || nd < found[0].distance) {
          candidates.push({ distance: nd, id: nid });
          found.push({ distance: nd, id: nid });
          found.sort((a, b) => b.distance - a.distance);
          if (found.length > ef) found.shift();
        }
      }
    }
    return found.sort((a, b) => a.distance - b.distance);
  }
  insert(item, dist) {
    const id = item.id;
    const level = this.randLevel();
    this.graph.set(id, { item, maxLayer: level, neighbors: Array.from({ length: level + 1 }, () => []) });
    if (this.entryPoint === -1) {
      this.entryPoint = id;
      this.topLayer = level;
      return;
    }
    let ep = this.entryPoint;
    for (let layer = this.topLayer; layer > level; layer--) {
      const w = this.searchLayer(item.embedding, ep, 1, layer, dist);
      if (w.length) ep = w[0].id;
    }
    for (let layer = Math.min(this.topLayer, level); layer >= 0; layer--) {
      const w = this.searchLayer(item.embedding, ep, this.efBuild, layer, dist);
      const maxM = layer === 0 ? this.M0 : this.M;
      const selected = w.slice(0, maxM).map(x => x.id);
      this.graph.get(id).neighbors[layer] = selected;
      for (const nid of selected) {
        const neighbor = this.graph.get(nid);
        if (!neighbor) continue;
        while (neighbor.neighbors.length <= layer) neighbor.neighbors.push([]);
        neighbor.neighbors[layer].push(id);
        if (neighbor.neighbors[layer].length > maxM) {
          neighbor.neighbors[layer] = neighbor.neighbors[layer]
            .filter(cid => this.graph.has(cid))
            .map(cid => ({ id: cid, distance: dist(neighbor.item.embedding, this.graph.get(cid).item.embedding) }))
            .sort((a, b) => a.distance - b.distance)
            .slice(0, maxM)
            .map(x => x.id);
        }
      }
      if (w.length) ep = w[0].id;
    }
    if (level > this.topLayer) {
      this.topLayer = level;
      this.entryPoint = id;
    }
  }
  remove(id) {
    if (!this.graph.has(id)) return;
    for (const node of this.graph.values()) {
      for (const layer of node.neighbors) {
        const idx = layer.indexOf(id);
        if (idx >= 0) layer.splice(idx, 1);
      }
    }
    this.graph.delete(id);
    if (this.entryPoint === id) this.entryPoint = this.graph.size ? this.graph.keys().next().value : -1;
    if (!this.graph.size) this.topLayer = -1;
  }
  knn(q, k, ef, dist) {
    if (this.entryPoint === -1) return [];
    let ep = this.entryPoint;
    for (let layer = this.topLayer; layer > 0; layer--) {
      const w = this.searchLayer(q, ep, 1, layer, dist);
      if (w.length) ep = w[0].id;
    }
    return this.searchLayer(q, ep, Math.max(ef, k), 0, dist).slice(0, k);
  }
  info() {
    const layerCount = Math.max(this.topLayer + 1, 1);
    const nodesPerLayer = Array(layerCount).fill(0);
    const edgesPerLayer = Array(layerCount).fill(0);
    const nodes = [];
    const edges = [];
    for (const [id, node] of this.graph.entries()) {
      nodes.push({ id, metadata: node.item.metadata, category: node.item.category, maxLyr: node.maxLayer });
      for (let layer = 0; layer <= node.maxLayer && layer < layerCount; layer++) {
        nodesPerLayer[layer]++;
        for (const nid of node.neighbors[layer] || []) {
          if (id < nid) {
            edgesPerLayer[layer]++;
            edges.push({ src: id, dst: nid, lyr: layer });
          }
        }
      }
    }
    return { topLayer: this.topLayer, nodeCount: this.graph.size, nodesPerLayer, edgesPerLayer, nodes, edges };
  }
}

class VectorDB {
  constructor(dims) {
    this.dims = dims;
    this.store = new Map();
    this.brute = new BruteForce();
    this.kdtree = new KDTree(dims);
    this.hnsw = new HNSW(16, 200);
    this.nextId = 1;
  }
  insert(metadata, category, embedding, dist = cosine) {
    const item = { id: this.nextId++, metadata, category, embedding };
    this.store.set(item.id, item);
    this.brute.insert(item);
    this.kdtree.insert(item);
    this.hnsw.insert(item, dist);
    return item.id;
  }
  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.brute.remove(id);
    this.hnsw.remove(id);
    this.kdtree.rebuild([...this.store.values()]);
    return true;
  }
  search(q, k, metric, algo) {
    const dist = distFn(metric);
    const start = performance.now();
    let raw;
    if (algo === 'bruteforce') raw = this.brute.knn(q, k, dist);
    else if (algo === 'kdtree') raw = this.kdtree.knn(q, k, dist);
    else raw = this.hnsw.knn(q, k, 50, dist);
    const latencyUs = Math.max(1, Math.round((performance.now() - start) * 1000));
    const results = raw.filter(x => this.store.has(x.id)).map(x => {
      const item = this.store.get(x.id);
      return { id: item.id, metadata: item.metadata, category: item.category, embedding: item.embedding, distance: x.distance };
    });
    return { results, latencyUs, algo, metric };
  }
  benchmark(q, k, metric) {
    const dist = distFn(metric);
    const time = fn => {
      const start = performance.now();
      fn();
      return Math.max(1, Math.round((performance.now() - start) * 1000));
    };
    return {
      bruteforceUs: time(() => this.brute.knn(q, k, dist)),
      kdtreeUs: time(() => this.kdtree.knn(q, k, dist)),
      hnswUs: time(() => this.hnsw.knn(q, k, 50, dist)),
      itemCount: this.store.size
    };
  }
  all() { return [...this.store.values()]; }
  size() { return this.store.size; }
}

class DocumentDB {
  constructor() {
    this.store = new Map();
    this.hnsw = new HNSW(16, 200);
    this.brute = new BruteForce();
    this.nextId = 1;
    this.dims = 0;
  }
  insert(title, text, embedding) {
    if (!this.dims) this.dims = embedding.length;
    const doc = { id: this.nextId++, title, text, embedding };
    this.store.set(doc.id, doc);
    const vector = { id: doc.id, metadata: title, category: 'doc', embedding };
    this.brute.insert(vector);
    this.hnsw.insert(vector, cosine);
    return doc.id;
  }
  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.brute.remove(id);
    this.hnsw.remove(id);
    return true;
  }
  search(q, k, maxDist = 0.7) {
    if (!this.store.size) return [];
    const raw = this.store.size < 10 ? this.brute.knn(q, k, cosine) : this.hnsw.knn(q, k, 50, cosine);
    return raw.filter(x => this.store.has(x.id) && x.distance <= maxDist).map(x => ({ distance: x.distance, doc: this.store.get(x.id) }));
  }
  all() { return [...this.store.values()]; }
  size() { return this.store.size; }
}

function chunkText(text, chunkWords = 250, overlapWords = 30) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  if (words.length <= chunkWords) return [text];
  const chunks = [];
  const step = chunkWords - overlapWords;
  for (let i = 0; i < words.length; i += step) {
    chunks.push(words.slice(i, Math.min(i + chunkWords, words.length)).join(' '));
    if (i + chunkWords >= words.length) break;
  }
  return chunks;
}

async function ollamaAvailable() {
  try {
    const res = await fetch(`${OLLAMA_URL}/api/tags`, { signal: AbortSignal.timeout(2000) });
    return res.ok;
  } catch (_) {
    return false;
  }
}

async function ollamaEmbed(text) {
  const res = await fetch(`${OLLAMA_URL}/api/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: EMBED_MODEL, prompt: text }),
    signal: AbortSignal.timeout(30000)
  });
  if (!res.ok) return [];
  const data = await res.json();
  return Array.isArray(data.embedding) ? data.embedding : [];
}

async function ollamaGenerate(prompt) {
  const res = await fetch(`${OLLAMA_URL}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: GEN_MODEL, prompt, stream: false }),
    signal: AbortSignal.timeout(180000)
  });
  if (!res.ok) return 'ERROR: Ollama unavailable. Run: ollama serve';
  const data = await res.json();
  return data.response || '';
}

function loadDemo(db) {
  const data = [
    ['Linked List: nodes connected by pointers','cs',[0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]],
    ['Binary Search Tree: O(log n) search and insert','cs',[0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]],
    ['Dynamic Programming: memoization overlapping subproblems','cs',[0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]],
    ['Graph BFS and DFS: breadth and depth first traversal','cs',[0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]],
    ['Hash Table: O(1) lookup with collision chaining','cs',[0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]],
    ['Calculus: derivatives integrals and limits','math',[0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]],
    ['Linear Algebra: matrices eigenvalues eigenvectors','math',[0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]],
    ['Probability: distributions random variables Bayes theorem','math',[0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]],
    ['Number Theory: primes modular arithmetic RSA cryptography','math',[0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]],
    ['Combinatorics: permutations combinations generating functions','math',[0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]],
    ['Neapolitan Pizza: wood-fired dough San Marzano tomatoes','food',[0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]],
    ['Sushi: vinegared rice raw fish and nori rolls','food',[0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]],
    ['Ramen: noodle soup with chashu pork and soft-boiled eggs','food',[0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]],
    ['Tacos: corn tortillas with carnitas salsa and cilantro','food',[0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]],
    ['Croissant: laminated pastry with buttery flaky layers','food',[0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]],
    ['Basketball: fast-paced shooting dribbling slam dunks','sports',[0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]],
    ['Football: tackles touchdowns field goals and strategy','sports',[0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]],
    ['Tennis: racket volleys groundstrokes and Wimbledon serves','sports',[0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]],
    ['Chess: openings endgames tactics strategic board game','sports',[0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]],
    ['Swimming: butterfly freestyle backstroke Olympic competition','sports',[0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]]
  ];
  for (const [metadata, category, embedding] of data) db.insert(metadata, category, embedding, cosine);
}

const db = new VectorDB(DIMS);
const docDB = new DocumentDB();
loadDemo(db);

function send(res, status, data, contentType = 'application/json') {
  res.writeHead(status, {
    'Content-Type': contentType,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type'
  });
  res.end(contentType === 'application/json' ? JSON.stringify(data) : data);
}

function readBody(req) {
  return new Promise(resolve => {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      try { resolve(body ? JSON.parse(body) : {}); }
      catch (_) { resolve({}); }
    });
  });
}

function serveStatic(req, res) {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const pathname = decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname);
  const filePath = path.normalize(path.join(ROOT, pathname));
  if (!filePath.startsWith(ROOT)) return send(res, 403, 'Forbidden', 'text/plain');
  fs.readFile(filePath, (err, data) => {
    if (err) return send(res, 404, 'Not found', 'text/plain');
    const ext = path.extname(filePath).toLowerCase();
    const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'application/javascript', '.png': 'image/png' };
    send(res, 200, data, types[ext] || 'application/octet-stream');
  });
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') return send(res, 204, {});
    const url = new URL(req.url, `http://${req.headers.host}`);
    const pathname = url.pathname;

    if (req.method === 'GET' && pathname === '/search') {
      const q = parseVec(url.searchParams.get('v'));
      if (q.length !== DIMS) return send(res, 400, { error: `need ${DIMS}D vector` });
      const k = Number(url.searchParams.get('k') || 5);
      const metric = url.searchParams.get('metric') || 'cosine';
      const algo = url.searchParams.get('algo') || 'hnsw';
      return send(res, 200, db.search(q, k, metric, algo));
    }

    if (req.method === 'POST' && pathname === '/insert') {
      const body = await readBody(req);
      if (!body.metadata || !Array.isArray(body.embedding) || body.embedding.length !== DIMS) return send(res, 400, { error: 'invalid body' });
      const id = db.insert(body.metadata, body.category || 'cs', body.embedding.map(Number), cosine);
      return send(res, 200, { id });
    }

    const deleteMatch = pathname.match(/^\/delete\/(\d+)$/);
    if (req.method === 'DELETE' && deleteMatch) return send(res, 200, { ok: db.remove(Number(deleteMatch[1])) });

    if (req.method === 'GET' && pathname === '/items') return send(res, 200, db.all());
    if (req.method === 'GET' && pathname === '/hnsw-info') return send(res, 200, db.hnsw.info());

    if (req.method === 'GET' && pathname === '/benchmark') {
      const q = parseVec(url.searchParams.get('v'));
      if (q.length !== DIMS) return send(res, 400, { error: `need ${DIMS}D vector` });
      return send(res, 200, db.benchmark(q, Number(url.searchParams.get('k') || 5), url.searchParams.get('metric') || 'cosine'));
    }

    if (req.method === 'POST' && pathname === '/doc/insert') {
      const body = await readBody(req);
      if (!body.title || !body.text) return send(res, 400, { error: 'need title and text' });
      const chunks = chunkText(body.text, 250, 30);
      const ids = [];
      for (let i = 0; i < chunks.length; i++) {
        let embedding;
        try { embedding = await ollamaEmbed(chunks[i]); }
        catch (_) { embedding = []; }
        if (!embedding.length) return send(res, 503, { error: 'Ollama unavailable. Run: ollama serve, then pull nomic-embed-text and llama3.2.' });
        const title = chunks.length > 1 ? `${body.title} [${i + 1}/${chunks.length}]` : body.title;
        ids.push(docDB.insert(title, chunks[i], embedding));
      }
      return send(res, 200, { ids, chunks: chunks.length, dims: docDB.dims });
    }

    const docDeleteMatch = pathname.match(/^\/doc\/delete\/(\d+)$/);
    if (req.method === 'DELETE' && docDeleteMatch) return send(res, 200, { ok: docDB.remove(Number(docDeleteMatch[1])) });

    if (req.method === 'GET' && pathname === '/doc/list') {
      return send(res, 200, docDB.all().map(doc => ({
        id: doc.id,
        title: doc.title,
        preview: doc.text.length > 120 ? `${doc.text.slice(0, 120)}...` : doc.text,
        words: doc.text.trim().split(/\s+/).filter(Boolean).length
      })));
    }

    if (req.method === 'POST' && pathname === '/doc/search') {
      const body = await readBody(req);
      if (!body.question) return send(res, 400, { error: 'need question' });
      let qEmb;
      try { qEmb = await ollamaEmbed(body.question); }
      catch (_) { qEmb = []; }
      if (!qEmb.length) return send(res, 503, { error: 'Ollama unavailable' });
      const hits = docDB.search(qEmb, Number(body.k || 3));
      return send(res, 200, { contexts: hits.map(h => ({ id: h.doc.id, title: h.doc.title, distance: h.distance })) });
    }

    if (req.method === 'POST' && pathname === '/doc/ask') {
      const body = await readBody(req);
      if (!body.question) return send(res, 400, { error: 'need question' });
      let qEmb;
      try { qEmb = await ollamaEmbed(body.question); }
      catch (_) { qEmb = []; }
      if (!qEmb.length) return send(res, 503, { error: 'Ollama unavailable' });
      const hits = docDB.search(qEmb, Number(body.k || 3));
      const context = hits.map((h, i) => `[${i + 1}] ${h.doc.title}:\n${h.doc.text}`).join('\n\n');
      const prompt = `You are a helpful assistant. Answer naturally. Use the context if relevant, but do not mention the word context.\n\nContext:\n${context}\n\nQuestion: ${body.question}\n\nAnswer:`;
      const answer = await ollamaGenerate(prompt);
      return send(res, 200, {
        answer,
        model: GEN_MODEL,
        contexts: hits.map(h => ({ id: h.doc.id, title: h.doc.title, text: h.doc.text, distance: h.distance })),
        docCount: docDB.size()
      });
    }

    if (req.method === 'GET' && pathname === '/status') {
      return send(res, 200, {
        ollamaAvailable: await ollamaAvailable(),
        embedModel: EMBED_MODEL,
        genModel: GEN_MODEL,
        docCount: docDB.size(),
        docDims: docDB.dims,
        demoDims: DIMS,
        demoCount: db.size()
      });
    }

    if (req.method === 'GET' && pathname === '/stats') {
      return send(res, 200, { count: db.size(), dims: DIMS, algorithms: ['bruteforce', 'kdtree', 'hnsw'], metrics: ['euclidean', 'cosine', 'manhattan'] });
    }

    return serveStatic(req, res);
  } catch (error) {
    console.error(error);
    return send(res, 500, { error: 'server error' });
  }
});

server.listen(PORT, '127.0.0.1', async () => {
  const up = await ollamaAvailable();
  console.log('=== VectorFlow JS ===');
  console.log(`http://localhost:${PORT}`);
  console.log(`${db.size()} demo vectors | ${DIMS} dims | HNSW + KD-Tree + Brute Force`);
  console.log(`Ollama: ${up ? 'ONLINE' : 'OFFLINE'} | embed: ${EMBED_MODEL} | generate: ${GEN_MODEL}`);
});

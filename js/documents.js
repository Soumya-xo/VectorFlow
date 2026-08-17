// ════════════════════════════════════════════════════════════
//  DOCUMENT MANAGEMENT
// ════════════════════════════════════════════════════════════
async function checkOllamaStatus() {
  try {
    const r=await fetch(API+'/status'), d=await r.json();
    const badge=document.getElementById('ollamaBadge');
    const box=document.getElementById('ollamaStatus');
    if (d.ollamaAvailable) {
      badge.className='badge ok'; badge.textContent='OLLAMA ✓';
      box.className='ollama-status ok';
      box.innerHTML=`<span style="color:var(--green)">● Online</span><br>`+
        `Embed: <span style="color:var(--accent)">${d.embedModel}</span><br>`+
        `Generate: <span style="color:var(--accent)">${d.genModel}</span><br>`+
        `Dims: <span style="color:var(--muted)">${d.docDims||'(first insert sets this)'}</span><br>`+
        `Documents: <span style="color:var(--text)">${d.docCount}</span>`;
    } else {
      badge.className='badge err'; badge.textContent='OLLAMA ✗';
      box.className='ollama-status err';
      box.innerHTML=`<span style="color:var(--red)">● Offline</span><br><br>`+
        `To enable RAG features:<br>`+
        `<span style="color:var(--muted)">1. Install from ollama.com<br>`+
        `2. ollama pull nomic-embed-text<br>`+
        `3. ollama pull llama3.2</span>`;
    }
  } catch(_) {}
}

async function insertDocument() {
  const title=document.getElementById('docTitle').value.trim();
  const text=document.getElementById('docText').value.trim();
  const btn=document.getElementById('insertDocBtn');
  const status=document.getElementById('insertStatus');
  if(!title||!text){status.textContent='⚠ Need both a title and text.';return;}

  btn.disabled=true; btn.textContent='Embedding…';
  status.innerHTML='<span style="color:var(--muted)">Calling Ollama nomic-embed-text…</span>';

  try {
    const r=await fetch(API+'/doc/insert',{
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({title,text})
    });
    const d=await r.json();
    if (d.error) {
      status.innerHTML=`<span style="color:var(--red)">✗ ${d.error}</span>`;
    } else {
      status.innerHTML=`<span style="color:var(--green)">✓ Inserted ${d.chunks} chunk(s) · ${d.dims}D embeddings</span>`;
      document.getElementById('docTitle').value='';
      document.getElementById('docText').value='';

      // Insert a 16D fake vector into the visualizer DB so it shows up on the map
      const emb16 = textToEmbedding(title + ' ' + text);
      fetch(API+'/insert', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({metadata: title, category: 'doc', embedding: emb16})
      }).then(() => { loadItems().then(loadHNSW); });

      loadDocList(); checkOllamaStatus();
    }
  } catch(_) {
    status.innerHTML='<span style="color:var(--red)">✗ Server error</span>';
  }
  btn.disabled=false; btn.textContent='⚡ EMBED & INSERT';
}

async function loadDocList() {
  try {
    const r=await fetch(API+'/doc/list'), docs=await r.json();
    document.getElementById('docCountLabel').textContent=docs.length;
    if (!docs.length) {
      document.getElementById('docList').innerHTML='<div style="color:var(--muted);font-size:11px">No documents yet.</div>';
      return;
    }
    document.getElementById('docList').innerHTML=docs.map(d=>`
      <div class="dcard">
        <div class="dcard-title">${d.title}</div>
        <div class="dcard-preview">${d.preview}</div>
        <div class="dcard-foot">
          <span class="dcard-words">${d.words} words</span>
          <button class="del" onclick="deleteDoc(${d.id})">✕</button>
        </div>
      </div>`).join('');
  } catch(_) {}
}

async function deleteDoc(id) {
  try {
    await fetch(`${API}/doc/delete/${id}`,{method:'DELETE'});
    loadDocList(); checkOllamaStatus();
  } catch(_) {}
}

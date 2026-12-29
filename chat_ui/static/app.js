(() => {
  const MODEL_ID = 'NemoChonk-Flash-422B-A24B-Preview';

  const DEFAULT_SETTINGS = {
    system_prompt: '', // Strictly empty by default — never inject hidden prompts!
    reasoning_effort: 'high',
    max_tokens: 4096,
    temperature: 0.6,
    top_p: 0.95,
    top_k: 0,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: '',
    stop: '',
    stream: true,
    response_format_type: 'text',
    response_format_name: 'response',
    response_format_schema: '',
    tools_enabled: false,
    tool_choice: 'auto',
    tools_json: '',
  };

  let state = {
    chats: [],
    currentChatId: null,
    messages: [], // [{id, role, content, reasoning_content?, images?:[{name,dataUrl}], docs?:[{name,text}], tool_calls?, tool_call_id?, name?, metrics?, usage?}]
    settings: { ...DEFAULT_SETTINGS },
    pendingImages: [], // [{name, dataUrl}]
    pendingDocs: [],   // [{name, text}]
    mode: 'chat',      // 'chat' | 'completions'
    generating: false,
    abortCtrl: null,
    compAbortCtrl: null,
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Utilities ----------
  function escHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function renderMathAndMarkdown(rawText) {
    const text = String(rawText || '');
    if (!text) return '';
    if (!window.marked) return '<p>' + escHtml(text).replace(/\n/g, '<br>') + '</p>';
    // Protect math segments before markdown parsing
    const mathTokens = [];
    let protectedText = text
      .replace(/\\\[([\s\S]*?)\\\]/g, (_, expr) => {
        const idx = mathTokens.length;
        mathTokens.push({ display: true, expr });
        return `@@MATH_${idx}@@`;
      })
      .replace(/\$\$([\s\S]*?)\$\$/g, (_, expr) => {
        const idx = mathTokens.length;
        mathTokens.push({ display: true, expr });
        return `@@MATH_${idx}@@`;
      })
      .replace(/\\\(([\s\S]*?)\\\)/g, (_, expr) => {
        const idx = mathTokens.length;
        mathTokens.push({ display: false, expr });
        return `@@MATH_${idx}@@`;
      });

    let html;
    if (window.marked) {
      const renderer = new marked.Renderer();
      renderer.code = function (codeArg, langArg) {
        const code = typeof codeArg === 'object' ? (codeArg.text || '') : String(codeArg || '');
        const lang = typeof codeArg === 'object' ? (codeArg.lang || '') : String(langArg || '');
        let highlighted = escHtml(code);
        if (window.hljs) {
          try {
            highlighted = lang && hljs.getLanguage(lang)
              ? hljs.highlight(code, { language: lang }).value
              : hljs.highlightAuto(code).value;
          } catch (_) {}
        }
        const safeLang = escHtml(lang || 'text');
        const b64 = btoa(unescape(encodeURIComponent(code)));
        return `<div class="code-block-wrap"><div class="code-block-head"><span>${safeLang}</span><button class="chip-btn copy-code-btn" data-code-b64="${b64}">Copy</button></div><pre><code>${highlighted}</code></pre></div>`;
      };
      html = marked.parse(protectedText, { breaks: true, gfm: true, renderer });
    } else {
      html = `<p>${escHtml(protectedText).replace(/\n/g, '<br>')}</p>`;
    }

    html = html.replace(/@@MATH_(\d+)@@/g, (_, i) => {
      const item = mathTokens[Number(i)];
      if (!item) return '';
      if (window.katex) {
        try {
          return katex.renderToString(item.expr.trim(), { displayMode: item.display, throwOnError: false });
        } catch (_) {}
      }
      return escHtml(item.expr);
    });
    return html;
  }

  function estTokens(str) {
    if (!str) return 0;
    return Math.ceil(str.length / 3.2);
  }

  // ---------- Persistence (Server SQLite) ----------
  async function loadChatList() {
    try {
      const r = await fetch('/api/chats');
      const data = await r.json();
      state.chats = data.chats || [];
      renderSidebar();
    } catch (e) {
      console.error('loadChatList failed', e);
    }
  }

  async function saveCurrentChat() {
    if (!state.currentChatId) {
      state.currentChatId = 'chat_' + Math.random().toString(16).slice(2, 14);
    }
    const existing = state.chats.find((c) => c.id === state.currentChatId);
    let title = existing ? existing.title : 'New chat';
    if (!existing || title === 'New chat') {
      const firstUser = state.messages.find((m) => m.role === 'user');
      if (firstUser && firstUser.content) {
        title = firstUser.content.trim().replace(/\s+/g, ' ').slice(0, 36) || 'New chat';
      } else if (firstUser && firstUser.images && firstUser.images.length) {
        title = '[Image chat]';
      }
    }
    const payload = {
      id: state.currentChatId,
      title,
      messages: state.messages,
      settings: state.settings,
    };
    try {
      await fetch(`/api/chats/${encodeURIComponent(state.currentChatId)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      await loadChatList();
    } catch (e) {
      console.error('saveCurrentChat failed', e);
    }
  }

  async function openChat(id) {
    if (state.generating) stopGeneration();
    const r = await fetch(`/api/chats/${encodeURIComponent(id)}`);
    if (!r.ok) return;
    const data = await r.json();
    state.currentChatId = data.id;
    state.messages = Array.isArray(data.messages) ? data.messages : [];
    state.settings = { ...DEFAULT_SETTINGS, ...(data.settings || {}) };
    state.pendingImages = [];
    state.pendingDocs = [];
    syncSettingsToUI();
    renderAttachments();
    renderMessages();
    renderSidebar();
  }

  function startNewChat() {
    if (state.generating) stopGeneration();
    state.currentChatId = null;
    state.messages = [];
    state.pendingImages = [];
    state.pendingDocs = [];
    renderAttachments();
    renderMessages();
    renderSidebar();
    $('prompt-input').focus();
  }

  async function deleteChat(id, ev) {
    ev.stopPropagation();
    if (!confirm('Delete this chat?')) return;
    await fetch(`/api/chats/${encodeURIComponent(id)}`, { method: 'DELETE' });
    if (state.currentChatId === id) startNewChat();
    await loadChatList();
  }

  async function renameChat(id, ev) {
    ev.stopPropagation();
    const item = state.chats.find((c) => c.id === id);
    const next = prompt('New chat title', item ? item.title : '');
    if (!next || !next.trim()) return;
    const r = await fetch(`/api/chats/${encodeURIComponent(id)}`);
    if (!r.ok) return;
    const data = await r.json();
    data.title = next.trim();
    await fetch(`/api/chats/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    await loadChatList();
  }

  // ---------- UI Rendering ----------
  function renderSidebar() {
    const q = ($('chat-search').value || '').trim().toLowerCase();
    const list = $('chat-list');
    list.innerHTML = '';
    const filtered = q ? state.chats.filter((c) => c.title.toLowerCase().includes(q)) : state.chats;
    for (const c of filtered) {
      const div = document.createElement('div');
      div.className = 'chat-item' + (c.id === state.currentChatId ? ' active' : '');
      div.innerHTML = `
        <span class="chat-item-title">${escHtml(c.title)}</span>
        <span class="chat-item-actions">
          <button class="icon-btn rename-btn" title="Rename">✎</button>
          <button class="icon-btn del-btn" title="Delete">✕</button>
        </span>
      `;
      div.addEventListener('click', () => openChat(c.id));
      div.querySelector('.rename-btn').addEventListener('click', (e) => renameChat(c.id, e));
      div.querySelector('.del-btn').addEventListener('click', (e) => deleteChat(c.id, e));
      list.appendChild(div);
    }
  }

  function renderAttachments() {
    const wrap = $('attachments-preview');
    wrap.innerHTML = '';
    if (!state.pendingImages.length && !state.pendingDocs.length) {
      wrap.classList.add('hidden');
      return;
    }
    wrap.classList.remove('hidden');
    state.pendingImages.forEach((img, idx) => {
      const chip = document.createElement('div');
      chip.className = 'att-chip';
      chip.innerHTML = `<img src="${img.dataUrl}" alt="" /><span>${escHtml(img.name)}</span><button class="att-remove">✕</button>`;
      chip.querySelector('.att-remove').onclick = () => {
        state.pendingImages.splice(idx, 1);
        renderAttachments();
      };
      wrap.appendChild(chip);
    });
    state.pendingDocs.forEach((doc, idx) => {
      const chip = document.createElement('div');
      chip.className = 'att-chip';
      chip.innerHTML = `<span>📄 ${escHtml(doc.name)} (~${estTokens(doc.text).toLocaleString()} tok)</span><button class="att-remove">✕</button>`;
      chip.querySelector('.att-remove').onclick = () => {
        state.pendingDocs.splice(idx, 1);
        renderAttachments();
      };
      wrap.appendChild(chip);
    });
  }

  function renderComposerBadges() {
    const badges = [];
    if (state.settings.system_prompt.trim()) badges.push('System');
    if (state.settings.response_format_type !== 'text') badges.push(state.settings.response_format_type);
    if (state.settings.tools_enabled) badges.push('Tools');
    if (Number(state.settings.temperature) === 0) badges.push('Greedy');
    if (!state.settings.stream) badges.push('Non-streaming');
    $('composer-badges').innerHTML = badges.map((b) => `<span class="mini-tag">${escHtml(b)}</span>`).join('');
  }

  function renderMessages() {
    const container = $('messages-container');
    container.innerHTML = '';
    if (!state.messages.length) {
      container.innerHTML = `
        <div class="empty-state">
          <h2>NemoChonk-Flash-422B</h2>
          <p>Dual DGX Spark · RoCE v2 RDMA · MTP-3 · 256K retrieval tested · Pixtral Vision · Tool Calling</p>
        </div>
      `;
      return;
    }

    state.messages.forEach((m, idx) => {
      const row = document.createElement('div');
      row.className = `msg-row ${m.role}`;
      row.dataset.index = String(idx);

      const roleLabel = m.role === 'user' ? 'You' : (m.role === 'assistant' ? 'NemoChonk-422B' : `Tool (${m.name || m.tool_call_id || ''})`);
      const meta = document.createElement('div');
      meta.className = 'msg-meta';
      meta.textContent = roleLabel;
      row.appendChild(meta);

      const bubble = document.createElement('div');
      bubble.className = 'msg-bubble';

      if (m.role === 'user') {
        if (m.images && m.images.length) {
          const imgs = document.createElement('div');
          imgs.className = 'msg-images';
          for (const im of m.images) {
            const el = document.createElement('img');
            el.src = im.dataUrl;
            el.onclick = () => showLightbox(im.dataUrl);
            imgs.appendChild(el);
          }
          bubble.appendChild(imgs);
        }
        if (m.docs && m.docs.length) {
          const docs = document.createElement('div');
          docs.className = 'msg-docs';
          for (const d of m.docs) {
            const b = document.createElement('span');
            b.className = 'doc-badge';
            b.textContent = `📄 ${d.name} (${d.text.length.toLocaleString()} characters)`;
            docs.appendChild(b);
          }
          bubble.appendChild(docs);
        }
        if (m.content) {
          const p = document.createElement('div');
          p.style.whiteSpace = 'pre-wrap';
          p.textContent = m.content;
          bubble.appendChild(p);
        }
      } else if (m.role === 'tool') {
        bubble.textContent = m.content || '';
      } else {
        // Assistant message: reasoning_content + content + tool_calls
        if (m.reasoning_content || m._thinking) {
          const det = document.createElement('details');
          det.className = 'think-details';
          if (m._thinking) det.open = true;
          const sum = document.createElement('summary');
          sum.innerHTML = m._thinking
            ? `<span class="pulse-dot"></span><span>Thinking... (${(m.reasoning_content || '').length} characters)</span>`
            : `<span>Reasoning (${(m.reasoning_content || '').length} characters)</span>`;
          det.appendChild(sum);
          const tb = document.createElement('div');
          tb.className = 'think-body';
          tb.textContent = m.reasoning_content || '';
          det.appendChild(tb);
          bubble.appendChild(det);
        }

        const bodyDiv = document.createElement('div');
        bodyDiv.className = 'md-body';
        bodyDiv.innerHTML = m.content ? renderMathAndMarkdown(m.content) : (m._streaming && !m._thinking ? '<span class="pulse-dot"></span>' : '');
        bubble.appendChild(bodyDiv);

        if (m.tool_calls && m.tool_calls.length) {
          const tcWrap = document.createElement('div');
          tcWrap.className = 'tool-calls-wrap';
          const isLastMsg = idx === state.messages.length - 1;
          m.tool_calls.forEach((tc) => {
            const card = document.createElement('div');
            card.className = 'tool-call-card';
            let prettyArgs = tc.function?.arguments || '';
            try { prettyArgs = JSON.stringify(JSON.parse(prettyArgs), null, 2); } catch (_) {}
            card.innerHTML = `
              <div class="tool-call-head">
                <span>🔧 ${escHtml(tc.function?.name || 'function')}</span>
                <span class="mono">${escHtml(tc.id || '')}</span>
              </div>
              <pre class="tool-call-args">${escHtml(prettyArgs)}</pre>
            `;
            if (isLastMsg && !state.generating) {
              const replyBox = document.createElement('div');
              replyBox.className = 'tool-reply-box';
              replyBox.innerHTML = `
                <textarea placeholder='Enter a tool result (JSON or text) to continue...'></textarea>
                <button class="btn-primary">Submit result</button>
              `;
              replyBox.querySelector('button').onclick = () => {
                const val = replyBox.querySelector('textarea').value.trim();
                if (!val) return;
                sendToolResult(tc.id, tc.function?.name || '', val);
              };
              card.appendChild(replyBox);
            }
            tcWrap.appendChild(card);
          });
          bubble.appendChild(tcWrap);
        }
      }

      row.appendChild(bubble);

      // Action bar
      const actions = document.createElement('div');
      actions.className = 'msg-actions';
      if (!m._streaming) {
        const cpBtn = document.createElement('button');
        cpBtn.className = 'msg-action-btn';
        cpBtn.textContent = 'Copy';
        cpBtn.onclick = () => {
          navigator.clipboard?.writeText(m.content || '');
          cpBtn.textContent = 'Copied';
          setTimeout(() => (cpBtn.textContent = 'Copy'), 1200);
        };
        actions.appendChild(cpBtn);

        if (m.role === 'user') {
          const edBtn = document.createElement('button');
          edBtn.className = 'msg-action-btn';
          edBtn.textContent = 'Edit and resend';
          edBtn.onclick = () => editAndResend(idx);
          actions.appendChild(edBtn);
        }
        if (m.role === 'assistant' && idx === state.messages.length - 1) {
          const regBtn = document.createElement('button');
          regBtn.className = 'msg-action-btn';
          regBtn.textContent = 'Regenerate';
          regBtn.onclick = () => regenerateLast();
          actions.appendChild(regBtn);
        }
        const delBtn = document.createElement('button');
        delBtn.className = 'msg-action-btn';
        delBtn.textContent = 'Delete';
        delBtn.onclick = () => {
          state.messages.splice(idx, 1);
          renderMessages();
          saveCurrentChat();
        };
        actions.appendChild(delBtn);
      }

      if (m.metrics) {
        const parts = [];
        if (m.metrics.decode_tok_s) parts.push(`${Number(m.metrics.decode_tok_s).toFixed(2)} tok/s`);
        if (m.metrics.ttft_ms) parts.push(`TTFT ${(m.metrics.ttft_ms / 1000).toFixed(2)}s`);
        if (m.metrics.mtp_avg_accept && m.metrics.mtp_avg_accept > 1) parts.push(`MTP ${m.metrics.mtp_avg_accept}x`);
        if (m.metrics.prefix_reused > 0) parts.push(`Reused tokens ${m.metrics.prefix_reused}`);
        if (m.usage && m.usage.total_tokens) parts.push(`${m.usage.prompt_tokens}+${m.usage.completion_tokens} tok`);
        if (parts.length) {
          const pill = document.createElement('span');
          pill.className = 'msg-metrics-pill';
          pill.textContent = parts.join(' · ');
          actions.appendChild(pill);
        }
      }
      row.appendChild(actions);
      container.appendChild(row);
    });

    // Attach code copy buttons
    container.querySelectorAll('.copy-code-btn').forEach((btn) => {
      btn.onclick = () => {
        try {
          const raw = decodeURIComponent(escape(atob(btn.dataset.codeB64)));
          navigator.clipboard?.writeText(raw);
          btn.textContent = 'Copied';
          setTimeout(() => (btn.textContent = 'Copy'), 1200);
        } catch (_) {}
      };
    });

    const vp = $('chat-viewport');
    vp.scrollTop = vp.scrollHeight;
  }

  // ---------- Build OpenAI API Payload ----------
  function buildApiMessages() {
    const out = [];
    // ONLY send system message if user explicitly typed one (never inject default prompt!)
    if (state.settings.system_prompt && state.settings.system_prompt.trim()) {
      out.push({ role: 'system', content: state.settings.system_prompt });
    }
    for (const m of state.messages) {
      if (m._streaming) continue;
      if (m.role === 'user') {
        let fullText = m.content || '';
        if (m.docs && m.docs.length) {
          const docBlocks = m.docs.map((d) => `[File: ${d.name}]\n${d.text}`).join('\n\n');
          fullText = fullText ? `${docBlocks}\n\n${fullText}` : docBlocks;
        }
        if (m.images && m.images.length) {
          const parts = m.images.map((im) => ({ type: 'image_url', image_url: { url: im.dataUrl } }));
          if (fullText) parts.push({ type: 'text', text: fullText });
          out.push({ role: 'user', content: parts });
        } else {
          out.push({ role: 'user', content: fullText });
        }
      } else if (m.role === 'assistant') {
        const am = { role: 'assistant', content: m.content || (m.tool_calls?.length ? null : '') };
        if (m.tool_calls && m.tool_calls.length) am.tool_calls = m.tool_calls;
        out.push(am);
      } else if (m.role === 'tool') {
        out.push({
          role: 'tool',
          tool_call_id: m.tool_call_id || '',
          name: m.name || '',
          content: m.content || '',
        });
      }
    }
    return out;
  }

  function buildCommonParams() {
    const s = state.settings;
    const p = {
      model: MODEL_ID,
      stream: Boolean(s.stream),
      max_tokens: Math.max(1, Number(s.max_tokens) || 4096),
      temperature: Number(s.temperature) || 0.0,
      top_p: Number(s.top_p) || 0.95,
      top_k: Number(s.top_k) || 0,
      min_p: Number(s.min_p) || 0.0,
      repetition_penalty: Number(s.repetition_penalty) || 1.0,
      presence_penalty: Number(s.presence_penalty) || 0.0,
      frequency_penalty: Number(s.frequency_penalty) || 0.0,
    };
    if (s.seed !== '' && s.seed !== null && !Number.isNaN(Number(s.seed))) {
      p.seed = Math.floor(Number(s.seed));
    }
    if (s.stop && s.stop.trim()) {
      const stops = s.stop.split('\n').map((x) => x).filter((x) => x.length > 0);
      if (stops.length) p.stop = stops;
    }
    return p;
  }

  function buildChatPayload() {
    const s = state.settings;
    const payload = {
      ...buildCommonParams(),
      reasoning_effort: s.reasoning_effort || 'high',
      messages: buildApiMessages(),
    };
    if (payload.stream) {
      payload.stream_options = { include_usage: true };
    }
    if (s.response_format_type === 'json_object') {
      payload.response_format = { type: 'json_object' };
    } else if (s.response_format_type === 'json_schema' && s.response_format_schema.trim()) {
      const schemaObj = JSON.parse(s.response_format_schema);
      payload.response_format = {
        type: 'json_schema',
        json_schema: { name: s.response_format_name || 'response', schema: schemaObj },
      };
    }
    if (s.tools_enabled && s.tools_json.trim()) {
      const toolsArr = JSON.parse(s.tools_json);
      if (Array.isArray(toolsArr) && toolsArr.length) {
        payload.tools = toolsArr;
        payload.tool_choice = s.tool_choice || 'auto';
      }
    }
    return payload;
  }

  // ---------- Chat Send & Streaming ----------
  function setGeneratingUI(busy) {
    state.generating = busy;
    $('btn-send').classList.toggle('hidden', busy);
    $('btn-stop').classList.toggle('hidden', !busy);
    $('prompt-input').disabled = busy;
    if (!busy) $('live-tok-stat').textContent = '';
  }

  function stopGeneration() {
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      state.abortCtrl = null;
    }
  }

  async function runAssistantTurn() {
    let payload;
    try {
      payload = buildChatPayload();
    } catch (e) {
      alert('Invalid JSON schema or tools JSON - ' + e.message);
      return;
    }

    const assistantMsg = {
      role: 'assistant',
      content: '',
      reasoning_content: '',
      tool_calls: [],
      _streaming: true,
      _thinking: false,
      metrics: null,
      usage: null,
    };
    state.messages.push(assistantMsg);
    setGeneratingUI(true);
    renderMessages();

    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    const t0 = performance.now();
    let tFirst = null;
    let tokChunks = 0;

    try {
      const resp = await fetch('/api/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      if (!resp.ok) {
        const errTxt = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errTxt}`);
      }

      if (!payload.stream) {
        const data = await resp.json();
        const ch = data.choices?.[0];
        assistantMsg.reasoning_content = ch?.message?.reasoning_content || '';
        assistantMsg.content = ch?.message?.content || '';
        assistantMsg.tool_calls = ch?.message?.tool_calls || [];
        assistantMsg.metrics = data.r04_metrics || null;
        assistantMsg.usage = data.usage || null;
      } else {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buf = '';
        let lastRender = 0;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith('data: ')) continue;
            const body = line.slice(6);
            if (body === '[DONE]') continue;
            let ev;
            try { ev = JSON.parse(body); } catch (_) { continue; }
            if (ev.error) throw new Error(ev.error.message || JSON.stringify(ev.error));
            if (ev.usage) assistantMsg.usage = ev.usage;
            if (ev.r04_metrics) assistantMsg.metrics = ev.r04_metrics;

            const delta = ev.choices?.[0]?.delta;
            if (delta) {
              if (delta.reasoning_content) {
                if (!tFirst) tFirst = performance.now();
                assistantMsg._thinking = true;
                assistantMsg.reasoning_content += delta.reasoning_content;
                tokChunks++;
              }
              if (delta.content) {
                if (!tFirst) tFirst = performance.now();
                assistantMsg._thinking = false;
                assistantMsg.content += delta.content;
                tokChunks++;
              }
              if (delta.tool_calls) {
                assistantMsg._thinking = false;
                for (const tc of delta.tool_calls) {
                  const i = tc.index ?? assistantMsg.tool_calls.length;
                  if (!assistantMsg.tool_calls[i]) {
                    assistantMsg.tool_calls[i] = {
                      id: tc.id || `call_${i}`,
                      type: 'function',
                      function: { name: tc.function?.name || '', arguments: tc.function?.arguments || '' },
                    };
                  } else {
                    if (tc.function?.name) assistantMsg.tool_calls[i].function.name += tc.function.name;
                    if (tc.function?.arguments) assistantMsg.tool_calls[i].function.arguments += tc.function.arguments;
                  }
                }
              }
            }
          }
          const now = performance.now();
          if (now - lastRender > 45) {
            lastRender = now;
            if (tFirst) {
              const sec = Math.max(0.05, (now - tFirst) / 1000);
              $('live-tok-stat').textContent = `${(tokChunks / sec).toFixed(1)} chunks/s · ${((now - t0) / 1000).toFixed(1)}s`;
            } else {
              $('live-tok-stat').textContent = `Waiting for first token... ${((now - t0) / 1000).toFixed(1)}s`;
            }
            renderMessages();
          }
        }
      }
    } catch (e) {
      if (e.name === 'AbortError') {
        assistantMsg.content += (assistantMsg.content ? '\n\n' : '') + '*(Generation stopped)*';
      } else {
        assistantMsg.content = `⚠️ Error - ${e.message}`;
      }
    } finally {
      assistantMsg._streaming = false;
      assistantMsg._thinking = false;
      if (tFirst && (!assistantMsg.metrics || !assistantMsg.metrics.ttft_ms)) {
        assistantMsg.metrics = { ...(assistantMsg.metrics || {}), ttft_ms: tFirst - t0 };
      }
      state.abortCtrl = null;
      setGeneratingUI(false);
      renderMessages();
      await saveCurrentChat();
      pollHealth();
    }
  }

  async function sendUserMessage() {
    if (state.generating) return;
    const input = $('prompt-input');
    const text = input.value.trim();
    if (!text && !state.pendingImages.length && !state.pendingDocs.length) return;

    state.messages.push({
      role: 'user',
      content: text,
      images: state.pendingImages.slice(),
      docs: state.pendingDocs.slice(),
    });
    input.value = '';
    input.style.height = 'auto';
    state.pendingImages = [];
    state.pendingDocs = [];
    renderAttachments();
    await runAssistantTurn();
  }

  async function sendToolResult(callId, fnName, resultText) {
    if (state.generating) return;
    state.messages.push({
      role: 'tool',
      tool_call_id: callId,
      name: fnName,
      content: resultText,
    });
    renderMessages();
    await runAssistantTurn();
  }

  function editAndResend(idx) {
    if (state.generating) return;
    const m = state.messages[idx];
    if (!m || m.role !== 'user') return;
    $('prompt-input').value = m.content || '';
    state.pendingImages = (m.images || []).slice();
    state.pendingDocs = (m.docs || []).slice();
    state.messages = state.messages.slice(0, idx);
    renderAttachments();
    renderMessages();
    $('prompt-input').focus();
    autoGrow($('prompt-input'));
  }

  async function regenerateLast() {
    if (state.generating || !state.messages.length) return;
    if (state.messages[state.messages.length - 1].role === 'assistant') {
      state.messages.pop();
    }
    await runAssistantTurn();
  }

  // ---------- Raw Completions Mode ----------
  async function runRawCompletion() {
    const promptText = $('comp-prompt').value;
    if (!promptText) return;
    const payload = { ...buildCommonParams(), prompt: promptText };
    const out = $('comp-output');
    out.textContent = '';
    $('comp-metrics').textContent = 'Generating...';
    $('btn-comp-run').classList.add('hidden');
    $('btn-comp-stop').classList.remove('hidden');

    const ctrl = new AbortController();
    state.compAbortCtrl = ctrl;
    try {
      const resp = await fetch('/api/v1/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      if (!payload.stream) {
        const d = await resp.json();
        out.textContent = d.choices?.[0]?.text || '';
        const m = d.r04_metrics;
        $('comp-metrics').textContent = m ? `${m.decode_tok_s} tok/s · TTFT ${(m.ttft_ms / 1000).toFixed(2)}s` : 'Done';
      } else {
        const reader = resp.body.getReader();
        const dec = new TextDecoder('utf-8');
        let buf = '';
        let lastM = null;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const rl of lines) {
            const l = rl.trim();
            if (!l.startsWith('data: ')) continue;
            const body = l.slice(6);
            if (body === '[DONE]') continue;
            try {
              const ev = JSON.parse(body);
              if (ev.choices?.[0]?.text) out.textContent += ev.choices[0].text;
              if (ev.r04_metrics) lastM = ev.r04_metrics;
            } catch (_) {}
          }
        }
        $('comp-metrics').textContent = lastM ? `${lastM.decode_tok_s} tok/s` : 'Done';
      }
    } catch (e) {
      $('comp-metrics').textContent = e.name === 'AbortError' ? 'Stopped' : `Error: ${e.message}`;
    } finally {
      state.compAbortCtrl = null;
      $('btn-comp-run').classList.remove('hidden');
      $('btn-comp-stop').classList.add('hidden');
    }
  }

  // ---------- File & Image Handling ----------
  function addImageFiles(files) {
    for (const f of files) {
      if (!f.type.startsWith('image/')) continue;
      const reader = new FileReader();
      reader.onload = () => {
        state.pendingImages.push({ name: f.name || 'image.png', dataUrl: reader.result });
        renderAttachments();
      };
      reader.readAsDataURL(f);
    }
  }

  function addDocFiles(files) {
    for (const f of files) {
      const reader = new FileReader();
      reader.onload = () => {
        state.pendingDocs.push({ name: f.name, text: String(reader.result || '') });
        renderAttachments();
      };
      reader.readAsText(f);
    }
  }

  function showLightbox(src) {
    $('lightbox-img').src = src;
    $('lightbox').classList.remove('hidden');
  }

  // ---------- Settings Sync ----------
  function syncSettingsToUI() {
    const s = state.settings;
    $('param-system').value = s.system_prompt || '';
    $('param-effort').value = s.reasoning_effort || 'high';
    $('quick-effort').value = s.reasoning_effort || 'high';
    $('param-max-tokens').value = s.max_tokens;
    $('param-temp').value = s.temperature;
    $('val-temp').textContent = Number(s.temperature).toFixed(2);
    $('param-top-p').value = s.top_p;
    $('param-top-k').value = s.top_k;
    $('param-min-p').value = s.min_p;
    $('param-rep-pen').value = s.repetition_penalty;
    $('param-pres-pen').value = s.presence_penalty;
    $('param-freq-pen').value = s.frequency_penalty;
    $('param-seed').value = s.seed;
    $('param-stop').value = s.stop;
    $('param-stream').checked = Boolean(s.stream);
    $('param-rf-type').value = s.response_format_type;
    $('param-rf-name').value = s.response_format_name;
    $('param-rf-schema').value = s.response_format_schema;
    $('rf-schema-wrap').classList.toggle('hidden', s.response_format_type !== 'json_schema');
    $('param-tools-enable').checked = Boolean(s.tools_enabled);
    $('param-tool-choice').value = s.tool_choice;
    $('param-tools-json').value = s.tools_json;
    $('tools-config-wrap').classList.toggle('hidden', !s.tools_enabled);
    renderComposerBadges();
  }

  function bindSettings() {
    const bind = (id, key, transform = (v) => v, ev = 'input') => {
      $(id).addEventListener(ev, () => {
        state.settings[key] = transform($(id).value);
        renderComposerBadges();
      });
    };
    bind('param-system', 'system_prompt');
    bind('param-max-tokens', 'max_tokens', (v) => Number(v) || 4096);
    bind('param-top-p', 'top_p', (v) => Number(v));
    bind('param-top-k', 'top_k', (v) => Number(v));
    bind('param-min-p', 'min_p', (v) => Number(v));
    bind('param-rep-pen', 'repetition_penalty', (v) => Number(v));
    bind('param-pres-pen', 'presence_penalty', (v) => Number(v));
    bind('param-freq-pen', 'frequency_penalty', (v) => Number(v));
    bind('param-seed', 'seed');
    bind('param-stop', 'stop');
    bind('param-rf-name', 'response_format_name');
    bind('param-tool-choice', 'tool_choice', (v) => v, 'change');

    $('param-effort').addEventListener('change', () => {
      state.settings.reasoning_effort = $('param-effort').value;
      $('quick-effort').value = state.settings.reasoning_effort;
    });
    $('quick-effort').addEventListener('change', () => {
      state.settings.reasoning_effort = $('quick-effort').value;
      $('param-effort').value = state.settings.reasoning_effort;
    });

    $('param-temp').addEventListener('input', () => {
      state.settings.temperature = Number($('param-temp').value);
      $('val-temp').textContent = state.settings.temperature.toFixed(2);
      renderComposerBadges();
    });
    $('btn-greedy').onclick = () => {
      state.settings.temperature = 0.0;
      $('param-temp').value = 0;
      $('val-temp').textContent = '0.00';
      renderComposerBadges();
    };
    $('param-stream').addEventListener('change', () => {
      state.settings.stream = $('param-stream').checked;
      renderComposerBadges();
    });

    $('param-rf-type').addEventListener('change', () => {
      state.settings.response_format_type = $('param-rf-type').value;
      $('rf-schema-wrap').classList.toggle('hidden', state.settings.response_format_type !== 'json_schema');
      renderComposerBadges();
    });
    $('param-rf-schema').addEventListener('input', () => {
      const v = $('param-rf-schema').value;
      state.settings.response_format_schema = v;
      try {
        if (v.trim()) JSON.parse(v);
        $('rf-schema-err').textContent = '';
      } catch (e) {
        $('rf-schema-err').textContent = 'JSON format error: ' + e.message;
      }
    });

    $('param-tools-enable').addEventListener('change', () => {
      state.settings.tools_enabled = $('param-tools-enable').checked;
      $('tools-config-wrap').classList.toggle('hidden', !state.settings.tools_enabled);
      renderComposerBadges();
    });
    $('param-tools-json').addEventListener('input', () => {
      const v = $('param-tools-json').value;
      state.settings.tools_json = v;
      try {
        if (v.trim()) {
          const parsed = JSON.parse(v);
          if (!Array.isArray(parsed)) throw new Error('Expected a JSON array [...]');
        }
        $('tools-json-err').textContent = '';
      } catch (e) {
        $('tools-json-err').textContent = 'JSON format error: ' + e.message;
      }
    });
    $('btn-insert-tool-example').onclick = () => {
      const ex = JSON.stringify([{
        type: 'function',
        function: {
          name: 'get_weather',
          description: 'Query current weather by city name',
          parameters: {
            type: 'object',
            properties: { city: { type: 'string' } },
            required: ['city'],
          },
        },
      }], null, 2);
      $('param-tools-json').value = ex;
      state.settings.tools_json = ex;
      $('tools-json-err').textContent = '';
    };

    $('btn-reset-params').onclick = () => {
      state.settings = { ...DEFAULT_SETTINGS };
      syncSettingsToUI();
    };
  }

  // ---------- Telemetry ----------
  async function pollHealth() {
    try {
      const r = await fetch('/api/health');
      if (!r.ok) throw new Error('bad status');
      const h = await r.json();
      const dot = $('status-dot');
      dot.className = 'status-dot ' + (h.queue_depth > 0 ? 'busy' : 'online');
      $('tel-rdma').textContent = `${(h.rdma || 'rdma').toUpperCase()} · ${h.verified_keys || 0} keys`;
      $('tel-rdma').className = 'pill ok';
      $('tel-kv').textContent = `KV ${Math.round((h.kv_capacity_tokens || 0) / 1024)}K · Prefix ${h.prefix_cached_tokens || 0}`;
      const c1 = h.node1?.cache_slots ?? '—';
      const c2 = h.node2?.cache_slots ?? '—';
      $('tel-cache').textContent = `Cache ${c1}/${c2}`;
      const a1 = h.node1 ? (h.node1.avail_B / 1073741824).toFixed(2) : '—';
      const a2 = h.node2 ? (h.node2.avail_B / 1073741824).toFixed(2) : '—';
      $('tel-ram').textContent = `RAM ${a1}/${a2} GiB`;
      const sw = (h.node1?.swap_B || 0) + (h.node2?.swap_B || 0);
      $('tel-swap').textContent = `Swap ${sw}B`;
      $('tel-swap').className = 'pill ' + (sw === 0 ? 'ok' : 'warn');
    } catch (_) {
      $('status-dot').className = 'status-dot offline';
      $('tel-rdma').textContent = 'Offline';
      $('tel-rdma').className = 'pill warn';
    }
  }

  // ---------- Export / Import ----------
  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportJson() {
    const cur = state.chats.find((c) => c.id === state.currentChatId);
    const title = cur ? cur.title : 'chat';
    downloadFile(`${title}.json`, JSON.stringify({ title, messages: state.messages, settings: state.settings }, null, 2), 'application/json');
  }

  function exportMarkdown() {
    const cur = state.chats.find((c) => c.id === state.currentChatId);
    const title = cur ? cur.title : 'chat';
    const md = state.messages.map((m) => {
      const head = `### ${m.role.toUpperCase()}\n\n`;
      const think = m.reasoning_content ? `<details><summary>Reasoning</summary>\n\n${m.reasoning_content}\n\n</details>\n\n` : '';
      return head + think + (m.content || '');
    }).join('\n\n---\n\n');
    downloadFile(`${title}.md`, md, 'text/markdown');
  }

  function autoGrow(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(220, el.scrollHeight) + 'px';
  }

  // ---------- Init ----------
  function init() {
    // Theme
    const savedTheme = localStorage.getItem('nc422_theme') || 'dark';
    document.documentElement.dataset.theme = savedTheme;
    $('btn-theme').onclick = () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      localStorage.setItem('nc422_theme', next);
    };

    $('btn-toggle-sidebar').onclick = () => $('sidebar').classList.toggle('collapsed');
    $('btn-toggle-settings').onclick = () => $('settings-drawer').classList.toggle('collapsed');
    $('btn-close-settings').onclick = () => $('settings-drawer').classList.add('collapsed');
    $('btn-new-chat').onclick = startNewChat;
    $('chat-search').addEventListener('input', renderSidebar);

    // Mode switch
    const setMode = (m) => {
      state.mode = m;
      $('mode-chat').classList.toggle('active', m === 'chat');
      $('mode-raw').classList.toggle('active', m === 'completions');
      $('chat-viewport').classList.toggle('hidden', m !== 'chat');
      $('composer-wrap').classList.toggle('hidden', m !== 'chat');
      $('completions-viewport').classList.toggle('hidden', m !== 'completions');
    };
    $('mode-chat').onclick = () => setMode('chat');
    $('mode-raw').onclick = () => setMode('completions');

    // Composer events (IME-safe!)
    const inp = $('prompt-input');
    inp.addEventListener('input', () => autoGrow(inp));
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        sendUserMessage();
      }
    });
    inp.addEventListener('paste', (e) => {
      const items = e.clipboardData?.items || [];
      const imgs = [];
      for (const it of items) {
        if (it.type.startsWith('image/')) {
          const f = it.getAsFile();
          if (f) imgs.push(f);
        }
      }
      if (imgs.length) addImageFiles(imgs);
    });

    // Drag & drop
    const dz = $('drop-zone');
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      dz.classList.remove('dragover');
      const files = Array.from(e.dataTransfer?.files || []);
      addImageFiles(files.filter((f) => f.type.startsWith('image/')));
      addDocFiles(files.filter((f) => !f.type.startsWith('image/')));
    });

    $('btn-attach-img').onclick = () => $('file-img-input').click();
    $('file-img-input').onchange = (e) => { addImageFiles(e.target.files); e.target.value = ''; };
    $('btn-attach-doc').onclick = () => $('file-doc-input').click();
    $('file-doc-input').onchange = (e) => { addDocFiles(e.target.files); e.target.value = ''; };

    $('btn-send').onclick = sendUserMessage;
    $('btn-stop').onclick = stopGeneration;
    $('btn-comp-run').onclick = runRawCompletion;
    $('btn-comp-stop').onclick = () => state.compAbortCtrl?.abort();
    $('btn-comp-clear').onclick = () => { $('comp-prompt').value = ''; $('comp-output').textContent = ''; $('comp-metrics').textContent = ''; };

    $('btn-export-chat').onclick = exportJson;
    $('btn-export-md').onclick = exportMarkdown;
    $('btn-import-chat').onclick = () => $('file-import-json').click();
    $('file-import-json').onchange = async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      try {
        const text = await f.text();
        await fetch('/api/chats/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: text,
        });
        await loadChatList();
      } catch (err) {
        alert('Import failed - ' + err.message);
      }
      e.target.value = '';
    };

    $('lightbox').onclick = () => $('lightbox').classList.add('hidden');

    bindSettings();
    syncSettingsToUI();
    renderMessages();
    loadChatList();
    pollHealth();
    setInterval(pollHealth, 8000);
  }

  document.addEventListener('DOMContentLoaded', init);
})();

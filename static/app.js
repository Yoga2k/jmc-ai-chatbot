/* ==========================================================================
   Jamal Mohamed College (Autonomous) AI Assistant — v2 Frontend Controller
   SSE Streaming · Custom + Shortcuts · Private My Feedback · Optional History
   ========================================================================== */

(() => {
  'use strict';

  // LocalStorage keys (private to this browser/device)
  const LS_CLIENT_TOKEN = 'jmc_v2_client_token';
  const LS_SHORTCUTS = 'jmc_v2_custom_shortcuts';
  const LS_HISTORY_ON = 'jmc_v2_save_history';
  const LS_SESSIONS = 'jmc_v2_chat_sessions';

  const REASON_CHIPS = [
    { id: 'Wrong Fee / Fact', label: '💰 Wrong Fee / Fact' },
    { id: 'Missing Info', label: '📚 Missing Info' },
    { id: 'Wrong Day Order', label: '📅 Wrong Day Order' },
    { id: 'Tanglish / Tamil', label: '🗣️ Tanglish / Tamil' },
    { id: 'Too Long / Slow', label: '⏱️ Too Long / Slow' },
  ];

  const DEFAULT_SHORTCUTS = [
    { id: 'def-week', icon: '🗓️', label: 'Weekly Day Orders', query: 'This week day orders and working Saturdays enna?', custom: false },
    { id: 'def-fees', icon: '💰', label: 'Course Fees (All Depts)', query: '2026-27 UG and PG course fees structure sollunga', custom: false },
    { id: 'def-syl', icon: '📚', label: 'Dept Syllabus', query: 'What department syllabi are available for 2026-27?', custom: false },
    { id: 'def-sch', icon: '🎓', label: 'Scholarships', query: 'Scholarship details available at JMC', custom: false },
    { id: 'def-cnt', icon: '☎️', label: 'Staff & Office Intercom', query: 'Principal, COE and college office intercom numbers enna?', custom: false },
  ];

  // Safe localStorage helpers
  function lsGet(key, fallback) {
    try {
      const raw = window.localStorage.getItem(key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch {
      return fallback;
    }
  }

  function lsSet(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Ignore quota / private browsing errors
    }
  }

  function lsRemove(key) {
    try {
      window.localStorage.removeItem(key);
    } catch {
      // Ignore
    }
  }

  function getOrCreateClientToken() {
    let tok = lsGet(LS_CLIENT_TOKEN, '');
    if (!tok || typeof tok !== 'string' || tok.length < 8) {
      const rand = (window.crypto && crypto.randomUUID)
        ? crypto.randomUUID()
        : `jmc-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
      tok = rand;
      lsSet(LS_CLIENT_TOKEN, tok);
    }
    return tok;
  }

  // Application State
  const state = {
    clientToken: getOrCreateClientToken(),
    bootstrap: null,
    shortcuts: lsGet(LS_SHORTCUTS, null) || [...DEFAULT_SHORTCUTS],
    saveHistory: lsGet(LS_HISTORY_ON, true),
    sessions: [],
    activeSessionId: '',
    isStreaming: false,
    myFeedbackItems: [],
    adminPin: '',
    adminActiveTab: 'feedback',
    adminData: null,
  };

  function initSessions() {
    const saved = state.saveHistory ? lsGet(LS_SESSIONS, []) : [];
    if (Array.isArray(saved) && saved.length > 0) {
      state.sessions = saved.slice(0, 20);
      state.activeSessionId = state.sessions[0].id;
    } else {
      const fresh = createEmptySession();
      state.sessions = [fresh];
      state.activeSessionId = fresh.id;
    }
  }

  function createEmptySession() {
    return {
      id: `chat-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      title: 'New Chat',
      updatedAt: 'Now',
      messages: [],
    };
  }

  function persistSessions() {
    if (!state.saveHistory) {
      lsRemove(LS_SESSIONS);
      return;
    }
    // Keep last 15 chats cleanly
    const clean = state.sessions.slice(0, 15).map((s) => ({
      id: s.id,
      title: s.title,
      updatedAt: s.updatedAt,
      messages: s.messages.slice(-30).map((m) => ({
        ...m,
        streaming: false,
        feedback: {
          ...m.feedback,
          drawerOpen: false,
        },
      })),
    }));
    lsSet(LS_SESSIONS, clean);
  }

  function getActiveSession() {
    let sess = state.sessions.find((s) => s.id === state.activeSessionId);
    if (!sess) {
      sess = state.sessions[0] || createEmptySession();
      if (!state.sessions.length) state.sessions = [sess];
      state.activeSessionId = sess.id;
    }
    return sess;
  }

  // =========================================================================
  // SAFE HTML & MARKDOWN RENDERING (XSS-Safe)
  // =========================================================================
  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatInline(text) {
    let s = escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return s;
  }

  function renderMarkdown(raw) {
    const text = String(raw || '').replace(/\r\n/g, '\n');
    const lines = text.split('\n');
    const html = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i].trim();

      if (!line) {
        i += 1;
        continue;
      }

      // Markdown Table
      if (line.includes('|') && i + 1 < lines.length && /^\|?[\s:-]+\|[\s|:-]+$/.test(lines[i + 1].trim())) {
        const parseRow = (r) => r.replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes('|')) {
          rows.push(parseRow(lines[i].trim()));
          i += 1;
        }
        html.push(
          `<div class="md-table-wrap"><table class="md-table"><thead><tr>${
            headers.map((h) => `<th>${formatInline(h)}</th>`).join('')
          }</tr></thead><tbody>${
            rows.map((r) => `<tr>${r.map((c) => `<td>${formatInline(c)}</td>`).join('')}</tr>`).join('')
          }</tbody></table></div>`
        );
        continue;
      }

      // Headings
      const hMatch = line.match(/^#{1,4}\s+(.+)$/);
      if (hMatch) {
        html.push(`<h4>${formatInline(hMatch[1])}</h4>`);
        i += 1;
        continue;
      }

      // Unordered List
      if (/^[-•*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^[-•*]\s+/.test(lines[i].trim())) {
          items.push(`<li>${formatInline(lines[i].trim().replace(/^[-•*]\s+/, ''))}</li>`);
          i += 1;
        }
        html.push(`<ul>${items.join('')}</ul>`);
        continue;
      }

      // Ordered List
      if (/^\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+\.\s+/, ''))}</li>`);
          i += 1;
        }
        html.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      // Paragraph
      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^#{1,4}\s+/.test(lines[i].trim()) &&
        !/^[-•*]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim())
      ) {
        para.push(formatInline(lines[i].trim()));
        i += 1;
      }
      html.push(`<p>${para.join('<br>')}</p>`);
    }

    return html.join('');
  }

  function formatShortTime(isoStr) {
    if (!isoStr) return '';
    try {
      const dt = new Date(isoStr.endsWith('Z') ? isoStr : `${isoStr}Z`);
      if (Number.isNaN(dt.getTime())) return isoStr.slice(0, 16);
      return dt.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
    } catch {
      return isoStr.slice(0, 16);
    }
  }

  // Toast
  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById('toastEl');
    document.getElementById('toastText').textContent = msg;
    el.classList.add('is-visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('is-visible'), 2500);
  }

  // =========================================================================
  // UI RENDERERS
  // =========================================================================
  function renderBootstrap() {
    if (!state.bootstrap) return;
    const { today, stats } = state.bootstrap;
    const badgeTxt = today?.badge || 'Campus Live';
    const shortDate = today?.short_date || '';

    document.querySelectorAll('.js-today-badge').forEach((el) => {
      el.textContent = badgeTxt;
    });
    document.querySelectorAll('.js-today-pill').forEach((el) => {
      el.textContent = shortDate ? `${shortDate} · ${badgeTxt}` : badgeTxt;
    });
    document.querySelectorAll('.js-today-full').forEach((el) => {
      el.textContent = `${today?.display_date || 'JMC'} · ${badgeTxt}`;
    });

    const sub = document.getElementById('headerSubtitle');
    if (sub && stats) {
      sub.textContent = `Students & Staff · ${stats.programmes || 63} Courses · ${stats.syllabus_subjects || 473} Subjects · ${stats.calendar_days || 365}-Day Calendar`;
    }
  }

  function renderShortcuts() {
    const listHtml = state.shortcuts.length
      ? state.shortcuts.map((s) => `
          <div class="shortcut-row">
            <button type="button" class="shortcut-ask-btn" data-quick-ask="${escapeHtml(s.query)}">
              <span aria-hidden="true">${escapeHtml(s.icon || '⭐')}</span>
              <span class="shortcut-label-txt">${escapeHtml(s.label)}</span>
            </button>
            <button type="button" class="shortcut-del-btn" data-remove-shortcut="${escapeHtml(s.id)}"
                    aria-label="Remove ${escapeHtml(s.label)}">✕</button>
          </div>
        `).join('')
      : `<div class="privacy-box">
           No shortcuts yet. Click <strong>＋ Add</strong> or
           <button type="button" class="btn-inline-link" data-action="reset-shortcuts">Restore Defaults</button>.
         </div>`;

    document.getElementById('desktopShortcutsList').innerHTML = listHtml;
    document.getElementById('drawerShortcutsList').innerHTML = listHtml;

    const stripHtml = state.shortcuts.map((s) => `
      <button type="button"
              class="strip-chip ${s.custom ? 'strip-chip-custom' : ''}"
              data-quick-ask="${escapeHtml(s.query)}">
        ${escapeHtml(s.icon || '⭐')} ${escapeHtml(s.label)}
      </button>
    `).join('') + `
      <button type="button" class="strip-chip strip-chip-add" data-open-modal="shortcut">
        ＋ Add
      </button>
    `;
    document.getElementById('quickStrip').innerHTML = stripHtml;
  }

  function renderHistory() {
    document.querySelectorAll('.js-history-toggle').forEach((btn) => {
      btn.setAttribute('aria-checked', String(state.saveHistory));
    });

    let html = '';
    if (!state.saveHistory) {
      html = `
        <div class="privacy-box">
          🔒 <strong>Privacy Mode ON</strong> — Chats clear automatically when you close. Toggle ON anytime to save history on this device.
        </div>`;
    } else {
      html = state.sessions.map((sess) => {
        const active = sess.id === state.activeSessionId;
        return `
          <button type="button" class="history-btn ${active ? 'is-active' : ''}" data-open-session="${escapeHtml(sess.id)}">
            <span class="history-title">${escapeHtml(sess.title)}</span>
            <span class="history-time">${escapeHtml(sess.updatedAt)}</span>
          </button>`;
      }).join('') + `
        <div style="display:flex;justify-content:flex-end;padding-top:2px;">
          <button type="button" class="text-link-subtle" data-action="clear-history">Clear history</button>
        </div>`;
    }

    document.getElementById('desktopHistoryList').innerHTML = html;
    document.getElementById('drawerHistoryList').innerHTML = html;
  }

  function buildMessageHTML(msg) {
    const fb = msg.feedback;
    const displayBody = msg.isSimplified && msg.simplified ? msg.simplified : msg.answer;
    const latencyLabel = msg.streaming
      ? 'streaming…'
      : (msg.latencyMs ? `⚡ ${(msg.latencyMs / 1000).toFixed(1)}s` : '⚡ ready');

    const sourcesHtml = (msg.showSources && msg.sources && msg.sources.length)
      ? `<div class="sources-wrap">
           ${msg.sources.map((s) => {
             const label = s.page ? `${s.source} (p.${s.page})` : s.source;
             return `<span class="source-chip">📄 ${escapeHtml(label)}</span>`;
           }).join('')}
         </div>`
      : '';

    const reasonsHtml = REASON_CHIPS.map((c) => {
      const active = fb.reasons.includes(c.id);
      return `
        <button type="button" class="reason-chip"
                data-fb-action="toggle-reason"
                data-msg-id="${escapeHtml(msg.id)}"
                data-reason="${escapeHtml(c.id)}"
                aria-pressed="${active ? 'true' : 'false'}">
          ${c.label}
        </button>`;
    }).join('');

    const feedbackDrawerHtml = (!msg.streaming && fb.rating === 'down' && fb.drawerOpen && !fb.submitted)
      ? `<div class="feedback-drawer">
           <div class="fb-drawer-head">
             <span class="fb-drawer-title">What should we improve? (1-tap select)</span>
             <button type="button" class="text-link-subtle" data-fb-action="close-drawer" data-msg-id="${escapeHtml(msg.id)}">✕</button>
           </div>
           <div class="reason-chips">${reasonsHtml}</div>
           <div class="fb-note-row">
             <input type="text" class="fb-note-input" data-fb-note="${escapeHtml(msg.id)}"
                    value="${escapeHtml(fb.note || '')}" maxlength="500"
                    placeholder="Optional: correct info or short note…" />
             <button type="button" class="btn-gold" data-fb-action="submit-feedback" data-msg-id="${escapeHtml(msg.id)}">
               Send Feedback →
             </button>
           </div>
         </div>`
      : '';

    const submittedBannerHtml = fb.submitted
      ? `<div class="fb-submitted-banner">
           <span>✓ Saved privately to your feedback log — Thank you!</span>
           <button type="button" class="btn-inline-link" data-open-modal="myfeedback">My Feedback</button>
         </div>`
      : '';

    const actionBarHtml = msg.streaming
      ? ''
      : `<div class="feedback-bar">
           <div class="feedback-actions">
             <button type="button"
                     class="fb-btn ${fb.rating === 'up' ? 'fb-btn-up-active' : ''}"
                     data-fb-action="thumb-up" data-msg-id="${escapeHtml(msg.id)}"
                     aria-pressed="${fb.rating === 'up' ? 'true' : 'false'}">
               <span>👍</span><span>${fb.rating === 'up' ? 'Helpful ✓' : 'Helpful'}</span>
             </button>

             <button type="button"
                     class="fb-btn ${fb.rating === 'down' ? 'fb-btn-down-active' : ''}"
                     data-fb-action="thumb-down" data-msg-id="${escapeHtml(msg.id)}"
                     aria-pressed="${fb.rating === 'down' ? 'true' : 'false'}">
               <span>👎</span><span>${fb.submitted ? 'Sent' : 'Fix'}</span>
             </button>

             <button type="button" class="fb-btn" data-fb-action="copy" data-msg-id="${escapeHtml(msg.id)}">
               📋 Copy
             </button>

             <button type="button" class="fb-btn fb-btn-gold"
                     data-fb-action="simplify" data-msg-id="${escapeHtml(msg.id)}"
                     ${msg.simplifying ? 'disabled' : ''}>
               ${msg.simplifying ? '⏳ Tanglish…' : (msg.isSimplified ? '↩ Full' : '✨ Tanglish')}
             </button>
           </div>

           ${(msg.sources && msg.sources.length) ? `
             <button type="button" class="fb-btn fb-btn-sources"
                     data-fb-action="toggle-sources" data-msg-id="${escapeHtml(msg.id)}">
               📄 ${msg.showSources ? 'Hide' : 'Sources'} (${msg.sources.length})
             </button>
           ` : ''}
         </div>`;

    return `
      <article class="msg-turn" data-turn-id="${escapeHtml(msg.id)}">
        <div class="user-row">
          <div class="user-bubble">${escapeHtml(msg.question)}</div>
        </div>
        <div class="bot-row">
          <div class="bot-avatar" aria-hidden="true">🎓</div>
          <div class="bot-bubble jmc-glass-card">
            <div class="bot-meta">
              <span class="bot-name">
                JMC AI Assistant
                ${msg.autoLearned ? '<span class="learned-badge">🌐 Auto-Learned</span>' : ''}
              </span>
              <span class="bot-latency">${escapeHtml(latencyLabel)}</span>
            </div>
            <div class="bot-content" data-content-id="${escapeHtml(msg.id)}">
              ${displayBody
                ? renderMarkdown(displayBody) + (msg.streaming ? '<span class="typing-cursor" aria-hidden="true"></span>' : '')
                : '<span style="color:#a7f3d0">Searching JMC verified records…</span><span class="typing-cursor" aria-hidden="true"></span>'}
            </div>
            ${sourcesHtml}
            ${actionBarHtml}
            ${feedbackDrawerHtml}
            ${submittedBannerHtml}
          </div>
        </div>
      </article>`;
  }

  function renderMessages() {
    const container = document.getElementById('chatMessages');
    const session = getActiveSession();

    if (!session.messages.length) {
      const stats = state.bootstrap?.stats;
      container.innerHTML = `
        <div class="welcome-hero jmc-glass-card">
          <img src="/assets/jmc_ai_bot.webp" alt="JMC AI Assistant Bot"
               class="welcome-bot-avatar" width="112" height="112" onerror="this.style.display='none'" />
          <h2 class="welcome-title">Vanakkam! Jamal Mohamed College AI Assistant</h2>
          <p class="welcome-sub">
            Built for <strong>all UG/PG Students &amp; Staff</strong> — ask about weekly day orders, any department fees,
            2026–27 syllabi, scholarships, exams, or staff intercoms in <strong>English, தமிழ், or Tanglish</strong>.
          </p>
          <div class="welcome-pills">
            <span class="welcome-stat">🎓 ${stats?.programmes || 63} UG &amp; PG Courses</span>
            <span class="welcome-stat">📚 ${stats?.syllabus_subjects || 473} Syllabus Papers</span>
            <span class="welcome-stat">📅 ${stats?.calendar_days || 365}-Day Official Calendar</span>
          </div>
          <button type="button" class="btn-add-pill" style="margin-top:6px;padding:7px 14px;" data-open-modal="shortcut">
            ＋ Customize Your Quick Menu
          </button>
        </div>`;
      return;
    }

    container.innerHTML = `<div class="chat-column">${session.messages.map(buildMessageHTML).join('')}</div>`;
  }

  function scrollChatBottom() {
    const container = document.getElementById('chatMessages');
    container.scrollTop = container.scrollHeight;
  }

  function renderMyFeedbackModal() {
    document.querySelectorAll('.js-my-fb-count').forEach((el) => {
      el.textContent = String(state.myFeedbackItems.length);
    });
    const list = document.getElementById('myFeedbackList');
    if (!state.myFeedbackItems.length) {
      list.innerHTML = `
        <div class="empty-state-box">
          <div style="font-size:1.3rem">🔒</div>
          <div style="font-size:0.84rem;font-weight:700;color:#fff">No feedback submitted from this device yet</div>
          <div style="font-size:0.78rem;color:#cbd5e1">Tap <strong>👍 Helpful</strong> or <strong>👎 Fix</strong> under any reply — only YOUR submissions appear here.</div>
        </div>`;
      return;
    }

    list.innerHTML = state.myFeedbackItems.map((item) => {
      const isUp = item.rating === 'up';
      const statusTxt = item.status === 'resolved'
        ? (isUp ? '✅ Logged as Helpful' : '✅ Reviewed & Fixed by Admin')
        : '⏳ Sent privately to JMC Admin';
      return `
        <div class="fb-card ${isUp ? '' : 'is-down'}">
          <div class="fb-card-head">
            <p class="fb-card-q">“${escapeHtml(item.user_query)}”</p>
            <span class="fb-card-time">${escapeHtml(formatShortTime(item.created_at))}</span>
          </div>
          <div class="fb-tag-row">
            <span class="fb-tag ${isUp ? 'fb-tag-up' : ''}">
              ${isUp ? '👍 Helpful' : '👎 Improvement Sent'}
            </span>
            ${(item.reasons || []).map((r) => `<span class="fb-tag">${escapeHtml(r)}</span>`).join('')}
          </div>
          ${item.comment ? `<p class="fb-note-box">Your note: ${escapeHtml(item.comment)}</p>` : ''}
          <div class="fb-status-row">
            <span style="color:${item.status === 'resolved' ? '#6ee7b7' : '#fde68a'};font-weight:600">${statusTxt}</span>
          </div>
        </div>`;
    }).join('');
  }

  // =========================================================================
  // SERVER API CALLS (Bootstrap, SSE Stream, Simplify, Private Feedback, Admin)
  // =========================================================================
  async function loadBootstrap() {
    try {
      const res = await fetch('/api/bootstrap');
      if (res.ok) {
        state.bootstrap = await res.json();
        renderBootstrap();
        if (!getActiveSession().messages.length) renderMessages();
      }
    } catch {
      // Offline / transient ignore
    }
  }

  async function refreshMyFeedback() {
    try {
      const url = `/api/feedback/mine?client_token=${encodeURIComponent(state.clientToken)}`;
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        state.myFeedbackItems = data.items || [];
        renderMyFeedbackModal();
      }
    } catch {
      // Ignore transient network errors
    }
  }

  async function sendQuestion(rawText) {
    const query = (rawText || '').trim();
    if (!query || state.isStreaming) return;

    const session = getActiveSession();
    if (!session.messages.length) {
      session.title = query.slice(0, 38);
      session.updatedAt = 'Just now';
    }

    // Build compact history for multi-turn follow-ups
    const historyPayload = [];
    for (const prev of session.messages.slice(-4)) {
      historyPayload.push({ role: 'user', content: prev.question });
      if (prev.answer) historyPayload.push({ role: 'assistant', content: prev.answer.slice(0, 400) });
    }

    const msg = {
      id: `m-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      question: query,
      answer: '',
      simplified: '',
      isSimplified: false,
      simplifying: false,
      sources: [],
      showSources: false,
      autoLearned: false,
      latencyMs: 0,
      queryLogId: null,
      streaming: true,
      feedback: {
        rating: null,
        drawerOpen: false,
        reasons: [],
        note: '',
        submitted: false,
      },
    };

    session.messages.push(msg);
    state.isStreaming = true;
    document.getElementById('sendBtn').disabled = true;
    renderHistory();
    renderMessages();
    scrollChatBottom();

    try {
      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          history: historyPayload,
          enable_auto_learn: true,
          enable_rerank: false,
        }),
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let splitIdx;
        while ((splitIdx = buffer.indexOf('\n\n')) !== -1) {
          const rawEvent = buffer.slice(0, splitIdx);
          buffer = buffer.slice(splitIdx + 2);

          let eventName = 'message';
          let dataStr = '';
          for (const line of rawEvent.split('\n')) {
            if (line.startsWith('event:')) eventName = line.slice(6).trim();
            else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;

          let payload;
          try {
            payload = JSON.parse(dataStr);
          } catch {
            continue;
          }

          if (eventName === 'token') {
            msg.answer += payload.delta || '';
            const contentEl = document.querySelector(`[data-content-id="${msg.id}"]`);
            if (contentEl) {
              contentEl.innerHTML = `${renderMarkdown(msg.answer)}<span class="typing-cursor" aria-hidden="true"></span>`;
              scrollChatBottom();
            }
          } else if (eventName === 'done') {
            msg.answer = payload.answer || msg.answer;
            msg.sources = payload.sources || [];
            msg.latencyMs = payload.latency_ms || 0;
            msg.queryLogId = payload.query_log_id || null;
            msg.autoLearned = Boolean(payload.auto_learned);
            msg.streaming = false;
          } else if (eventName === 'error') {
            msg.answer = payload.message || 'Unable to reach AI right now. Please try again.';
            msg.streaming = false;
          }
        }
      }
    } catch (err) {
      msg.answer = `Connection error while answering your question (${err.message}). Please try again.`;
      msg.streaming = false;
    } finally {
      msg.streaming = false;
      state.isStreaming = false;
      document.getElementById('sendBtn').disabled = false;
      persistSessions();
      renderMessages();
      scrollChatBottom();
    }
  }

  async function postFeedbackToServer(msg, rating, reasons, comment) {
    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          client_token: state.clientToken,
          query_log_id: msg.queryLogId,
          user_query: msg.question,
          answer_preview: (msg.answer || '').slice(0, 350),
          rating,
          reasons,
          comment,
        }),
      });
      if (!res.ok) throw new Error('Failed to save feedback');
      await refreshMyFeedback();
      return true;
    } catch {
      showToast('Could not save feedback — check connection');
      return false;
    }
  }

  async function handleSimplify(msg) {
    if (msg.isSimplified) {
      msg.isSimplified = false;
      renderMessages();
      return;
    }
    if (msg.simplified) {
      msg.isSimplified = true;
      renderMessages();
      return;
    }
    msg.simplifying = true;
    renderMessages();
    try {
      const res = await fetch('/api/simplify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: msg.question, answer: msg.answer }),
      });
      if (!res.ok) throw new Error('Simplify failed');
      const data = await res.json();
      msg.simplified = data.simplified || msg.answer;
      msg.isSimplified = true;
      persistSessions();
      showToast('✨ Switched to quick Tanglish summary');
    } catch {
      showToast('Could not simplify right now — try again');
    } finally {
      msg.simplifying = false;
      renderMessages();
    }
  }

  // =========================================================================
  // ADMIN CONSOLE LOGIC (PIN-Protected)
  // =========================================================================
  async function loadAdminDashboard() {
    const res = await fetch('/api/admin/dashboard', {
      headers: { 'X-Admin-Pin': state.adminPin },
    });
    if (!res.ok) throw new Error('Unauthorized');
    state.adminData = await res.json();
    renderAdminDashboard();
  }

  function renderAdminDashboard() {
    if (!state.adminData) return;
    const { summary, feedback, auto_learned, uploaded_documents, chunks_count } = state.adminData;
    const totalVotes = (summary.thumbs_up || 0) + (summary.thumbs_down || 0);
    const satPct = totalVotes > 0 ? Math.round((summary.thumbs_up / totalVotes) * 100) : 100;
    const openFixes = (feedback || []).filter((f) => f.rating === 'down' && f.status !== 'resolved').length;

    document.getElementById('adminKpiRow').innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Total Queries</div><div class="kpi-val">${summary.total_queries}</div></div>
      <div class="kpi-card"><div class="kpi-label">Helpful Rate</div><div class="kpi-val">${satPct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Open Fixes</div><div class="kpi-val" style="color:#fde68a">${openFixes}</div></div>
      <div class="kpi-card"><div class="kpi-label">FAISS Chunks</div><div class="kpi-val">${chunks_count}</div></div>
    `;

    // Smart Uploaded Documents History
    const upList = document.getElementById('adminUploadedList');
    if (upList) {
      const docs = uploaded_documents || [];
      if (!docs.length) {
        upList.innerHTML = `<div class="empty-state-box" style="padding:14px;">No smart-uploaded files logged yet. Upload any PDF, TXT, DOCX, CSV, or image above!</div>`;
      } else {
        upList.innerHTML = docs.map((d) => `
          <div class="fb-card">
            <div class="fb-card-head">
              <p class="fb-card-q">${escapeHtml(d.title || d.filename)}</p>
              <span class="fb-card-time">${escapeHtml(formatShortTime(d.created_at))}</span>
            </div>
            <div class="fb-tag-row">
              <span class="fb-tag fb-tag-up">${d.doc_type === 'custom' ? '🆕 ' : '📂 '}${escapeHtml(d.type_label || d.doc_type)}</span>
              <span class="fb-tag">+${d.chunks_added} FAISS</span>
              ${d.sqlite_rows_added > 0 ? `<span class="fb-tag">+${d.sqlite_rows_added} SQLite (${escapeHtml(d.sqlite_table)})</span>` : ''}
            </div>
            ${d.summary ? `<p class="fb-note-box">${escapeHtml(d.summary)}</p>` : ''}
            <div class="fb-status-row"><span style="color:#94a3b8">${escapeHtml(d.saved_path)}</span></div>
          </div>
        `).join('');
      }
    }

    // Feedback Queue Tab
    const fbContainer = document.getElementById('adminTabFeedback');
    if (!feedback.length) {
      fbContainer.innerHTML = `<div class="empty-state-box">No user feedback entries yet.</div>`;
    } else {
      fbContainer.innerHTML = feedback.map((f) => {
        const isUp = f.rating === 'up';
        const isResolved = f.status === 'resolved';
        return `
          <div class="fb-card ${isUp ? '' : 'is-down'}">
            <div class="fb-card-head">
              <p class="fb-card-q">“${escapeHtml(f.user_query)}”</p>
              <span class="fb-card-time">${escapeHtml(formatShortTime(f.created_at))}</span>
            </div>
            <div class="fb-tag-row">
              <span class="fb-tag ${isUp ? 'fb-tag-up' : ''}">${isUp ? '👍 Helpful' : '👎 Needs Fix'}</span>
              ${(f.reasons || []).map((r) => `<span class="fb-tag">${escapeHtml(r)}</span>`).join('')}
            </div>
            ${f.comment ? `<p class="fb-note-box">Note: ${escapeHtml(f.comment)}</p>` : ''}
            <div class="fb-status-row">
              <span style="color:${isResolved ? '#6ee7b7' : '#fde68a'}">${isResolved ? '✅ Resolved' : '⏳ Open'}</span>
              ${!isUp ? `
                <button type="button" class="fb-btn" data-admin-toggle-fb="${f.id}" data-next-status="${isResolved ? 'open' : 'resolved'}">
                  ${isResolved ? '↩ Reopen' : '✓ Mark Fixed'}
                </button>` : ''}
            </div>
          </div>`;
      }).join('');
    }

    // Auto-Learned Tab
    const learnedContainer = document.getElementById('adminTabLearned');
    if (!auto_learned.length) {
      learnedContainer.innerHTML = `<div class="empty-state-box">No web auto-learned notes yet.</div>`;
    } else {
      learnedContainer.innerHTML = auto_learned.map((entry) => `
        <div class="fb-card">
          <div class="fb-card-head">
            <p class="fb-card-q">${escapeHtml(entry.user_query)}</p>
            <span class="fb-card-time">${escapeHtml(formatShortTime(entry.created_at))}</span>
          </div>
          <p class="fb-note-box">${escapeHtml(entry.summary_preview || entry.saved_file)}</p>
          <div class="fb-status-row">
            <span style="color:#94a3b8">${escapeHtml(entry.saved_file)}</span>
            <button type="button" class="fb-btn" data-admin-del-learned="${entry.id}">🗑️ Delete</button>
          </div>
        </div>
      `).join('');
    }

    // Active tab visibility
    document.querySelectorAll('.admin-tab').forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.adminTab === state.adminActiveTab);
    });
    document.getElementById('adminTabFeedback').classList.toggle('hidden', state.adminActiveTab !== 'feedback');
    document.getElementById('adminTabUpload').classList.toggle('hidden', state.adminActiveTab !== 'upload');
    document.getElementById('adminTabLearned').classList.toggle('hidden', state.adminActiveTab !== 'learned');
  }

  // =========================================================================
  // NATIVE <dialog> MOBILE DRAWER + IntersectionObserver
  // =========================================================================
  const drawerDialog = document.getElementById('mobileDrawerDialog');
  const drawerTrack = document.getElementById('drawerScrollTrack');
  const drawerSheet = document.getElementById('drawerSheet');

  function openMobileDrawer() {
    if (!drawerDialog.open) {
      drawerDialog.showModal();
      drawerTrack.scrollLeft = 0;
    }
  }

  function closeMobileDrawer() {
    if (drawerDialog.open) drawerDialog.close();
  }

  const drawerObserver = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (drawerDialog.open && !entry.isIntersecting) {
        drawerDialog.close();
      }
    }
  }, { root: drawerTrack, threshold: 0.05 });
  drawerObserver.observe(drawerSheet);

  // =========================================================================
  // EVENT DELEGATION & HANDLERS
  // =========================================================================
  document.getElementById('menuToggleBtn').addEventListener('click', () => {
    if (window.innerWidth < 960) {
      openMobileDrawer();
    } else {
      document.getElementById('desktopRail').classList.toggle('is-collapsed');
    }
  });

  document.getElementById('closeMobileDrawerBtn').addEventListener('click', closeMobileDrawer);
  document.getElementById('drawerDismissZone').addEventListener('click', closeMobileDrawer);

  document.getElementById('chatForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const inp = document.getElementById('chatInput');
    const q = inp.value;
    inp.value = '';
    sendQuestion(q);
  });

  // Add Custom Shortcut
  document.getElementById('addShortcutForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const raw = document.getElementById('shortcutPromptInput').value.trim();
    if (!raw) return;
    state.shortcuts.unshift({
      id: `custom-${Date.now()}`,
      icon: '⭐',
      label: raw.length > 26 ? `${raw.slice(0, 26)}…` : raw,
      query: raw,
      custom: true,
    });
    lsSet(LS_SHORTCUTS, state.shortcuts);
    document.getElementById('shortcutModal').close();
    renderShortcuts();
    showToast(`⭐ Added "${raw.slice(0, 24)}" to your menu`);
  });

  // Admin PIN Form
  document.getElementById('adminPinForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const pin = document.getElementById('adminPinInput').value.trim();
    const errEl = document.getElementById('adminPinError');
    errEl.classList.add('hidden');
    try {
      const res = await fetch('/api/admin/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pin }),
      });
      if (!res.ok) {
        errEl.textContent = 'Invalid Admin PIN. Access denied.';
        errEl.classList.remove('hidden');
        return;
      }
      state.adminPin = pin;
      document.getElementById('adminPinForm').classList.add('hidden');
      document.getElementById('adminDashboardBody').classList.remove('hidden');
      await loadAdminDashboard();
    } catch {
      errEl.textContent = 'Server unreachable. Please try again.';
      errEl.classList.remove('hidden');
    }
  });

  // Admin Smart AI Upload Document
  document.getElementById('adminUploadForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById('adminFileInput');
    const hintInput = document.getElementById('adminHintInput');
    const statusEl = document.getElementById('adminUploadStatus');
    const btn = document.getElementById('adminUploadBtn');
    if (!fileInput.files || !fileInput.files[0]) return;

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    const hintText = hintInput ? hintInput.value.trim() : '';
    if (hintText) formData.append('hint', hintText);
    btn.disabled = true;
    statusEl.textContent = '🧠 Reading content, classifying document type & auto-indexing…';
    statusEl.classList.remove('hidden');

    try {
      const res = await fetch('/api/admin/upload', {
        method: 'POST',
        headers: { 'X-Admin-Pin': state.adminPin },
        body: formData,
      });
      const rawText = await res.text();
      let data = {};
      try {
        data = JSON.parse(rawText);
      } catch {
        throw new Error(rawText.slice(0, 140) || `Server error (HTTP ${res.status})`);
      }
      if (!res.ok) throw new Error(data.detail || `Upload failed (HTTP ${res.status})`);

      const badge = data.is_new_type ? `🆕 New Type: ${data.type_label}` : `📂 Detected: ${data.type_label}`;
      const sqlLine = data.sqlite_rows_added > 0
        ? `<div><strong>SQLite Auto-Updated:</strong> +${data.sqlite_rows_added} rows into <code>${escapeHtml(data.sqlite_table)}</code></div>`
        : '';
      const hintLine = data.hint
        ? `<div><strong>Admin Hint Used:</strong> ${escapeHtml(data.hint)}</div>`
        : '';
      const kws = (data.keywords || []).slice(0, 8).map((k) => `<span class="fb-tag">${escapeHtml(k)}</span>`).join('');
      statusEl.innerHTML = `
        <div style="display:flex;flex-direction:column;gap:5px;">
          <div style="font-weight:800;color:#6ee7b7;">✅ Smart Analysis &amp; Auto-Add Complete!</div>
          <div class="fb-tag-row">
            <span class="fb-tag fb-tag-up">${escapeHtml(badge)}</span>
            <span class="fb-tag">+${data.chunks_added} FAISS chunks (Total ${data.total_chunks})</span>
          </div>
          <div><strong>Title:</strong> ${escapeHtml(data.title || data.filename)} · <strong>Scope:</strong> ${escapeHtml(data.department || 'All')}</div>
          ${hintLine}
          ${data.summary ? `<div><strong>Summary:</strong> ${escapeHtml(data.summary)}</div>` : ''}
          ${sqlLine}
          <div><strong>Routed To:</strong> <code>${escapeHtml(data.saved_path)}</code></div>
          ${kws ? `<div class="fb-tag-row">${kws}</div>` : ''}
        </div>
      `;
      fileInput.value = '';
      if (hintInput) hintInput.value = '';
      await loadAdminDashboard();
    } catch (err) {
      statusEl.textContent = `❌ ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  // Admin Full Rebuild Sync
  document.getElementById('adminSyncBtn').addEventListener('click', async () => {
    const btn = document.getElementById('adminSyncBtn');
    const statusEl = document.getElementById('adminUploadStatus');
    btn.disabled = true;
    statusEl.textContent = '⏳ Syncing SQLite & FAISS index…';
    statusEl.classList.remove('hidden');
    try {
      const res = await fetch('/api/admin/sync', {
        method: 'POST',
        headers: { 'X-Admin-Pin': state.adminPin },
      });
      const rawText = await res.text();
      let data = {};
      try {
        data = JSON.parse(rawText);
      } catch {
        throw new Error(rawText.slice(0, 140) || `Server error (HTTP ${res.status})`);
      }
      if (!res.ok) throw new Error(data.detail || `Sync failed (HTTP ${res.status})`);
      const modeLabel = data.stats?.mode === 'cloud_incremental_safe_sync'
        ? 'Safe Cloud Sync'
        : 'Full Index Rebuild';
      statusEl.textContent = `✅ ${modeLabel} complete! Total indexed chunks: ${data.total_chunks}`;
      await loadAdminDashboard();
    } catch (err) {
      statusEl.textContent = `❌ ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  // Keep feedback note edits synced without losing focus
  document.addEventListener('input', (e) => {
    if (e.target.matches('[data-fb-note]')) {
      const msgId = e.target.dataset.fbNote;
      const msg = getActiveSession().messages.find((m) => m.id === msgId);
      if (msg) msg.feedback.note = e.target.value;
    }
  });

  // Global click delegation
  document.addEventListener('click', async (e) => {
    // Open Modals
    const openModalBtn = e.target.closest('[data-open-modal]');
    if (openModalBtn) {
      closeMobileDrawer();
      const key = openModalBtn.dataset.openModal;
      if (key === 'shortcut') {
        document.getElementById('shortcutPromptInput').value = '';
        document.getElementById('shortcutModal').showModal();
        document.getElementById('shortcutPromptInput').focus();
      } else if (key === 'myfeedback') {
        renderMyFeedbackModal();
        document.getElementById('myFeedbackModal').showModal();
        refreshMyFeedback();
      } else if (key === 'admin') {
        if (state.adminPin) {
          document.getElementById('adminPinForm').classList.add('hidden');
          document.getElementById('adminDashboardBody').classList.remove('hidden');
          document.getElementById('adminModal').showModal();
          loadAdminDashboard().catch(() => {});
        } else {
          document.getElementById('adminPinInput').value = '';
          document.getElementById('adminPinError').classList.add('hidden');
          document.getElementById('adminPinForm').classList.remove('hidden');
          document.getElementById('adminDashboardBody').classList.add('hidden');
          document.getElementById('adminModal').showModal();
          document.getElementById('adminPinInput').focus();
        }
      }
      return;
    }

    // Close Modals
    const closeBtn = e.target.closest('[data-close-modal]');
    if (closeBtn) {
      document.getElementById(closeBtn.dataset.closeModal).close();
      return;
    }

    // Fill Shortcut Idea
    const fillBtn = e.target.closest('[data-fill-shortcut]');
    if (fillBtn) {
      const inp = document.getElementById('shortcutPromptInput');
      inp.value = fillBtn.dataset.fillShortcut;
      inp.focus();
      return;
    }

    // Remove Shortcut
    const delSc = e.target.closest('[data-remove-shortcut]');
    if (delSc) {
      state.shortcuts = state.shortcuts.filter((s) => s.id !== delSc.dataset.removeShortcut);
      lsSet(LS_SHORTCUTS, state.shortcuts);
      renderShortcuts();
      showToast('Removed shortcut from your menu');
      return;
    }

    // Quick Ask Shortcut
    const quickBtn = e.target.closest('[data-quick-ask]');
    if (quickBtn) {
      closeMobileDrawer();
      sendQuestion(quickBtn.dataset.quickAsk);
      return;
    }

    // Open Saved Session
    const sessBtn = e.target.closest('[data-open-session]');
    if (sessBtn) {
      state.activeSessionId = sessBtn.dataset.openSession;
      closeMobileDrawer();
      renderHistory();
      renderMessages();
      scrollChatBottom();
      return;
    }

    // General Actions
    const actBtn = e.target.closest('[data-action]');
    if (actBtn) {
      const act = actBtn.dataset.action;
      if (act === 'new-chat') {
        const fresh = createEmptySession();
        if (state.saveHistory) {
          // Drop any existing empty "New Chat" session before pushing
          state.sessions = state.sessions.filter((s) => s.messages.length > 0);
          state.sessions.unshift(fresh);
        } else {
          state.sessions = [fresh];
        }
        state.activeSessionId = fresh.id;
        persistSessions();
        closeMobileDrawer();
        renderHistory();
        renderMessages();
        showToast('Started a fresh chat');
      } else if (act === 'toggle-history') {
        state.saveHistory = !state.saveHistory;
        lsSet(LS_HISTORY_ON, state.saveHistory);
        if (!state.saveHistory) {
          lsRemove(LS_SESSIONS);
          state.sessions = [getActiveSession()];
        } else {
          persistSessions();
        }
        renderHistory();
        showToast(state.saveHistory ? '🕒 Chat History turned ON' : '🔒 Privacy Mode ON (History off)');
      } else if (act === 'clear-history') {
        const fresh = createEmptySession();
        state.sessions = [fresh];
        state.activeSessionId = fresh.id;
        persistSessions();
        renderHistory();
        renderMessages();
        showToast('Cleared saved chat history');
      } else if (act === 'reset-shortcuts') {
        state.shortcuts = [...DEFAULT_SHORTCUTS];
        lsSet(LS_SHORTCUTS, state.shortcuts);
        renderShortcuts();
        showToast('Restored default JMC shortcuts');
      }
      return;
    }

    // Smart Feedback Bar Actions
    const fbBtn = e.target.closest('[data-fb-action]');
    if (fbBtn) {
      const msgId = fbBtn.dataset.msgId;
      const action = fbBtn.dataset.fbAction;
      const msg = getActiveSession().messages.find((m) => m.id === msgId);
      if (!msg) return;

      if (action === 'thumb-up') {
        if (msg.feedback.rating !== 'up') {
          msg.feedback.rating = 'up';
          msg.feedback.drawerOpen = false;
          renderMessages();
          persistSessions();
          const ok = await postFeedbackToServer(msg, 'up', [], '');
          if (ok) showToast('👍 Marked Helpful — saved privately in My Feedback');
        }
      } else if (action === 'thumb-down') {
        msg.feedback.rating = 'down';
        msg.feedback.drawerOpen = !msg.feedback.submitted;
        renderMessages();
        scrollChatBottom();
      } else if (action === 'close-drawer') {
        msg.feedback.drawerOpen = false;
        renderMessages();
      } else if (action === 'toggle-reason') {
        const r = fbBtn.dataset.reason;
        const idx = msg.feedback.reasons.indexOf(r);
        if (idx >= 0) msg.feedback.reasons.splice(idx, 1);
        else msg.feedback.reasons.push(r);
        renderMessages();
      } else if (action === 'submit-feedback') {
        const reasons = msg.feedback.reasons.length ? [...msg.feedback.reasons] : ['Needs Improvement'];
        const ok = await postFeedbackToServer(msg, 'down', reasons, msg.feedback.note || '');
        if (ok) {
          msg.feedback.submitted = true;
          msg.feedback.drawerOpen = false;
          persistSessions();
          renderMessages();
          showToast('✓ Feedback saved privately to My Feedback!');
        }
      } else if (action === 'copy') {
        const plain = (msg.isSimplified && msg.simplified ? msg.simplified : msg.answer);
        if (navigator.clipboard?.writeText) {
          navigator.clipboard.writeText(plain).catch(() => {});
        }
        showToast('📋 Answer copied to clipboard');
      } else if (action === 'simplify') {
        await handleSimplify(msg);
      } else if (action === 'toggle-sources') {
        msg.showSources = !msg.showSources;
        renderMessages();
      }
      return;
    }

    // Admin Tabs
    const adminTabBtn = e.target.closest('[data-admin-tab]');
    if (adminTabBtn) {
      state.adminActiveTab = adminTabBtn.dataset.adminTab;
      renderAdminDashboard();
      return;
    }

    // Admin Mark Feedback Fixed / Reopen
    const toggleFbBtn = e.target.closest('[data-admin-toggle-fb]');
    if (toggleFbBtn) {
      const fbId = toggleFbBtn.dataset.adminToggleFb;
      const nextStatus = toggleFbBtn.dataset.nextStatus;
      try {
        const res = await fetch(`/api/admin/feedback/${fbId}`, {
          method: 'PATCH',
          headers: {
            'Content-Type': 'application/json',
            'X-Admin-Pin': state.adminPin,
          },
          body: JSON.stringify({ status: nextStatus }),
        });
        if (res.ok) {
          await loadAdminDashboard();
          await refreshMyFeedback();
          showToast(nextStatus === 'resolved' ? '✓ Marked feedback resolved' : '↩ Reopened feedback');
        }
      } catch {
        showToast('Failed to update feedback status');
      }
      return;
    }

    // Admin Delete Auto-Learned Entry
    const delLearnedBtn = e.target.closest('[data-admin-del-learned]');
    if (delLearnedBtn) {
      const entryId = delLearnedBtn.dataset.adminDelLearned;
      try {
        const res = await fetch(`/api/admin/auto-learned/${entryId}`, {
          method: 'DELETE',
          headers: { 'X-Admin-Pin': state.adminPin },
        });
        if (res.ok) {
          await loadAdminDashboard();
          showToast('🗑️ Deleted auto-learned entry');
        }
      } catch {
        showToast('Failed to delete entry');
      }
    }
  });

  // Boot sequence
  initSessions();
  renderShortcuts();
  renderHistory();
  renderMessages();
  loadBootstrap();
  refreshMyFeedback();
})();

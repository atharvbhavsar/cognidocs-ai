const API = 'http://localhost:8000';
let _u = null;
try { _u = JSON.parse(sessionStorage.getItem('cogni_user')); } catch(e) {}
const USER_ID = _u && _u.uid ? _u.uid : 'default_user';

let allDocs = [];
let compareSelectedIds = new Set();
let summarizeSelectedId = null;
let sidebarSelectedIds = new Set();  // Track checked documents in sidebar
let currentSessionId = null; // Phase 2: Recent Chats Tracking
let currentZoom = 1.0;
let currentDocId = null;

// ── Auth: read Firebase session ──────────────────────────────────────────────
function getSessionUser() {
  try { return JSON.parse(sessionStorage.getItem('cogni_user')); } catch(_) { return null; }
}

function updateWelcomeGreeting() {
  const user = getSessionUser();
  const hour = new Date().getHours();
  const greet = hour < 12 ? 'Good morning,' : hour < 17 ? 'Good afternoon,' : 'Good evening,';
  const nameEl = document.getElementById('user-name-display');
  const greetEl = document.getElementById('greeting-word');
  if (greetEl) greetEl.textContent = greet;
  if (nameEl) nameEl.textContent = user ? (user.name || user.email?.split('@')[0] || 'there') : 'there';

  // Update nav avatar and dropdown profile
  const avatarEl = document.getElementById('btn-profile');
  if (avatarEl && user?.name) avatarEl.setAttribute('title', user.name);
  
  const dropName = document.getElementById('profile-drop-name');
  const dropEmail = document.getElementById('profile-drop-email');
  if (dropName) dropName.textContent = user?.name || user?.email?.split('@')[0] || 'Guest User';
  if (dropEmail) dropEmail.textContent = user?.email || 'Not logged in';
}

function doLogout() {
  sessionStorage.removeItem('cogni_user');
  window.location.href = '/login?logout=1';
}

window.addEventListener('DOMContentLoaded', () => {
  updateWelcomeGreeting();
  loadDocuments();
  setupUploadZone();
  setupResizers();
  autoResizeTextarea();
  setupMentionAutocomplete();
  
  // Show auth modal instantly if not logged in
  if (typeof window.isLoggedIn === 'function' && !window.isLoggedIn()) {
    if (typeof window.showAuthGate === 'function') window.showAuthGate();
  }

  // Listen for messages from navigator windows
  window.addEventListener('message', (event) => {
    if (event.data && event.data.action === 'jump_to_pdf') {
      showDocument(event.data.doc_id, event.data.page);
    }
  });

  // Header Dropdowns
  const btnNotif = document.getElementById('btn-notifications');
  const btnProfile = document.getElementById('btn-profile');
  const dropNotif = document.getElementById('dropdown-notifications');
  const dropProfile = document.getElementById('dropdown-profile');

  if (btnNotif) btnNotif.onclick = (e) => {
    e.stopPropagation();
    if(dropProfile) dropProfile.classList.add('hidden');
    dropNotif.classList.toggle('hidden');
  };
  if (btnProfile) btnProfile.onclick = (e) => {
    e.stopPropagation();
    if(dropNotif) dropNotif.classList.add('hidden');
    dropProfile.classList.toggle('hidden');
  };

  document.addEventListener('click', () => {
    if (dropNotif) dropNotif.classList.add('hidden');
    if (dropProfile) dropProfile.classList.add('hidden');
  });
});

// ── View Navigation ─────────────────────────────────────────────────────────
function switchView(viewId, navId) {
  // Update sidebar active state
  document.querySelectorAll('.sidebar-nav .nav-item').forEach(el => el.classList.remove('active'));
  document.getElementById(navId).classList.add('active');
  
  // Update main views
  document.querySelectorAll('.view').forEach(el => el.classList.remove('active'));
  document.getElementById(viewId).classList.add('active');
  
  // Re-render specifics if needed
  if(viewId === 'view-compare') renderCompareDocs();
  if(viewId === 'view-summarize') renderSummarizeDocs();
  if(viewId === 'view-docs') renderDocsGrid();
  
  lucide.createIcons();
}

function togglePdfSidebar() {
  const pane = document.getElementById('pdf-sidebar');
  pane.classList.toggle('hidden');
}



function goToChat() { switchView('view-chat', 'nav-chat'); }
function goToCompare() { switchView('view-compare', 'nav-compare'); }
function goToSummarize() { switchView('view-summarize', 'nav-summarize'); }
function goToVideo() { switchView('view-video', 'nav-video'); }
function goToDocs() { switchView('view-docs', 'nav-docs'); }

function clearHistory() {
  currentSessionId = null; // reset session
  const msgs = document.getElementById('chat-messages');
  msgs.innerHTML = `
    <div class="welcome-state" id="welcome-state">
      <div class="welcome-icon"><i data-lucide="sparkles"></i></div>
      <h2>New Chat</h2>
      <p>Ask a new research question to get started.</p>
    </div>`;
  lucide.createIcons();
}

// ── Uploads & Documents ─────────────────────────────────────────────────────
function setupUploadZone() {
  const zone = document.getElementById('upload-zone');
  const input = document.getElementById('file-input');

  zone.addEventListener('click', () => input.click());
  input.addEventListener('change', () => uploadFiles(input.files));

  zone.addEventListener('dragover', e => { e.preventDefault(); zone.style.borderColor = 'var(--blue-primary)'; });
  zone.addEventListener('dragleave', () => zone.style.borderColor = 'var(--border-color)');
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.style.borderColor = 'var(--border-color)';
    uploadFiles(e.dataTransfer.files);
  });
}

async function uploadFiles(files) {
  if (!files || !files.length) return;
  const progress = document.getElementById('upload-progress');
  progress.classList.remove('hidden');

  for (let file of files) {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('user_id', USER_ID);
    progress.innerHTML = `<div style="font-size:0.75rem; color:var(--text-gray); margin-bottom:8px">Queuing ${file.name}...</div>`;
    
    try {
      const res = await fetch(`${API}/upload`, { method: 'POST', body: fd });
      const data = await res.json();
      
      if (data.status === 'processing' && data.task_group_id) {
        let isComplete = false;
        while (!isComplete) {
          await new Promise(r => setTimeout(r, 2000)); // poll every 2s
          const statRes = await fetch(`${API}/upload/status/${data.task_group_id}`);
          const statData = await statRes.json();
          
          if (statData.status === 'completed') {
            isComplete = true;
          } else if (statData.status === 'failed') {
            showToast("Upload pipeline failed for " + file.name);
            isComplete = true;
          } else {
            progress.innerHTML = `<div style="font-size:0.75rem; color:var(--text-gray); margin-bottom:8px">Processing ${file.name}: ${statData.progress_percent}%</div>`;
          }
        }
      }
    } catch(e) { console.error('Upload error', e); }
  }
  progress.innerHTML = '';
  progress.classList.add('hidden');
  loadDocuments();
  showToast("Upload processing complete!");
}

async function loadDocuments() {
  try {
    const res = await fetch(`${API}/documents?user_id=${USER_ID}`);
    const data = await res.json();
    allDocs = data.documents || [];
    renderDocList();
    renderCompareDocs();
    renderSummarizeDocs();
    renderVideoDocs();
    renderDocsGrid();
    updatePlanUsage();
  } catch(e) { console.error(e); }
}

function updatePlanUsage() {
  const usage = document.getElementById('plan-usage');
  if(!usage) return;
  const totalChunks = allDocs.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
  usage.textContent = `${allDocs.length} docs · ${totalChunks} chunks`;
}

function renderDocList() {
  const list = document.getElementById('doc-list');
  if (!list) return;
  if (!allDocs.length) {
    list.innerHTML = '';
    return;
  }
  list.innerHTML = allDocs.map(d => `
    <div class="doc-item">
      <label class="custom-checkbox" onclick="event.stopPropagation()">
        <input type="checkbox" data-id="${d.document_id}" ${sidebarSelectedIds.has(d.document_id) ? 'checked' : ''} onchange="toggleSidebarDoc('${d.document_id}')">
        <span class="checkmark"></span>
      </label>
      <div class="doc-item-content" onclick="showDocument('${d.document_id}', 1)">
        <i data-lucide="file-text" class="doc-icon"></i>
        <div class="doc-info">
          <span class="doc-name" title="${d.name}">${d.name}</span>
          <span class="doc-meta">${d.page_count||'?'} pages</span>
        </div>
      </div>
    </div>
  `).join('');
  lucide.createIcons();
}

function toggleSidebarDoc(id) {
  if(sidebarSelectedIds.has(id)) sidebarSelectedIds.delete(id);
  else sidebarSelectedIds.add(id);
  renderDocList();
}

// ── All Documents Grid ──────────────────────────────────────────────────────
function renderDocsGrid() {
  const grid = document.getElementById('docs-grid');
  if (!grid) return;
  const query = (document.getElementById('docs-search')?.value || '').toLowerCase();
  
  const filtered = allDocs.filter(d => d.name.toLowerCase().includes(query));
  
  if (!filtered.length) {
    grid.innerHTML = `
      <div style="color:var(--text-gray); grid-column: 1/-1; text-align:center; padding: 60px 20px;">
        <div style="width:72px;height:72px;background:var(--bg-hover);border-radius:50%;display:flex;align-items:center;justify-content:center;margin:0 auto 20px;box-shadow:inset 0 2px 10px rgba(0,0,0,0.05);">
          <i data-lucide="file-search" style="width:36px;height:36px;color:var(--text-gray);"></i>
        </div>
        <h3 style="color:var(--text-dark);font-size:1.2rem;font-weight:600;margin-bottom:8px;">No documents found</h3>
        <p style="font-size:0.95rem;">Upload some documents to get started or try a different search term.</p>
      </div>`;
    lucide.createIcons();
    return;
  }
  
  grid.innerHTML = filtered.map(d => {
    const isPDF = d.file_type === 'pdf';
    return `
    <div class="premium-doc-card group">
      <div class="doc-card-inner">
        <!-- Floating badge -->
        <div class="doc-format-badge ${isPDF ? 'pdf-badge' : 'img-badge'}">${d.file_type?.toUpperCase() || 'DOC'}</div>
        
        <div class="doc-icon-wrapper">
          <div class="doc-icon-bg"></div>
          <i data-lucide="${isPDF ? 'file-text' : 'image'}"></i>
        </div>
        
        <div class="doc-content-area">
          <h3 class="doc-title" title="${d.name}">${d.name}</h3>
          <div class="doc-stats">
            <span class="stat-badge"><i data-lucide="file"></i> ${d.page_count||1} Pgs</span>
            <span class="stat-badge"><i data-lucide="hard-drive"></i> ${(d.file_size/1024).toFixed(1)} KB</span>
          </div>
        </div>
        
        <div class="doc-action-overlay">
          <button class="doc-action-btn primary-action" onclick="showDocument('${d.document_id}', 1)" title="View Document">
            <i data-lucide="eye"></i>
          </button>
          <button class="doc-action-btn ai-action" onclick="window.open('/static/navigator.html?doc_id=${d.document_id}', '_blank')" title="AI Navigator">
            <i data-lucide="network"></i>
          </button>
          <button class="doc-action-btn danger-action" onclick="deleteDoc('${d.document_id}')" title="Delete Document">
            <i data-lucide="trash-2"></i>
          </button>
        </div>
      </div>
    </div>
  `}).join('');
  lucide.createIcons();
}

function filterDocsGrid() { renderDocsGrid(); }

async function deleteDoc(id) {
  if(!confirm("Delete this document?")) return;
  try {
    await fetch(`${API}/documents/${id}?user_id=${USER_ID}`, { method: 'DELETE' });
    loadDocuments();
  } catch(e) { console.error(e); }
}

// ── Chat & Typing Logic ─────────────────────────────────────────────────────
let mentionActive = false;
let mentionSearch = '';

function setupMentionAutocomplete() {
  const input = document.getElementById('question-input');
  const videoInput = document.getElementById('video-topic');
  
  if (input) bindMentionListener(input, 'mention-menu', selectMention);
  if (videoInput) bindMentionListener(videoInput, 'video-mention-menu', selectVideoMention);
}

function bindMentionListener(inputEl, menuId, selectHandler) {
  inputEl.addEventListener('input', (e) => {
    const val = inputEl.value;
    const cursor = inputEl.selectionStart;
    const lastAtIdx = val.lastIndexOf('@', cursor - 1);
    
    if (lastAtIdx !== -1) {
      // Check if there's a space after @ before the cursor
      const textAfterAt = val.substring(lastAtIdx + 1, cursor);
      if (!textAfterAt.includes(' ')) {
        mentionActive = true;
        mentionSearch = textAfterAt.toLowerCase();
        renderMentionMenu(menuId, selectHandler);
        return;
      }
    }
    
    mentionActive = false;
    document.getElementById(menuId).classList.add('hidden');
  });
}

function renderMentionMenu(menuId, selectHandler) {
  const menu = document.getElementById(menuId);
  
  const filtered = allDocs.filter(d => d.name.toLowerCase().includes(mentionSearch));
  
  if (!mentionActive || filtered.length === 0) {
    menu.classList.add('hidden');
    return;
  }
  
  // Create HTML securely
  menu.innerHTML = '';
  filtered.forEach(d => {
    const div = document.createElement('div');
    div.className = 'mention-item';
    const escapedName = d.name.replace(/'/g, "\\'");
    div.onclick = () => selectHandler(d.document_id, escapedName);
    div.innerHTML = `
      <i data-lucide="${d.file_type === 'pdf' ? 'file-text' : 'image'}"></i>
      <span class="truncate">${escHtml(d.name)}</span>
    `;
    menu.appendChild(div);
  });
  
  lucide.createIcons();
  menu.classList.remove('hidden');
}

function selectMention(docId, docName) {
  const input = document.getElementById('question-input');
  applyMentionToInput(input, docId, docName);
  mentionActive = false;
  document.getElementById('mention-menu').classList.add('hidden');
}

function selectVideoMention(docId, docName) {
  const input = document.getElementById('video-topic');
  applyMentionToInput(input, docId, docName);
  
  // Also auto-select the document in the video UI checkboxes
  selectVideoDoc(docId);
  
  mentionActive = false;
  document.getElementById('video-mention-menu').classList.add('hidden');
}

function applyMentionToInput(input, docId, docName) {
  const val = input.value;
  const cursor = input.selectionStart;
  const lastAtIdx = val.lastIndexOf('@', cursor - 1);
  
  if (lastAtIdx !== -1) {
    // Replace the @search with the doc name
    const newVal = val.substring(0, lastAtIdx) + '@"' + docName + '" ' + val.substring(cursor);
    input.value = newVal;
    input.focus();
    
    // Automatically add it to the sidebarSelectedIds so it acts as a filter (only matters for chat)
    if (!sidebarSelectedIds.has(docId)) {
      toggleSidebarDoc(docId);
    }
  }
}

let loadedSessions = [];
let currentRecentFilter = 'all';

async function goToRecentChats() {
  switchView('view-recent', 'nav-chat');
  await loadRecentChatsList();
}

function setRecentFilter(filter) {
  currentRecentFilter = filter;
  const btns = document.querySelectorAll('.recent-filters .filter-chip');
  btns.forEach(b => b.classList.remove('active'));
  const activeBtn = Array.from(btns).find(b => b.textContent.toLowerCase().replace('this ', '') === filter);
  if (activeBtn) activeBtn.classList.add('active');
  renderRecentChatsList();
}

async function loadRecentChatsList() {
  const list = document.getElementById('recent-list-container');
  list.innerHTML = `<div style="text-align:center; padding: 48px; color:var(--text-gray);"><i data-lucide="loader" class="spin" style="width:32px;height:32px;margin-bottom:16px;"></i><br>Loading your conversations...</div>`;
  lucide.createIcons();
  
  try {
    const res = await fetch(`${API}/sessions?user_id=${USER_ID}`);
    const data = await res.json();
    loadedSessions = data.sessions || [];
    renderRecentChatsList();
  } catch(e) {
    list.innerHTML = `<div style="color:red; padding: 24px; text-align:center;">Failed to load history</div>`;
  }
}

function renderRecentChatsList() {
  const list = document.getElementById('recent-list-container');
  let sessions = [...loadedSessions];
  
  // Apply filter
  const now = new Date();
  sessions = sessions.filter(s => {
    const d = new Date(s.updated_at);
    if (currentRecentFilter === 'today') {
      return d.getDate() === now.getDate() && d.getMonth() === now.getMonth() && d.getFullYear() === now.getFullYear();
    }
    if (currentRecentFilter === 'yesterday') {
      const yesterday = new Date(now); yesterday.setDate(yesterday.getDate() - 1);
      return d.getDate() === yesterday.getDate() && d.getMonth() === yesterday.getMonth() && d.getFullYear() === yesterday.getFullYear();
    }
    if (currentRecentFilter === 'week') {
      const weekAgo = new Date(now); weekAgo.setDate(weekAgo.getDate() - 7);
      return d >= weekAgo;
    }
    if (currentRecentFilter === 'month') {
      return d.getMonth() === now.getMonth() && d.getFullYear() === now.getFullYear();
    }
    return true;
  });

  if (!sessions.length) {
    list.innerHTML = `<div style="padding: 48px; text-align:center; color:var(--text-gray);">No recent chats found.</div>`;
    return;
  }
  
  // Assign random colors for visual variety since we don't have explicit categories
  const colors = ['color-teal', 'color-cyan', 'color-blue', 'color-emerald'];
  
  list.innerHTML = sessions.map((s, idx) => {
    const cIdx = idx % colors.length;
    const colorClass = colors[cIdx];
    const icon = s.topic ? 'video' : (s.title && s.title.toLowerCase().includes('compare') ? 'scale' : (s.title && s.title.toLowerCase().includes('summar') ? 'zap' : 'message-square'));
    
    return `
    <div class="recent-card" onclick="loadRecentPreview('${s.session_id}')" style="animation-delay: ${idx * 0.05}s">
      <div class="recent-card-icon ${colorClass}">
        <i data-lucide="${icon}"></i>
      </div>
      <div class="recent-card-content">
        <div class="recent-card-header">
          <div class="recent-card-title">${escHtml(s.title || "Conversation")}</div>
          <div class="recent-card-time">${new Date(s.updated_at).toLocaleDateString()}</div>
        </div>
        <div class="recent-card-preview">
          <span>You:</span> ${escHtml(s.last_message || "...")}
        </div>
      </div>
      <div class="recent-card-actions">
        <button class="btn-icon-round" onclick="event.stopPropagation(); renameSession('${s.session_id}', '${escHtml(s.title || "Conversation")}')" title="Rename" style="color: var(--text-gray);"><i data-lucide="edit-2" style="width: 16px; height: 16px;"></i></button>
        <button class="btn-icon-round" onclick="event.stopPropagation(); deleteSession('${s.session_id}')" title="Delete" style="color: var(--error-red);"><i data-lucide="trash-2" style="width: 16px; height: 16px;"></i></button>
        <button class="btn-icon-round" onclick="event.stopPropagation(); loadSession('${s.session_id}')" title="Open"><i data-lucide="arrow-right"></i></button>
      </div>
    </div>
  `}).join('');
  
  lucide.createIcons();
}

async function renameSession(sessionId, oldTitle) {
  const newTitle = prompt("Enter new name for this chat:", oldTitle);
  if (!newTitle || newTitle.trim() === "" || newTitle === oldTitle) return;
  
  try {
    const res = await fetch(`${API}/sessions/${sessionId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: newTitle.trim() })
    });
    if (res.ok) {
      const s = loadedSessions.find(s => s.session_id === sessionId);
      if (s) s.title = newTitle.trim();
      renderRecentChatsList();
    }
  } catch (e) {
    console.error("Failed to rename session:", e);
    alert("Failed to rename session.");
  }
}

async function deleteSession(sessionId) {
  if (!confirm("Are you sure you want to delete this chat session? This cannot be undone.")) return;
  
  try {
    const res = await fetch(`${API}/sessions/${sessionId}`, {
      method: 'DELETE'
    });
    if (res.ok) {
      loadedSessions = loadedSessions.filter(s => s.session_id !== sessionId);
      renderRecentChatsList();
      
      // If deleted session was currently open in chat, clear it
      if (currentSessionId === sessionId) {
        clearHistory();
      }
      
      // Clear preview unconditionally because the active session might have been deleted
      document.getElementById('recent-preview-empty').classList.remove('hidden');
      document.getElementById('recent-preview-content').classList.add('hidden');
    }
  } catch (e) {
    console.error("Failed to delete session:", e);
    alert("Failed to delete session.");
  }
}

async function loadRecentPreview(sessionId) {
  document.querySelectorAll('.recent-card').forEach(c => c.classList.remove('active'));
  event.currentTarget.classList.add('active');
  
  document.getElementById('recent-preview-empty').classList.add('hidden');
  document.getElementById('recent-preview-content').classList.remove('hidden');
  
  const session = loadedSessions.find(s => s.session_id === sessionId);
  document.getElementById('preview-doc-name').textContent = session ? (session.title || "Conversation") : "Details";
  document.getElementById('preview-doc-time').textContent = session ? new Date(session.updated_at).toLocaleString() : "";
  
  const msgs = document.getElementById('preview-messages');
  msgs.innerHTML = `<div style="text-align:center; padding: 24px; color:var(--text-gray);"><i data-lucide="loader" class="spin"></i> Loading...</div>`;
  lucide.createIcons();

  try {
    const res = await fetch(`${API}/sessions/${sessionId}`);
    const data = await res.json();
    
    msgs.innerHTML = ''; 
    if (data.messages && data.messages.length) {
      data.messages.forEach(msg => {
        const div = document.createElement('div');
        if (msg.role === 'user') {
          div.className = 'message user';
          div.innerHTML = `<div class="msg-bubble">${escHtml(msg.content)}</div>`;
        } else {
          div.className = 'message assistant';
          div.innerHTML = `
            <div class="msg-bubble">
              <div class="markdown-body" style="font-size: 0.9rem;">${renderMarkdown(msg.content)}</div>
            </div>`;
        }
        msgs.appendChild(div);
      });
      msgs.scrollTop = msgs.scrollHeight;
    } else {
      msgs.innerHTML = `<div style="text-align:center; color:var(--text-gray);">No messages found.</div>`;
    }
  } catch(e) {
    msgs.innerHTML = `<div style="color:red; text-align:center;">Error loading preview</div>`;
  }
}

function closeRecentPreview() {
  document.getElementById('recent-preview-content').classList.add('hidden');
  document.getElementById('recent-preview-empty').classList.remove('hidden');
  document.querySelectorAll('.recent-card').forEach(c => c.classList.remove('active'));
}

function handlePreviewKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendPreviewFollowup();
  }
}

function sendPreviewFollowup() {
  const input = document.getElementById('preview-followup');
  const val = input.value.trim();
  if(!val) return;
  
  // Find the currently active session
  const activeCard = document.querySelector('.recent-card.active');
  if (activeCard) {
    activeCard.click(); // Ensure it's the right context if needed, but we already have session open
    // Since we are in preview, sending a follow-up should transition to the main chat view
    const sessionName = document.getElementById('preview-doc-name').textContent;
    const session = loadedSessions.find(s => (s.title||"Conversation") === sessionName);
    if (session) {
      loadSession(session.session_id);
      setTimeout(() => {
        document.getElementById('question-input').value = val;
        document.getElementById('send-btn').click();
      }, 500);
      input.value = '';
    }
  }
}

async function loadSession(sessionId) {
  closeHistoryModal();
  goToChat();
  currentSessionId = sessionId;
  
  const msgs = document.getElementById('chat-messages');
  msgs.innerHTML = `<div style="text-align:center; padding: 24px; color:var(--text-gray);"><i data-lucide="loader" class="spin"></i> Loading conversation...</div>`;
  lucide.createIcons();

  try {
    const res = await fetch(`${API}/sessions/${sessionId}`);
    const data = await res.json();
    
    msgs.innerHTML = ''; // clear
    if (data.messages && data.messages.length) {
      data.messages.forEach(msg => {
        if (msg.role === 'user') {
          appendUserMessage(msg.content);
        } else {
          // Render assistant message
          const div = document.createElement('div');
          div.className = 'message assistant';
          div.innerHTML = `
            <div class="msg-bubble">
              <div class="analysis-header"><i data-lucide="history"></i> RESTORED ANALYSIS</div>
              <div class="markdown-body">${renderMarkdown(msg.content)}</div>
              ${buildMetadataHTML({ sources: msg.sources, suggestions: msg.suggestions, confidence: 0 })}
            </div>`;
          msgs.appendChild(div);
        }
      });
      lucide.createIcons();
      msgs.scrollTop = msgs.scrollHeight;
    }
  } catch(e) {
    msgs.innerHTML = `<div class="welcome-state"><p style="color:red;">Error loading session</p></div>`;
  }
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendQuestion();
  }
}

function autoResizeTextarea() {
  const ta = document.getElementById('question-input');
  if(!ta) return;
  ta.addEventListener('input', () => {
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 120) + 'px';
  });
}

async function sendQuestion() {
  const input = document.getElementById('question-input');
  const sendBtn = document.getElementById('send-btn');
  const q = input.value.trim();
  if (!q) return;

  // Disable UI
  input.disabled = true;
  sendBtn.disabled = true;

  const msgs = document.getElementById('chat-messages');
  const welcome = document.getElementById('welcome-state');
  if (welcome) welcome.remove();

  appendUserMessage(q);
  input.value = '';
  input.style.height = 'auto';

  const typingId = appendTypingIndicator();

  try {
    const requestBody = { question: q, user_id: USER_ID };
    if (sidebarSelectedIds.size > 0) {
      requestBody.doc_ids = Array.from(sidebarSelectedIds);
    }
    if (currentSessionId) {
      requestBody.session_id = currentSessionId;
    }
    
    const res = await fetch(`${API}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(requestBody)
    });
    const data = await res.json();
    if (data.session_id) currentSessionId = data.session_id;

    document.getElementById(typingId).remove();
    appendAssistantMessageStreaming(data);
  } catch(e) {
    document.getElementById(typingId).remove();
    appendAssistantMessageStreaming({ answer: "Error connecting to server.", sources: [], confidence: 0 });
  } finally {
    // Re-enable UI
    input.disabled = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

function appendUserMessage(text) {
  const msgs = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = 'message user';
  div.innerHTML = `<div class="msg-bubble">${escHtml(text)}</div>`;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
}

function appendTypingIndicator() {
  const msgs = document.getElementById('chat-messages');
  const id = 'typing-' + Date.now();
  const div = document.createElement('div');
  div.className = 'message assistant';
  div.id = id;
  div.innerHTML = `
    <div class="msg-bubble ai-thinking-state">
      <div class="ai-orb-micro">
        <i data-lucide="sparkles"></i>
        <div class="orb-pulse"></div>
      </div>
      <div class="thinking-text">Thinking through your documents<span class="typing-dots">...</span></div>
      <div class="shimmer-line"></div>
    </div>`;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
  return id;
}

function appendAssistantMessageStreaming(data) {
  const msgs = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = 'message assistant';
  
  div.innerHTML = `
    <div class="msg-bubble premium-ai-response">
      <div class="premium-response-header">
        <div class="ai-avatar-micro"><i data-lucide="sparkles"></i></div>
        <div class="response-title">CogniDocs AI</div>
        <div class="response-timestamp">Just now</div>
      </div>
      <div class="markdown-body stream-target"></div>
      <div class="streaming-cursor hidden"></div>
      <div class="metadata-target" style="opacity: 0; transition: opacity 0.5s ease; height: 0; overflow: hidden;"></div>
    </div>
  `;
  msgs.appendChild(div);
  lucide.createIcons();
  
  const textTarget = div.querySelector('.stream-target');
  const metaTarget = div.querySelector('.metadata-target');
  
  typeWriterHTML(textTarget, renderMarkdown(data.answer, data.sources), 15, () => {
    metaTarget.innerHTML = buildMetadataHTML(data);
    metaTarget.style.height = 'auto';
    metaTarget.style.opacity = '1';
    metaTarget.style.marginTop = '16px';
    lucide.createIcons();
    msgs.scrollTop = msgs.scrollHeight;
  });
}

function buildMetadataHTML(data) {
  let html = '';
  
  if (data.images && data.images.length) {
    html += `<div style="margin-top:16px; margin-bottom:16px;">
      <img src="${API}${data.images[0].url}" style="max-width:100%; border-radius:12px; border:1px solid var(--border-color); cursor:pointer; box-shadow:var(--shadow-sm);" onclick="showDocument('${data.sources[0]?.doc_id}', ${data.images[0].page_number})">
      <div style="font-size:0.75rem; color:var(--text-light); margin-top:8px;">${escHtml(data.images[0].caption || 'Visual Context extracted from document')}</div>
    </div>`;
  }
  
  if (data.confidence) {
    let conf = (data.confidence * 100).toFixed(0);
    html += `
      <div class="confidence-container">
        <div class="confidence-label"><i data-lucide="bar-chart-2" style="width:14px;height:14px;"></i> Source Confidence</div>
        <div class="confidence-meter">
          <div class="confidence-fill" style="width: ${conf}%;"></div>
        </div>
        <div class="confidence-value">${conf}%</div>
      </div>
    `;
  }

  if (data.sources && data.sources.length) {
    html += `<div class="source-cards-grid">`;
    data.sources.forEach((s, idx) => {
      html += `
        <div class="source-card" onclick="showDocument('${s.doc_id}', ${s.page_number})" style="--delay: ${idx * 0.1}s">
          <div class="source-card-header">
            <div class="source-card-icon"><i data-lucide="file-text"></i></div>
            <span class="source-name" title="${escHtml(s.doc_name||'Doc')}">${escHtml((s.doc_name||'Doc').substring(0, 24))}</span>
          </div>
          <div class="source-card-footer">
            <span class="page-badge">Pg. ${s.page_number}</span>
            <span class="source-score">${(s.score*100).toFixed(0)}% Match</span>
          </div>
        </div>`;
    });
    html += `</div>`;
  }
  
  if (data.suggestions && data.suggestions.length) {
    html += `
      <div class="suggestions-container">
        <div class="suggestions-label"><i data-lucide="sparkles" style="width:14px;height:14px;"></i> Suggested Follow-ups</div>
        <div class="suggestion-chips">
          ${data.suggestions.map(s => `
            <button class="suggestion-chip" onclick="askSuggestion('${escHtml(s)}')">
              ${escHtml(s)} <i data-lucide="arrow-up-right"></i>
            </button>
          `).join('')}
        </div>
      </div>`;
  }
  return html;
}

function askSuggestion(text) {
  const input = document.getElementById('question-input');
  input.value = text;
  sendQuestion();
}

// ── Typewriter Logic ────────────────────────────────────────────────────────
function typeWriterHTML(element, htmlContent, speed = 15, onComplete = null) {
  element.innerHTML = '';
  let i = 0;
  let isTag = false;
  let currentHTML = '';
  const msgs = document.getElementById('chat-messages');

  function type() {
    if (i < htmlContent.length) {
      currentHTML += htmlContent.charAt(i);
      if (htmlContent.charAt(i) === '<') isTag = true;
      if (htmlContent.charAt(i) === '>') isTag = false;

      element.innerHTML = currentHTML + (!isTag && i < htmlContent.length - 1 ? '<span class="streaming-cursor"></span>' : '');
      if (!isTag && msgs) msgs.scrollTop = msgs.scrollHeight;

      i++;
      let delay = isTag ? 0 : speed + (Math.random() * 10 - 5);
      setTimeout(type, delay);
    } else {
      element.innerHTML = currentHTML;
      if (onComplete) onComplete();
    }
  }
  type();
}

// ── Compare Logic ───────────────────────────────────────────────────────────
function renderCompareDocs() {
  const container = document.getElementById('compare-doc-list');
  if(!container) return;
  container.innerHTML = allDocs.map(d => `
    <div class="doc-item ${compareSelectedIds.has(d.document_id) ? 'selected' : ''}" onclick="toggleCompareDoc('${d.document_id}')">
      <label class="custom-checkbox" onclick="event.preventDefault()">
        <input type="checkbox" ${compareSelectedIds.has(d.document_id) ? 'checked' : ''}>
        <span class="checkmark"></span>
      </label>
      <div style="color: #ef4444; width: 32px; height: 32px; display: flex; align-items: center; justify-content: center; background: #fef2f2; border-radius: 8px;">
        <i data-lucide="file-text"></i>
      </div>
      <div style="flex: 1">
        <div style="font-weight: 600; font-size: 14px; color: var(--text-dark)">${d.name}</div>
        <div style="font-size: 12px; color: var(--text-gray); margin-top: 2px">${d.page_count||1} pages</div>
      </div>
      <div style="font-size: 12px; color: var(--text-gray)">
        15 May 2026
      </div>
    </div>
  `).join('');
  
  const footerHtml = `
    <div style="padding: 16px 24px; font-size: 12px; color: var(--text-gray); border-top: 1px solid var(--border-color); background: #fafafa; border-radius: 0 0 var(--radius-lg) var(--radius-lg); margin: 12px -12px -12px -12px;">
      ${compareSelectedIds.size} of 2 minimum selected
    </div>
  `;
  container.innerHTML += footerHtml;
  
  lucide.createIcons();
}

function toggleCompareDoc(id) {
  if(compareSelectedIds.has(id)) compareSelectedIds.delete(id);
  else compareSelectedIds.add(id);
  renderCompareDocs();
}

async function runCompare() {
  if (compareSelectedIds.size < 2) return alert("Select at least 2 documents.");
  const q = document.getElementById('compare-question').value.trim();
  if (!q) return alert("Please enter a question.");
  
  const btn = document.getElementById('btn-compare');
  if (btn.disabled) return; // Prevent double clicks
  
  const ogContent = btn.innerHTML;
  btn.disabled = true;
  btn.classList.add('loading');
  btn.innerHTML = `<div class="sum-btn-content">
    <svg class="sum-btn-icon spin-slow" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5z"/>
    </svg>
    <span class="sum-btn-text">Analyzing Documents...</span>
  </div>`;
  lucide.createIcons();
  
  const processing = document.getElementById('cmp-processing');
  const resDiv = document.getElementById('compare-result');
  
  resDiv.classList.add('hidden');
  processing.classList.remove('hidden');
  processing.classList.add('fade-in-up');
  startStageAnimation('cmp-stages');
  
  try {
    const res = await fetch(`${API}/compare`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q, user_id: USER_ID, doc_ids: Array.from(compareSelectedIds) })
    });
    const data = await res.json();
    
    // Stop stage animation, complete all stages
    stopStageAnimation('cmp-stages');
    await new Promise(r => setTimeout(r, 600)); // brief pause for dramatic effect
    
    // Transition: hide processing, show result
    processing.classList.add('fade-out');
    await new Promise(r => setTimeout(r, 400));
    processing.classList.add('hidden');
    processing.classList.remove('fade-out', 'fade-in-up');
    
    resDiv.classList.remove('hidden');
    resDiv.style.opacity = '0';
    resDiv.style.transform = 'translateY(20px)';
    resDiv.innerHTML = `
      <div class="sum-result-header">
        <div class="sum-result-orb"></div>
        <div class="sum-result-title">Comparison Results</div>
        <div class="sum-result-meta">Generated securely</div>
      </div>
      <div class="markdown-body stream-target"></div>
      <div class="metadata-target" style="opacity:0; transition:opacity 0.5s; margin-top:16px;"></div>
    `;
    
    requestAnimationFrame(() => {
      resDiv.style.transition = 'all 0.6s cubic-bezier(0.2, 0.8, 0.2, 1)';
      resDiv.style.opacity = '1';
      resDiv.style.transform = 'translateY(0)';
    });
    
    const textTarget = resDiv.querySelector('.stream-target');
    const metaTarget = resDiv.querySelector('.metadata-target');
    
    typeWriterHTML(textTarget, renderMarkdown(data.answer), 10, () => {
      metaTarget.innerHTML = buildMetadataHTML(data);
      metaTarget.style.opacity = '1';
      lucide.createIcons();
      
      // Restore button only after typing is done
      btn.disabled = false;
      btn.classList.remove('loading');
      btn.innerHTML = ogContent;
      lucide.createIcons();
    });
  } catch(e) {
    processing.classList.add('hidden');
    resDiv.classList.remove('hidden');
    resDiv.innerHTML = `<div style="color:red; padding:16px;">Error comparing documents: ${e.message}</div>`;
    btn.disabled = false;
    btn.classList.remove('loading');
    btn.innerHTML = ogContent;
    lucide.createIcons();
  }
}

// ── Summarize Logic ─────────────────────────────────────────────────────────
function renderSummarizeDocs() {
  const container = document.getElementById('summarize-doc-list');
  if(!container) return;
  if (!allDocs.length) {
    container.innerHTML = `<div style="color:var(--text-gray); text-align:center; padding:32px; font-size:14px;">No documents uploaded yet. Upload a PDF to get started.</div>`;
    return;
  }
  container.innerHTML = allDocs.map((d, idx) => `
    <div class="sum-doc-card ${summarizeSelectedId === d.document_id ? 'selected' : ''}"
         onclick="selectSummarizeDoc('${d.document_id}')"
         style="animation-delay: ${idx * 0.07}s">
      <div class="sum-doc-radio">
        <div class="sum-radio-dot ${summarizeSelectedId === d.document_id ? 'active' : ''}"></div>
      </div>
      <div class="sum-doc-icon">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
          <polyline points="14 2 14 8 20 8"/>
          <line x1="16" y1="13" x2="8" y2="13"/>
          <line x1="16" y1="17" x2="8" y2="17"/>
          <polyline points="10 9 9 9 8 9"/>
        </svg>
      </div>
      <div class="sum-doc-info">
        <div class="sum-doc-name">${d.name}</div>
        <div class="sum-doc-meta">${d.page_count||1} pages &bull; PDF</div>
      </div>
      ${summarizeSelectedId === d.document_id ? `<div class="sum-doc-scanning"><div class="scan-line"></div></div>` : ''}
      <div class="sum-doc-badge">PDF</div>
      <div class="sum-doc-view" onclick="event.stopPropagation(); showDocument('${d.document_id}', 1)" title="Preview">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
          <circle cx="12" cy="12" r="3"/>
        </svg>
      </div>
    </div>
  `).join('');
}

function selectSummarizeDoc(id) {
  summarizeSelectedId = id;
  renderSummarizeDocs();
}

let _stageTimer = null;
function startStageAnimation(containerId = 'sum-stages') {
  const container = document.getElementById(containerId);
  if (!container) return;
  const stages = container.querySelectorAll('.sum-stage');
  let current = 0;
  stages.forEach(s => s.classList.remove('active', 'done'));
  
  function activateStage(idx) {
    if (idx >= stages.length) return;
    if (idx > 0) stages[idx - 1].classList.remove('active');
    if (idx > 0) stages[idx - 1].classList.add('done');
    stages[idx].classList.add('active');
    // Animate the fill bar
    const fill = stages[idx].querySelector('.stage-fill');
    if (fill) {
      fill.style.transition = 'none';
      fill.style.width = '0%';
      requestAnimationFrame(() => {
        fill.style.transition = 'width 1.8s cubic-bezier(0.25, 1, 0.5, 1)';
        fill.style.width = '100%';
      });
    }
  }
  
  activateStage(0);
  _stageTimer = setInterval(() => {
    current++;
    if (current < stages.length) activateStage(current);
    else clearInterval(_stageTimer);
  }, 1900);
}

function stopStageAnimation(containerId = 'sum-stages') {
  clearInterval(_stageTimer);
  const container = document.getElementById(containerId);
  if (!container) return;
  container.querySelectorAll('.sum-stage').forEach(s => {
    s.classList.add('done');
    s.classList.remove('active');
    const fill = s.querySelector('.stage-fill');
    if (fill) fill.style.width = '100%';
  });
}

async function runSummarize() {
  if (!summarizeSelectedId) return alert("Select a document to summarize.");
  
  const btn = document.getElementById('btn-summarize');
  const processing = document.getElementById('sum-processing');
  const resDiv = document.getElementById('summarize-result');
  
  // Button morph to loading state
  btn.classList.add('loading');
  btn.innerHTML = `<div class="sum-btn-content">
    <svg class="sum-btn-icon spin-slow" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5z"/>
    </svg>
    <span class="sum-btn-text">Analyzing Document...</span>
  </div>`;
  
  // Show AI processing block
  resDiv.classList.add('hidden');
  processing.classList.remove('hidden');
  processing.classList.add('fade-in-up');
  startStageAnimation();
  
  try {
    const res = await fetch(`${API}/summarize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ doc_id: summarizeSelectedId, user_id: USER_ID })
    });
    const data = await res.json();
    
    // Stop stage animation, complete all stages
    stopStageAnimation();
    await new Promise(r => setTimeout(r, 600)); // brief pause for dramatic effect
    
    // Transition: hide processing, show result
    processing.classList.add('fade-out');
    await new Promise(r => setTimeout(r, 400));
    processing.classList.add('hidden');
    processing.classList.remove('fade-out', 'fade-in-up');
    
    // Build result panel
    resDiv.classList.remove('hidden');
    resDiv.style.opacity = '0';
    resDiv.style.transform = 'translateY(20px)';
    resDiv.innerHTML = `
      <div class="sum-result-header">
        <div class="sum-result-orb"></div>
        <div>
          <div class="sum-result-title">AI Summary</div>
          <div class="sum-result-meta">${escHtml(data.doc_name)} &bull; ${data.chunks_used} chunks analyzed</div>
        </div>
      </div>
      <div class="markdown-body stream-target"></div>
      <div class="metadata-target" style="opacity:0; transition:opacity 0.5s; margin-top:16px;"></div>
    `;
    
    // Slide in result
    requestAnimationFrame(() => {
      resDiv.style.transition = 'opacity 0.5s ease, transform 0.5s cubic-bezier(0.16, 1, 0.3, 1)';
      resDiv.style.opacity = '1';
      resDiv.style.transform = 'translateY(0)';
    });
    
    const textTarget = resDiv.querySelector('.stream-target');
    const metaTarget = resDiv.querySelector('.metadata-target');
    
    typeWriterHTML(textTarget, renderMarkdown(data.summary || data.answer), 10, () => {
      let mHtml = '';
      if(data.images && data.images.length) {
        mHtml += `<div style="display:flex; gap:8px; margin-top:12px; overflow-x:auto; padding-bottom:8px;">`;
        data.images.forEach(img => {
          mHtml += `<img src="${API}${img.url}" style="height:120px; border-radius:8px; border:1px solid var(--border-color); cursor:pointer; flex-shrink:0; transition:transform 0.2s;" onmouseover="this.style.transform='scale(1.03)'" onmouseout="this.style.transform='scale(1)'" onclick="showDocument('${summarizeSelectedId}', ${img.page_number})" title="${escHtml(img.caption)}">`;
        });
        mHtml += `</div>`;
      }
      metaTarget.innerHTML = mHtml;
      metaTarget.style.opacity = '1';
      lucide.createIcons();
    });
    
  } catch(e) {
    stopStageAnimation();
    processing.classList.add('hidden');
    resDiv.classList.remove('hidden');
    resDiv.innerHTML = `<div style="color:red; padding:16px; border-radius:8px; background:#fef2f2;">Failed to summarize document: ${e.message}</div>`;
  } finally {
    // Restore button
    btn.classList.remove('loading');
    btn.innerHTML = `<div class="sum-btn-content">
      <svg class="sum-btn-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5z"/>
        <path d="M19 14l.75 2.25L22 17l-2.25.75L19 20l-.75-2.25L16 17l2.25-.75z"/>
      </svg>
      <span class="sum-btn-text">Generate Summary</span>
      <svg class="sum-btn-arrow" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M5 12h14M12 5l7 7-7 7"/>
      </svg>
    </div>`;
  }
}


// ── Video Studio Logic ──────────────────────────────────────────────────────
let videoSelectedId = null;
let sceneEngine = null;
let voiceEnabled = true;

function renderVideoDocs() {
  const container = document.getElementById('video-doc-list');
  if(!container) return;
  container.innerHTML = allDocs.map(d => `
    <div class="selectable-doc-card ${videoSelectedId === d.document_id ? 'selected' : ''}" onclick="selectVideoDoc('${d.document_id}')">
      <div class="checkbox" style="border-radius:50%;"><i data-lucide="check"></i></div>
      <div class="doc-card-info">
        <div class="doc-card-title">${d.name}</div>
        <div class="doc-card-meta">${d.page_count||1} pages</div>
      </div>
    </div>
  `).join('');
  // Quality radio sync
  document.querySelectorAll('input[name="vq"]').forEach(r => {
    r.onchange = () => {
      document.querySelectorAll('.quality-opt').forEach(l => l.classList.remove('active'));
      r.closest('.quality-opt').classList.add('active');
    };
  });
  lucide.createIcons();
}

function selectVideoDoc(id) { videoSelectedId = id; renderVideoDocs(); }

// ── Video timeline state machine ──────────────────────────────────────────
const VID_STAGES = [
  { label: 'Initializing AI engine...',       sub: 'Preparing cinematic generation pipeline',   pct: 5  },
  { label: 'Reading document...',             sub: 'Scanning content and extracting knowledge', pct: 18 },
  { label: 'Extracting concepts...',          sub: 'Identifying key educational frameworks',    pct: 32 },
  { label: 'Building storyboard...',          sub: 'Crafting scene-by-scene narrative arc',     pct: 48 },
  { label: 'Creating narration...',           sub: 'Scripting voice commentary with AI',        pct: 62 },
  { label: 'Generating visuals...',           sub: 'Compositing educational graphics',          pct: 76 },
  { label: 'Rendering scenes...',            sub: 'Applying cinematic transitions',             pct: 88 },
  { label: 'Finalizing video...',            sub: 'Packaging your educational masterpiece',     pct: 96 },
];

let _vidStageTimer = null;
let _currentVidStage = 0;

function startVidTimeline() {
  _currentVidStage = 0;
  const stages = document.querySelectorAll('.vid-timeline-stage');
  stages.forEach(s => s.classList.remove('active', 'done'));

  function activateStage(idx) {
    if (idx >= VID_STAGES.length) return;
    stages.forEach(s => s.classList.remove('active'));
    if (idx > 0 && stages[idx - 1]) stages[idx - 1].classList.add('done');

    const cfg = VID_STAGES[idx];
    const statusText = document.getElementById('vid-status-text');
    const statusSub  = document.getElementById('vid-status-sub');
    const fillEl     = document.getElementById('vid-progress-fill');
    const pctEl      = document.getElementById('vid-progress-pct');

    if (statusText) { statusText.style.opacity = '0'; setTimeout(() => { statusText.textContent = cfg.label; statusText.style.transition = 'opacity 0.4s'; statusText.style.opacity = '1'; }, 200); }
    if (statusSub)  { statusSub.style.opacity  = '0'; setTimeout(() => { statusSub.textContent  = cfg.sub;   statusSub.style.transition  = 'opacity 0.4s'; statusSub.style.opacity  = '1'; }, 300); }
    if (fillEl) fillEl.style.width = cfg.pct + '%';
    if (pctEl)  pctEl.textContent = cfg.pct + '%';

    // Only activate timeline dot if within 7 stage dots
    if (idx < stages.length) stages[idx].classList.add('active');
  }

  activateStage(0);
  _vidStageTimer = setInterval(() => {
    _currentVidStage++;
    if (_currentVidStage < VID_STAGES.length) {
      activateStage(_currentVidStage);
    } else {
      clearInterval(_vidStageTimer);
    }
  }, 1800);
}

function stopVidTimeline(success = true) {
  clearInterval(_vidStageTimer);
  const stages = document.querySelectorAll('.vid-timeline-stage');
  if (success) {
    stages.forEach(s => { s.classList.remove('active'); s.classList.add('done'); });
    const fillEl = document.getElementById('vid-progress-fill');
    const pctEl  = document.getElementById('vid-progress-pct');
    if (fillEl) fillEl.style.width = '100%';
    if (pctEl)  pctEl.textContent  = '100%';
  }
}

async function generateVideo() {
  if (!videoSelectedId) return alert('Select a document first.');
  const topic = document.getElementById('video-topic').value.trim().replace(/@"[^"]*"\s*/g, '') || 'Complete Overview';
  const quality = document.querySelector('input[name="vq"]:checked')?.value || 'balanced';

  const btn = document.getElementById('btn-generate-video');
  if (btn.disabled) return;

  const ogContent = btn.innerHTML;
  btn.disabled = true;
  btn.classList.add('loading');
  btn.innerHTML = `<div class="sum-btn-content">
    <svg class="sum-btn-icon spin-slow" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
    </svg>
    <span class="sum-btn-text">Generating AI Video...</span>
  </div>`;
  lucide.createIcons();

  const processing     = document.getElementById('vid-processing');
  const playerContainer = document.getElementById('video-player-container');

  // Hide result, show cinematic processing overlay
  playerContainer.classList.add('hidden');
  processing.classList.remove('hidden');
  processing.classList.add('fade-in-up');
  lucide.createIcons();

  // Start the cinematic timeline animation
  startVidTimeline();

  try {
    const res = await fetch(`${API}/generate-video-script`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic, doc_id: videoSelectedId, user_id: USER_ID, quality })
    });
    const data = await res.json();

    if (!data.success || !data.scenes?.length) throw new Error(data.detail || 'No scenes generated');

    // Complete all stages
    stopVidTimeline(true);

    // Status text: complete
    const statusText = document.getElementById('vid-status-text');
    const statusSub  = document.getElementById('vid-status-sub');
    if (statusText) statusText.textContent = 'Video ready!';
    if (statusSub)  statusSub.textContent  = `${data.scenes.length} scenes · ~${data.estimated_duration}s`;

    await new Promise(r => setTimeout(r, 900));

    // Cinematic fade out processing overlay
    processing.classList.add('fade-out');
    await new Promise(r => setTimeout(r, 400));
    processing.classList.add('hidden');
    processing.classList.remove('fade-out', 'fade-in-up');

    // Reveal result panel
    playerContainer.classList.remove('hidden');
    playerContainer.style.opacity = '0';
    playerContainer.style.transform = 'translateY(24px)';
    requestAnimationFrame(() => {
      playerContainer.style.transition = 'all 0.7s cubic-bezier(0.2, 0.8, 0.2, 1)';
      playerContainer.style.opacity = '1';
      playerContainer.style.transform = 'translateY(0)';
    });

    // Update title
    const titleEl = document.getElementById('video-title-label');
    if (titleEl) titleEl.textContent = topic;

    // Init scene engine
    sceneEngine = new SceneEngine(data.scenes, data.topic, data.doc_name);
    sceneEngine.mount(document.getElementById('scene-stage'));
    lucide.createIcons();

  } catch(e) {
    stopVidTimeline(false);
    const statusText = document.getElementById('vid-status-text');
    if (statusText) { statusText.textContent = 'Generation failed'; statusText.style.color = '#ef4444'; }
    const statusSub = document.getElementById('vid-status-sub');
    if (statusSub) statusSub.textContent = e.message;
    console.error(e);
    await new Promise(r => setTimeout(r, 2500));
    processing.classList.add('hidden');
    processing.classList.remove('fade-in-up');
  } finally {
    btn.disabled = false;
    btn.classList.remove('loading');
    btn.innerHTML = ogContent;
    lucide.createIcons();
  }
}


// ── Global Video Player Controls ──
function vpTogglePlay() { if(sceneEngine) sceneEngine.togglePlay(); }
function vpRestart() { if(sceneEngine) sceneEngine.seek(0); }
function vpToggleCC() { 
  if(sceneEngine) sceneEngine.toggleCC(); 
  const btn = document.getElementById('btn-vp-cc');
  btn.classList.toggle('active');
}
function vpSetSpeed(speed) { 
  if(sceneEngine) sceneEngine.setSpeed(speed); 
  document.getElementById('btn-vp-speed').textContent = speed + 'x';
}
function vpToggleMute() {
  if(sceneEngine) sceneEngine.toggleMute();
  const btn = document.getElementById('btn-vp-volume');
  btn.innerHTML = sceneEngine.muted ? '<i data-lucide="volume-x"></i>' : '<i data-lucide="volume-2"></i>';
  lucide.createIcons();
}
function vpToggleFullscreen() {
  const container = document.getElementById('scene-player');
  if (!document.fullscreenElement) {
    if(container.requestFullscreen) container.requestFullscreen();
  } else {
    if(document.exitFullscreen) document.exitFullscreen();
  }
}

document.getElementById('video-scrubber-container').addEventListener('click', (e) => {
  if(!sceneEngine) return;
  const rect = e.currentTarget.getBoundingClientRect();
  const perc = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  sceneEngine.seek(perc * sceneEngine.totalDuration);
});

async function recordAndDownload() {
  alert("Exporting requires playing through the video. This feature is being updated for the new player engine.");
}

// ═══════════════════════════════════════════════════════
// ADVANCED SCENE ENGINE — React-Style Custom Video Player
// ═══════════════════════════════════════════════════════
class SceneEngine {
  constructor(scenes, topic, docName) {
    this.scenes = scenes;
    this.topic = topic;
    this.docName = docName;
    
    // Calculate accurate durations based on narration length
    let t = 0;
    this.scenes.forEach(s => {
      // 150 words/min = 2.5 words/sec -> 0.4 sec/word. Add 2 sec buffer.
      if (s.narration) {
        const wordCount = s.narration.split(/\s+/).length;
        s.duration = Math.max(s.duration || 7, Math.ceil(wordCount * 0.4) + 2);
      } else {
        s.duration = s.duration || 7;
      }
      s.startTime = t;
      t += s.duration;
      s.endTime = t;
      s.audio = null;
    });
    this.totalDuration = t;
    
    this.currentTime = 0;
    this.playbackRate = 1.0;
    this.paused = true;
    this.muted = false;
    this.showCC = true;
    
    this.currentSceneIndex = -1;
    this.lastFrameTime = performance.now();
    this.rafId = null;
    this.stage = document.getElementById('scene-stage');
    this.stage.innerHTML = '';
    
    // Preload Kokoro TTS Audio asynchronously
    this.scenes.forEach(s => {
      if(s.narration) {
        fetch(`${API}/api/tts`, {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({text: s.narration, speed: 1.0})
        })
        .then(res => res.blob())
        .then(blob => {
          s.audio = new Audio(URL.createObjectURL(blob));
          s.audio.preservesPitch = true;
          // If this is the currently playing scene, start audio immediately
          if (!this.paused && !this.muted && this.scenes[this.currentSceneIndex] === s) {
            s.audio.currentTime = (this.currentTime - s.startTime);
            s.audio.playbackRate = this.playbackRate;
            s.audio.play().catch(e => console.log('Audio autoplay blocked:', e));
          }
        }).catch(e => console.error('TTS error', e));
      }
    });
  }

  mount() {
    this.paused = false;
    this.lastFrameTime = performance.now();
    document.getElementById('btn-vp-play').innerHTML = '<i data-lucide="pause" style="fill:white;"></i>';
    lucide.createIcons();
    this._checkScene(true);
    this.rafId = requestAnimationFrame(this._loop.bind(this));
  }

  togglePlay() {
    this.paused = !this.paused;
    document.getElementById('btn-vp-play').innerHTML = this.paused ? '<i data-lucide="play" style="fill:white;"></i>' : '<i data-lucide="pause" style="fill:white;"></i>';
    lucide.createIcons();
    
    if(!this.paused) {
      this.lastFrameTime = performance.now();
      this.rafId = requestAnimationFrame(this._loop.bind(this));
    } else {
      cancelAnimationFrame(this.rafId);
    }
    
    this._syncAnimations();
    
    const s = this.scenes[this.currentSceneIndex];
    if(s && s.audio) {
      if(this.paused) s.audio.pause();
      else if(!this.muted) s.audio.play().catch(e=>console.log(e));
    }
  }

  setSpeed(speed) {
    this.playbackRate = speed;
    this.scenes.forEach(s => { if(s.audio) s.audio.playbackRate = speed; });
    this._syncAnimations();
  }

  toggleMute() {
    this.muted = !this.muted;
    this.scenes.forEach(s => { if(s.audio) s.audio.muted = this.muted; });
    const s = this.scenes[this.currentSceneIndex];
    if(s && s.audio && !this.paused) {
      if(this.muted) s.audio.pause();
      else s.audio.play().catch(e=>console.log(e));
    }
  }

  toggleCC() {
    this.showCC = !this.showCC;
    document.getElementById('subtitle-overlay').classList.toggle('hidden', !this.showCC);
  }

  seek(time) {
    this.currentTime = Math.max(0, Math.min(time, this.totalDuration));
    if(this.currentTime === this.totalDuration) this.currentTime = 0; // restart
    this._checkScene(true);
    if(this.paused) this.togglePlay();
  }

  _loop(now) {
    if(this.paused) return;
    const dt = (now - this.lastFrameTime) / 1000;
    this.lastFrameTime = now;
    
    this.currentTime += (dt * this.playbackRate);
    
    if (this.currentTime >= this.totalDuration) {
      this.currentTime = this.totalDuration;
      this.paused = true;
      document.getElementById('btn-vp-play').innerHTML = '<i data-lucide="rotate-ccw"></i>';
      lucide.createIcons();
    }
    
    this._updateUI();
    this._checkScene(false);
    
    if(!this.paused) {
      this.rafId = requestAnimationFrame(this._loop.bind(this));
    }
  }

  _updateUI() {
    const perc = (this.currentTime / this.totalDuration) * 100;
    document.getElementById('video-scrubber-fill').style.width = `${perc}%`;
    document.getElementById('video-scrubber-thumb').style.left = `${perc}%`;
    
    const fmt = (s) => `${Math.floor(s/60).toString().padStart(2,'0')}:${Math.floor(s%60).toString().padStart(2,'0')}`;
    document.getElementById('vp-time-display').textContent = `${fmt(this.currentTime)} / ${fmt(this.totalDuration)}`;
  }

  _checkScene(force = false) {
    let idx = this.scenes.findIndex(s => this.currentTime >= s.startTime && this.currentTime < s.endTime);
    if(idx === -1) idx = this.scenes.length - 1;
    if(this.currentTime >= this.totalDuration) idx = this.scenes.length - 1;
    
    if(idx !== this.currentSceneIndex || force) {
      // Stop old audio
      if(this.currentSceneIndex >= 0 && this.scenes[this.currentSceneIndex]?.audio) {
        this.scenes[this.currentSceneIndex].audio.pause();
      }
      
      this.currentSceneIndex = idx;
      const scene = this.scenes[idx];
      this._renderScene(scene);
      
      document.getElementById('vp-scene-title').textContent = scene.title || '';
      document.getElementById('subtitle-text').textContent = scene.narration || '';
      document.getElementById('subtitle-overlay').classList.toggle('hidden', !this.showCC || !scene.narration);
      
      // Play new audio
      if(!this.muted && scene.audio && !this.paused) {
        scene.audio.currentTime = (this.currentTime - scene.startTime);
        scene.audio.playbackRate = this.playbackRate;
        scene.audio.play().catch(e=>console.log(e));
      }
      
      this._syncAnimations();
    }
  }

  _syncAnimations() {
    const s = this.scenes[this.currentSceneIndex];
    if(!s) return;
    const localOffset = (this.currentTime - s.startTime) * 1000;
    this.stage.getAnimations({subtree: true}).forEach(anim => {
      anim.currentTime = localOffset;
      anim.playbackRate = this.paused ? 0 : this.playbackRate;
    });
  }

  _renderScene(scene) {
    const t = scene.type;
    const vd = scene.visual_data || {};
    if      (t === 'intro')   this._renderIntro(scene, vd);
    else if (t === 'concept') this._renderConcept(scene, vd);
    else if (t === 'diagram') this._renderDiagram(scene, vd);
    else if (t === 'flow')    this._renderFlow(scene, vd);
    else if (t === 'compare') this._renderCompare(scene, vd);
    else if (t === 'summary') this._renderSummary(scene, vd);
    else                      this._renderConcept(scene, vd);
  }

  _bg(type) {
    const bgs = {
      intro:   'linear-gradient(135deg, #0f172a 0%, #312e81 50%, #0f172a 100%)',
      concept: 'linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%)',
      diagram: 'linear-gradient(135deg, #0a0a1a 0%, #1a1040 100%)',
      flow:    'linear-gradient(135deg, #0f172a 0%, #064e3b 100%)',
      compare: 'linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%)',
      summary: 'linear-gradient(135deg, #0f172a 0%, #3730a3 100%)',
    };
    return bgs[type] || bgs.concept;
  }

  _wrap(html, type) {
    return `<div style="width:100%;height:100%;background:${this._bg(type)};position:relative;display:flex;flex-direction:column;justify-content:center;align-items:center;padding:40px;box-sizing:border-box;font-family:Inter,Arial,sans-serif;">${html}</div>`;
  }

  _renderIntro(scene, vd) {
    this.stage.innerHTML = this._wrap(`
      <div style="text-align:center;animation:sceneSlideIn 1s cubic-bezier(0.16, 1, 0.3, 1) both;">
        <div style="font-size:0.85rem;letter-spacing:3px;color:#818cf8;text-transform:uppercase;margin-bottom:16px;font-weight:600;">CogniDocs AI · Interactive Lesson</div>
        <h1 style="font-size:3.5rem;font-weight:800;color:#fff;margin:0 0 16px;line-height:1.15;text-shadow:0 0 40px rgba(99,102,241,0.5);">${scene.title}</h1>
        <div style="width:80px;height:4px;background:linear-gradient(90deg,#6366f1,#a78bfa);border-radius:2px;margin:0 auto 20px;"></div>
        <div style="font-size:1.1rem;color:#94a3b8;">📄 ${this.docName}</div>
        <div style="margin-top:32px;font-size:1.05rem;color:#6366f1;font-style:italic;animation:sceneFadeIn 1s ease 1s both;">"${vd.tagline || 'Master this concept'}"</div>
      </div>
      <div style="position:absolute;inset:0;pointer-events:none;overflow:hidden;">
        ${[...Array(6)].map((_,i) => `<div style="position:absolute;width:${80+i*60}px;height:${80+i*60}px;border:1px solid rgba(99,102,241,${0.15-i*0.02});border-radius:50%;top:50%;left:50%;transform:translate(-50%,-50%);animation:pulse-ring ${3+i*0.5}s ease-out ${i*0.4}s infinite;"></div>`).join('')}
      </div>`, 'intro');
  }

  _renderConcept(scene, vd) {
    const bullets = (vd.bullets || []).slice(0, 4);
    this.stage.innerHTML = this._wrap(`
      <div style="width:100%;max-width:840px;">
        <div style="font-size:0.8rem;color:#818cf8;letter-spacing:2px;margin-bottom:12px;font-weight:600;text-transform:uppercase;">KEY CONCEPT</div>
        <h2 style="font-size:2.4rem;color:#fff;margin:0 0 12px;animation:sceneSlideIn 0.8s cubic-bezier(0.16, 1, 0.3, 1) both;">${scene.title}</h2>
        <div style="height:3px;width:80px;background:linear-gradient(90deg,#6366f1,#a78bfa);border-radius:2px;margin-bottom:24px;"></div>
        ${vd.term ? `<div style="background:rgba(99,102,241,0.15);border:1px solid rgba(99,102,241,0.4);border-radius:12px;padding:20px 24px;margin-bottom:24px;animation:popIn 0.6s cubic-bezier(0.34, 1.56, 0.64, 1) 0.3s both;box-shadow: 0 10px 30px rgba(0,0,0,0.3);">
          <div style="font-size:1.6rem;font-weight:700;color:#a78bfa;margin-bottom:8px;">${vd.term}</div>
          <div style="font-size:1.05rem;color:#cbd5e1;line-height:1.6;">${vd.definition || ''}</div>
        </div>` : ''}
        <div style="display:flex;flex-direction:column;gap:14px;">
          ${bullets.map((b,i) => `
            <div style="display:flex;align-items:flex-start;gap:14px;animation:flowDown 0.6s ease ${0.6+i*0.8}s both;background:rgba(0,0,0,0.2);padding:12px;border-radius:8px;">
              <div style="width:32px;height:32px;background:rgba(99,102,241,0.3);border:1px solid #6366f1;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:0.9rem;font-weight:700;color:#a78bfa;flex-shrink:0;">${i+1}</div>
              <div style="color:#e2e8f0;font-size:1.05rem;line-height:1.5;padding-top:4px;">${b}</div>
            </div>`).join('')}
        </div>
      </div>`, 'concept');
  }

  _renderDiagram(scene, vd) {
    const nodes = vd.nodes || [];
    const edges = vd.edges || [];
    const W = 820, H = 420;
    const cols = Math.min(nodes.length, 3);
    const positions = nodes.map((n, i) => ({
      ...n,
      x: cols === 1 ? W/2 : 120 + (i % cols) * ((W - 240) / (cols - 1)),
      y: 100 + Math.floor(i / cols) * 160
    }));
    const posMap = Object.fromEntries(positions.map(p => [p.id, p]));

    const edgeSVG = edges.map((e, i) => {
      const s = posMap[e.from], t = posMap[e.to];
      if (!s || !t) return '';
      const mx = (s.x + t.x) / 2, my = (s.y + t.y) / 2 - 40;
      return `<g>
        <path d="M${s.x},${s.y} Q${mx},${my} ${t.x},${t.y}" stroke="#6366f1" stroke-width="3" fill="none" stroke-dasharray="300" stroke-dashoffset="300" style="animation:arrowGrow 2s ease ${2.5+i*3}s forwards;"/>
        ${e.label ? `<text x="${mx}" y="${my-10}" fill="#818cf8" font-size="13" font-weight="600" text-anchor="middle" font-family="Inter,Arial" opacity="0" style="animation:sceneFadeIn 0.8s ease ${3.5+i*3}s forwards;">${e.label}</text>` : ''}
        <polygon points="${t.x},${t.y} ${t.x-10},${t.y-16} ${t.x+10},${t.y-16}" fill="#6366f1" opacity="0" style="animation:sceneFadeIn 0.5s ease ${4.5+i*3}s forwards;"/>
      </g>`;
    }).join('');

    const nodeSVG = positions.map((n, i) => `
      <g transform="translate(${n.x},${n.y})">
        <g style="animation:popIn 0.8s cubic-bezier(0.34, 1.56, 0.64, 1) ${0.5+i*2.5}s both; transform-origin: 0 0;">
          <rect x="-80" y="-30" width="160" height="60" rx="12" fill="rgba(30,27,75,0.8)" stroke="#6366f1" stroke-width="2"/>
          <text y="6" fill="white" font-size="15" font-weight="600" text-anchor="middle" font-family="Inter,Arial">${n.label}</text>
        </g>
      </g>`).join('');

    this.stage.innerHTML = this._wrap(`
      <div style="width:100%;max-width:840px;">
        <div style="font-size:0.8rem;color:#818cf8;letter-spacing:2px;margin-bottom:8px;font-weight:600;">VISUAL DIAGRAM</div>
        <h2 style="font-size:1.8rem;color:#fff;margin:0 0 24px;">${scene.title}</h2>
        <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(99,102,241,0.25);border-radius:16px;padding:16px;overflow:hidden;box-shadow:inset 0 0 40px rgba(0,0,0,0.5);">
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;filter:drop-shadow(0 4px 8px rgba(0,0,0,0.3));">
            ${edgeSVG}${nodeSVG}
          </svg>
        </div>
      </div>`, 'diagram');
  }

  _renderFlow(scene, vd) {
    const steps = (vd.steps || []).slice(0, 5);
    this.stage.innerHTML = this._wrap(`
      <div style="width:100%;max-width:900px;">
        <div style="font-size:0.8rem;color:#34d399;letter-spacing:2px;margin-bottom:8px;font-weight:600;">STEP-BY-STEP PROCESS</div>
        <h2 style="font-size:2rem;color:#fff;margin:0 0 32px;">${scene.title}</h2>
        <div style="display:flex;align-items:flex-start;gap:0;flex-wrap:wrap;justify-content:center;">
          ${steps.map((s, i) => `
            <div style="display:flex;align-items:center;animation:flowDown 0.7s cubic-bezier(0.16, 1, 0.3, 1) ${0.5+i*1.5}s both;">
              <div style="text-align:center;width:140px;padding:16px 12px;background:rgba(6,78,59,0.4);border:1px solid rgba(52,211,153,0.3);border-radius:12px;box-shadow:0 10px 20px rgba(0,0,0,0.2);">
                <div style="font-size:2.2rem;margin-bottom:10px;">${s.icon || '🔹'}</div>
                <div style="font-size:0.85rem;font-weight:700;color:#34d399;text-transform:uppercase;margin-bottom:6px;">${s.title}</div>
                <div style="font-size:0.8rem;color:#a7f3d0;line-height:1.4;">${s.desc || ''}</div>
              </div>
              ${i < steps.length-1 ? `<div style="font-size:2rem;color:#10b981;margin:0 8px;flex-shrink:0;opacity:0;animation:sceneFadeIn 0.4s ease ${1.5+i*1.5}s forwards;">→</div>` : ''}
            </div>`).join('')}
        </div>
      </div>`, 'flow');
  }

  _renderCompare(scene, vd) {
    const L = vd.left || {}, R = vd.right || {};
    const lp = L.points || []; const rp = R.points || [];
    this.stage.innerHTML = this._wrap(`
      <div style="width:100%;max-width:840px;">
        <div style="font-size:0.8rem;color:#a78bfa;letter-spacing:2px;margin-bottom:8px;font-weight:600;">COMPARISON</div>
        <h2 style="font-size:2rem;color:#fff;margin:0 0 28px;text-align:center;">${scene.title}</h2>
        <div style="display:grid;grid-template-columns:1fr auto 1fr;gap:24px;align-items:stretch;">
          <div style="background:rgba(99,102,241,0.15);border:2px solid rgba(99,102,241,0.5);border-radius:16px;padding:24px;animation:sceneSlideIn 0.7s cubic-bezier(0.16, 1, 0.3, 1) 0.5s both;box-shadow:0 10px 30px rgba(0,0,0,0.3);">
            <div style="font-size:1.4rem;font-weight:800;color:#a78bfa;margin-bottom:16px;text-align:center;text-transform:uppercase;">${L.label || 'Option A'}</div>
            ${lp.map((p,i) => `<div style="font-size:0.95rem;color:#e2e8f0;margin-bottom:12px;display:flex;gap:10px;animation:sceneFadeIn 0.4s ease ${1.5+i*0.8}s both;"><span style="color:#818cf8;">✓</span><span>${p}</span></div>`).join('')}
          </div>
          <div style="font-size:2rem;font-weight:800;color:#475569;align-self:center;background:rgba(0,0,0,0.3);padding:16px;border-radius:50%;opacity:0;animation:popIn 0.5s ease 2s forwards;">VS</div>
          <div style="background:rgba(52,211,153,0.1);border:2px solid rgba(52,211,153,0.4);border-radius:16px;padding:24px;animation:sceneSlideIn 0.7s cubic-bezier(0.16, 1, 0.3, 1) 2.5s both;box-shadow:0 10px 30px rgba(0,0,0,0.3);">
            <div style="font-size:1.4rem;font-weight:800;color:#34d399;margin-bottom:16px;text-align:center;text-transform:uppercase;">${R.label || 'Option B'}</div>
            ${rp.map((p,i) => `<div style="font-size:0.95rem;color:#e2e8f0;margin-bottom:12px;display:flex;gap:10px;animation:sceneFadeIn 0.4s ease ${3.5+i*0.8}s both;"><span style="color:#10b981;">✓</span><span>${p}</span></div>`).join('')}
          </div>
        </div>
      </div>`, 'compare');
  }

  _renderSummary(scene, vd) {
    const pts = (vd.key_points || []).slice(0, 5);
    this.stage.innerHTML = this._wrap(`
      <div style="width:100%;max-width:760px;text-align:center;">
        <div style="font-size:3.5rem;margin-bottom:16px;animation:popIn 0.8s cubic-bezier(0.34, 1.56, 0.64, 1) both;">🎓</div>
        <h2 style="font-size:2.4rem;color:#fff;margin:0 0 12px;animation:sceneFadeIn 0.6s ease 0.4s both;">${scene.title}</h2>
        <div style="height:4px;width:80px;background:linear-gradient(90deg,#6366f1,#a78bfa);border-radius:2px;margin:0 auto 32px;opacity:0;animation:sceneFadeIn 0.6s ease 0.6s forwards;"></div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;text-align:left;">
          ${pts.map((p, i) => `
            <div style="background:rgba(99,102,241,0.15);border:1px solid rgba(99,102,241,0.3);border-radius:12px;padding:16px 20px;display:flex;gap:12px;align-items:flex-start;animation:popIn 0.6s cubic-bezier(0.34, 1.56, 0.64, 1) ${1.0+i*0.8}s both;box-shadow:0 8px 20px rgba(0,0,0,0.2);">
              <span style="color:#a78bfa;font-size:1.2rem;">★</span>
              <span style="font-size:1rem;color:#f8fafc;line-height:1.5;">${p}</span>
            </div>`).join('')}
        </div>
        <div style="margin-top:32px;font-size:0.9rem;color:#64748b;animation:sceneFadeIn 1s ease 4s both;">Generated by CogniDocs AI · Interactive Learning OS</div>
      </div>`, 'summary');
  }
}


// ── PDF Viewer & Resizing ───────────────────────────────────────────────────


function showDocument(docId, pageNum) {
  currentDocId = docId;
  const pane = document.getElementById('pdf-sidebar');
  pane.classList.remove('hidden');
  const title = document.getElementById('pdf-modal-title');
  const doc = allDocs.find(d => d.document_id === docId);
  title.textContent = (doc ? doc.name : 'Document') + ' - Page ' + pageNum;

  const container = document.getElementById('pdf-page-container');
  const img = new Image();
  img.id = 'pdf-active-image';
  img.src = `${API}/document/${docId}/page/${pageNum}?user_id=${USER_ID}`;
  img.style.cssText = 'max-width: 100%; height: auto; display: block; border-radius: 4px; transform-origin: top center; transition: transform 0.2s; position: relative; z-index: 1;';
  
  // Add a fake "highlight" flash effect for Phase 4 Show Me Where
  const highlightOverlay = document.createElement('div');
  highlightOverlay.style.cssText = 'position: absolute; top: 20%; left: 10%; width: 80%; height: 30%; background: rgba(250, 204, 21, 0.3); border: 2px solid rgba(250, 204, 21, 0.8); border-radius: 8px; z-index: 2; pointer-events: none; animation: flashHighlight 1.5s ease-out; opacity: 0;';
  
  img.onload = () => {
    container.scrollTop = 0;
  };
  container.innerHTML = '';
  
  const wrapper = document.createElement('div');
  wrapper.style.position = 'relative';
  wrapper.style.display = 'inline-block';
  wrapper.style.width = '100%';
  
  wrapper.appendChild(img);
  wrapper.appendChild(highlightOverlay);
  container.appendChild(wrapper);
  
  currentZoom = 1.0;
  updateZoomLabel();
  applyZoom();
  renderThumbnails(docId, doc?.page_count || 1, pageNum);
}

function renderThumbnails(docId, pageCount, activePage) {
  const container = document.getElementById('pdf-thumbnails');
  // keep resizer intact
  const resizer = document.getElementById('thumb-resizer');
  container.innerHTML = '';
  if(resizer) container.appendChild(resizer);
  
  for(let i=1; i<=pageCount; i++) {
    const d = document.createElement('div');
    d.className = `thumb ${i === activePage ? 'active' : ''}`;
    d.onclick = () => showDocument(docId, i);
    const img = new Image();
    img.src = `${API}/document/${docId}/page/${i}?user_id=${USER_ID}`;
    d.appendChild(img);
    const pageNum = document.createElement('div');
    pageNum.className = 'page-num';
    pageNum.textContent = i;
    d.appendChild(pageNum);
    container.appendChild(d);
  }
}

function changePdfZoom(delta) {
  currentZoom = Math.max(0.5, Math.min(currentZoom + delta, 3.0));
  updateZoomLabel();
  applyZoom();
}
function updateZoomLabel() {
  const lbl = document.getElementById('zoom-label');
  if(lbl) lbl.textContent = Math.round(currentZoom * 100) + '%';
}
function applyZoom() {
  const img = document.getElementById('pdf-active-image');
  if(img) {
    img.style.transform = `scale(${currentZoom})`;
    img.style.transformOrigin = 'top center';
  }
}

function closePdfModal() {
  document.getElementById('pdf-sidebar').classList.add('hidden');
}

function setupResizers() {
  const pdfSidebar = document.getElementById('pdf-sidebar');
  const pdfResizer = document.getElementById('pdf-resizer');
  const thumbSidebar = document.getElementById('pdf-thumbnails');
  const thumbResizer = document.getElementById('thumb-resizer');

  // Main PDF Pane Resizer
  let isResizingPdf = false, startPdfX, startPdfW;
  if(pdfResizer) {
    pdfResizer.addEventListener('mousedown', e => {
      isResizingPdf = true; startPdfX = e.clientX; 
      startPdfW = parseInt(getComputedStyle(pdfSidebar).width, 10);
      document.body.style.cursor = 'ew-resize';
      pdfResizer.classList.add('active');
    });
  }

  // Thumbnails Resizer
  let isResizingThumb = false, startThumbX, startThumbW;
  if(thumbResizer) {
    thumbResizer.addEventListener('mousedown', e => {
      isResizingThumb = true; startThumbX = e.clientX;
      startThumbW = parseInt(getComputedStyle(thumbSidebar).width, 10);
      document.body.style.cursor = 'ew-resize';
      thumbResizer.classList.add('active');
      e.stopPropagation();
    });
  }

  window.addEventListener('mousemove', e => {
    if (isResizingPdf) {
      const newW = startPdfW - (e.clientX - startPdfX); // dragging left increases width
      if (newW > 300 && newW < window.innerWidth * 0.8) {
        pdfSidebar.style.width = newW + 'px';
      }
    }
    if (isResizingThumb) {
      const newW = startThumbW + (e.clientX - startThumbX); // dragging right increases width
      if (newW > 40 && newW < 250) {
        thumbSidebar.style.width = newW + 'px';
      }
    }
  });

  window.addEventListener('mouseup', () => {
    isResizingPdf = false;
    isResizingThumb = false;
    document.body.style.cursor = '';
    if(pdfResizer) pdfResizer.classList.remove('active');
    if(thumbResizer) thumbResizer.classList.remove('active');
  });
}

// ── Utils ───────────────────────────────────────────────────────────────────
function escHtml(str) { return String(str).replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
function renderMarkdown(md, sources = []) {
  if (!md) return '';
  try {
    // Strip broken inline markdown images (like ![caption](path)) and raw HTML img tags
    let cleanMd = md.replace(/!\[.*?\]\(.*?\)/g, '');
    cleanMd = cleanMd.replace(/<img[^>]*>/gi, '');
    
    let rendered = marked.parse(cleanMd);
    
    // Replace [1], [2], etc with clickable badges if sources exist
    if (sources && sources.length) {
      rendered = rendered.replace(/\[(\d+)\]/g, (match, num) => {
        const idx = parseInt(num) - 1;
        if (sources[idx]) {
          const s = sources[idx];
          return `<span class="citation-badge" onclick="showDocument('${s.doc_id}', ${s.page_number})">${num}</span>`;
        }
        return match;
      });
    }
    
    return rendered;
  } catch (e) {
    return '<p>' + escHtml(md) + '</p>';
  }
}

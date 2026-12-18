const USER_ID = 'demo_user';

const els = {
  fileInput: document.getElementById('fileInput'),
  uploadZone: document.getElementById('uploadZone'),
  uploadStatus: document.getElementById('uploadStatus'),
  docList: document.getElementById('docList'),
  docCount: document.getElementById('docCount'),
  conversationList: document.getElementById('conversationList'),
  conversationCount: document.getElementById('conversationCount'),
  newThreadBtn: document.getElementById('newThreadBtn'),
  messages: document.getElementById('messages'),
  welcome: document.getElementById('welcome'),
  questionInput: document.getElementById('questionInput'),
  sendBtn: document.getElementById('sendBtn'),
  stopBtn: document.getElementById('stopBtn'),
  toast: document.getElementById('toast'),
  threadChip: document.getElementById('threadChip'),
  milvusDot: document.getElementById('milvusDot'),
  ollamaDot: document.getElementById('ollamaDot'),
  modelName: document.getElementById('modelName'),
  serviceStatus: document.getElementById('serviceStatus'),
};

const ALLOWED_EXTS = ['.txt', '.md', '.docx', '.pdf'];
const MAX_FILE_SIZE = 10 * 1024 * 1024;

const state = {
  userId: USER_ID,
  threadId: createThreadId(),
  conversations: [],
  streaming: false,
  abortController: null,
};

const TOOL_DONE_LABELS = {
  local_search: '已检索本地知识库',
  web_search: '已联网检索',
  memory: '已更新长期记忆',
};

let toastTimer = null;

/* ================= 基础工具函数 ================= */
function createThreadId() {
  if (window.crypto && typeof window.crypto.randomUUID === 'function') {
    return window.crypto.randomUUID();
  }
  return 't-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10);
}

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[ch]));
}

function inlineFormat(text) {
  return text
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>');
}

function formatAnswer(raw) {
  const lines = escapeHtml(raw || '').split('\n');
  const html = lines.map((line) => {
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    if (heading) {
      return `<div class="answer-h">${inlineFormat(heading[1])}</div>`;
    }
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    if (bullet) {
      return `<div class="answer-li">• ${inlineFormat(bullet[1])}</div>`;
    }
    if (!line.trim()) {
      return '<div class="answer-gap"></div>';
    }
    return `<div class="answer-line">${inlineFormat(line)}</div>`;
  });
  return html.join('');
}

function formatTime(seconds) {
  if (!seconds) return '';
  const date = new Date(seconds * 1000);
  const pad = (value) => String(value).padStart(2, '0');
  const now = new Date();
  const day = pad(date.getMonth() + 1) + '-' + pad(date.getDate());
  const time = pad(date.getHours()) + ':' + pad(date.getMinutes());
  return date.getFullYear() === now.getFullYear()
    ? day + ' ' + time
    : date.getFullYear() + '-' + day;
}

function showToast(message, type = 'info') {
  clearTimeout(toastTimer);
  els.toast.textContent = message;
  els.toast.className = 'toast ' + type;
  els.toast.hidden = false;
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 3200);
}

function updateThreadChip() {
  els.threadChip.textContent = '会话：' + state.threadId.slice(0, 8);
  els.threadChip.title = 'thread_id：' + state.threadId;
}

function setUploadStatus(text, type = 'info') {
  if (!text) {
    els.uploadStatus.hidden = true;
    return;
  }
  els.uploadStatus.textContent = text;
  els.uploadStatus.className = 'status-line ' + type;
  els.uploadStatus.hidden = false;
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function autoResizeInput() {
  els.questionInput.style.height = 'auto';
  els.questionInput.style.height = Math.min(els.questionInput.scrollHeight, 140) + 'px';
}

async function readJson(response) {
  try {
    return await response.json();
  } catch (error) {
    throw new Error('服务返回格式异常（HTTP ' + response.status + '）');
  }
}

/* ================= 知识库：上传 / 列表 / 删除 ================= */
async function refreshDocs() {
  try {
    const response = await fetch('/api/documents', { cache: 'no-store' });
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error(result.message || '获取文档列表失败');
    }
    renderDocs(result.data || []);
  } catch (error) {
    els.docList.innerHTML = '';
    const item = document.createElement('li');
    item.className = 'doc-empty';
    item.textContent = '文档列表加载失败：' + error.message;
    els.docList.appendChild(item);
  }
}

function renderDocs(docs) {
  els.docCount.textContent = docs.length + ' 篇';
  els.docList.innerHTML = '';
  if (!docs.length) {
    const empty = document.createElement('li');
    empty.className = 'doc-empty';
    empty.textContent = '暂无文档';
    els.docList.appendChild(empty);
    return;
  }
  docs.forEach((doc) => {
    const item = document.createElement('li');
    item.className = 'doc-item';

    const main = document.createElement('div');
    main.className = 'doc-main';

    const name = document.createElement('div');
    name.className = 'doc-name';
    name.textContent = doc.source || '未命名文档';
    name.title = doc.source || '';

    const meta = document.createElement('div');
    meta.className = 'doc-meta';
    const typeLabel = doc.doc_type === 'web' ? '网页' : '文件';
    meta.textContent = typeLabel + ' · ' + doc.chunk_count + ' 个分块';

    main.appendChild(name);
    main.appendChild(meta);

    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'doc-delete';
    deleteBtn.textContent = '删除';
    deleteBtn.title = '从知识库删除该文档';
    deleteBtn.addEventListener('click', () => deleteDoc(doc.md5, deleteBtn));

    item.appendChild(main);
    item.appendChild(deleteBtn);
    els.docList.appendChild(item);
  });
}

async function deleteDoc(md5, button) {
  if (!md5) return;
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = '删除中…';
  try {
    const response = await fetch('/api/documents/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ md5 }),
    });
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error(result.message || '删除失败');
    }
    showToast('文档已删除', 'success');
    await refreshDocs();
    await checkHealth();
  } catch (error) {
    showToast(error.message || '删除失败', 'error');
    button.disabled = false;
    button.textContent = originalText;
  }
}

async function uploadFile(file) {
  if (!file) return;

  const dotIndex = file.name.lastIndexOf('.');
  const ext = dotIndex >= 0 ? file.name.slice(dotIndex).toLowerCase() : '';
  if (!ALLOWED_EXTS.includes(ext)) {
    setUploadStatus('仅支持 txt / md / docx / pdf 文件', 'error');
    showToast('不支持的文件类型：' + (ext || '未知'), 'error');
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    setUploadStatus('文件超过 10MB 限制', 'error');
    showToast('文件过大，最大支持 10MB', 'error');
    return;
  }

  els.uploadZone.classList.add('is-busy');
  els.fileInput.disabled = true;
  setUploadStatus('正在上传并解析：' + file.name + ' …', 'info');

  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await fetch('/api/documents/upload', {
      method: 'POST',
      body: formData,
    });
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error(result.message || '上传失败');
    }
    const data = result.data || {};
    setUploadStatus(
      '已入库：' + data.filename + '（' + data.chunk_count + ' 个分块）',
      'success'
    );
    showToast('文档已加入知识库', 'success');
    await refreshDocs();
    await checkHealth();
  } catch (error) {
    const message = error.message || '上传失败，请稍后重试';
    setUploadStatus(message, 'error');
    showToast(message, 'error');
  } finally {
    els.fileInput.value = '';
    els.fileInput.disabled = false;
    els.uploadZone.classList.remove('is-busy');
  }
}

/* ================= 健康检查 ================= */
async function checkHealth() {
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error('健康检查失败');
    }
    const data = result.data || {};
    els.milvusDot.className = 'dot ' + (data.milvus ? 'ok' : 'bad');
    els.ollamaDot.className = 'dot ' + (data.ollama ? 'ok' : 'bad');
    els.modelName.textContent = data.model || 'Ollama';
    els.serviceStatus.title =
      'Milvus：' + (data.milvus ? '正常' : '不可用') +
      ' ｜ Ollama 模型 ' + data.model + '：' + (data.ollama ? '正常' : '不可用') +
      ' ｜ 知识库分块：' + data.chunk_count;
  } catch (error) {
    els.milvusDot.className = 'dot bad';
    els.ollamaDot.className = 'dot bad';
    els.serviceStatus.title = '服务状态检查失败：' + error.message;
  }
}

/* ================= 历史会话：列表 / 加载 / 删除 ================= */
async function refreshConversations() {
  try {
    const params = new URLSearchParams({ user_id: state.userId });
    const response = await fetch('/api/conversations?' + params.toString(), { cache: 'no-store' });
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error(result.message || '会话列表加载失败');
    }
    state.conversations = result.data || [];
    renderConversations();
  } catch (error) {
    state.conversations = [];
    els.conversationList.innerHTML = '';
    const empty = document.createElement('li');
    empty.className = 'conversation-empty';
    empty.textContent = '会话列表加载失败';
    els.conversationList.appendChild(empty);
  }
}

function renderConversations() {
  const items = state.conversations || [];
  els.conversationCount.textContent = items.length + ' 个';
  els.conversationList.innerHTML = '';
  if (!items.length) {
    const empty = document.createElement('li');
    empty.className = 'conversation-empty';
    empty.textContent = '暂无历史会话';
    els.conversationList.appendChild(empty);
    return;
  }
  items.forEach((conversation) => {
    const item = document.createElement('li');
    item.className = 'conversation-item' +
      (conversation.thread_id === state.threadId ? ' is-active' : '');

    const openBtn = document.createElement('button');
    openBtn.type = 'button';
    openBtn.className = 'conversation-main';

    const title = document.createElement('span');
    title.className = 'conversation-title';
    title.textContent = conversation.title || '新会话';
    title.title = conversation.title || '';

    const meta = document.createElement('span');
    meta.className = 'conversation-meta';
    meta.textContent = formatTime(conversation.updated_at);

    openBtn.appendChild(title);
    openBtn.appendChild(meta);
    openBtn.addEventListener('click', () => selectConversation(conversation.thread_id));

    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'conversation-delete';
    deleteBtn.textContent = '×';
    deleteBtn.title = '删除该会话';
    deleteBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      deleteConversation(conversation.thread_id, deleteBtn);
    });

    item.appendChild(openBtn);
    item.appendChild(deleteBtn);
    els.conversationList.appendChild(item);
  });
}

async function selectConversation(threadId) {
  if (state.streaming) {
    stopGeneration();
  }
  try {
    const params = new URLSearchParams({ user_id: state.userId });
    const response = await fetch(
      '/api/conversations/' + encodeURIComponent(threadId) + '?' + params.toString()
    );
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error(result.message || '加载会话失败');
    }
    const conversation = result.data || {};
    state.threadId = conversation.thread_id || threadId;
    updateThreadChip();
    renderConversationMessages(conversation.messages || []);
    renderConversations();
  } catch (error) {
    showToast(error.message || '加载会话失败', 'error');
    await refreshConversations();
  }
}

async function deleteConversation(threadId, button) {
  if (!threadId) return;
  button.disabled = true;
  try {
    const response = await fetch('/api/conversations/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: state.userId, thread_id: threadId }),
    });
    const result = await readJson(response);
    if (!response.ok || result.code !== 0) {
      throw new Error(result.message || '删除会话失败');
    }
    if (threadId === state.threadId) {
      startNewThread();
    }
    await refreshConversations();
  } catch (error) {
    button.disabled = false;
    showToast(error.message || '删除会话失败', 'error');
  }
}

function renderConversationMessages(messages) {
  els.messages.querySelectorAll('.message-row').forEach((node) => node.remove());
  if (!messages.length) {
    els.welcome.hidden = false;
    return;
  }
  els.welcome.hidden = true;
  messages.forEach((item) => {
    if (item.role === 'user') {
      appendUserMessage(item.content || '');
      return;
    }
    const msg = createAssistantMessage();
    (item.tools || []).forEach((name) => addDoneToolChip(msg, name));
    appendAssistantText(msg, item.content || '');
    renderSources(msg, item.sources || []);
  });
  scrollToBottom();
}

/* ================= 会话与消息渲染 ================= */
function hideWelcome() {
  els.welcome.hidden = true;
}

function appendUserMessage(text) {
  const row = document.createElement('div');
  row.className = 'message-row user';
  const bubble = document.createElement('div');
  bubble.className = 'bubble user-bubble';
  bubble.textContent = text;
  row.appendChild(bubble);
  els.messages.appendChild(row);
  scrollToBottom();
}

function createAssistantMessage() {
  const row = document.createElement('div');
  row.className = 'message-row assistant';

  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = '研';

  const body = document.createElement('div');
  body.className = 'assistant-body';

  const tools = document.createElement('div');
  tools.className = 'tool-list';

  const content = document.createElement('div');
  content.className = 'bubble assistant-bubble is-thinking';
  content.innerHTML = '<span class="thinking-dots"><span></span><span></span><span></span></span><span class="thinking-text">正在处理</span>';

  const sources = document.createElement('div');
  sources.className = 'sources';
  sources.hidden = true;

  body.appendChild(tools);
  body.appendChild(content);
  body.appendChild(sources);
  row.appendChild(avatar);
  row.appendChild(body);
  els.messages.appendChild(row);
  scrollToBottom();

  return {
    row,
    tools,
    content,
    sources,
    rawText: '',
    hasError: false,
    pendingChips: {},
  };
}

function appendAssistantText(msg, text) {
  msg.rawText += text;
  msg.content.classList.remove('is-thinking');
  msg.content.innerHTML = formatAnswer(msg.rawText);
  scrollToBottom();
}

function addDoneToolChip(msg, name) {
  const chip = document.createElement('div');
  chip.className = 'tool-chip is-done';
  chip.dataset.name = name;

  const check = document.createElement('span');
  check.className = 'tool-check';
  check.textContent = '✓';

  const text = document.createElement('span');
  text.className = 'tool-text';
  text.textContent = TOOL_DONE_LABELS[name] || ('已完成 ' + name);

  chip.appendChild(check);
  chip.appendChild(text);
  msg.tools.appendChild(chip);
}

function addToolChip(msg, name, label) {
  const existing = Array.from(msg.tools.children).find((node) => node.dataset.name === name);
  if (existing) return;
  const chip = document.createElement('div');
  chip.className = 'tool-chip is-running';
  chip.dataset.name = name;

  const spinner = document.createElement('span');
  spinner.className = 'tool-spinner';

  const text = document.createElement('span');
  text.className = 'tool-text';
  text.textContent = label || ('正在调用 ' + name + '…');

  chip.appendChild(spinner);
  chip.appendChild(text);
  msg.tools.appendChild(chip);

  if (!msg.pendingChips[name]) {
    msg.pendingChips[name] = [];
  }
  msg.pendingChips[name].push(chip);
  scrollToBottom();
}

function markToolDone(msg, name, summary) {
  const queue = msg.pendingChips[name] || [];
  const chip = queue.shift();
  if (!chip) return;

  chip.classList.remove('is-running');
  chip.classList.add('is-done');
  chip.title = summary || '';

  const text = document.createElement('span');
  text.className = 'tool-text';
  text.textContent = TOOL_DONE_LABELS[name] || ('已完成 ' + name);

  const check = document.createElement('span');
  check.className = 'tool-check';
  check.textContent = '✓';

  chip.replaceChildren(check, text);
  scrollToBottom();
}

function renderSources(msg, items) {
  msg.sources.innerHTML = '';
  if (!items || !items.length) {
    msg.sources.hidden = true;
    return;
  }
  const label = document.createElement('span');
  label.className = 'sources-label';
  label.textContent = '参考来源';
  msg.sources.appendChild(label);

  items.forEach((item, index) => {
    const source = item.source || '';
    let node;
    if (/^https?:\/\//.test(source)) {
      node = document.createElement('a');
      node.href = source;
      node.target = '_blank';
      node.rel = 'noopener noreferrer';
      node.textContent = '[' + (index + 1) + '] ' + shortenUrl(source);
    } else {
      node = document.createElement('span');
      node.textContent = '[' + (index + 1) + '] ' + source;
    }
    node.className = 'source-chip';
    node.title = source;
    msg.sources.appendChild(node);
  });
  msg.sources.hidden = false;
}

function shortenUrl(url) {
  return url.length > 46 ? url.slice(0, 44) + '…' : url;
}

function appendAssistantError(msg, text) {
  msg.hasError = true;
  msg.content.classList.remove('is-thinking');
  const answerHtml = msg.rawText ? formatAnswer(msg.rawText) : '';
  const note = document.createElement('div');
  note.className = 'error-note';
  note.textContent = text;
  msg.content.innerHTML = answerHtml;
  msg.content.appendChild(note);
  scrollToBottom();
}

function finalizeStopped(msg) {
  msg.content.classList.remove('is-thinking');
  if (!msg.rawText) {
    const note = document.createElement('div');
    note.className = 'stop-note';
    note.textContent = '已停止生成';
    msg.content.innerHTML = '';
    msg.content.appendChild(note);
  } else {
    const note = document.createElement('div');
    note.className = 'stop-note';
    note.textContent = '已停止生成';
    msg.content.appendChild(note);
  }
}

/* ================= SSE 解析与提问 ================= */
function parseSseBlock(rawBlock) {
  const lines = rawBlock.split('\n');
  let eventName = 'message';
  const dataLines = [];
  lines.forEach((line) => {
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim());
    }
  });
  if (!dataLines.length) return null;
  let data = {};
  try {
    data = JSON.parse(dataLines.join('\n'));
  } catch (error) {
    return null;
  }
  return { event: eventName, data };
}

function handleSseEvent(eventName, data, msg) {
  switch (eventName) {
    case 'tool_start':
      msg.content.classList.add('is-thinking');
      addToolChip(msg, data.name, data.label);
      return 'tool';
    case 'tool_end':
      markToolDone(msg, data.name, data.summary);
      return 'tool';
    case 'token':
      appendAssistantText(msg, data.content || '');
      return 'token';
    case 'sources':
      renderSources(msg, data.items || []);
      return 'sources';
    case 'done':
      if (data.answer) {
        msg.rawText = data.answer;
        msg.content.classList.remove('is-thinking');
        msg.content.innerHTML = formatAnswer(msg.rawText);
      }
      scrollToBottom();
      return 'done';
    case 'error':
      appendAssistantError(msg, data.message || '服务暂时不可用，请稍后重试。');
      return 'error';
    default:
      return 'ignore';
  }
}

function setStreaming(streaming) {
  state.streaming = streaming;
  els.sendBtn.disabled = streaming;
  els.sendBtn.hidden = streaming;
  els.stopBtn.hidden = !streaming;
  els.messages.classList.toggle('is-streaming', streaming);
}

async function askQuestion(question) {
  const trimmed = (question || '').trim();
  if (!trimmed || state.streaming) return;

  hideWelcome();
  els.questionInput.value = '';
  autoResizeInput();
  appendUserMessage(trimmed);
  const msg = createAssistantMessage();

  setStreaming(true);
  const controller = new AbortController();
  state.abortController = controller;
  let finished = false;

  try {
    const response = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: trimmed,
        user_id: state.userId,
        thread_id: state.threadId,
      }),
      signal: controller.signal,
    });

    if (!response.ok || !response.body) {
      let message = '请求失败（HTTP ' + response.status + '）';
      try {
        const result = await response.json();
        if (result && result.message) message = result.message;
      } catch (error) {
        // 忽略解析失败，使用默认提示
      }
      throw new Error(message);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf('\n\n');
      while (boundary !== -1) {
        const rawEvent = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const parsed = parseSseBlock(rawEvent);
        if (parsed) {
          const outcome = handleSseEvent(parsed.event, parsed.data, msg);
          if (outcome === 'done' || outcome === 'error') {
            finished = true;
          }
        }
        boundary = buffer.indexOf('\n\n');
      }
    }

    if (!finished && !controller.signal.aborted) {
      appendAssistantError(msg, '连接意外中断，请重试。');
    }
  } catch (error) {
    if (error.name === 'AbortError') {
      finalizeStopped(msg);
    } else {
      appendAssistantError(msg, error.message || '请求失败，请稍后重试。');
    }
  } finally {
    state.abortController = null;
    setStreaming(false);
    if (!msg.rawText && !msg.hasError) {
      const note = msg.content.querySelector('.stop-note');
      if (!note) {
        appendAssistantError(msg, '未收到回答，请重试。');
      }
    }
    scrollToBottom();
    if (finished && !controller.signal.aborted) {
      await refreshConversations();
    }
  }
}

function stopGeneration() {
  if (state.abortController) {
    state.abortController.abort();
  }
}

function startNewThread() {
  if (state.streaming) {
    stopGeneration();
  }
  state.threadId = createThreadId();
  updateThreadChip();
  els.messages.querySelectorAll('.message-row').forEach((node) => node.remove());
  els.welcome.hidden = false;
  els.questionInput.value = '';
  autoResizeInput();
  renderConversations();
  els.questionInput.focus();
}

/* ================= 事件绑定与初始化 ================= */
function bindEvents() {
  els.sendBtn.addEventListener('click', () => askQuestion(els.questionInput.value));
  els.stopBtn.addEventListener('click', stopGeneration);
  els.newThreadBtn.addEventListener('click', startNewThread);

  els.questionInput.addEventListener('input', autoResizeInput);
  els.questionInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      askQuestion(els.questionInput.value);
    }
  });

  els.fileInput.addEventListener('change', () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (file) uploadFile(file);
  });

  ['dragenter', 'dragover'].forEach((name) => {
    els.uploadZone.addEventListener(name, (event) => {
      event.preventDefault();
      els.uploadZone.classList.add('is-dragover');
    });
  });
  ['dragleave', 'drop'].forEach((name) => {
    els.uploadZone.addEventListener(name, (event) => {
      event.preventDefault();
      els.uploadZone.classList.remove('is-dragover');
    });
  });
  els.uploadZone.addEventListener('drop', (event) => {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files[0]) uploadFile(files[0]);
  });
}

function init() {
  updateThreadChip();
  bindEvents();
  refreshDocs();
  checkHealth();
  refreshConversations();
  autoResizeInput();
}

init();

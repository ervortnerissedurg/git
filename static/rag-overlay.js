(function () {
  const STATE_KEY = "inkstone-rag-options-v1";
  const DEFAULT_OPTIONS = {
    enabled: true,
    profile: true,
    path: true,
    content: true,
    tutor: true,
    assessment: true,
  };
  const ENDPOINT_MODULES = [
    { pattern: "/api/profile/", module: "profile" },
    { pattern: "/api/path/", module: "path" },
    { pattern: "/api/content/", module: "content" },
    { pattern: "/api/tutor/", module: "tutor" },
    { pattern: "/api/assessment/", module: "assessment" },
  ];

  let statusCache = null;

  function loadOptions() {
    try {
      return Object.assign({}, DEFAULT_OPTIONS, JSON.parse(localStorage.getItem(STATE_KEY) || "{}"));
    } catch (_) {
      return Object.assign({}, DEFAULT_OPTIONS);
    }
  }

  function saveOptions(options) {
    localStorage.setItem(STATE_KEY, JSON.stringify(options));
  }

  function requestModule(url) {
    const raw = typeof url === "string" ? url : (url && url.url) || "";
    const path = raw.startsWith("http") ? new URL(raw).pathname : raw;
    const hit = ENDPOINT_MODULES.find((item) => path.includes(item.pattern));
    return hit ? hit.module : "";
  }

  function patchFetch() {
    if (window.__inkstoneRagFetchPatched) return;
    window.__inkstoneRagFetchPatched = true;
    const originalFetch = window.fetch.bind(window);
    window.fetch = function (input, init) {
      const moduleName = requestModule(input);
      if (!moduleName) return originalFetch(input, init);

      const options = loadOptions();
      const nextInit = Object.assign({}, init || {});
      const method = (nextInit.method || "GET").toUpperCase();
      if (method === "GET") return originalFetch(input, init);

      const headers = new Headers(nextInit.headers || {});
      let bodyData = {};
      if (typeof nextInit.body === "string" && nextInit.body.trim()) {
        try {
          bodyData = JSON.parse(nextInit.body);
        } catch (_) {
          return originalFetch(input, init);
        }
      } else if (!nextInit.body) {
        bodyData = {};
      } else {
        return originalFetch(input, init);
      }

      bodyData.rag_options = options;
      headers.set("Content-Type", "application/json");
      nextInit.headers = headers;
      nextInit.body = JSON.stringify(bodyData);
      return originalFetch(input, nextInit);
    };
  }

  function createPanel() {
    if (document.getElementById("inkstone-rag-button")) return;
    const button = document.createElement("button");
    button.id = "inkstone-rag-button";
    button.type = "button";
    button.textContent = "知识库";

    const panel = document.createElement("section");
    panel.id = "inkstone-rag-panel";
    panel.innerHTML = `
      <div class="inkstone-rag-head">
        <div>
          <h2>知识库 / RAG</h2>
          <div class="inkstone-rag-muted">上传资料后，模型会按下方开关在对应模块中引用知识库。</div>
        </div>
        <button class="inkstone-rag-close" type="button" title="关闭">×</button>
      </div>
      <div class="inkstone-rag-body">
        <div class="inkstone-rag-upload">
          <input id="inkstone-rag-files" type="file" multiple accept=".pdf,.md,.markdown,.txt,.doc,.docx">
          <div class="inkstone-rag-actions">
            <button class="inkstone-rag-action primary" id="inkstone-rag-upload" type="button">上传到知识库</button>
            <button class="inkstone-rag-action" id="inkstone-rag-refresh" type="button">刷新状态</button>
            <button class="inkstone-rag-action danger" id="inkstone-rag-clear" type="button">清空知识库</button>
          </div>
        </div>

        <div class="inkstone-rag-muted">模块开关</div>
        <div class="inkstone-rag-switches">
          ${switchHtml("enabled", "总开关")}
          ${switchHtml("profile", "画像构建")}
          ${switchHtml("path", "学习路径")}
          ${switchHtml("content", "内容生成")}
          ${switchHtml("tutor", "智能辅导")}
          ${switchHtml("assessment", "能力评估")}
        </div>

        <div class="inkstone-rag-status" id="inkstone-rag-status">正在读取知识库状态...</div>
        <div id="inkstone-rag-files-list"></div>
      </div>
    `;

    document.body.appendChild(button);
    document.body.appendChild(panel);

    button.addEventListener("click", () => {
      panel.classList.toggle("open");
      refreshStatus();
    });
    panel.querySelector(".inkstone-rag-close").addEventListener("click", () => panel.classList.remove("open"));
    panel.querySelector("#inkstone-rag-upload").addEventListener("click", uploadFiles);
    panel.querySelector("#inkstone-rag-refresh").addEventListener("click", refreshStatus);
    panel.querySelector("#inkstone-rag-clear").addEventListener("click", clearKnowledgeBase);
    panel.querySelectorAll("input[data-rag-option]").forEach((input) => {
      input.addEventListener("change", () => {
        const options = loadOptions();
        options[input.dataset.ragOption] = input.checked;
        saveOptions(options);
      });
    });

    renderSwitches();
    refreshStatus();
  }

  function switchHtml(key, label) {
    return `<label><input type="checkbox" data-rag-option="${key}"> ${label}</label>`;
  }

  function renderSwitches() {
    const options = loadOptions();
    document.querySelectorAll("input[data-rag-option]").forEach((input) => {
      input.checked = !!options[input.dataset.ragOption];
    });
  }

  async function refreshStatus() {
    const statusEl = document.getElementById("inkstone-rag-status");
    const listEl = document.getElementById("inkstone-rag-files-list");
    const button = document.getElementById("inkstone-rag-button");
    if (!statusEl || !listEl) return;
    try {
      const res = await fetch("/api/kb/status");
      const data = await res.json();
      statusCache = data;
      button.setAttribute("data-count", String(data.file_count || 0));
      statusEl.className = "inkstone-rag-status";
      statusEl.innerHTML = `
        文件：${data.file_count || 0} 个 · 分块：${data.chunk_count || 0} 个<br>
        内置模型：${data.local_model_present ? "已找到" : "未找到"}<br>
        检索后端：${escapeHtml(data.embedding_backend || "未初始化")}
        ${data.embedding_error ? `<br><span style="color:#8b2c2c">向量模型不可用，已降级：${escapeHtml(data.embedding_error.slice(0, 120))}</span>` : ""}
      `;
      listEl.innerHTML = (data.files || []).map(fileRow).join("") || '<div class="inkstone-rag-muted">还没有上传文件。</div>';
      listEl.querySelectorAll("[data-delete-file]").forEach((btn) => {
        btn.addEventListener("click", () => deleteFile(btn.dataset.deleteFile));
      });
    } catch (err) {
      statusEl.className = "inkstone-rag-status error";
      statusEl.textContent = "读取知识库状态失败，请确认后端正在运行。";
    }
  }

  function fileRow(file) {
    const status = file.status === "ready" ? `已索引 ${file.chunk_count || 0} 块` : `失败：${file.error || "未知错误"}`;
    return `
      <div class="inkstone-rag-file">
        <div class="inkstone-rag-file-main">
          <div>
            <div class="inkstone-rag-file-name">${escapeHtml(file.filename || "")}</div>
            <div class="inkstone-rag-file-meta">${escapeHtml(status)} · ${formatSize(file.size || 0)}</div>
          </div>
          <button class="inkstone-rag-action danger" type="button" data-delete-file="${escapeHtml(file.id || "")}">删除</button>
        </div>
      </div>
    `;
  }

  async function uploadFiles() {
    const input = document.getElementById("inkstone-rag-files");
    const statusEl = document.getElementById("inkstone-rag-status");
    if (!input || !input.files || !input.files.length) {
      statusEl.textContent = "请选择 PDF、Markdown、Word 或 TXT 文件。";
      return;
    }
    const form = new FormData();
    Array.from(input.files).forEach((file) => form.append("files", file));
    statusEl.className = "inkstone-rag-status";
    statusEl.textContent = "正在上传并建立索引，首次加载本地向量模型可能需要一些时间...";
    try {
      const res = await fetch("/api/kb/upload", { method: "POST", body: form });
      const data = await res.json();
      input.value = "";
      statusCache = data.status;
      refreshStatus();
    } catch (err) {
      statusEl.className = "inkstone-rag-status error";
      statusEl.textContent = "上传失败，请查看后端窗口日志。";
    }
  }

  async function deleteFile(fileId) {
    if (!fileId) return;
    await fetch(`/api/kb/files/${encodeURIComponent(fileId)}`, { method: "DELETE" });
    refreshStatus();
  }

  async function clearKnowledgeBase() {
    if (!confirm("确定清空知识库吗？已上传文件和索引都会删除。")) return;
    await fetch("/api/kb/clear", { method: "POST" });
    refreshStatus();
  }

  function formatSize(size) {
    if (size < 1024) return `${size} B`;
    if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
    return `${(size / 1024 / 1024).toFixed(1)} MB`;
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  patchFetch();
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", createPanel);
  } else {
    createPanel();
  }
})();

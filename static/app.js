/* PhotoDupeCleaner — frontend.
 *
 * State machine: scan -> hash -> cluster (live on slider) -> review -> copy.
 * Single page; later steps reveal as earlier ones complete.
 *
 * Cluster review uses per-path "deselected" flags rather than per-cluster
 * "kept" flags. Default state for every image is selected (keep); clicking
 * a thumbnail toggles its deselected class and flips the bit. The discard
 * set is the union of all currently-deselected paths.
 */

(() => {
  const $ = (id) => document.getElementById(id);

  // ───────── Persistent UI state ─────────
  const state = {
    clusters: [],
    clusterIdx: 0,
    discards: new Set(),     // POSIX rel paths
    hashBits: 64,
  };

  // ───────── Helpers ─────────
  function showStatus(el, text, kind = "") {
    el.textContent = text;
    el.className = "status " + kind;
  }
  function show(id) { $(id).classList.remove("hidden"); }
  function hide(id) { $(id).classList.add("hidden"); }
  function fmtBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
    return `${(n / 1024 ** 3).toFixed(2)} GB`;
  }

  async function apiPost(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(err.error || r.statusText);
    }
    return r.json();
  }
  async function apiGet(url) {
    const r = await fetch(url);
    if (!r.ok) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(err.error || r.statusText);
    }
    return r.json();
  }

  // ───────── Step 1: scan ─────────
  $("btn-scan").addEventListener("click", async () => {
    const directory = $("input-path").value.trim();
    if (!directory) {
      showStatus($("scan-status"), "Enter a path first.", "warn");
      return;
    }
    showStatus($("scan-status"), "Scanning…");
    try {
      const data = await apiPost("/api/scan", { directory });
      renderExtTable(data.by_ext);
      showStatus(
        $("scan-status"),
        `Found ${data.image_count.toLocaleString()} supported image(s) in ${data.directory}.`,
        "ok"
      );
      show("step-hash");
    } catch (e) {
      showStatus($("scan-status"), `Scan failed: ${e.message}`, "bad");
    }
  });

  function renderExtTable(byExt) {
    const allowed = new Set([".jpg", ".jpeg", ".png", ".heic", ".heif"]);
    const rows = Object.entries(byExt).sort((a, b) => b[1].count - a[1].count);
    const tbl = $("ext-table");
    tbl.innerHTML = "<thead><tr><th>Ext</th><th>Count</th><th>Size</th></tr></thead>";
    const tbody = document.createElement("tbody");
    for (const [ext, info] of rows) {
      const tr = document.createElement("tr");
      if (allowed.has(ext)) tr.className = "highlight";
      tr.innerHTML = `<td>${ext}</td><td class="num">${info.count.toLocaleString()}</td><td class="num">${fmtBytes(info.bytes)}</td>`;
      tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    tbl.classList.remove("hidden");
  }

  // ───────── Step 2: hash ─────────
  $("btn-hash").addEventListener("click", async () => {
    const hash_size = parseInt($("hash-size").value, 10) || 8;
    showStatus($("hash-status"), "Computing pHashes (this is the slow step)…");
    $("btn-hash").disabled = true;
    try {
      const data = await apiPost("/api/hash", { hash_size });
      state.hashBits = data.bits;
      // Slider range is [0, max_useful_threshold]: 0 means only identical
      // pairs cluster, and max means everything has merged into a single
      // component. Higher values are pointless — they can't add edges.
      const maxThr = data.max_useful_threshold;
      $("threshold-slider").max = maxThr;
      $("threshold-max").textContent = maxThr;
      // Default to ~15% of the way to "all merged" — usually catches burst
      // shots and obvious near-dupes without over-clustering.
      const defaultThr = Math.max(1, Math.round(maxThr * 0.15));
      $("threshold-slider").value = defaultThr;
      $("threshold-value").textContent = defaultThr;

      let msg = `Computed ${data.computed.toLocaleString()} hashes`;
      if (data.failed_count) msg += ` (${data.failed_count} failed)`;
      showStatus($("hash-status"), msg + ".", "ok");

      show("step-cluster");
      show("step-output");
      await recluster();
    } catch (e) {
      showStatus($("hash-status"), `Hashing failed: ${e.message}`, "bad");
    } finally {
      $("btn-hash").disabled = false;
    }
  });

  // ───────── Step 3: threshold + clusters ─────────
  let reclusterTimer = null;
  $("threshold-slider").addEventListener("input", (e) => {
    $("threshold-value").textContent = e.target.value;
    // Debounce — the slider fires rapidly while dragging.
    clearTimeout(reclusterTimer);
    reclusterTimer = setTimeout(recluster, 80);
  });

  async function recluster() {
    const threshold = parseInt($("threshold-slider").value, 10);
    showStatus($("cluster-status"), "Clustering…");
    try {
      const data = await apiPost("/api/cluster", { threshold });
      state.clusters = data.clusters;
      state.clusterIdx = 0;
      // Don't clear discards on re-cluster: a file the user already
      // deselected at threshold=8 should stay deselected at threshold=10
      // even if its cluster grows. The discards set is keyed by path,
      // not by cluster membership.
      const totalImages = data.clusters.reduce((a, c) => a + c.length, 0);
      showStatus(
        $("cluster-status"),
        `${data.count} cluster(s) — ${totalImages} image(s) involved.`,
        data.count ? "ok" : ""
      );
      if (data.count > 0) {
        show("carousel");
        renderCluster();
      } else {
        hide("carousel");
      }
    } catch (e) {
      showStatus($("cluster-status"), `Cluster failed: ${e.message}`, "bad");
    }
  }

  $("btn-prev").addEventListener("click", () => {
    if (state.clusterIdx > 0) {
      state.clusterIdx--;
      renderCluster();
    }
  });
  $("btn-next").addEventListener("click", () => {
    if (state.clusterIdx < state.clusters.length - 1) {
      state.clusterIdx++;
      renderCluster();
    }
  });
  document.addEventListener("keydown", (e) => {
    // Only intercept arrow keys when the carousel is visible and we're not
    // inside a text input.
    if ($("carousel").classList.contains("hidden")) return;
    if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.key === "ArrowLeft") $("btn-prev").click();
    if (e.key === "ArrowRight") $("btn-next").click();
  });

  function renderCluster() {
    const cluster = state.clusters[state.clusterIdx];
    $("cluster-counter").textContent =
      `Cluster ${state.clusterIdx + 1} / ${state.clusters.length}  ·  ${cluster.length} image(s)`;
    $("btn-prev").disabled = state.clusterIdx === 0;
    $("btn-next").disabled = state.clusterIdx === state.clusters.length - 1;

    const stage = $("cluster-stage");
    stage.innerHTML = "";
    for (const relPath of cluster) {
      const card = document.createElement("div");
      card.className = "thumb";
      if (state.discards.has(relPath)) card.classList.add("deselected");
      card.dataset.path = relPath;

      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = `/api/thumbnail?path=${encodeURIComponent(relPath)}&px=560`;
      card.appendChild(img);

      const meta = document.createElement("div");
      meta.className = "thumb-meta";
      meta.textContent = relPath;
      card.appendChild(meta);

      const stateLabel = document.createElement("div");
      stateLabel.className = "thumb-state";
      stateLabel.textContent = state.discards.has(relPath) ? "discard" : "keep";
      card.appendChild(stateLabel);

      card.addEventListener("click", () => {
        const isDeselected = card.classList.toggle("deselected");
        stateLabel.textContent = isDeselected ? "discard" : "keep";
        if (isDeselected) state.discards.add(relPath);
        else state.discards.delete(relPath);
      });

      stage.appendChild(card);
    }
  }

  // ───────── Step 4: copy ─────────
  $("btn-copy").addEventListener("click", async () => {
    const output_directory = $("output-path").value.trim();
    const flatten = $("flatten").checked;
    if (!output_directory) {
      showStatus($("copy-summary"), "Pick an output folder first.", "warn");
      return;
    }
    if (!confirm(
      `Copy everything from the input folder to:\n  ${output_directory}\n\n` +
      `Skipping ${state.discards.size} deselected file(s). Proceed?`
    )) return;

    showStatus($("copy-summary"), "Copying…");
    $("btn-copy").disabled = true;
    try {
      const data = await apiPost("/api/copy", {
        output_directory,
        discards: Array.from(state.discards),
        flatten,
      });
      let msg = `Copied ${data.copied.toLocaleString()} file(s); skipped ${data.skipped.toLocaleString()}.`;
      if (data.error_count) msg += `  ${data.error_count} error(s) — first few: ${data.errors.join(" | ")}`;
      showStatus($("copy-summary"), msg, data.error_count ? "warn" : "ok");
    } catch (e) {
      showStatus($("copy-summary"), `Copy failed: ${e.message}`, "bad");
      // Render an equivalent shell snippet so the user can still proceed
      // manually if the server-side copy is for some reason refused.
      renderShellFallback(output_directory, flatten);
    } finally {
      $("btn-copy").disabled = false;
    }
  });

  function renderShellFallback(outPath, flatten) {
    const src = $("input-path").value.trim();
    const discardLines = Array.from(state.discards).map((p) => `  '${p}'`).join("\n");
    const cmd = flatten
      ? `# Flatten copy excluding deselected dupes:\nmkdir -p '${outPath}'\nfind '${src}' -type f | while read f; do\n  rel="\${f#${src}/}"\n  case "$rel" in\n${Array.from(state.discards).map(p => `    '${p}') continue;;`).join("\n")}\n  esac\n  cp -p "$f" '${outPath}'/\ndone`
      : `# Mirror copy excluding deselected dupes:\nmkdir -p '${outPath}'\nrsync -a${state.discards.size ? ' \\\n  ' + Array.from(state.discards).map(p => `--exclude='${p}'`).join(' \\\n  ') : ''} \\\n  '${src}'/ '${outPath}'/`;
    $("copy-cmd").textContent = cmd;
    show("copy-cmd-wrap");
  }

  // ───────── Browse modal ─────────
  let modalTarget = null;   // which input the modal will write back to
  $("btn-browse-input").addEventListener("click", () => openModal("input-path", "Browse input folder"));
  $("btn-browse-output").addEventListener("click", () => openModal("output-path", "Browse output folder"));
  $("modal-close").addEventListener("click", closeModal);
  $("modal-go").addEventListener("click", () => loadModal($("modal-path").value));
  $("modal-path").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadModal($("modal-path").value);
  });
  $("modal-select").addEventListener("click", () => {
    if (modalTarget) $(modalTarget).value = $("modal-path").value;
    closeModal();
  });
  $("modal").parentElement.addEventListener("click", (e) => {
    if (e.target === $("modal").parentElement) closeModal();
  });

  function openModal(targetId, title) {
    modalTarget = targetId;
    $("modal-title").textContent = title;
    show("modal");
    // Seed from the current input, fall back to home.
    const seed = $(targetId).value.trim();
    loadModal(seed || "");
  }
  function closeModal() {
    hide("modal");
    modalTarget = null;
  }
  async function loadModal(path) {
    try {
      const data = await apiGet("/api/ls?path=" + encodeURIComponent(path || ""));
      $("modal-path").value = data.path;
      const ul = $("modal-entries");
      ul.innerHTML = "";
      if (data.parent) {
        const li = document.createElement("li");
        li.className = "parent";
        li.innerHTML = `<span class="icon">↑</span><span>.. (${data.parent})</span>`;
        li.addEventListener("click", () => loadModal(data.parent));
        ul.appendChild(li);
      }
      for (const name of data.entries) {
        const li = document.createElement("li");
        li.innerHTML = `<span class="icon">📁</span><span></span>`;
        li.querySelector("span:last-child").textContent = name;
        const child = data.path.endsWith("/") ? data.path + name : data.path + "/" + name;
        li.addEventListener("click", () => loadModal(child));
        ul.appendChild(li);
      }
      if (!data.entries.length) {
        const li = document.createElement("li");
        li.style.color = "var(--ink-dim)";
        li.textContent = "(no subdirectories)";
        ul.appendChild(li);
      }
    } catch (e) {
      const ul = $("modal-entries");
      ul.innerHTML = "";
      const li = document.createElement("li");
      li.style.color = "var(--bad)";
      li.textContent = e.message;
      ul.appendChild(li);
    }
  }
})();

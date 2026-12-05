(() => {
  const byId = id => document.getElementById(id);
  const dialog = byId("publicKifuDialog");
  const content = byId("publicKifuDialogContent");
  const status = byId("publicKifuDialogStatus");
  const pageSize = 12;
  let revision = 0;
  let view = "";

  function element(tag, label, className) {
    const node = document.createElement(tag);
    if (label) node.textContent = uiText(label);
    if (className) node.className = className;
    return node;
  }

  function userText(tag, value, className) {
    const node = element(tag, null, className);
    node.setAttribute("data-i18n-ignore", "");
    node.textContent = value;
    return node;
  }

  function button(label, action) {
    const node = element("button", label);
    node.type = "button";
    node.addEventListener("click", action);
    return node;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      ...options, credentials: "same-origin", cache: "no-store",
      headers: {"Content-Type": "application/json", "X-Goita-Member": "1"},
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "通信に失敗しました。");
    return data;
  }

  function postRow(post, showStatus = false) {
    const row = element("li");
    const details = element("div");
    details.append(userText("strong", post.description ? post.title : uiText(post.title)));
    if (post.description) details.append(userText("p", post.description, "public-kifu-comment"));
    if (showStatus) details.append(element("p", post.status === "published" ? "掲載中" : "公開前"));
    row.append(details);
    return row;
  }

  function openView(name, title) {
    view = name;
    const current = ++revision;
    const header = byId("publicKifuDialogTitle");
    header.removeAttribute("data-i18n-ignore");
    header.textContent = uiText(title);
    content.replaceChildren();
    status.textContent = uiText("棋譜を読み込んでいます。");
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
    return current;
  }

  function isCurrent(current) {
    return dialog.open && current === revision;
  }

  function showBoard(payload) {
    const wrap = element("div", null, "research-kifu-board-wrap");
    const board = element("div", null, "research-kifu-board");
    board.setAttribute("aria-label", uiText("棋譜の盤面"));
    wrap.append(board);
    content.append(wrap);
    renderResearchKifuBoard(payload, {container: board});
    return board;
  }

  async function openPost(id, back) {
    const current = openView("public", "みんなの棋譜");
    if (back) content.append(button("一覧に戻る", back));
    try {
      const {post} = await api(`/api/public-kifu/${encodeURIComponent(id)}`);
      if (!isCurrent(current)) return;
      const title = byId("publicKifuDialogTitle");
      title.setAttribute("data-i18n-ignore", "");
      title.textContent = post.description ? post.title : uiText(post.title);
      if (post.description) content.append(userText("p", post.description, "public-kifu-comment"));
      const board = showBoard(post.payload);
      const replayStatus = element("p");
      replayStatus.setAttribute("role", "status");
      let replayRun = 0;
      let playing = false;
      const replay = button("棋譜再生", async () => {
        const run = ++replayRun;
        if (playing) {
          playing = false;
          replay.textContent = uiText("棋譜再生");
          replayStatus.textContent = "";
          renderResearchKifuBoard(post.payload, {container: board});
          return;
        }
        playing = true;
        replay.textContent = uiText("停止");
        replayStatus.textContent = uiText("棋譜を再生しています。");
        renderResearchKifuBoard(post.payload, {container: board, rows: [], finished: false, hideHands: true});
        let wait = 620;
        for (const frame of researchKifuReplayFrames(post.payload)) {
          await new Promise(resolve => setTimeout(resolve, wait));
          if (!isCurrent(current) || run !== replayRun) return;
          renderResearchKifuBoard(post.payload, {container: board, rows: frame.rows, finished: false,
            hideHands: true, latestAction: frame.latestAction});
          wait = frame.delay;
        }
        await new Promise(resolve => setTimeout(resolve, 760));
        if (!isCurrent(current) || run !== replayRun) return;
        playing = false;
        renderResearchKifuBoard(post.payload, {container: board});
        replay.textContent = uiText("もう一度再生");
        replayStatus.textContent = uiText("再生が終了しました。");
      });
      content.append(replay, replayStatus);
      status.textContent = "";
    } catch (error) {
      if (isCurrent(current)) status.textContent = uiText(error.message);
    }
  }

  async function openList(own = false, offset = 0, restore = null) {
    const current = openView(own ? "member" : "public", own ? "自分が紹介した棋譜" : "みんなの棋譜");
    const path = own ? "/api/member/showcase" : "/api/public-kifu";
    try {
      const {items, has_more} = await api(`${path}?limit=${pageSize}&offset=${offset}`);
      if (!isCurrent(current)) return;
      if (offset && !items.length) return openList(own, Math.max(0, offset - pageSize));
      const list = element("ul", null, "public-kifu-list");
      let restoreFocus;
      for (const post of items) {
        const row = postRow(post, own);
        list.append(row);
        if (!own) {
          const inspect = button("棋譜を見る", () => {
            const position = {id: post.id, top: dialog.scrollTop};
            void openPost(post.id, () => openList(false, offset, position));
          });
          if (restore?.id === post.id) restoreFocus = inspect;
          row.append(inspect);
          continue;
        }
        const controls = element("div", null, "public-kifu-list-controls");
        if (post.status === "pending") {
          controls.append(button("棋譜を公開する", () => openDraftPublication(post.id)));
        }
        controls.append(button("取り下げる", async event => {
          if (!confirm(uiText("この棋譜の紹介を取り下げますか？"))) return;
          const control = event.currentTarget;
          control.disabled = true;
          try {
            await api(`${path}/${encodeURIComponent(post.id)}`, {method: "DELETE"});
            if (isCurrent(current)) void openList(true, offset);
          } catch (error) {
            if (isCurrent(current)) status.textContent = uiText(error.message);
          } finally {
            control.disabled = false;
          }
        }));
        row.append(controls);
      }
      const pagination = element("div", null, "public-kifu-pagination");
      if (offset) pagination.append(button("前へ", () => openList(own, offset - pageSize)));
      if (has_more) pagination.append(button("次へ", () => openList(own, offset + pageSize)));
      content.append(list, pagination);
      status.textContent = items.length ? "" : uiText("まだ紹介された棋譜はありません。");
      if (restore) {
        restoreFocus?.focus({preventScroll: true});
        dialog.scrollTop = restore.top;
      }
    } catch (error) {
      if (isCurrent(current)) status.textContent = uiText(error.message);
    }
  }

  function openSubmission(recordId) {
    const path = `/${encodeURIComponent(recordId)}/showcase`;
    return openPublication(() => researchKifuApi(`${path}-preview`), data => researchKifuApi(path, data));
  }

  function openDraftPublication(id) {
    const path = `/api/member/showcase/${encodeURIComponent(id)}`;
    return openPublication(() => api(`${path}/preview`), data => api(`${path}/publish`, {
      method: "POST", body: JSON.stringify(data),
    }));
  }

  async function openPublication(loadPreview, publish) {
    const current = openView("member", "この棋譜を紹介する");
    try {
      const {payload, highlights} = await loadPreview();
      if (!isCurrent(current)) return;
      const form = element("form", null, "public-kifu-form");
      const highlightLabel = element("label", "見どころ");
      const highlight = element("select");
      highlight.required = true;
      const prompt = element("option", "見どころを選ぶ");
      prompt.value = "";
      highlight.append(prompt);
      for (const [id, label] of Object.entries(highlights)) {
        const option = element("option", label);
        option.value = id;
        highlight.append(option);
      }
      highlightLabel.append(highlight);
      const confirmLabel = element("label", "公開内容を確認しました。公開後はどなたでも閲覧できます。", "public-kifu-confirm");
      const confirmed = element("input");
      confirmed.type = "checkbox";
      confirmed.required = true;
      confirmLabel.prepend(confirmed, " ");
      const submit = element("button", "棋譜を公開する");
      submit.type = "submit";
      showBoard(payload);
      form.append(highlightLabel, confirmLabel, submit);
      content.append(form);
      status.textContent = "";
      form.addEventListener("submit", async event => {
        event.preventDefault();
        submit.disabled = true;
        try {
          const post = await publish({highlight: highlight.value, confirmed: confirmed.checked});
          if (!isCurrent(current)) return;
          content.replaceChildren(button("棋譜を見る", () => openPost(post.id, () => openList(true))),
            button("自分が紹介した棋譜", () => openList(true)));
          status.textContent = uiText("棋譜を公開しました。");
        } catch (error) {
          if (isCurrent(current)) status.textContent = uiText(error.message);
        } finally {
          submit.disabled = false;
        }
      });
    } catch (error) {
      if (isCurrent(current)) status.textContent = uiText(error.message);
    }
  }

  byId("openPublicKifuList").addEventListener("click", () => openList());
  window.goitaPublicKifu = {
    openSubmission, openMine: () => openList(true),
    closeMemberView: () => { if (dialog.open && view === "member") dialog.close(); },
  };
})();

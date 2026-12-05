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

  function postRow(post, label, action, showStatus = false) {
    const row = element("li");
    const details = element("div");
    details.append(userText("strong", post.title), userText("p", post.description, "public-kifu-comment"));
    if (showStatus) details.append(element("p", post.status === "published" ? "掲載中" : "確認待ち"));
    row.append(details, button(label, action));
    return row;
  }

  async function loadLobby() {
    const list = byId("publicKifuLobbyList");
    const indicator = byId("publicKifuLobbyStatus");
    const more = byId("publicKifuMore");
    try {
      const {items, has_more} = await api("/api/public-kifu");
      list.replaceChildren(...items.map(post => postRow(post, "棋譜を見る", () => openPost(post.id))));
      more.hidden = !has_more;
      indicator.textContent = items.length ? "" : uiText("まだ紹介された棋譜はありません。");
    } catch (error) {
      indicator.textContent = uiText(error.message);
    }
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
    try {
      const {post} = await api(`/api/public-kifu/${encodeURIComponent(id)}`);
      if (!isCurrent(current)) return;
      const title = byId("publicKifuDialogTitle");
      title.setAttribute("data-i18n-ignore", "");
      title.textContent = post.title;
      content.append(userText("p", post.description, "public-kifu-comment"));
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
      if (back) content.append(button("一覧に戻る", back));
      status.textContent = "";
    } catch (error) {
      if (isCurrent(current)) status.textContent = uiText(error.message);
    }
  }

  async function openList(own = false, offset = 0) {
    const current = openView(own ? "member" : "public", own ? "自分が紹介した棋譜" : "みんなの棋譜");
    const path = own ? "/api/member/showcase" : "/api/public-kifu";
    try {
      const {items, has_more} = await api(`${path}?limit=${pageSize}&offset=${offset}`);
      if (!isCurrent(current)) return;
      if (offset && !items.length) return openList(own, Math.max(0, offset - pageSize));
      const list = element("ul", null, "public-kifu-list");
      for (const post of items) {
        if (!own) {
          list.append(postRow(post, "棋譜を見る", () => openPost(post.id, () => openList(false, offset))));
          continue;
        }
        list.append(postRow(post, "取り下げる", async event => {
          if (!confirm(uiText("この棋譜の紹介を取り下げますか？"))) return;
          const control = event.currentTarget;
          control.disabled = true;
          try {
            await api(`${path}/${encodeURIComponent(post.id)}`, {method: "DELETE"});
            void loadLobby();
            if (isCurrent(current)) void openList(true, offset);
          } catch (error) {
            if (isCurrent(current)) status.textContent = uiText(error.message);
          } finally {
            control.disabled = false;
          }
        }, true));
      }
      const pagination = element("div", null, "public-kifu-pagination");
      if (offset) pagination.append(button("前へ", () => openList(own, offset - pageSize)));
      if (has_more) pagination.append(button("次へ", () => openList(own, offset + pageSize)));
      content.append(list, pagination);
      status.textContent = items.length ? "" : uiText("まだ紹介された棋譜はありません。");
    } catch (error) {
      if (isCurrent(current)) status.textContent = uiText(error.message);
    }
  }

  async function openSubmission(recordId) {
    const current = openView("member", "この棋譜を紹介する");
    const path = `/${encodeURIComponent(recordId)}/showcase`;
    try {
      const {payload} = await researchKifuApi(`${path}-preview`);
      if (!isCurrent(current)) return;
      const form = element("form", null, "public-kifu-form");
      const titleLabel = element("label", "公開タイトル");
      const title = element("input");
      title.type = "text";
      title.maxLength = 60;
      title.required = true;
      titleLabel.append(title);
      const descriptionLabel = element("label", "紹介文");
      const description = element("textarea");
      description.maxLength = 240;
      description.rows = 3;
      description.required = true;
      descriptionLabel.append(description);
      const confirmLabel = element("label", "掲載後はどなたでも閲覧できます。名前や個人を特定できる情報を書いていないことを確認しました。", "public-kifu-confirm");
      const confirmed = element("input");
      confirmed.type = "checkbox";
      confirmed.required = true;
      confirmLabel.prepend(confirmed, " ");
      const submit = element("button", "掲載を申し込む");
      submit.type = "submit";
      content.append(element("p", "管理者の確認後、トップページの「みんなの棋譜」に掲載されます。"));
      showBoard(payload);
      form.append(titleLabel, descriptionLabel, confirmLabel, submit);
      content.append(form);
      status.textContent = "";
      form.addEventListener("submit", async event => {
        event.preventDefault();
        submit.disabled = true;
        try {
          await researchKifuApi(path, {title: title.value.trim(), description: description.value.trim(), confirmed: confirmed.checked});
          if (!isCurrent(current)) return;
          content.replaceChildren(button("自分が紹介した棋譜", () => openList(true)));
          status.textContent = uiText("掲載を申し込みました。管理者の確認をお待ちください。");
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

  byId("publicKifuMore").addEventListener("click", () => openList());
  window.goitaPublicKifu = {
    loadLobby, openSubmission, openMine: () => openList(true),
    closeMemberView: () => { if (dialog.open && view === "member") dialog.close(); },
  };
})();

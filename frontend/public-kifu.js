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

  function authorLine(post) {
    const line = element("div", null, "public-kifu-author");
    line.append(element("span", "投稿者"), userText("span", post.author_name || uiText("匿名")));
    return line;
  }

  function postRow(post, showStatus = false) {
    const row = element("li");
    const details = element("div");
    details.append(userText("strong", post.description ? post.title : uiText(post.title)));
    if (post.status !== "pending") details.append(authorLine(post));
    if (post.description) details.append(userText("p", post.description, "public-kifu-comment"));
    if (showStatus) details.append(element("p", post.status === "published" ? "掲載中" : "公開前"));
    row.append(details);
    return row;
  }

  function openView(name, title, back = null) {
    view = name;
    const current = ++revision;
    const header = byId("publicKifuDialogTitle");
    header.removeAttribute("data-i18n-ignore");
    header.textContent = uiText(title);
    const backButton = byId("publicKifuDialogBack");
    backButton.hidden = !back;
    backButton.onclick = back;
    content.replaceChildren();
    status.textContent = uiText("棋譜を読み込んでいます。");
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
    if (back) backButton.focus({preventScroll: true});
    return current;
  }

  function isCurrent(current) {
    return dialog.open && current === revision;
  }

  function showBoard(payload, onPlayedCell) {
    const wrap = element("div", null, "research-kifu-board-wrap");
    const board = element("div", null, "research-kifu-board");
    board.setAttribute("aria-label", uiText("棋譜の盤面"));
    wrap.append(board);
    content.append(wrap);
    renderResearchKifuBoard(payload, {container: board, onPlayedCell});
    const marked = board.querySelector(".is-kifu-highlight");
    if (marked) {
      content.append(userText("p", uiText("みどころの駒") + "　" + marked.title, "public-kifu-mark-label"));
    }
  }

  function showLikeControl(post, current) {
    let liked = post.liked === true;
    let saving = false;
    const icon = element("span", null, "public-kifu-like-icon");
    icon.setAttribute("aria-hidden", "true");
    const count = element("span");
    count.setAttribute("aria-live", "polite");
    const control = button(null, async () => {
      if (saving) return;
      saving = true;
      control.setAttribute("aria-busy", "true");
      status.textContent = "";
      try {
        const result = await api(`/api/member/showcase/${encodeURIComponent(post.id)}/like`, {
          method: "PUT", body: JSON.stringify({liked: !liked}),
        });
        updateLobbyLikes(post.id, result.like_count);
        if (isCurrent(current)) render(result.liked, result.like_count);
      } catch (error) {
        if (isCurrent(current)) status.textContent = uiText(error.message);
      } finally {
        saving = false;
        control.removeAttribute("aria-busy");
      }
    });
    function render(pressed, total) {
      liked = pressed;
      icon.textContent = liked ? "♥" : "♡";
      count.textContent = String(total ?? 0);
      control.setAttribute("aria-pressed", String(liked));
    }
    control.className = "public-kifu-like";
    control.disabled = post.can_like !== true;
    control.append(icon, element("span", "いいね"), count);
    render(liked, post.like_count);
    const actions = element("div", null, "public-kifu-like-actions");
    actions.append(control);
    if (control.disabled) actions.append(element("span", "ログインするといいねできます。", "research-kifu-item-meta"));
    content.append(actions);
  }

  async function openPost(id, back) {
    const current = openView("public", "みんなの棋譜", back);
    try {
      const {post} = await api(`/api/public-kifu/${encodeURIComponent(id)}`);
      if (!isCurrent(current)) return;
      const title = byId("publicKifuDialogTitle");
      title.setAttribute("data-i18n-ignore", "");
      title.textContent = post.description ? post.title : uiText(post.title);
      content.append(authorLine(post));
      showBoard(post.payload);
      if (post.description) content.append(userText("p", post.description, "public-kifu-comment"));
      showLikeControl(post, current);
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
        const controls = element("div", null, "public-kifu-list-controls");
        row.append(controls);
        if (!own || post.status === "published") {
          const tally = element("span", null, "public-kifu-like-count");
          tally.textContent = `${uiText("いいね")} ${post.like_count ?? 0}`;
          controls.append(tally);
        }
        if (!own) {
          const inspect = button("棋譜を見る", () => {
            const position = {id: post.id, top: dialog.scrollTop};
            void openPost(post.id, () => openList(false, offset, position));
          });
          if (restore?.id === post.id) restoreFocus = inspect;
          controls.append(inspect);
          continue;
        }
        if (post.status === "pending") {
          controls.append(button("棋譜を公開する", () => openDraftPublication(post.id)));
        }
        controls.append(button("取り下げる", async event => {
          if (!confirm(uiText("この棋譜の紹介を取り下げますか？"))) return;
          const control = event.currentTarget;
          control.disabled = true;
          try {
            await api(`${path}/${encodeURIComponent(post.id)}`, {method: "DELETE"});
            invalidateLobby();
            if (isCurrent(current)) void openList(true, offset);
          } catch (error) {
            if (isCurrent(current)) status.textContent = uiText(error.message);
          } finally {
            control.disabled = false;
          }
        }));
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

  function openRoundSubmission(target) {
    const path = "/api/member/showcase/round";
    const post = (url, body) => api(url, {method: "POST", body: JSON.stringify(body)});
    return openPublication(
      () => post(`${path}/preview`, target),
      data => post(path, {...target, ...data}),
      "この局を紹介する",
    );
  }

  function openDraftPublication(id) {
    const path = `/api/member/showcase/${encodeURIComponent(id)}`;
    return openPublication(() => api(`${path}/preview`), data => api(`${path}/publish`, {
      method: "POST", body: JSON.stringify(data),
    }));
  }

  function showPiecePicker(payload) {
    const picker = element("div", null, "public-kifu-picker");
    const selection = element("span", "盤面から1枚選べます。");
    selection.setAttribute("aria-live", "polite");
    const clear = button("選択解除", () => select(null));
    clear.hidden = true;
    picker.append(selection, clear);
    content.append(element("strong", "みどころの駒（任意）"), picker);
    let selected = null;
    function select(option) {
      if (selected) {
        selected.cell.classList.remove("is-kifu-highlight");
        selected.control.setAttribute("aria-pressed", "false");
      }
      selected = option;
      if (selected) {
        selected.cell.classList.add("is-kifu-highlight");
        selected.control.setAttribute("aria-pressed", "true");
      }
      clear.hidden = !selected;
      selection.textContent = selected?.label || uiText("盤面から1枚選べます。");
    }
    showBoard(payload, (cell, id, label) => {
      const control = button(null, () => select(selected?.id === id ? null : {id, label, cell, control}));
      control.className = "public-kifu-pick";
      control.setAttribute("aria-label", label);
      control.setAttribute("aria-pressed", "false");
      control.title = label;
      cell.append(control);
    });
    return () => selected?.id ?? null;
  }

  async function openPublication(loadPreview, publish, title = "この棋譜を紹介する") {
    const current = openView("member", title);
    try {
      const {payload, highlights} = await loadPreview();
      if (!isCurrent(current)) return;
      const form = element("form", null, "public-kifu-form");
      const highlightLabel = element("label", "見どころのタイトル");
      const highlight = element("input");
      highlight.type = "text";
      highlight.maxLength = 80;
      highlight.required = true;
      const suggestions = element("datalist");
      suggestions.id = "publicKifuHighlightSuggestions";
      highlight.setAttribute("list", suggestions.id);
      for (const label of Object.values(highlights)) {
        const option = element("option");
        option.value = uiText(label);
        suggestions.append(option);
      }
      highlightLabel.append(highlight);
      const descriptionLabel = element("label", "説明（任意・300文字まで）");
      const description = element("textarea");
      description.rows = 3;
      description.maxLength = 300;
      description.placeholder = uiText("この駒に注目してほしい理由や、対局の面白かったところなど");
      descriptionLabel.append(description);
      const notice = element("small", "タイトルや説明に、プレイヤー名や個人情報は書かないでください。");
      const name = sanitizeName(personalSettings.playerName).trim();
      const canUseName = name && !isNumberedGuestName(name) && !/^(ゲスト|プレイヤー[ABCD])$/.test(name);
      const anonymous = element("input");
      anonymous.type = "checkbox";
      anonymous.checked = true;
      anonymous.disabled = !canUseName;
      const privacy = element("div", null, "public-kifu-privacy");
      const nameLabel = element("label", "匿名を希望する", "public-kifu-confirm");
      nameLabel.prepend(anonymous, " ");
      const author = authorLine({});
      anonymous.onchange = () => {
        author.lastElementChild.textContent = anonymous.checked ? uiText("匿名") : name;
      };
      privacy.append(author, nameLabel);
      if (!canUseName) privacy.append(element("small", "名前が未設定のため、匿名で公開されます。"));
      if (payload.public_table?.bottom) privacy.append(element("small", "匿名でも、あなたの席は盤面の下に表示されます。"));
      const confirmLabel = element("label", "公開内容を確認しました。公開後はどなたでも閲覧できます。", "public-kifu-confirm");
      const confirmed = element("input");
      confirmed.type = "checkbox";
      confirmed.required = true;
      confirmLabel.prepend(confirmed, " ");
      const submit = element("button", "棋譜を公開する");
      submit.type = "submit";
      const selectedPiece = showPiecePicker(payload);
      form.append(highlightLabel, suggestions, descriptionLabel, notice, privacy, confirmLabel, submit);
      content.append(form);
      status.textContent = "";
      form.addEventListener("submit", async event => {
        event.preventDefault();
        submit.disabled = true;
        try {
          const post = await publish({
            highlight_text: highlight.value.trim(), highlight_piece: selectedPiece(),
            description: description.value.trim(), confirmed: confirmed.checked,
            anonymous: anonymous.checked, author_name: anonymous.checked ? "" : name,
          });
          window.dispatchEvent(new Event("goita-public-kifu-published"));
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

  const lobby = byId("lobbyCommunityKifu");
  const choices = byId("lobbyKifuChoices");
  const preview = byId("lobbyKifuBoard");
  const inspect = byId("lobbyKifuInspect");
  const lobbyStatus = byId("lobbyKifuStatus");
  let posts = [];
  let selectedId = null;
  let listRequest, boardRequest;
  let refreshAt = 0;

  function updateLobbyLikes(id, count) {
    const index = posts.findIndex(item => item.id === id);
    if (index < 0) return;
    posts[index].like_count = count;
    const tally = choices.children[index].lastElementChild;
    tally.textContent = "♡ " + count;
    tally.setAttribute("aria-label", uiText("いいね") + " " + count);
  }

  function renderLobbyChoices() {
    const focusedIndex = Array.from(choices.children).indexOf(document.activeElement);
    choices.replaceChildren();
    for (const item of posts) {
      const control = button(null, () => selectLobbyPost(item.id));
      const title = item.description ? item.title : uiText(item.title);
      control.title = title;
      control.setAttribute("aria-pressed", String(item.id === selectedId));
      control.setAttribute("aria-controls", "lobbyKifuBoard");
      control.append(userText("span", title), userText("span", item.author_name || uiText("匿名"), "lobby-kifu-author"),
        element("span", null, "public-kifu-like-count"));
      choices.append(control);
      updateLobbyLikes(item.id, item.like_count ?? 0);
    }
    if (focusedIndex >= 0) choices.children[focusedIndex]?.focus({preventScroll: true});
  }

  async function selectLobbyPost(id) {
    if (selectedId === id && !inspect.disabled) return;
    selectedId = id;
    for (const [i, item] of posts.entries()) {
      choices.children[i].setAttribute("aria-pressed", String(item.id === id));
    }
    boardRequest?.abort();
    const request = boardRequest = new AbortController();
    inspect.disabled = true;
    preview.replaceChildren();
    preview.setAttribute("aria-busy", "true");
    lobbyStatus.textContent = "";
    try {
      const {post} = await api("/api/public-kifu/" + encodeURIComponent(id), {signal: request.signal});
      if (request.signal.aborted) return;
      renderResearchKifuBoard(post.payload, {container: preview});
      updateLobbyLikes(id, post.like_count);
      inspect.disabled = false;
    } catch {
      if (!request.signal.aborted) lobbyStatus.textContent = uiText("棋譜を読み込めませんでした。");
    } finally {
      if (!request.signal.aborted) preview.removeAttribute("aria-busy");
    }
  }

  async function syncLobby(gathering) {
    lobby.hidden = gathering;
    if (gathering || Date.now() < refreshAt || listRequest || byId("lobbyView").style.display === "none") return;
    const request = listRequest = new AbortController();
    const body = lobby.querySelector(".lobby-kifu-content");
    if (!posts.length) lobbyStatus.textContent = uiText("棋譜を読み込んでいます。");
    try {
      const {items} = await api("/api/public-kifu?limit=4", {signal: request.signal});
      if (request.signal.aborted) return;
      refreshAt = Date.now() + 60000;
      posts = items;
      body.hidden = !posts.length;
      lobbyStatus.textContent = posts.length ? "" : uiText("まだ紹介された棋譜はありません。");
      renderLobbyChoices();
      if (!posts.length) {
        boardRequest?.abort();
        selectedId = null;
        preview.replaceChildren();
      } else if (!posts.some(item => item.id === selectedId)) {
        void selectLobbyPost(posts[Math.floor(Math.random() * posts.length)].id);
      } else if (inspect.disabled && !preview.hasAttribute("aria-busy")) {
        void selectLobbyPost(selectedId);
      }
    } catch {
      if (request.signal.aborted) return;
      refreshAt = Date.now() + 15000;
      if (!posts.length) lobbyStatus.textContent = uiText("棋譜を読み込めませんでした。");
    } finally {
      if (listRequest === request) listRequest = null;
    }
  }

  function invalidateLobby() {
    refreshAt = 0;
    listRequest?.abort();
    listRequest = null;
    if (!lobby.hidden) void syncLobby(false);
  }
  window.addEventListener("goita-public-kifu-published", invalidateLobby);
  window.addEventListener("goita-language-change", renderLobbyChoices);
  byId("lobbyKifuAll").addEventListener("click", () => openList());
  inspect.addEventListener("click", () => {
    if (selectedId) void openPost(selectedId, () => openList());
  });
  byId("openPublicKifuList").addEventListener("click", () => {
    closeKifuFiles();
    void openList();
  });
  window.goitaPublicKifu = {
    syncLobby, openSubmission, openRoundSubmission, openMine: () => openList(true),
    closeMemberView: () => { if (dialog.open && view === "member") dialog.close(); },
  };
})();

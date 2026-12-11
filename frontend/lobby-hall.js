const WALLS = [
  ["bulletin", "掲示板"], ["players", "プレイヤーリスト"],
];
const SEATS = ["A", "B", "C", "D"];

export function createLobbyHall(dialog, { translate: t, enter, leave, openContact, refreshBoards, renderKifu, kifuSnapshot, sendChat, fillStamps, sendPresence, ads }) {
  // The lobby is hidden by enterRoom while the dialog stays open.
  document.body.append(dialog);
  const stage = dialog.querySelector(".hall-stage");
  const lockButton = dialog.querySelector(".hall-lock");
  const reticle = dialog.querySelector(".hall-reticle");
  const interaction = dialog.querySelector(".hall-interaction");
  const detail = dialog.querySelector(".hall-detail");
  const detailClose = dialog.querySelector(".hall-detail-close");
  const status = dialog.querySelector(".hall-status");
  const close = dialog.querySelector(".hall-close");
  const eyeHeight = dialog.querySelector(".hall-eye-height input");
  const matchTitle = dialog.querySelector(".hall-match-title");
  const matchStatus = dialog.querySelector(".hall-match-status");
  const matchScore = dialog.querySelector(".hall-match-score");
  const leaveButton = dialog.querySelector(".hall-leave-seat");
  const resetViewButton = dialog.querySelector(".hall-reset-view");
  const viewHelp = dialog.querySelector(".hall-view-help");
  const chatForm = dialog.querySelector(".hall-chat-form");
  const chatInput = chatForm.elements.message;
  const chatSend = chatForm.querySelector('button[type="submit"]');
  const chatStatus = chatForm.querySelector(".hall-chat-status");
  const stampButton = chatForm.querySelector(".chat-stamp-button");
  const stampPicker = chatForm.querySelector(".chat-stamp-picker");
  let presenceTimer = 0;
  let lastPose = "";
  let data = { rooms: [], peopleRows: [], boards: [], eventActive: false, localName: "" };
  let selected = { kind: "rooms" };
  let renderer = null;
  let trigger = null;
  let session = 0;
  let unlockedAt = -Infinity;
  let joining = false;
  let boardTimer = 0;
  let adTimer = 0;
  let adRequest = null;
  let wallAd = null;
  let playingRoom = "";
  let match = null;
  let posts = [];
  let post = null;
  let postId = null;
  let kifuStatus = "";
  let kifuRequest = null;
  let postRequest = null;
  const viewedAds = new Set();
  const eyeHeightKey = "goitaHallEyeHeight";
  const savedEyeHeight = Number(localStorage.getItem(eyeHeightKey));
  if (savedEyeHeight >= Number(eyeHeight.min) && savedEyeHeight <= Number(eyeHeight.max)) {
    eyeHeight.value = String(savedEyeHeight);
  }

  const el = (tag, value, className = "") => {
    const element = document.createElement(tag);
    element.textContent = value;
    if (className) element.className = className;
    return element;
  };
  function button(label, run, className = "hall-control") {
    const element = el("button", label, className);
    element.type = "button";
    element.addEventListener("click", run);
    return element;
  }
  function panelButton(label, id, run, selectedTab = false) {
    const element = button(label, run);
    element.dataset.hallFocus = id;
    element.setAttribute("aria-pressed", String(selectedTab));
    return element;
  }

  function renderPanel() {
    if (!dialog.open) return;
    if (playingRoom) {
      updateScene();
      return;
    }
    const focusKey = document.activeElement?.dataset.hallFocus;
    const activeRoom = data.rooms.find(room => room.id === selected.id);
    if (selected.kind === "table" && !activeRoom) selected = { kind: "rooms" };
    dialog.classList.toggle("hall-inspecting", selected.kind !== "rooms" || stage.hidden);
    detailClose.hidden = stage.hidden && selected.kind === "rooms";
    if (selected.kind === "table") {
      const room = activeRoom;
      const started = room.started;
      const title = el("h3", t(room.name));
      const seats = el("div", "", "hall-seats");
      for (const seat of SEATS) {
        const state = room.seats[seat];
        const name = state === "empty" ? t("空席") : state === "ai" ? "AI" : room.names[seat];
        const item = button(`${seat} · ${name}`, () => join(room.id, seat), "hall-control hall-seat");
        item.dataset.hallFocus = "seat-" + seat;
        item.disabled = !renderer || state !== "empty";
        seats.append(item);
      }
      const observe = button(t("観戦する"), () => join(room.id), "hall-control primary");
      observe.dataset.hallFocus = "watch";
      detail.replaceChildren(title, el("p", t(started ? "対局中" : "開始待ち")), seats, observe);
    } else if (selected.kind === "bulletin") {
      const list = el("div", "", "hall-room-list");
      for (const item of posts) {
        list.append(panelButton(postTitle(item), "kifu-" + item.id, () => showKifu(item.id), item.id === postId));
      }
      detail.replaceChildren(el("h3", t("みんなの棋譜")));
      if (data.eventActive) detail.append(el("p", t("そろうごいた会を開催中です")));
      if (post) {
        const author = el("p", t("投稿者") + "　" + (post.author_name || t("匿名")));
        author.setAttribute("data-i18n-ignore", "");
        detail.append(author);
        const board = el("div", "", "research-kifu-board hall-kifu-board");
        board.setAttribute("aria-label", t("棋譜の盤面"));
        renderKifu(post.payload, board);
        detail.append(board);
        if (post.description) {
          const comment = el("p", post.description, "public-kifu-comment");
          comment.setAttribute("data-i18n-ignore", "");
          detail.append(comment);
        }
      }
      if (kifuStatus) detail.append(el("p", t(kifuStatus)));
      detail.append(list);
    } else {
      const list = el("div", "", "hall-room-list");
      for (const room of data.rooms) {
        const title = t(room.name);
        const state = t(room.started ? "対局中" : "開始待ち");
        list.append(panelButton(`${title} · ${state}`, "room-" + room.id, () => activate({ kind: "table", id: room.id })));
      }
      if (!data.rooms.length) list.append(el("p", t("表示できる対局ルームはありません。")));
      detail.replaceChildren(list);
    }
    if (focusKey) {
      const replacement = Array.from(dialog.querySelectorAll("[data-hall-focus]"))
        .find(element => element.dataset.hallFocus === focusKey && !element.disabled);
      replacement?.focus({ preventScroll: true });
    }
    updateScene();
  }

  function postTitle(item) {
    return item.description ? item.title : t(item.title);
  }

  async function requestKifu(path, signal) {
    const response = await fetch(path, { cache: "no-store", signal });
    if (!response.ok) throw new Error("Could not load public kifu");
    return response.json();
  }

  async function refreshKifu() {
    kifuRequest?.abort();
    const request = new AbortController();
    kifuRequest = request;
    kifuStatus = "棋譜を読み込んでいます。";
    try {
      const {items} = await requestKifu("/api/public-kifu?limit=6", request.signal);
      if (request.signal.aborted) return;
      posts = items;
      if (posts.length) {
        void showKifu(posts[0].id);
        return;
      }
      kifuStatus = "公開されている棋譜はありません。";
    } catch {
      if (request.signal.aborted) return;
      kifuStatus = "棋譜を読み込めませんでした。";
    }
    refreshBulletin();
  }

  async function showKifu(id) {
    postRequest?.abort();
    const request = new AbortController();
    postRequest = request;
    postId = id;
    post = null;
    kifuStatus = "棋譜を読み込んでいます。";
    refreshBulletin();
    try {
      const result = await requestKifu(`/api/public-kifu/${encodeURIComponent(id)}`, request.signal);
      if (request.signal.aborted) return;
      post = result.post;
      kifuStatus = "";
    } catch {
      if (request.signal.aborted) return;
      kifuStatus = "棋譜を読み込めませんでした。";
    }
    refreshBulletin();
  }

  function refreshBulletin() {
    if (selected.kind === "bulletin" && !playingRoom) renderPanel();
    else updateScene();
  }

  function boardSnapshots() {
    return match ? [...data.boards.filter(board => board.roomId !== playingRoom), match.board] : data.boards;
  }

  function updateScene() {
    if (!renderer) return;
    // Keep the active table in the scene if the public room list changes mid-game.
    const rooms = data.rooms.map(room => room.id === match?.room.id ? match.room : room);
    if (match && !rooms.some(room => room.id === playingRoom)) rooms.push(match.room);
    renderer.setRooms(rooms.map(room => ({ ...room, title: t(room.name) })), {
      label: Object.fromEntries(WALLS.map(([kind, text]) => [kind, t(text)])),
      localName: data.localName,
      passLabel: t("パス"),
      players: data.peopleRows,
      noPlayers: t("現在、このサイトにいる人はいません。"),
      nextPage: t("Eで次のページ"),
      read: t("Eで開く"),
      adLabel: t("広告"),
      adOpen: t("Eで広告を見る"),
      bulletin: {
        title: t("みんなの棋譜"),
        rows: posts.map(postTitle),
        current: posts.findIndex(item => item.id === postId),
        author: post ? t("投稿者") + "　" + (post.author_name || t("匿名")) : "",
        board: post ? kifuSnapshot(post.payload) : null,
        status: t(kifuStatus),
      },
      ad: wallAd,
      recruitment: {
        title: t("広告募集中"),
        message: t("掲載についてはお問い合わせください。"),
        background_theme: "green",
        url: true,
      },
      contact: t("Eでお問い合わせ"),
    }, boardSnapshots());
  }

  async function refreshAd() {
    if (!ads || adRequest || document.hidden) return;
    const request = new AbortController();
    adRequest = request;
    try {
      const next = await ads.load(viewedAds, request.signal);
      if (!request.signal.aborted) wallAd = next;
    } catch {
      if (!request.signal.aborted) wallAd = null;
    } finally {
      if (adRequest === request) {
        adRequest = null;
        updateScene();
      }
    }
  }

  function activate(target) {
    if (!dialog.open || joining || playingRoom) return;
    selected = target;
    renderPanel();
  }

  function targetedAction(target) {
    if (!target || playingRoom) return null;
    if (target.kind === "players") {
      return renderer?.playerPages > 1 ? { hint: t("Eで次のページ") } : null;
    }
    if (target.kind === "bulletin") {
      return { hint: t("Eで開く"), run: () => {
        renderer?.unlock();
        activate(target);
        detailClose.focus();
      } };
    }
    if (target.kind === "ad") {
      if (!wallAd?.url) return null;
      return { hint: t("Eで広告を見る"), run: () => {
        renderer?.unlock();
        ads.open(wallAd);
      } };
    }
    if (target.kind === "recruitment") {
      return { hint: t("Eでお問い合わせ"), run: () => {
        closeHall();
        openContact();
      } };
    }
    const room = data.rooms.find(item => item.id === target.id);
    if (!room) return null;
    const title = t(room.name);
    if (target.kind === "table") {
      return { hint: `${t("Eで開く")} · ${title}`, run: () => {
        renderer?.unlock();
        activate(target);
        detailClose.focus();
      } };
    }
    if (room.seats[target.seat] === "empty") {
      return { hint: `${t("Eで着席")} · ${title} ${target.seat}`, run: () => join(room.id, target.seat) };
    }
    return null;
  }

  function showAim(target) {
    if (target?.kind === "ad" && wallAd && !viewedAds.has(wallAd.id) && !document.hidden) {
      viewedAds.add(wallAd.id);
      ads.view(wallAd);
    }
    const hint = targetedAction(target)?.hint || "";
    if (interaction.textContent !== hint) interaction.textContent = hint;
    if (interaction.hidden !== !hint) interaction.hidden = !hint;
  }

  function showLock(locked) {
    if (!locked) unlockedAt = performance.now();
    lockButton.hidden = locked || !!playingRoom;
    reticle.hidden = !locked || !!playingRoom;
    if (locked) status.hidden = true;
    else showAim(null);
  }

  function showLockError() {
    if (!dialog.open) return;
    status.textContent = t("マウス操作を開始できませんでした。会場をもう一度クリックしてください。");
    status.hidden = false;
  }

  function translateControls() {
    detailClose.textContent = t("閉じる");
    stage.querySelector("canvas").setAttribute("aria-label", t("3D会場を歩く"));
    lockButton.textContent = t("会場をクリックして操作を開始");
    leaveButton.textContent = t("会場を歩く");
    resetViewButton.textContent = t("盤面に戻す");
    viewHelp.textContent = t("右ドラッグで視点を動かす");
    chatForm.querySelector("label").textContent = t("会場チャット");
    chatSend.textContent = t("送信");
    stampButton.title = t("スタンプ");
    stampButton.setAttribute("aria-label", stampButton.title);
    stampPicker.setAttribute("aria-label", t("スタンプ一覧"));
  }

  function publishPose() {
    if (!renderer || playingRoom || !dialog.open) return;
    const {x, z} = renderer.avatar.position;
    const pose = JSON.stringify([+x.toFixed(2), +z.toFixed(2), +renderer.yaw.toFixed(3)]);
    if (pose !== lastPose && sendPresence(pose)) lastPose = pose;
  }

  function resumePresence() {
    if (!renderer || !dialog.open) return;
    lastPose = "";
    if (sendPresence("watch")) publishPose();
  }

  async function join(roomId, seat = "") {
    const room = data.rooms.find(item => item.id === roomId);
    if (!dialog.open || joining || playingRoom || !room) return;
    if (seat && (!renderer || room.seats[seat] !== "empty")) {
      renderPanel();
      return;
    }
    joining = true;
    close.disabled = true;
    try {
      if (!seat) {
        closeHall();
        await enter(room, "");
        return;
      }
      playingRoom = roomId;
      selected = { kind: "table", id: roomId };
      renderer.sit(roomId, seat);
      showLock(false);
      dialog.classList.add("hall-playing");
      leaveButton.disabled = true;
      matchTitle.textContent = `${t(room.name)} · ${seat}`;
      matchStatus.textContent = "";
      matchScore.textContent = "";
      if (!await enter(room, seat)) {
        endPlay();
        status.textContent = t("着席できませんでした。空いている席を選び直してください。");
        status.hidden = false;
      }
    } finally {
      joining = false;
      close.disabled = false;
      leaveButton.disabled = false;
    }
  }

  function endPlay() {
    if (!playingRoom) return;
    playingRoom = "";
    match = null;
    selected = {kind: "rooms"};
    chatInput.value = "";
    chatStatus.textContent = "";
    hideStamps();
    dialog.classList.remove("hall-playing");
    renderer?.sit();
    lockButton.hidden = !renderer;
    renderPanel();
    void refreshBoards();
  }

  async function leavePlay(closeAfter = false) {
    if (joining) return;
    if (!playingRoom) {
      if (closeAfter) closeHall();
      return;
    }
    joining = true;
    close.disabled = leaveButton.disabled = true;
    try {
      if (await leave() && closeAfter) closeHall();
    } finally {
      joining = false;
      close.disabled = leaveButton.disabled = false;
    }
  }

  function closeHall() {
    if (!dialog.open) return;
    session++;
    clearInterval(boardTimer);
    clearInterval(adTimer);
    clearInterval(presenceTimer);
    if (renderer) sendPresence("leave");
    adRequest?.abort();
    kifuRequest?.abort();
    postRequest?.abort();
    adRequest = null;
    wallAd = null;
    viewedAds.clear();
    if (renderer) {
      renderer.destroy();
      renderer = null;
    }
    const canvas = stage.querySelector("canvas");
    canvas.replaceWith(canvas.cloneNode(false));
    lockButton.hidden = true;
    reticle.hidden = true;
    showAim(null);
    dialog.close();
    if (trigger?.isConnected && trigger.getClientRects().length) trigger.focus({ preventScroll: true });
  }

  close.addEventListener("click", () => void leavePlay(true));
  leaveButton.addEventListener("click", () => void leavePlay());
  resetViewButton.addEventListener("click", () => renderer?.resetSeatedView());
  detailClose.addEventListener("click", () => {
    activate({kind: "rooms"});
    if (!stage.hidden) lockButton.focus();
  });
  function hideStamps() {
    stampPicker.hidden = true;
    stampButton.setAttribute("aria-expanded", "false");
  }
  stampButton.addEventListener("click", () => {
    if (!stampPicker.hidden) return hideStamps();
    stampPicker.replaceChildren();
    fillStamps(stampPicker, id => {
      hideStamps();
      chatInput.focus();
      void submitChat(id);
    });
    stampPicker.hidden = false;
    stampButton.setAttribute("aria-expanded", "true");
    stampPicker.querySelector("button")?.focus();
  });
  dialog.addEventListener("click", event => {
    if (!stampButton.contains(event.target) && !stampPicker.contains(event.target)) hideStamps();
  });
  chatForm.addEventListener("submit", event => {
    event.preventDefault();
    void submitChat();
  });
  async function submitChat(stampId = "") {
    const message = stampId ? "" : chatInput.value.trim();
    if (!playingRoom || chatSend.disabled || (!message && !stampId)) return;
    const room = playingRoom;
    chatStatus.textContent = "";
    chatSend.disabled = stampButton.disabled = true;
    try {
      await sendChat(room, message, stampId);
      if (playingRoom === room) {
        if (!stampId && chatInput.value.trim() === message) chatInput.value = "";
        chatStatus.textContent = t("送信しました。");
      }
    } catch (error) {
      if (playingRoom === room) chatStatus.textContent = t(error.message);
    } finally {
      chatSend.disabled = stampButton.disabled = false;
    }
  }
  window.addEventListener("goita-public-kifu-published", () => {
    if (dialog.open) void refreshKifu();
  });
  eyeHeight.addEventListener("input", () => {
    const height = Number(eyeHeight.value);
    renderer?.setEyeHeight(height);
    localStorage.setItem(eyeHeightKey, String(height));
  });
  lockButton.addEventListener("click", () => renderer?.lock());
  matchMedia("(hover: hover) and (pointer: fine)").addEventListener("change", event => {
    if (!event.matches && !playingRoom && !joining) closeHall();
  });
  dialog.addEventListener("cancel", event => {
    event.preventDefault();
    if (!stampPicker.hidden) {
      hideStamps();
      stampButton.focus();
    } else if (renderer?.locked) renderer.unlock();
    else if (!playingRoom && !joining && performance.now() - unlockedAt > 300) closeHall();
  });

  return {
    async open(buttonElement) {
      if (dialog.open || joining) return;
      const token = ++session;
      trigger = buttonElement;
      selected = { kind: "rooms" };
      posts = [];
      post = null;
      postId = null;
      kifuStatus = "棋譜を読み込んでいます。";
      unlockedAt = -Infinity;
      stage.hidden = false;
      translateControls();
      status.textContent = t("3D会場を読み込んでいます…");
      status.hidden = false;
      dialog.showModal();
      renderPanel();
      void refreshKifu();
      try {
        const { HallScene } = await import("./lobby-hall-scene.js?v=20261211byline");
        if (!dialog.open || session !== token) return;
        renderer = new HallScene(stage.querySelector("canvas"), {
          onActivate: target => targetedAction(target)?.run?.(),
          onAim: showAim,
          onLockChange: showLock,
          onLockError: showLockError,
        });
        renderer.setEyeHeight(Number(eyeHeight.value));
        renderPanel();
        lockButton.hidden = false;
        status.hidden = true;
        if (!data.eventActive) void refreshBoards();
        boardTimer = setInterval(() => {
          // Gathering tables already arrive via the lobby's live updates.
          if (!document.hidden && (playingRoom || (!data.eventActive && data.rooms.some(room => room.started)))) {
            void refreshBoards();
          }
        }, 2500);
        void refreshAd();
        adTimer = setInterval(refreshAd, 60000);
        resumePresence();
        presenceTimer = setInterval(publishPose, 200);
      } catch (error) {
        if (!dialog.open || session !== token) return;
        renderer?.destroy();
        renderer = null;
        stage.hidden = true;
        status.textContent = t("3Dを表示できません。対局ルームは下の一覧から開けます。");
        renderPanel();
        console.warn("Could not render the 3D lobby", error);
      }
    },
    close: closeHall,
    endPlay,
    resumePresence,
    showWalkers(walkers) {
      if (dialog.open) renderer?.setWalkers(walkers);
    },
    showChat({room_id, seat, message}) {
      if (dialog.open) renderer?.showChatBubble(room_id, seat, message);
    },
    setMatch(next, seat, result) {
      if (next.room.id !== playingRoom) return;
      const peopleChanged = JSON.stringify(match?.room) !== JSON.stringify(next.room);
      match = next;
      const name = seat && (data.localName || next.room.avatarNames[seat]);
      chatForm.hidden = !seat;
      if (!seat) hideStamps();
      matchTitle.textContent = seat
        ? `${t(next.room.name)} · ${seat}${name ? ` ${name}` : ""}`
        : t(next.room.name);
      if (matchStatus.textContent !== result) matchStatus.textContent = result;
      const {AC, BD} = next.board.scores;
      matchScore.textContent = `AC ${AC} / BD ${BD}`;
      renderer?.sit(playingRoom, seat);
      if (peopleChanged) updateScene();
      else renderer?.setBoards(boardSnapshots());
    },
    update(next) {
      const roomsChanged = JSON.stringify(next.rooms) !== JSON.stringify(data.rooms);
      const wallChanged = selected.kind === "bulletin" && data.eventActive !== next.eventActive;
      const signsChanged = data.eventActive !== next.eventActive || data.localName !== next.localName
        || JSON.stringify(data.peopleRows) !== JSON.stringify(next.peopleRows);
      const boardsChanged = JSON.stringify(data.boards) !== JSON.stringify(next.boards);
      data = next;
      if (dialog.open && (roomsChanged || wallChanged)) renderPanel();
      else if (dialog.open && signsChanged) updateScene();
      else if (dialog.open && boardsChanged) renderer?.setBoards(boardSnapshots());
    },
    translate() {
      if (!dialog.open) return;
      translateControls();
      renderPanel();
    },
  };
}

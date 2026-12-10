const WALLS = [
  ["bulletin", "掲示板"], ["players", "プレイヤーリスト"],
];
const SEATS = ["A", "B", "C", "D"];

export function createLobbyHall(dialog, { translate: t, enter, openKifu, openDiscord, peopleFragment, refreshBoards, ads }) {
  const stage = dialog.querySelector(".hall-stage");
  const lockButton = dialog.querySelector(".hall-lock");
  const reticle = dialog.querySelector(".hall-reticle");
  const interaction = dialog.querySelector(".hall-interaction");
  const detail = dialog.querySelector(".hall-detail");
  const tabs = dialog.querySelector(".hall-tabs");
  const status = dialog.querySelector(".hall-status");
  const close = dialog.querySelector(".hall-close");
  let data = { rooms: [], people: [], peopleRows: [], boards: [], eventActive: false };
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
  const viewedAds = new Set();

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
    const focusKey = document.activeElement?.dataset.hallFocus;
    const activeRoom = data.rooms.find(room => room.id === selected.id);
    if (selected.kind === "table" && !activeRoom) selected = { kind: "rooms" };
    tabs.replaceChildren(...[["rooms", "対局ルーム"], ...WALLS].map(([kind, label]) =>
      panelButton(t(label), "tab-" + kind, () => activate({ kind }),
        selected.kind === kind || (kind === "rooms" && selected.kind === "table")),
    ));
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
        item.disabled = started || state !== "empty";
        seats.append(item);
      }
      const observe = button(t("観戦する"), () => join(room.id), "hall-control primary");
      observe.dataset.hallFocus = "watch";
      detail.replaceChildren(title, el("p", t(started ? "対局中" : "開始待ち")), seats, observe);
    } else if (selected.kind === "players") {
      const players = el("div", "", "hall-people");
      players.append(peopleFragment(data.people));
      detail.replaceChildren(el("h3", t("プレイヤーリスト")), players);
    } else if (selected.kind === "bulletin") {
      const options = el("div", "", "hall-controls");
      options.append(button(t("みんなの棋譜"), () => leaveWith(openKifu)),
        button(t("Discordを見る"), () => leaveWith(openDiscord)));
      detail.replaceChildren(el("h3", t("掲示板")),
        ...(data.eventActive ? [el("p", t("そろうごいた会を開催中です"))] : []), options);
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

  function updateScene() {
    if (!renderer) return;
    renderer.setRooms(data.rooms.map(room => ({ ...room, title: t(room.name) })), {
      label: Object.fromEntries(WALLS.map(([kind, text]) => [kind, t(text)])),
      players: data.peopleRows,
      noPlayers: t("現在、このサイトにいる人はいません。"),
      nextPage: t("Eで次のページ"),
      read: t("Eで開く"),
      adLabel: t("広告"),
      adOpen: t("Eで広告を見る"),
      event: [
        ...(data.eventActive ? [t("そろうごいた会を開催中です")] : []),
        t("みんなの棋譜"), t("Discordを見る"),
      ],
      ad: wallAd,
    }, data.boards);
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
    if (!dialog.open || joining) return;
    selected = target;
    renderPanel();
  }

  function targetedAction(target) {
    if (!target) return null;
    if (target.kind === "players") {
      return renderer?.playerPages > 1 ? { hint: t("Eで次のページ") } : null;
    }
    if (target.kind === "bulletin") {
      return { hint: t("Eで開く"), run: () => {
        renderer?.unlock();
        activate(target);
        tabs.querySelector('[aria-pressed="true"]')?.focus();
      } };
    }
    if (target.kind === "ad") {
      if (!wallAd?.url) return null;
      return { hint: t("Eで広告を見る"), run: () => {
        renderer?.unlock();
        ads.open(wallAd);
      } };
    }
    const room = data.rooms.find(item => item.id === target.id);
    if (!room) return null;
    const title = t(room.name);
    if (target.kind === "table" || room.started) {
      return { hint: `${t("Eで観戦")} · ${title}`, run: () => join(room.id) };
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
    lockButton.hidden = locked;
    reticle.hidden = !locked;
    if (locked) status.hidden = true;
    else showAim(null);
  }

  function showLockError() {
    if (!dialog.open) return;
    status.textContent = t("マウス操作を開始できませんでした。会場をもう一度クリックしてください。");
    status.hidden = false;
  }

  async function join(roomId, seat = "") {
    const room = data.rooms.find(item => item.id === roomId);
    if (!dialog.open || joining || !room) return;
    if (seat && (room.started || room.seats[seat] !== "empty")) {
      renderPanel();
      return;
    }
    joining = true;
    try {
      closeHall();
      await enter(room, seat);
    } finally {
      joining = false;
    }
  }

  function leaveWith(run) {
    closeHall();
    run();
  }

  function closeHall() {
    if (!dialog.open) return;
    session++;
    clearInterval(boardTimer);
    clearInterval(adTimer);
    adRequest?.abort();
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

  close.addEventListener("click", closeHall);
  lockButton.addEventListener("click", () => renderer?.lock());
  matchMedia("(hover: hover) and (pointer: fine)").addEventListener("change", event => {
    if (!event.matches) closeHall();
  });
  dialog.addEventListener("cancel", event => {
    event.preventDefault();
    if (renderer?.locked) renderer.unlock();
    else if (performance.now() - unlockedAt > 300) closeHall();
  });

  return {
    async open(buttonElement) {
      if (dialog.open || joining) return;
      const token = ++session;
      trigger = buttonElement;
      selected = { kind: "rooms" };
      unlockedAt = -Infinity;
      stage.hidden = false;
      lockButton.textContent = t("会場をクリックして操作を開始");
      status.textContent = t("3D会場を読み込んでいます…");
      status.hidden = false;
      dialog.showModal();
      stage.querySelector("canvas").setAttribute("aria-label", t("3D会場を歩く"));
      renderPanel();
      try {
        const { HallScene } = await import("./lobby-hall-scene.js?v=20261210live");
        if (!dialog.open || session !== token) return;
        renderer = new HallScene(stage.querySelector("canvas"), {
          onActivate: target => targetedAction(target)?.run?.(),
          onAim: showAim,
          onLockChange: showLock,
          onLockError: showLockError,
        });
        updateScene();
        lockButton.hidden = false;
        status.hidden = true;
        if (!data.eventActive) void refreshBoards();
        boardTimer = setInterval(() => {
          // Gathering tables already arrive via the lobby's live updates.
          if (!document.hidden && !data.eventActive && data.rooms.some(room => room.started)) void refreshBoards();
        }, 2500);
        void refreshAd();
        adTimer = setInterval(refreshAd, 60000);
      } catch (error) {
        if (!dialog.open || session !== token) return;
        renderer?.destroy();
        renderer = null;
        stage.hidden = true;
        status.textContent = t("3Dを表示できません。対局ルームは下の一覧から開けます。");
        console.warn("Could not render the 3D lobby", error);
      }
    },
    close: closeHall,
    update(next) {
      const roomsChanged = JSON.stringify(next.rooms) !== JSON.stringify(data.rooms);
      const wallChanged = selected.kind === "players"
        || (selected.kind === "bulletin" && data.eventActive !== next.eventActive);
      const signsChanged = data.eventActive !== next.eventActive
        || JSON.stringify(data.peopleRows) !== JSON.stringify(next.peopleRows);
      const boardsChanged = JSON.stringify(data.boards) !== JSON.stringify(next.boards);
      data = next;
      if (dialog.open && (roomsChanged || wallChanged)) renderPanel();
      else if (dialog.open && signsChanged) updateScene();
      else if (dialog.open && boardsChanged) renderer?.setBoards(data.boards);
    },
    translate() {
      if (!dialog.open) return;
      stage.querySelector("canvas").setAttribute("aria-label", t("3D会場を歩く"));
      lockButton.textContent = t("会場をクリックして操作を開始");
      renderPanel();
    },
  };
}

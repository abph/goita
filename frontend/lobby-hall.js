const WALLS = [
  ["bulletin", "掲示板"], ["players", "プレイヤーリスト"], ["chat", "チャット"],
];
const SEATS = ["A", "B", "C", "D"];

export function createLobbyHall(dialog, { translate: t, enter, openKifu, openDiscord, openChat, peopleFragment }) {
  const stage = dialog.querySelector(".hall-stage");
  const labels = dialog.querySelector(".hall-labels");
  const detail = dialog.querySelector(".hall-detail");
  const tabs = dialog.querySelector(".hall-tabs");
  const status = dialog.querySelector(".hall-status");
  const close = dialog.querySelector(".hall-close");
  let data = { rooms: [], people: [], chat: [], eventActive: false };
  let selected = { kind: "rooms" };
  let renderer = null;
  let trigger = null;
  let session = 0;
  let markerKey = "";
  let joining = false;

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

  function renderPanel({ focus = false } = {}) {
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
        const item = button(`${seat} · ${name}`, () => activate({ kind: "seat", id: room.id, seat }), "hall-control hall-seat");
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
    } else if (selected.kind === "chat") {
      const list = el("ul", "", "hall-chat-list");
      for (const item of data.chat) {
        if (!item.text) continue;
        const row = el("li", "");
        row.append(el("strong", item.name + " "), document.createTextNode(item.text));
        list.append(row);
      }
      if (!list.childElementCount) list.append(el("li", t("表示できるメッセージはありません。")));
      detail.replaceChildren(el("h3", t("チャット")), list,
        button(t("チャットを開く"), () => leaveWith(openChat)));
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
    if (focus && stage.clientWidth <= 700) detail.scrollIntoView({ block: "nearest" });
    updateMarkers();
  }

  function updateMarkers() {
    if (!renderer) return;
    const tableMarkers = data.rooms.map(room => [room.id, t(room.name), { kind: "table", id: room.id }]);
    const markers = [...WALLS.map(([kind, name]) => [kind, t(name), { kind }]), ...tableMarkers];
    const nextKey = JSON.stringify(markers);
    if (nextKey !== markerKey) {
      markerKey = nextKey;
      labels.replaceChildren(...markers.map(([key, name, target]) => {
        const item = button(name, () => activate(target), "hall-marker");
        item.dataset.anchor = key;
        item.title = name;
        return item;
      }));
    }
    const anchored = Array.from(labels.children, item => {
      const key = item.dataset.anchor;
      item.setAttribute("aria-pressed", String(key === (selected.id || selected.kind)));
      return [key, item];
    });
    renderer.setRooms(data.rooms, anchored);
  }

  function activate(target) {
    if (!dialog.open || joining) return;
    if (target.kind === "seat") {
      const room = data.rooms.find(item => item.id === target.id);
      if (!room) return;
      if (!room.started && room.seats[target.seat] === "empty") {
        if (renderer) renderer.approach(target.id + target.seat, () => join(target.id, target.seat));
        else void join(target.id, target.seat);
        return;
      }
      target = { kind: "table", id: target.id };
    }
    selected = target;
    if (renderer) {
      if (target.kind === "rooms") renderer.stopWalking();
      else renderer.approach(target.id || target.kind);
    }
    renderPanel({ focus: true });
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
    if (renderer) {
      renderer.destroy();
      renderer = null;
    }
    const canvas = stage.querySelector("canvas");
    canvas.replaceWith(canvas.cloneNode(false));
    labels.replaceChildren();
    markerKey = "";
    dialog.close();
    if (trigger?.isConnected && trigger.getClientRects().length) trigger.focus({ preventScroll: true });
  }

  close.addEventListener("click", closeHall);
  dialog.addEventListener("cancel", event => {
    event.preventDefault();
    closeHall();
  });

  return {
    async open(buttonElement) {
      if (dialog.open || joining) return;
      const token = ++session;
      trigger = buttonElement;
      selected = { kind: "rooms" };
      stage.hidden = false;
      status.textContent = t("3D会場を読み込んでいます…");
      status.hidden = false;
      dialog.showModal();
      stage.querySelector("canvas").setAttribute("aria-label", t("3D会場を歩く"));
      renderPanel();
      try {
        const { HallScene } = await import("./lobby-hall-scene.js");
        if (!dialog.open || session !== token) return;
        renderer = new HallScene(stage.querySelector("canvas"), activate);
        updateMarkers();
        status.hidden = true;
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
      const wallChanged = selected.kind === "players" || selected.kind === "chat"
        || (selected.kind === "bulletin" && data.eventActive !== next.eventActive);
      data = next;
      if (dialog.open && (roomsChanged || wallChanged)) renderPanel();
    },
    translate() {
      if (!dialog.open) return;
      stage.querySelector("canvas").setAttribute("aria-label", t("3D会場を歩く"));
      renderPanel();
    },
  };
}

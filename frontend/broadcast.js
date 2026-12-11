// The private snapshot lives only in this tab, outside the normal room state.
window.goitaBroadcast = (() => {
  const byId = id => document.getElementById(id);
  const view = byId("broadcastView");
  const table = view.querySelector(".broadcast-table");
  const trays = [...table.querySelectorAll(".broadcast-hand")];
  const start = byId("broadcastStart");
  const status = byId("broadcastStatus");
  const wrap = byId("board").closest(".board-wrap");
  const home = document.createComment("room board");
  let pending = null;
  let frame = null;

  function canWatch() {
    return PRIVATE_ROOM_IDS.has(gid) && settingTargetGid === gid && currentWsGid === gid
      && byId("gameView").style.display !== "none";
  }

  function syncSettings() {
    byId("broadcastSettings").hidden = !canWatch();
    start.disabled = !!pending || !isSpectator();
    status.textContent = isSpectator() ? "" : uiText("席を離れてから配信モードを開始してください。");
  }

  function stopFeed() {
    if (socket?.readyState === WebSocket.OPEN) socket.send("broadcast:stop");
  }

  function cancelPending() {
    if (!pending) return;
    clearTimeout(pending);
    pending = null;
    stopFeed();
    syncSettings();
  }

  start.addEventListener("click", () => {
    if (pending || view.open || !canWatch() || !currentAdminPass || !isSpectator()) return;
    if (socket?.readyState !== WebSocket.OPEN) {
      status.textContent = uiText("接続を確認して、もう一度お試しください。");
      return;
    }
    start.disabled = true;
    status.textContent = "";
    pending = setTimeout(interrupt, 10000);
    socket.send("broadcast:start:" + currentAdminPass);
  });

  function drawHands(state) {
    for (const tray of trays) {
      const seat = tray.dataset.seat;
      tray.classList.toggle("is-turn", state.is_started && !state.finished && state.turn === seat);
      const hand = sortHandNumeric(state.hands[seat]);
      const key = hand.join("");
      if (key === tray.dataset.hand) continue;
      tray.dataset.hand = key;
      tray.replaceChildren(...hand.map(piece => {
        const tile = document.createElement("span");
        tile.className = "slot phys-" + seat;
        const label = document.createElement("span");
        label.className = "val";
        setPieceValue(label, piece);
        tile.appendChild(label);
        return tile;
      }));
    }
  }

  function receive(message, room) {
    if (room !== gid || (!pending && !view.open)) return;
    if (message.type === "broadcast_end" || !isSpectator()) {
      interrupt();
      return;
    }
    if (pending) {
      clearTimeout(pending);
      pending = null;
      closeSettings();
      cancelImmediateAction();
      stopTurnCountdown();
      resetLiveBoardFeedback();
      closeSharedKifuViewer();
      wrap.before(home);
      table.appendChild(wrap);
      byId("broadcastInterrupted").hidden = true;
      table.hidden = false;
      view.showModal();
      applyBoardViewMode();
    }
    if (table.hidden) return;
    const next = message.state;
    const count = next.log.length;
    if (!frame || count < lastLogCount || frame.round_count !== next.round_count) {
      resetLogAudioSync(count);
      resetLiveBoardFeedback();
    }
    frame = next;
    drawHands(frame);
    renderBoard(frame);
    playNewPieceSoundsAfterBoardRender(frame, count);
    syncRoundStartBanner(frame);
    processGameLogFeedback(frame, count);
  }

  function clearFrame() {
    frame = null;
    ++logAnimationGeneration;
    hideRoundStartBanner(true);
    resetLiveBoardFeedback();
    for (const tray of trays) {
      tray.replaceChildren();
      delete tray.dataset.hand;
    }
    const effects = byId("liveBoardSlotEffects");
    byId("board").replaceChildren(effects);
    wrap.querySelectorAll(".special-anim-wrapper").forEach(item => item.remove());
  }

  function interrupt() {
    if (pending) {
      cancelPending();
      status.textContent = uiText("配信モードを開始できませんでした。接続と管理用パスワードを確認してください。");
    }
    if (!view.open) return;
    // Keep the capture surface opaque on connection loss so chat never appears on stream.
    table.hidden = true;
    clearFrame();
    byId("broadcastInterrupted").hidden = false;
  }

  function leave() {
    cancelPending();
    if (!view.open) return;
    stopFeed();
    clearFrame();
    home.replaceWith(wrap);
    view.close();
    resetLogAudioSync();
    applyBoardViewMode();
    if (latestState) renderBoard(latestState);
    syncSettings();
  }

  function exit() {
    leave();
    void refresh();
  }

  byId("broadcastExit").addEventListener("click", exit);
  view.addEventListener("cancel", event => {
    event.preventDefault();
    exit();
  });
  window.addEventListener("pagehide", leave);
  return {
    get active() { return view.open; },
    get frame() { return frame; },
    get showHidden() { return byId("broadcastHidden").checked; },
    get showNumbers() { return byId("broadcastNumbers").checked; },
    get showStamps() { return byId("broadcastStamps").checked; },
    syncSettings, cancelPending, receive, interrupt, leave,
  };
})();

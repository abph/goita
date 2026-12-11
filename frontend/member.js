(() => {
  "use strict";
  const roots = [...document.querySelectorAll("[data-member-panel]")];
  const guide = document.getElementById("memberKifuGuide");
  let guideRound = null;
  let member = null;
  let busy = false;
  let revision = 0;
  let libraryRoot = null;
  let roomRoot = null;
  let achievementRoot = null;
  const notifiedAchievements = new Set();
  const achievementNoticeTimers = new Map();
  let sessionResolved = false;
  let registrationRequested = false;
  let libraryRequested = false;
  let pendingLibraryRefresh = null;
  const t = value => typeof uiText === "function" ? uiText(value) : value;
  const escape = value => String(value ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
  const label = value => escape(t(value));

  function memberStartDate(timestamp) {
    if (typeof timestamp !== "number" || !Number.isFinite(timestamp)) return "—";
    const date = new Date(timestamp * 1000);
    if (Number.isNaN(date.getTime())) return "—";
    return date.toLocaleDateString("ja-JP", {
      timeZone: "Asia/Tokyo", year: "numeric", month: "2-digit", day: "2-digit",
    });
  }

  async function request(path, body) {
    const response = await fetch(`/api/member/${path}`, {
      method: body === undefined ? "GET" : "POST", credentials: "same-origin", cache: "no-store",
      headers: {"Content-Type": "application/json", "X-Goita-Member": "1"},
      ...(body === undefined ? {} : {body: JSON.stringify(body)}),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.detail || t("通信に失敗しました。"));
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function passwordForm(initial) {
    return `<form data-action="password">
      <input name="username" autocomplete="username" value="${escape(member.member_id)}" hidden>
      <label>${label(initial ? "仮パスワード" : "現在のパスワード")}
        <input name="current_password" type="password" autocomplete="current-password" maxlength="128" required></label>
      <label>${label("新しいパスワード（8〜128文字）")}
        <input name="new_password" type="password" autocomplete="new-password" minlength="8" maxlength="128" required></label>
      <label>${label("新しいパスワード（確認）")}
        <input name="confirm_password" type="password" autocomplete="new-password" minlength="8" maxlength="128" required></label>
      <div class="member-actions"><button class="member-primary" type="submit">${label("パスワードを変更")}</button></div>
    </form>`;
  }

  function render() {
    document.getElementById("memberKifuParking").appendChild(document.getElementById("researchKifuPanel"));
    if (typeof initializeChatStampPickers === "function") initializeChatStampPickers();
    document.querySelectorAll("[data-member-entry]").forEach(button => {
      button.textContent = t(member ? "マイページ" : "ログイン");
    });
    roots.forEach((root, index) => {
      const hasTabs = member && !member.must_change_password;
      const prefix = `member-section-${index}`;
      let body;
      if (!member) {
        body = `<h4>${label("会員ログイン")}</h4>
          <form data-action="login">
          <label>${label("会員ID")}<input name="member_id" autocomplete="username" autocapitalize="none" spellcheck="false" maxlength="32" required></label>
          <label>${label("パスワード")}<input name="password" type="password" autocomplete="current-password" maxlength="128" required></label>
          <div class="member-actions"><button class="member-primary" type="submit">${label("ログイン")}</button></div>
        </form>
        <details class="member-register-details">
          <summary>${label("無料会員に登録")}</summary>
          <p class="member-help">${label("無料会員は最初に20局分の棋譜を自分専用のライブラリに保存できます。")}</p>
          <form data-action="register">
            <label>${label("会員ID")}<input name="member_id" autocomplete="username" autocapitalize="none" spellcheck="false" maxlength="32" required></label>
            <label>${label("パスワード")}<input name="password" type="password" autocomplete="new-password" minlength="8" maxlength="128" required></label>
            <label>${label("パスワード（確認）")}<input name="confirm_password" type="password" autocomplete="new-password" minlength="8" maxlength="128" required></label>
            <label class="member-auto-kifu member-register-auto">
              <input type="checkbox" name="auto_save_kifu" checked>
              <span>${label("参加した局の棋譜をサーバーに自動保存する")}
                <small>${label("不要な場合はチェックを外してください。マイページで棋譜の閲覧・分析や自動保存の設定変更ができます。")}</small>
              </span>
            </label>
            <div class="member-actions"><button class="member-primary" type="submit">${label("登録して始める")}</button></div>
          </form>
        </details>`;
      } else if (member.must_change_password) {
        body = `<h4>${label("初回パスワード変更")}</h4><p>${label("会員ID")}：${escape(member.member_id)}</p>
          ${passwordForm(true)}<div class="member-actions"><button type="button" data-action="logout">${label("ログアウト")}</button></div>`;
      } else {
        const plan = member.paid_active ? "有料権限：有効" : member.paid_enabled ? "有料権限：期限切れ" : "無料会員";
        body = `<dl class="member-info">
          <dt>${label("会員ID")}</dt><dd>${escape(member.member_id)}</dd>
          <dt>${label("利用開始日")}</dt><dd>${escape(memberStartDate(member.created_at))} (JST)</dd>
          <dt>${label("プラン状態")}</dt><dd>${label(plan)}</dd>
          ${member.research_enabled ? `<dt>${label("プラン")}</dt><dd>${label("研究用プラン")}</dd>` : ""}
          <dt>${label("有効期限")}</dt><dd>${escape(member.paid_until || t("期限なし"))}${member.paid_until ? " (JST)" : ""}</dd>
          ${member.score_title ? `<dt>${label("スコアアタック称号")}</dt><dd>${escape(member.score_title.medal)} ${label(member.score_title.label)}</dd>` : ""}
          <dt>${label("受賞履歴")}</dt><dd>🥇 ${Number(member.score_award_history?.gold || 0)} / 🥈 ${Number(member.score_award_history?.silver || 0)} / 🥉 ${Number(member.score_award_history?.bronze || 0)}</dd>
          <dt>${label("デイリー1位")}</dt><dd>${Number(member.daily_score_first_place_count || 0)}${label("回")}</dd>
          <dt>${label("デイリー報酬枠")}</dt><dd>${Number(member.daily_kifu_bonus || 0)} / ${Number(member.daily_kifu_bonus_cap || 50)}${label("局")}</dd>
          ${member.score_champion_stamp ? `<dt>${label("限定スタンプ")}</dt><dd>${label("週間王者スタンプ獲得済み")}</dd>` : ""}
        </dl>
        <p class="member-help">${label("支援・解約は以下のリンクからできます")}<br>
          <a href="https://vrcgoita.com/support/" target="_blank" rel="noopener noreferrer">${label("支援・解約のご案内")}</a></p>
        <details><summary>${label("パスワード変更")}</summary>${passwordForm(false)}</details>
        <div class="member-actions"><button type="button" data-action="logout">${label("ログアウト")}</button></div>`;
      }
      const tabs = hasTabs ? `<div class="member-tabs${member.research_enabled ? " has-room-tab" : ""}" role="tablist" aria-label="${label("マイページ")}">
        <button type="button" role="tab" id="${prefix}-account-tab" aria-controls="${prefix}-account" aria-selected="true" data-action="account">${label("アカウント")}</button>
        <button type="button" role="tab" id="${prefix}-library-tab" aria-controls="${prefix}-library" aria-selected="false" tabindex="-1" data-action="library">${label("棋譜ライブラリ")}</button>
        <button type="button" role="tab" id="${prefix}-achievements-tab" aria-controls="${prefix}-achievements" aria-selected="false" tabindex="-1" data-action="achievements">${label("達成リスト")}</button>
        ${member.research_enabled ? `<button type="button" role="tab" id="${prefix}-room-tab" aria-controls="${prefix}-room" aria-selected="false" tabindex="-1" data-action="room">${label("ルーム管理")}</button>` : ""}
      </div>` : "";
      root.innerHTML = `${tabs}<div data-member-account id="${prefix}-account" ${hasTabs ? `role="tabpanel" aria-labelledby="${prefix}-account-tab"` : ""}>${body}</div><div class="member-status" role="status" aria-live="polite"></div>
        <div data-member-library id="${prefix}-library" role="tabpanel" aria-labelledby="${prefix}-library-tab" hidden>
        ${member && !member.can_save_kifu ? `<p class="member-help">${label("新規保存には有効な有料権限が必要です。")}</p>` : ""}
        <div data-member-library-slot></div></div>
        ${hasTabs ? `<div data-member-achievements id="${prefix}-achievements" role="tabpanel" aria-labelledby="${prefix}-achievements-tab" hidden></div>` : ""}
        ${hasTabs && member.research_enabled ? `<div data-member-room id="${prefix}-room" role="tabpanel" aria-labelledby="${prefix}-room-tab" hidden></div>` : ""}`;
    });
    if (registrationRequested) {
      if (member) {
        registrationRequested = false;
      } else {
        const activeRoot = roots.find(root => root.classList.contains("active"));
        const details = activeRoot?.querySelector(".member-register-details")
          || roots.map(root => root.querySelector(".member-register-details")).find(Boolean);
        if (details) {
          details.open = true;
          registrationRequested = false;
        }
      }
    }
    if (libraryRequested) {
      const activeRoot = roots.find(root => root.classList.contains("active"));
      if (member && !member.must_change_password && activeRoot) {
        showLibrary(activeRoot);
        libraryRequested = false;
      } else if (sessionResolved) {
        libraryRequested = false;
      }
    }
    const autoSave = document.getElementById("researchKifuAutoSave");
    autoSave.checked = !!member?.auto_save_kifu;
    autoSave.disabled = !member || member.must_change_password || !member.can_save_kifu;
    roots.forEach(root => {
      if (member?.is_operator) root.insertAdjacentHTML("afterbegin", `<p class="member-operator-notice">${label("管理者用：一覧非表示・利用状況の記録対象外")}</p>`);
    });
    if (libraryRoot && member && !member.must_change_password) showLibrary(libraryRoot, false);
    if (roomRoot && member?.research_enabled && !member.must_change_password) showRoom(roomRoot);
    else if (roomRoot) { roomRoot = null; window.goitaMemberRoom?.reset(); }
    if (achievementRoot && hasMemberAccess()) showAchievements(achievementRoot);
    window.syncAchievementTagOptions?.(member?.achievement_titles || {});
  }

  function resetLibrary() {
    syncKifuGuide(null);
    libraryRoot = null;
    roomRoot = null;
    achievementRoot = null;
    window.goitaMemberRoom?.reset();
    resetMemberKifuLibrary();
    const notice = document.getElementById("memberAutoKifuNotice");
    if (notice) { notice.hidden = true; notice.textContent = ""; }
    const firstNotice = document.getElementById("memberFirstKifuNotice");
    if (firstNotice) firstNotice.hidden = true;
  }

  function showLibrary(root, load = true) {
    if (!member || member.must_change_password) return;
    roomRoot = null;
    achievementRoot = null;
    window.goitaMemberRoom?.reset();
    if (libraryRoot && libraryRoot !== root) selectTab(libraryRoot, "account");
    libraryRoot = root;
    selectTab(root, "library");
    mountMemberKifuLibrary(root.querySelector("[data-member-library-slot]"), canSaveKifu());
    if (load) {
      resetMemberKifuDisclosures();
      resetMemberKifuLibrary();
      loadResearchKifuList();
    }
  }

  function selectTab(root, action) {
    root.querySelector("[data-member-account]").hidden = action !== "account";
    root.querySelector("[data-member-library]").hidden = action !== "library";
    const room = root.querySelector("[data-member-room]");
    if (room) room.hidden = action !== "room";
    const achievements = root.querySelector("[data-member-achievements]");
    if (achievements) achievements.hidden = action !== "achievements";
    root.querySelectorAll('[role="tab"]').forEach(tab => {
      const selected = tab.dataset.action === action;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
  }

  function status(message) {
    roots.forEach(root => { root.querySelector(".member-status").textContent = message; });
  }

  function showRoom(root) {
    if (!member?.research_enabled || member.must_change_password) return;
    if (roomRoot && roomRoot !== root) selectTab(roomRoot, "account");
    libraryRoot = null;
    achievementRoot = null;
    roomRoot = root;
    stopResearchKifuReplay({restoreFinal: true, clearStatus: true});
    selectTab(root, "room");
    window.goitaMemberRoom?.mount(root.querySelector("[data-member-room]"), member);
  }

  const hasMemberAccess = () => member && !member.must_change_password;

  function rememberTitles(items) {
    if (!hasMemberAccess()) return;
    for (const item of items) {
      if (item.title) (member.achievement_titles ||= {})[item.id] = item.title;
    }
    window.syncAchievementTagOptions?.(member.achievement_titles || {});
  }

  async function showAchievements(root) {
    if (!hasMemberAccess()) return;
    const panel = root.querySelector("[data-member-achievements]");
    if (!panel) return;
    const owner = member.member_id;
    libraryRoot = null;
    roomRoot = null;
    achievementRoot = root;
    window.goitaMemberRoom?.reset();
    stopResearchKifuReplay({restoreFinal: true, clearStatus: true});
    selectTab(root, "achievements");
    panel.innerHTML = `<p role="status">${label("達成リストを読み込んでいます。")}</p>`;
    try {
      const data = await request("achievements");
      if (member?.member_id !== owner || achievementRoot !== root || !panel.isConnected) return;
      member.kifu_limit = data.kifu_limit;
      rememberTitles(data.groups.flatMap(group => group.items.filter(item => item.reached_at !== null)));
      const groups = data.groups.map(group => {
        const completed = group.items.filter(item => item.reached_at !== null).length;
        return `<details class="achievement-group"><summary>${label(group.label)} <span>${completed} / ${group.items.length}</span></summary>
          <ul>${group.items.map(item => {
            const done = item.reached_at !== null;
            const reward = [item.bonus ? `${t("棋譜保存枠")} ＋${Number(item.bonus)}${t("局")}` : "",
              item.title ? `${t("称号")}「${t(item.title)}」` : ""].filter(Boolean).join("　");
            return `<li class="${done ? "achieved" : ""}"><span class="achievement-check" aria-label="${label(done ? "達成済み" : "未達成")}">${done ? "✓" : "○"}</span>
              <div>${label(item.label)}<small>${escape(reward)}</small></div>
              <span class="achievement-progress">${done ? escape(memberStartDate(item.reached_at)) :
                (item.target > 1 ? `${Number(item.progress)} / ${Number(item.target)}` : "")}</span></li>`;
          }).join("")}</ul></details>`;
      }).join("");
      panel.innerHTML = `<p class="achievement-total"><strong>${label("達成リスト")}</strong> ${Number(data.completed)} / ${Number(data.total)}</p>
        <p class="member-help">${label("初めて達成した項目の報酬を獲得できます。")}</p>${groups}`;
      panel.querySelector("details")?.setAttribute("open", "");
    } catch (_error) {
      panel.textContent = t("達成リストを読み込めませんでした。");
    }
  }

  function achievementNotice(update, target = "memberAchievementNotice") {
    if (!hasMemberAccess() || update?.member_id !== member.member_id) return;
    const items = (update.items || []).filter(item => {
      const key = `${member.member_id}:${item.id}`;
      if (notifiedAchievements.has(key)) return false;
      notifiedAchievements.add(key);
      return true;
    });
    if (!items.length) return;
    rememberTitles(items);
    const notice = document.getElementById(target);
    if (!notice) return;
    const bonus = items.reduce((sum, item) => sum + Number(item.bonus), 0);
    const titles = items.filter(item => item.title).map(item => `「${t(item.title)}」`).join("、");
    notice.textContent = [t("新しい達成！"), bonus ? `${t("棋譜保存枠")}＋${bonus}${t("局")}` : "", titles].filter(Boolean).join(" ");
    notice.hidden = false;
    clearTimeout(achievementNoticeTimers.get(target));
    achievementNoticeTimers.set(target, setTimeout(() => { notice.hidden = true; }, 6500));
  }

  async function recordBrowserAchievement(action) {
    if (!hasMemberAccess()) return;
    const owner = member.member_id;
    try {
      const data = await request(`achievements/${action}`, {});
      if (member?.member_id !== owner) return;
      member.kifu_limit = data.kifu_limit;
      achievementNotice({member_id: owner, items: data.granted});
    } catch (_error) { /* Viewing and downloading remain available. */ }
  }

  async function refresh(options = {}) {
    if (busy) {
      if (options.reloadLibrary) pendingLibraryRefresh = options;
      return;
    }
    if (options.reloadLibrary && roomRoot) window.goitaMemberRoom?.reset();
    const ticket = ++revision;
    try {
      const data = await request("session");
      if (ticket !== revision) return;
      if (member?.member_id !== data.member?.member_id || data.member?.must_change_password) resetLibrary();
      member = data.member;
      render();
      if (options.reloadLibrary && libraryRoot && member && !member.must_change_password) {
        showLibrary(options.root || libraryRoot);
      }
      if (options.reloadLibrary && roomRoot && options.root && options.root !== roomRoot) showRoom(options.root);
      sessionResolved = true;
      window.onMemberSessionReady?.();
    } catch (_error) {
      if (ticket === revision) status(t("通信に失敗しました。"));
    }
  }

  async function perform(action, form, values = {}) {
    if (busy) return;
    let body = values;
    if (form) {
      body = Object.fromEntries(new FormData(form));
      if (action === "register") body.auto_save_kifu = form.elements.auto_save_kifu.checked;
      if (action === "password") {
        if (body.new_password !== body.confirm_password) {
          status(t("確認用パスワードが一致しません。"));
          return;
        }
        delete body.confirm_password;
        delete body.username;
      }
      if (action === "register" && String(body.member_id || "").trim().length < 5) {
        status(t("会員IDは5文字以上で入力してください。"));
        return;
      }
    }
    busy = true;
    ++revision;
    window.goitaMemberRoom?.reset();
    roots.forEach(root => root.querySelectorAll("button").forEach(button => { button.disabled = true; }));
    status("");
    try {
      const data = await request(action, body);
      if (action !== "kifu-auto-save") resetLibrary();
      member = data.member || null;
      render();
      sessionResolved = true;
      window.onMemberSessionReady?.();
      if (["login", "logout", "password", "register"].includes(action) && typeof currentWsGid !== "undefined" && currentWsGid) connectWS(currentWsGid);
      if (action === "password") status(t("パスワードを変更しました。"));
      if (action === "kifu-auto-save") status(t(member.auto_save_kifu ? "棋譜の自動保存をオンにしました。" : "棋譜の自動保存をオフにしました。"));
      if (action === "kifu-auto-save" && !values.expected_member_id) syncKifuGuide(null);
    } catch (error) {
      if (error.status === 401 && action !== "login") { resetLibrary(); member = null; render(); }
      if (action === "kifu-auto-save") render();
      status(t(error.message));
      return t(error.message);
    } finally {
      clearSecrets();
      busy = false;
      roots.forEach(root => root.querySelectorAll("button").forEach(button => { button.disabled = false; }));
      if (libraryRoot) syncMemberKifuControls(canSaveKifu());
      if (pendingLibraryRefresh) {
        const options = pendingLibraryRefresh;
        pendingLibraryRefresh = null;
        refresh(options);
      }
    }
  }

  function clearSecrets() {
    roots.forEach(root => root.querySelectorAll('input[type="password"]').forEach(input => { input.value = ""; }));
  }
  roots.forEach(root => {
    root.addEventListener("change", event => {
      if (event.target.matches("[data-auto-kifu]")) {
        if (busy) { event.target.checked = !!member?.auto_save_kifu; return; }
        const enabled = event.target.checked;
        event.target.disabled = true;
        perform("kifu-auto-save", null, {enabled});
      }
    });
    root.addEventListener("submit", event => {
      if (event.target.closest("[data-member-room]")) return;
      event.preventDefault(); perform(event.target.dataset.action, event.target);
    });
    root.addEventListener("click", event => {
      if (event.target.closest('[data-action="logout"]')) perform("logout");
      if (event.target.closest('[data-action="library"]') && libraryRoot !== root) showLibrary(root);
      if (event.target.closest('[data-action="room"]') && roomRoot !== root) showRoom(root);
      if (event.target.closest('[data-action="achievements"]')) showAchievements(root);
      if (event.target.closest('[data-action="account"]')) {
        libraryRoot = null;
        roomRoot = null;
        achievementRoot = null;
        window.goitaMemberRoom?.reset();
        stopResearchKifuReplay({restoreFinal: true, clearStatus: true});
        selectTab(root, "account");
      }
    });
    root.addEventListener("keydown", event => {
      const tab = event.target.closest('[role="tab"]');
      if (!tab || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const tabs = [...root.querySelectorAll('[role="tab"]')];
      const index = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 :
        (tabs.indexOf(tab) + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      tabs[index].focus();
      tabs[index].click();
    });
  });
  function canUseAllStamps() {
    if (!member || member.must_change_password) return false;
    return Boolean(member.is_operator || canUseCenterStamp());
  }
  function canUseCenterStamp() {
    return Boolean(member?.paid_active && !member.must_change_password
      && (!member.paid_until || Date.now() < Date.parse(`${member.paid_until}T23:59:59.999+09:00`)));
  }
  function canUseChampionStamp() {
    return Boolean(member && !member.must_change_password
      && (member.is_operator || member.score_champion_stamp));
  }
  function canSaveKifu() {
    return !!member && !member.must_change_password && member.can_save_kifu === true;
  }
  function kifuStatus() {
    if (!member) return null;
    return {
      count: Number(member.kifu_count || 0),
      limit: Number(member.kifu_limit || 0),
      canSave: canSaveKifu(),
    };
  }
  function isGuest() {
    return sessionResolved && !member;
  }
  function isMember() {
    return sessionResolved && !!member;
  }
  function requestRegistration() {
    registrationRequested = true;
    const activeRoot = roots.find(root => root.classList.contains("active"));
    const details = activeRoot?.querySelector(".member-register-details");
    if (details) details.open = true;
  }
  function requestLibrary() {
    libraryRequested = true;
    const activeRoot = roots.find(root => root.classList.contains("active"));
    if (member && !member.must_change_password && activeRoot) {
      showLibrary(activeRoot);
      libraryRequested = false;
    }
  }
  function syncKifuGuide(state, room) {
    if (!guide) return;
    const eligible = state?.finished && state.played_completed_round && state.owned_human_seats?.length
      && !state.practice_replay_active && !state.tutorial_mode;
    const key = eligible ? JSON.stringify([room, state.round_count]) : null;
    if (key !== guideRound?.key) {
      guide.hidden = true;
      guideRound = key ? {key, requested: false} : null;
    }
    if (guideRound) void showKifuGuide(guideRound);
  }

  async function showKifuGuide(round) {
    if (round.requested || document.hidden || !canSaveKifu() || !member.kifu_guide_pending || member.auto_save_kifu) return;
    round.requested = true;
    const owner = member.member_id;
    try {
      const result = await request("kifu-guide", {expected_member_id: owner});
      if (!result.show || guideRound !== round || member?.member_id !== owner || member.auto_save_kifu) return;
      member.kifu_guide_pending = false;
      const enable = document.getElementById("memberKifuGuideEnable");
      const dismiss = document.getElementById("memberKifuGuideDismiss");
      const message = document.getElementById("memberKifuGuideStatus");
      guide.classList.remove("is-enabled");
      message.textContent = "";
      enable.disabled = false;
      dismiss.onclick = () => { guide.hidden = true; };
      enable.onclick = async () => {
        if (busy || guideRound !== round || member?.member_id !== owner) return;
        enable.disabled = true;
        const error = await perform("kifu-auto-save", null, {enabled: true, expected_member_id: owner});
        if (guideRound !== round || member?.member_id !== owner) return;
        enable.disabled = false;
        guide.classList.toggle("is-enabled", member.auto_save_kifu);
        message.textContent = member.auto_save_kifu ? t("棋譜の自動保存をオンにしました。") : error;
      };
      guide.hidden = false;
    } catch (_) {
      // The optional invitation must not interrupt play or trigger a retry loop.
    }
  }
  document.addEventListener?.("visibilitychange", () => {
    if (guideRound) void showKifuGuide(guideRound);
  });

  function automaticKifuResult(data) {
    if (!member || data.member_id !== member.member_id) return;
    const messages = {
      saved: "棋譜を自動保存しました。",
      unavailable: "棋譜を自動保存できませんでした。会員の有効期限を確認してください。",
      error: "棋譜を自動保存できませんでした。終局画面から手動で保存してください。",
    };
    const limit = Number(data.limit || member.kifu_limit || 0);
    const limitMessage = `保存上限の${limit}件に達したため、自動保存を停止しました。`;
    if (data.status === "limit") messages.limit = limitMessage;
    if (!messages[data.status]) return;
    if (data.status === "limit") { member.auto_save_kifu = false; render(); }
    if (data.status === "saved") {
      invalidateResearchKifuStatistics();
      if (libraryRoot && document.getElementById("researchKifuDetailView").style.display === "none") loadResearchKifuList();
    }
    status(t(messages[data.status]));
    const notice = document.getElementById("memberAutoKifuNotice");
    notice.hidden = data.status === "saved";
    notice.textContent = data.status === "saved" ? "" : t(messages[data.status]);
    const firstNotice = document.getElementById("memberFirstKifuNotice");
    if (firstNotice) firstNotice.hidden = !(data.status === "saved" && data.first_auto_save === true);
  }
  const shouldRecordAnalytics = () => sessionResolved && !member?.is_operator;
  window.goitaMembers = {refresh, clearSecrets, canUseAllStamps, canUseCenterStamp, canUseChampionStamp, canSaveKifu, kifuStatus, syncKifuGuide, automaticKifuResult, shouldRecordAnalytics, isGuest, isMember, requestRegistration, requestLibrary, achievementNotice, recordBrowserAchievement, achievementViewer: () => member?.member_id};
  render();
  refresh();
})();

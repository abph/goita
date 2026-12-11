const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const script = fs.readFileSync(path.join(__dirname, '../frontend/member.js'), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  const status = {textContent: ''};
  const notice = {hidden: true, textContent: ''};
  const firstNotice = {hidden: true};
  const guide = {hidden: true, classList: {remove() {}, toggle() {}}};
  const enable = {}, dismiss = {}, guideStatus = {};
  const guideElements = {memberKifuGuide: guide, memberKifuGuideEnable: enable,
    memberKifuGuideDismiss: dismiss, memberKifuGuideStatus: guideStatus};
  let claims = 0;
  const autoSave = {checked: false, disabled: false};
  const listeners = {};
  const root = {innerHTML: '', querySelector: () => status, querySelectorAll: () => [],
    addEventListener: (name, fn) => {listeners[name] = fn;}};
  let member = {member_id: 'qa-auto', paid_active: true, can_save_kifu: true, kifu_limit: 1000, must_change_password: false, auto_save_kifu: false};
  let invalidations = 0, fail = false, lastRequest;
  const context = vm.createContext({
    document: {querySelectorAll: s => s === '[data-member-panel]' ? [root] : [],
      getElementById: id => id === 'researchKifuAutoSave' ? autoSave : id === 'memberAutoKifuNotice' ? notice :
        id === 'memberFirstKifuNotice' ? firstNotice : guideElements[id] || {appendChild() {}}},
    fetch: async (url, options) => {
      lastRequest = {url, options};
      if (url.endsWith('kifu-guide')) {
        claims++;
        return {ok: true, json: async () => ({show: true})};
      }
      if (url.endsWith('kifu-auto-save')) {
        if (fail) return {ok: false, status: 500, json: async () => ({detail: 'failed'})};
        member = {...member, auto_save_kifu: JSON.parse(options.body).enabled};
      }
      return {ok: true, json: async () => ({member})};
    },
    resetMemberKifuLibrary() {}, invalidateResearchKifuStatistics() {invalidations++;},
  });
  context.window = context;
  vm.runInContext(script, context);
  await tick();
  assert.equal(autoSave.checked, false);
  assert.equal(autoSave.disabled, false);
  const finished = {finished:true, played_completed_round:true, owned_human_seats:['C'], round_count:1};
  const sync = state => context.goitaMembers.syncKifuGuide(state, 'main');
  sync(finished);
  assert.equal(claims, 0); // A new account with automatic saving off.
  member = {...member, member_id:'legacy', kifu_guide_pending:true};
  await context.goitaMembers.refresh();
  sync({...finished, finished:false});
  sync({...finished, owned_human_seats:[]});
  sync({...finished, played_completed_round:false});
  sync({...finished, practice_replay_active:true});
  assert.equal(claims, 0);
  sync(finished);
  sync(finished);
  await tick();
  assert.equal(claims, 1);
  assert.equal(guide.hidden, false);
  dismiss.onclick();
  sync({...finished, round_count:2});
  await tick();
  assert.equal(guide.hidden, true);
  assert.equal(claims, 1);
  assert.equal(autoSave.checked, false);
  member = {...member, member_id:'other-legacy', kifu_guide_pending:true};
  await context.goitaMembers.refresh();
  sync(finished);
  await tick();
  fail = true;
  await enable.onclick();
  assert.equal(autoSave.checked, false);
  assert.equal(enable.disabled, false);
  assert.equal(guideStatus.textContent, 'failed');
  fail = false;
  await enable.onclick();
  assert.deepEqual(JSON.parse(lastRequest.options.body), {enabled:true, expected_member_id:'other-legacy'});
  assert.equal(autoSave.checked, true);
  sync(null);
  assert.equal(guide.hidden, true);
  member = {...member, member_id:'qa-auto', auto_save_kifu:false, kifu_guide_pending:false};
  await context.goitaMembers.refresh();
  const input = {checked: true, disabled: false, matches: () => true};
  listeners.change({target: input});
  await tick();
  assert.equal(lastRequest.url, '/api/member/kifu-auto-save');
  assert.deepEqual(JSON.parse(lastRequest.options.body), {enabled: true});
  assert.equal(autoSave.checked, true);
  fail = true;
  input.checked = false;
  listeners.change({target: input});
  await tick();
  assert.equal(autoSave.checked, true); // Failed request must not pretend consent changed.
  context.goitaMembers.automaticKifuResult({member_id: 'other', status: 'saved', first_auto_save: true});
  assert.equal(invalidations, 0);
  assert.equal(firstNotice.hidden, true);
  context.goitaMembers.automaticKifuResult({member_id: member.member_id, status: 'saved', first_auto_save: true});
  assert.equal(firstNotice.hidden, false);
  assert.equal(notice.hidden, true);
  context.goitaMembers.automaticKifuResult({member_id: member.member_id, status: 'saved'});
  assert.equal(invalidations, 2);
  assert.equal(firstNotice.hidden, true);
  context.goitaMembers.automaticKifuResult({member_id: member.member_id, status: 'limit'});
  assert.equal(autoSave.checked, false);
  assert.equal(notice.hidden, false);
  assert.match(notice.textContent, /1000/);
  member = {...member, paid_active: false, can_save_kifu: true, kifu_limit: 20, auto_save_kifu: true};
  context.goitaMembers.automaticKifuResult({member_id: member.member_id, status: 'limit', limit: 20});
  assert.match(notice.textContent, /20/);
  member = null;
  await context.goitaMembers.refresh();
  assert.equal(notice.hidden, true);
  context.goitaMembers.automaticKifuResult({member_id: 'qa-auto', status: 'error'});
  assert.equal(notice.hidden, true);
  console.log('Automatic kifu UI: opt-in, request failure, owner isolation, capacity and logout passed');
})().catch(error => {console.error(error); process.exitCode = 1;});

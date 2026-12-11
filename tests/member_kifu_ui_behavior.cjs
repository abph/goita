const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../frontend/index.html'), 'utf8');
const source = html.slice(html.indexOf('async function researchKifuApi('), html.indexOf('function researchKifuDateLabel('));

(async () => {
  let captured;
  let reset = 0;
  let refreshed = 0;
  const context = vm.createContext({
    uiText: text => text,
    resetMemberKifuLibrary: () => reset++,
    window: {goitaMembers: {refresh: () => refreshed++}},
    fetch: async (url, options) => {
      captured = {url, options};
      return {ok: true, json: async () => ({records: []})};
    },
  });
  vm.runInContext('let memberKifuRevision = 0;' + source, context);
  await context.researchKifuApi('/list');
  assert.equal(captured.url, '/api/member/kifu/list');
  assert.equal(captured.options.credentials, 'same-origin');
  assert.equal(captured.options.cache, 'no-store');
  assert.equal(captured.options.headers['X-Goita-Member'], '1');
  assert.deepEqual(JSON.parse(captured.options.body), {});

  let finish;
  context.fetch = () => new Promise(resolve => {finish = resolve;});
  const pending = context.researchKifuApi('/record');
  vm.runInContext('memberKifuRevision++;', context);
  finish({ok: true, json: async () => ({record: {payload: 'old account data'}})});
  await assert.rejects(pending, /ログイン状態/);

  context.fetch = async () => ({ok: false, status: 401, json: async () => ({detail: 'expired'})});
  await assert.rejects(context.researchKifuApi('/list'), /expired/);
  assert.equal(reset, 1);
  assert.equal(refreshed, 1);

  // Compile every inline script as well as exercising the reused text exporter.
  for (const script of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) new vm.Script(script[1]);
  // Rotate the public display only. The actual player, winner, and annotation IDs must survive.
  const boards = vm.createContext({currentUiLanguage: () => 'ja'});
  vm.runInContext(html.slice(html.indexOf('const RESEARCH_KIFU_SEATS ='), html.indexOf('function renderResearchKifuBoard('))
    + html.slice(html.indexOf('function lobbyHallKifuSnapshot('), html.indexOf('function syncLobbyHall(')), boards);
  const record = {hand:{p0:'しし香香金銀角馬',p1:'馬馬しし香銀玉金',p2:'しし馬金銀角飛王',p3:'しししし香金銀飛'},
    moves:[['1','し','馬'],['0','馬','銀']], winner:'A', highlight_piece:'B:attack:1'};
  assert.equal(boards.lobbyHallKifuSnapshot(record).seats.A, 'A');
  for (const bottom of 'ABCD') {
    const view = boards.lobbyHallKifuSnapshot({...record, public_table:{bottom, ai_seats:[]}});
    assert.equal(view.seats.A, bottom);
    assert.equal(view.seats.C, 'CDAB'['ABCD'.indexOf(bottom)]);
    assert.equal(view.winner, 'A');
    assert.equal(view.pieces.length, 32);
    const marked = view.pieces.filter(p => p.highlighted);
    assert.equal(marked.length, 1);
    assert.equal(marked[0].seat, 'B');
    assert.equal(marked[0].moveNumber, 1);
    assert.equal(view.seats[marked[0].side], 'B');
    assert.equal(new Set(view.pieces.map(p => p.col + ',' + p.row)).size, 32);
  }
  const exportSource = html.slice(html.indexOf('function researchKifuYamlValue('), html.indexOf('function downloadSelectedResearchKifu('));
  vm.runInContext(exportSource, context);
  const text = context.researchKifuDownloadText({payload: {dealer: 'A', hand: {p0: 'し', p1: 'し', p2: 'し', p3: 'し'}, game: [['0','し','し']], player_names: {A: 'Alice'}}});
  assert.match(text, /version: 1\.0/);
  assert.match(text, /Alice/);
  const elements = Object.fromEntries(['researchKifuSaveStatus', 'researchKifuTitle', 'researchKifuMemo', 'researchKifuImportMySeat'].map(id => [id, {value:'',textContent:''}]));
  elements.researchKifuImportMySeat.value = 'D';
  let imported;
  const importContext = vm.createContext({
    memberKifuRevision:0, document:{getElementById:id=>elements[id]}, uiText:text=>text,
    selectedResearchKifuTags:()=>[], renderResearchKifuTagOptions:()=>{},
    loadResearchKifuList:async()=>{}, trackAnalytics:()=>{},
    researchKifuApi:async (url,body)=>{imported=body; assert.equal(url,'/import'); return {count:10};},
  });
  vm.runInContext(html.slice(html.indexOf('function researchKifuImportTitle('),html.indexOf('function researchKifuMoveLabel(')), importContext);
  const input={value:'selected',files:[{name:'match.yaml',size:12,text:async()=>'match contents'}]};
  await importContext.importResearchKifuFile({target:input});
  assert.equal(imported.my_seat,'D');
  assert.equal(imported.title,'match');
  assert.equal(elements.researchKifuSaveStatus.textContent,'10局の棋譜を局ごとに保存しました。');
  assert.equal(input.value,'');

  const detailElements = new Map();
  const detailElement = id => {
    if (!detailElements.has(id)) detailElements.set(id, {style: {}, closest: () => null});
    return detailElements.get(id);
  };
  const detailContext = vm.createContext({
    document: {getElementById: detailElement}, selectedResearchKifu: null,
    stopResearchKifuReplay() {}, researchKifuDetailMetaLabel: () => '', researchKifuSeatLabel: () => '',
    renderResearchKifuTags() {}, renderResearchKifuTagOptions() {}, renderResearchKifuBoard() {},
    updateResearchKifuReplayControls() {}, syncResearchKifuShareButton() {},
  });
  const detailSource = html.slice(html.indexOf('function renderResearchKifuDetail('), html.indexOf('function startResearchKifuEdit('));
  vm.runInContext(detailSource, detailContext);
  assert.doesNotMatch(html.match(/<button id="researchKifuShowcaseButton"[^>]+>/)[0], /\bhidden\b/);
  for (const payload of [{}, {public_showcase_eligible: true}, {public_showcase_eligible: false}]) {
    detailContext.renderResearchKifuDetail({payload});
    assert.equal(detailElement('researchKifuShowcaseButton').disabled, payload.public_showcase_eligible !== true);
    assert.equal(detailElement('researchKifuShowcaseHelp').hidden, payload.public_showcase_eligible === true);
  }
  console.log('Member library UI: authenticated requests, stale-response rejection, expiry, and export passed');
})().catch(error => {console.error(error); process.exitCode = 1;});

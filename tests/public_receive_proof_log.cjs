const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync('frontend/index.html', 'utf8');
function extract(name) {
  const start = html.indexOf('function ' + name + '(');
  assert.ok(start >= 0);
  const end = html.indexOf('\nfunction ', start + 1);
  return html.slice(start, end < 0 ? undefined : end);
}
const context = vm.createContext({});
vm.runInContext(['localizeGameLogAttackCandidates', 'gameLogCandidatePieceLabel'].map(extract).join('\n'), context);
for (const language of ['ja', 'en', 'zh']) {
  const message = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    public_receive_proof: {source: 'public_information', proven: true, receive: '3',
      hand_size_before: 8, minimum_score: 40, followups: [{action: ['attack', null, '9'], minimum_score: 40}]}
  })), language, 'receive');
  assert.match(message, /40/);
  assert.match(message, language === 'ja' ? /確定上がり/ : language === 'en' ? /proves a finish/ : /必胜路线/);
  assert.match(message, language === 'ja' ? /非公開手駒や標本の勝率は使っていません/ : language === 'en' ? /No hidden opponent pieces or sampled win rates/ : /不使用对手隐藏牌或抽样胜率/);
  assert.ok(!message.includes('undefined') && !message.includes('NaN'));
  const comparison = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    guaranteed_receive_comparison: {
      basis: 'minimum_score',
      selected: [['pass', null, null]],
      candidates: [
        {actions: [['pass', null, null]], minimum_score: 30, maximum_score: 50, expected_score: 47.2},
        {actions: [['receive', '2', null], ['attack', null, '4']], minimum_score: 10, maximum_score: 50, expected_score: null},
      ],
      opening_receive_plans: {
        absolute_rank: 'S',
        plans: [{priority: 1, minimum_score: 50, maximum_score: 100,
          routes: [{receive: '1', attack: '4', all_pass_steps: [['1', '6'], ['2', '6'], ['9', '8']]}]}],
      },
    },
  })), language, 'receive');
  assert.match(comparison, /30.*47\.2.*10/);
  assert.match(comparison, language === 'ja' ? /最低保証点が高い.*期待値未算出/ :
    language === 'en' ? /higher guaranteed score.*estimate unavailable/ : /保底分数更高.*未获得估算/);
  assert.match(comparison, language === 'ja' ? /配牌時に立てた条件付きプラン.*し.*銀.*角.*角.*100/ :
    language === 'en' ? /Conditional plans from the initial hand.*100/ : /初始手牌的条件路线.*100/);
  const opening = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    attack_and_block_plan: {steps: [['3', '5'], ['3', '6']], receive_reserves: ['1', '6', '7']},
  })), language, 'attack');
  assert.match(opening, language === 'ja' ? /馬を伏せて金で攻める.*受けに残す駒：し・角・飛/ :
    language === 'en' ? /hide .*attack with .*Kept for receiving: / : /伏馬、攻金.*保留用于接牌：/);
  const blockPreference = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    opening_block_receive_preference: {
      previous_action: ['attack_after_block', '1', '6'],
      selected_action: ['attack_after_block', '7', '6'],
      royal_only_attacks: 3,
      previous_receive_types: ['3', '4', '5', '6', '7'],
      receive_types: ['1', '3', '4', '5', '6', '7'],
    },
  })), language, 'attack');
  assert.match(blockPreference, language === 'ja' ? /3回.*しから飛.*5種類から6種類/ :
    language === 'en' ? /3 with either block.*from 5 to 6/ : /3次.*6种.*5种/);
  const laterBlock = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    later_block_receive_preference: {
      previous_action: ['attack_after_block', '1', '6'],
      selected_action: ['attack_after_block', '7', '6'],
      attack_number: 2, receive_width: 4, previous_receive_width: 3,
      strong_followups: ['7'],
    },
  })), language, 'attack');
  assert.match(laterBlock, language === 'ja' ? /2回目.*角.*しから飛.*3種類から4種類.*次の強い攻めには飛/ :
    language === 'en' ? /Attack 2.*from 3 to 4.*strong setup attack/ : /第2次.*伏牌从し改为飞.*3种增至4种.*继续强攻/);
  const lastReceiver = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    later_block_receive_preference: {
      previous_action: ['attack_after_block', '1', '7'],
      selected_action: ['attack_after_block', '3', '7'],
      attack_number: 2, receive_width: 9, previous_receive_width: 8,
      preserved_receiver: '1', planned_followup: '4',
    },
  })), language, 'attack');
  assert.match(lastReceiver, language === 'ja' ? /飛で攻める.*馬.*最後のし.*8種類から9種類.*一巡.*銀/ :
    language === 'en' ? /Attack with.*last .*8 to 9.*goes around.*next/ :
      /用飞进攻.*伏下馬.*最后一枚し.*8种增至9种.*用银继续进攻/);
  const royalFollowup = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    royal_receive_followup: {
      previous_action: ['attack', null, '8'],
      selected_action: ['attack', null, '1'],
      royal_unanswered_finish_mass: 0,
      candidates: [{
        action: ['attack', null, '1'],
        enemy_last_shi_cover_mass: 0.394,
        ally_receive_opportunity_mass: 0.152,
      }],
    },
  })), language, 'attack');
  assert.match(royalFollowup, /0%.*39%.*15%/);
  assert.match(royalFollowup, language === 'ja' ? /玉.*し.*相方/ :
    language === 'en' ? /royal|Gyoku|Jewel|partner/i : /玉.*し.*搭档/);
  const shiLance = context.localizeGameLogAttackCandidates(encodeURIComponent(JSON.stringify({
    ally_shi_lance_routes: {
      routes: [
        {value: -90},
        {value: -85},
        {value: -45, continued_after_lap: 0.54, enemy_interception: 0.84,
          counterattack_covered: 0.19, direct_loss: 0.08},
      ],
    },
  })), language, 'receive');
  assert.match(shiLance, /-90.*-85.*-45.*54%.*84%.*19%.*8%/);
  assert.match(shiLance, language === 'ja' ? /パス.*し受けし.*し受け香/ :
    language === 'en' ? /Pass.*attack shi.*attack lance/ : /跳过.*接し攻し.*接し攻香/);
}
console.log('Receive proofs, guaranteed-route comparisons and opening plan logs passed in all three languages');

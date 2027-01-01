// One local voice channel. The server chooses the line once for all viewers.
window.goitaKanburiVoice = (() => {
    const clips = new Map([
        ["寒ブリ、参上！", "entrance"],
        ["さすが相方！", "partner-win"],
        ["し攻めだ！", "pawn"],
        ["香ばっかりだ！", "lances"],
        ["そんなぁ～！", "double-loss"],
        ["海に帰ります…", "shutout"],
        ["よろしくね！", "hello"],
        ["いくよ！", "attack"],
        ["さあ、泳ぐぞ！", "start"],
        ["リーチ！", "reach"],
        ["あと一歩！", "partner-reach"],
        ["敵がリーチ！", "danger"],
        ["ナイス！", "nice"],
        ["いいぞ相方！", "cheer"],
        ["そう来たか…", "watch"],
        ["ふむふむ…", "hmm"],
        ["やった！", "win"],
        ["その調子！", "keep-going"],
        ["もう一枚！？", "repeat"],
    ]);
    const cache = new Map();
    let context, output, playing, lastId;
    let generation = 0;
    let duck = 1;
    let level = 0.7;

    function volume(value) {
        return Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 70;
    }

    // Called from a user gesture, including Save and Preview on mobile.
    function unlock() {
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!AudioContext) return;
        try {
            if (!context) {
                context = new AudioContext();
                output = context.createGain();
                output.connect(context.destination);
            }
            if (context.state !== "running") context.resume().catch(() => {});
        } catch (_) { /* Text is still available when audio is unsupported. */ }
    }

    function stop() {
        generation++;
        if (playing) {
            playing.stop();
            playing = null;
        }
    }

    function load(clip) {
        if (!cache.has(clip)) {
            const request = fetch(`/static/sounds/kanburi/${clip}.mp3`)
                .then(response => {
                    if (!response.ok) throw new Error("Voice clip unavailable");
                    return response.arrayBuffer();
                })
                .then(bytes => context.decodeAudioData(bytes))
                .catch(() => {
                    cache.delete(clip);
                    return null;
                });
            cache.set(clip, request);
        }
        return cache.get(clip);
    }

    async function play(clip, value, remaining) {
        stop();
        const ticket = generation;
        level = volume(value) / 100;
        if (!output || !level || document.hidden) return;
        const expires = performance.now() + remaining;
        const buffer = await load(clip);
        if (!buffer || ticket !== generation || context.state !== "running" ||
            document.hidden || performance.now() >= expires) return;
        output.gain.value = level * duck;
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(output);
        source.onended = () => { if (playing === source) playing = null; };
        playing = source;
        source.start();
    }

    function sync(reaction, settings) {
        // Ignore repeated state updates and the client-only thinking bubble.
        if (!reaction?.id || reaction.id === lastId) return;
        lastId = reaction.id;
        const clip = clips.get(reaction.text);
        if (!clip || !settings.enableKanburiVoice || reaction.remaining_ms < 1000) {
            generation++; // Cancel an old download without cutting off a spoken word.
            return;
        }
        void play(clip, settings.kanburiVoiceVolume, reaction.remaining_ms);
    }

    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
    return {
        volume, unlock, sync, stop,
        apply(settings) {
            stop();
            if (settings.enableKanburiVoice) unlock();
        },
        preview(value) {
            unlock();
            void play("entrance", Number(value), 5000);
        },
        setDucking(multiplier) {
            duck = multiplier;
            if (output) output.gain.value = level * duck;
        },
    };
})();

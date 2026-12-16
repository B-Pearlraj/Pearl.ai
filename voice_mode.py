"""
voice_mode.py
-------------
Hands-free "Voice mode" for Pearl.Ai - a full-screen voice conversation
in the style of ChatGPT's voice screen.

    1. Tap the waveform button inside the chat box -> the orb screen opens.
    2. Just talk. The browser listens, notices when you stop speaking and
       sends a short recording to the server.
    3. The server transcribes it with Gemini (voice_service.py). Gemini
       detects the language by itself (Tamil, English, Hindi, mixed ...),
       so there is NO language menu.
    4. Pearl answers in the language you spoke, and the answer is read aloud:
         - English        -> the browser's own voice (free, instant)
         - other languages -> Gemini text-to-speech (tts_service.py);
                              if that fails the browser voice is tried
    5. Pearl listens again. Tap the orb to interrupt, mic to mute, X to end.

Python hooks used by app.py:
    CONTROLLER_LOADER                 installs the screen + button (once)
    transcribe_clip(data, fn)         recording -> (text, failed)
    agent_prompt(text)                "answer short, in the user's language"
    build_payload(reply, strip, tts)  what the browser needs to speak
    empty_payload(text)               "nothing to answer, listen again"
    speak_script(payload)             JS that hands the answer to the screen

No new Python packages are needed.
"""

import base64
import json
import re
import uuid

import tts_service

# longest reply read aloud in voice mode (keeps answers snappy)
MAX_SPOKEN_CHARS = 700

VOICE_HINT = (
    "\n\n[VOICE CONVERSATION] The user is talking to you by voice and your "
    "answer will be read aloud. Reply in the language the user spoke "
    "(Tamil in Tamil script, Hindi in Devanagari, English in English; if they "
    "mix Tamil and English, answer in Tamil and keep technical words in "
    "English). Use 1 to 4 short, natural, spoken sentences. No markdown, no "
    "bullet points, no emojis, no URLs and no code. If more detail is needed, "
    "give the key point and offer to continue."
)


# ------------------------------------------------------------------
# Python side
# ------------------------------------------------------------------

def transcribe_clip(data: bytes, transcribe_fn):
    """Recording -> (text, failed). `failed` is True only on a real error."""
    try:
        text = (transcribe_fn(data, "audio/wav") or "").strip()
    except Exception as exc:
        print(f"[voice-mode] transcription failed: {exc}")
        return "", True
    if not re.search(r"\w", text):          # only punctuation / nothing
        return "", False
    return text, False


def agent_prompt(prompt: str) -> str:
    return prompt + VOICE_HINT


def _shorten(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "),
              cut.rfind("\u0964"), cut.rfind("\u3002"))
    if end > limit // 2:
        return cut[: end + 1].strip()
    space = cut.rfind(" ")
    return (cut[:space] if space > limit // 2 else cut).strip()


def empty_payload(text: str = "") -> dict:
    """Used when there is nothing to answer: the screen just listens again
    (or speaks the short `text`, e.g. an apology)."""
    return {"id": uuid.uuid4().hex, "text": text, "audio": "", "mime": "audio/wav"}


def build_payload(reply: str, strip_fn, synth_fn) -> dict:
    """
    reply     the assistant's answer (Markdown)
    strip_fn  app.strip_markdown_for_speech
    synth_fn  app.cached_speech  (text -> (wav_bytes, shortened))
    """
    speech = " ".join(strip_fn(reply or "").split())
    speech = _shorten(speech)

    audio = ""
    if speech and tts_service.prefers_server_voice(speech):
        try:
            wav, _ = synth_fn(speech)
            audio = base64.b64encode(wav).decode("ascii")
        except Exception as exc:                      # quota, network ...
            print(f"[voice-mode] server voice failed, using browser voice: {exc}")

    payload = empty_payload(speech)
    payload["audio"] = audio
    return payload


def speak_script(payload: dict) -> str:
    """JS (run in the hidden iframe) that hands the answer to the screen."""
    data = (
        json.dumps(payload, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return (
        "(function () {\n"
        "  var W; try { W = window.parent; void W.document; } catch (e) { return; }\n"
        "  var P = %s;\n"
        "  function go(n) {\n"
        "    if (W.__pearlVoice && W.__pearlVoice.speak) { W.__pearlVoice.speak(P); }\n"
        "    else if (n < 30) { setTimeout(function () { go(n + 1); }, 150); }\n"
        "  }\n"
        "  go(0);\n"
        "})();\n"
    ) % data


# ------------------------------------------------------------------
# Browser side (installed once into the PARENT page, so it keeps running
# across every Streamlit rerun)
# ------------------------------------------------------------------

_CONTROLLER_JS = r"""
(function () {
  var VERSION = __VERSION__;
  var D = document, W = window;
  if (W.__pearlVoice) { try { W.__pearlVoice.destroy(); } catch (e) {} }

  var UPLOAD_SEL = '[class*="st-key-micguard_voice_up"] input[type="file"]';
  var SILENT = 'data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=';
  var SPEECH_END_MS = 1300;      // silence that ends your sentence
  var MIN_SPEECH_MS = 350;       // shorter sounds are ignored (coughs, clicks)
  var MAX_UTTER_MS = 30000;

  var synth = W.speechSynthesis;
  var active = false, muted = false, status = 'idle';
  var ac = null, stream = null, srcNode = null, proc = null, mute0 = null;
  var player = null, token = 0, lastId = '', watchdog = null, timers = [];
  var pre = [], utter = [], loud = 0, speechMs = 0, silenceMs = 0, totalMs = 0;
  var noise = 0.004, micLevel = 0, lvl = 0, raf = 0, speakT0 = 0;

  // ================= styles =================
  var style = D.createElement('style');
  style.id = 'pv-style';
  style.textContent = [
    '#pv-btn{display:none;align-items:center;justify-content:center;flex:0 0 auto;border:0;padding:0;',
    'border-radius:50%;cursor:pointer;color:#fff;margin:0 2px;',
    'background:linear-gradient(135deg,#ff5fa2,#a855f7);box-shadow:0 2px 10px rgba(168,85,247,.45);}',
    '#pv-btn:hover{filter:brightness(1.12);}',
    '#pv-btn.float{position:fixed;right:16px;bottom:96px;z-index:1000;width:44px;height:44px;}',

    '#pv-ov{position:fixed;inset:0;z-index:999999;display:none;flex-direction:column;align-items:center;',
    'height:100vh;height:100dvh;overflow:hidden;color:#e9ecff;font-family:inherit;',
    'padding-top:env(safe-area-inset-top,0px);-webkit-tap-highlight-color:transparent;user-select:none;',
    'background:radial-gradient(120% 85% at 50% 40%,#151b42 0%,#080b1f 55%,#03040c 100%);}',
    '#pv-ov.open{display:flex;}',

    '#pv-stage{flex:1 1 auto;min-height:0;width:100%;display:flex;align-items:center;justify-content:center;}',
    '#pv-breath{position:relative;display:flex;align-items:center;justify-content:center;animation:pvBreath 4.4s ease-in-out infinite;}',
    '#pv-glow{position:absolute;left:-60%;top:-60%;width:220%;height:220%;pointer-events:none;border-radius:50%;',
    'background:radial-gradient(circle,rgba(255,95,170,.42) 0%,rgba(168,85,247,.2) 30%,rgba(79,91,255,0) 60%);',
    'opacity:calc(.6 + var(--lvl,0) * .4);transform:scale(calc(.9 + var(--lvl,0) * .35));transition:transform .09s linear;}',
    '#pv-orb{--d:clamp(150px,min(50vw,38vh),300px);width:var(--d);height:var(--d);border-radius:50%;',
    'position:relative;overflow:hidden;cursor:pointer;isolation:isolate;',
    'background:radial-gradient(circle at 50% 55%,#ff7ab6 0%,#b04df0 55%,#4a3df5 100%);',
    'transform:scale(calc(1 + var(--lvl,0) * .24));transition:transform .09s linear,filter .5s;',
    'box-shadow:inset 0 0 36px rgba(255,255,255,.22);}',
    '#pv-orb i{position:absolute;border-radius:50%;filter:blur(18px);opacity:.88;}',
    '#pv-orb .a{width:78%;height:78%;left:-14%;top:-10%;background:#ff8a3d;',
    'animation:pvA calc(9s / var(--spd,1)) ease-in-out infinite;}',
    '#pv-orb .b{width:70%;height:70%;right:-16%;top:8%;background:#4f5bff;',
    'animation:pvB calc(11s / var(--spd,1)) ease-in-out infinite;}',
    '#pv-orb .c{width:64%;height:64%;left:12%;bottom:-18%;background:#ff2e93;',
    'animation:pvC calc(13s / var(--spd,1)) ease-in-out infinite;}',
    '#pv-orb::after{content:"";position:absolute;inset:0;border-radius:50%;z-index:2;pointer-events:none;',
    'background:radial-gradient(circle at 32% 24%,rgba(255,255,255,.38),rgba(255,255,255,0) 42%);}',
    '@keyframes pvA{0%,100%{transform:translate(0,0) scale(1);}50%{transform:translate(48%,34%) scale(1.25);}}',
    '@keyframes pvB{0%,100%{transform:translate(0,0) scale(1);}50%{transform:translate(-52%,26%) scale(1.15);}}',
    '@keyframes pvC{0%,100%{transform:translate(0,0) scale(1);}50%{transform:translate(30%,-46%) scale(1.3);}}',
    '@keyframes pvBreath{0%,100%{transform:scale(1);}50%{transform:scale(1.045);}}',
    '@keyframes pvThink{0%,100%{transform:scale(.84);}50%{transform:scale(.94);}}',
    '#pv-ov[data-s=hearing]{--spd:2.4;}',
    '#pv-ov[data-s=thinking]{--spd:3.6;}',
    '#pv-ov[data-s=thinking] #pv-breath{animation:pvThink 1.3s ease-in-out infinite;}',
    '#pv-ov[data-s=speaking]{--spd:2;}',
    '#pv-ov[data-s=paused] #pv-orb{filter:saturate(.2) brightness(.55);}',
    '#pv-ov[data-s=paused] #pv-glow{opacity:.15;}',
    '#pv-ov[data-s=paused] #pv-breath{animation:none;}',
    '#pv-orb,#pv-orb i{--spd:inherit;}',

    '#pv-cap{width:min(720px,90vw);min-height:92px;text-align:center;padding:0 4px 10px;flex:0 0 auto;}',
    '#pv-status{font-size:15px;font-weight:600;letter-spacing:.3px;color:#c9cffc;}',
    '#pv-text{margin-top:8px;font-size:clamp(14px,1.8vw,17px);line-height:1.5;color:#8f98c4;',
    'display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;}',

    '#pv-bar{flex:0 0 auto;display:flex;gap:20px;justify-content:center;align-items:center;',
    'padding:6px 0 calc(30px + env(safe-area-inset-bottom,0px));}',
    '.pv-b{width:60px;height:60px;border-radius:50%;border:0;padding:0;display:flex;align-items:center;',
    'justify-content:center;cursor:pointer;color:#fff;transition:transform .15s,background .2s;}',
    '.pv-b:active{transform:scale(.92);}',
    '#pv-mute{background:rgba(255,255,255,.12);}',
    '#pv-mute.off{background:#fff;color:#0b1030;}',
    '#pv-end{background:linear-gradient(135deg,#6d5efc,#a855f7);box-shadow:0 4px 18px rgba(109,94,252,.5);}',
    '@media (max-height:520px){#pv-cap{min-height:60px;}.pv-b{width:50px;height:50px;}}'
  ].join('');
  D.head.appendChild(style);

  // ================= icons =================
  var ICON_WAVE = '<svg width="55%" height="55%" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.6" stroke-linecap="round"><path d="M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4"/></svg>';
  var ICON_MIC = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="3" width="6" height="12" rx="3"/>' +
    '<path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>';
  var ICON_MIC_OFF = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="3" width="6" height="12" rx="3"/>' +
    '<path d="M5 11a7 7 0 0 0 14 0M12 18v3M3 3l18 18"/></svg>';
  var ICON_X = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.4" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>';

  // ================= launcher button (inside the chat box) =================
  var btn = D.createElement('button');
  btn.id = 'pv-btn';
  btn.type = 'button';
  btn.title = 'Voice mode';
  btn.setAttribute('aria-label', 'Start voice conversation');
  btn.innerHTML = ICON_WAVE;

  // Put the button in the same row as the chat box's mic / send buttons, and
  // copy the mic button's size, so it lines up on every screen size.
  function mount() {
    if (active) return;
    var box = D.querySelector('[data-testid="stChatInput"]');
    var send = D.querySelector('[data-testid="stChatInputSubmitButton"]');
    var mic = D.querySelector('[data-testid="stChatInputMicButton"]');
    if (!box) { btn.style.display = 'none'; return; }

    if (send && send.parentElement && box.contains(send.parentElement)) {
      var host = send.parentElement;
      if (btn.parentElement !== host || btn.nextSibling !== send) host.insertBefore(btn, send);
      btn.classList.remove('float');
      var ref = mic || send, r = ref.getBoundingClientRect();
      var s = Math.max(32, Math.min(56, Math.round(r.height || r.width || 36)));
      btn.style.width = s + 'px';
      btn.style.height = s + 'px';
    } else {
      if (btn.parentElement !== D.body) D.body.appendChild(btn);
      btn.classList.add('float');
      btn.style.width = btn.style.height = '';
    }
    btn.style.display = 'flex';
  }
  var placer = W.setInterval(mount, 500);
  mount();

  // ================= the voice screen =================
  var ov = D.createElement('div');
  ov.id = 'pv-ov';
  ov.setAttribute('role', 'dialog');
  ov.setAttribute('aria-label', 'Voice conversation');
  ov.innerHTML =
    '<div id="pv-stage"><div id="pv-breath"><div id="pv-glow"></div><div id="pv-orb" role="button" aria-label="Pearl">' +
    '<i class="a"></i><i class="b"></i><i class="c"></i></div></div></div>' +
    '<div id="pv-cap"><div id="pv-status"></div><div id="pv-text"></div></div>' +
    '<div id="pv-bar">' +
    '<button id="pv-mute" class="pv-b" type="button" aria-label="Mute microphone">' + ICON_MIC + '</button>' +
    '<button id="pv-end" class="pv-b" type="button" aria-label="End voice mode">' + ICON_X + '</button>' +
    '</div>';
  D.body.appendChild(ov);

  var orb = ov.querySelector('#pv-orb');
  var stEl = ov.querySelector('#pv-status');
  var txEl = ov.querySelector('#pv-text');
  var muteBtn = ov.querySelector('#pv-mute');
  var endBtn = ov.querySelector('#pv-end');

  var LABELS = {
    idle: '', listening: 'Listening\u2026', hearing: 'Listening\u2026', thinking: 'Thinking\u2026',
    speaking: 'Tap the orb to interrupt', paused: 'Microphone is off'
  };

  function setStatus(s, text) {
    status = s;
    ov.setAttribute('data-s', s);
    stEl.textContent = LABELS[s] !== undefined ? LABELS[s] : s;
    if (text !== undefined) txEl.textContent = text;
  }

  function later(fn, ms) {
    var id = W.setTimeout(fn, ms);
    timers.push(id);
    return id;
  }

  // orb animation: follows your voice while you talk, a soft wave while Pearl speaks
  function frame(t) {
    raf = W.requestAnimationFrame(frame);
    var target = 0;
    if (status === 'listening' || status === 'hearing') target = Math.min(1, micLevel * 7);
    else if (status === 'speaking') {
      var s = t / 1000;
      target = Math.max(0, .38 + .22 * Math.sin(s * 7.1) + .14 * Math.sin(s * 12.7 + 1.3) + .08 * Math.sin(s * 3.1));
    }
    lvl += (target - lvl) * .25;
    ov.style.setProperty('--lvl', lvl.toFixed(3));
  }

  // ================= microphone =================
  async function startMic() {
    if (stream) return true;
    var AC = W.AudioContext || W.webkitAudioContext;
    if (!AC || !W.navigator.mediaDevices || !W.navigator.mediaDevices.getUserMedia) {
      setStatus('paused', 'This browser cannot use the microphone here. Please use Chrome, Edge or Safari on https.');
      return false;
    }
    try {
      stream = await W.navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
      });
    } catch (e) {
      muted = true;
      muteBtn.classList.add('off'); muteBtn.innerHTML = ICON_MIC_OFF;
      setStatus('paused', 'The microphone is blocked. Allow it in the address bar, then tap the mic button.');
      return false;
    }
    if (!active) { stopMicTracks(); return false; }
    if (!ac) ac = new AC();
    try { await ac.resume(); } catch (e) {}
    srcNode = ac.createMediaStreamSource(stream);
    proc = ac.createScriptProcessor(4096, 1, 1);
    mute0 = ac.createGain(); mute0.gain.value = 0;
    srcNode.connect(proc); proc.connect(mute0); mute0.connect(ac.destination);
    proc.onaudioprocess = onChunk;
    return true;
  }

  function stopMicTracks() {
    try { if (proc) { proc.onaudioprocess = null; proc.disconnect(); } } catch (e) {}
    try { if (srcNode) srcNode.disconnect(); } catch (e) {}
    try { if (mute0) mute0.disconnect(); } catch (e) {}
    try { if (stream) stream.getTracks().forEach(function (t) { t.stop(); }); } catch (e) {}
    try { if (ac) ac.close(); } catch (e) {}
    proc = srcNode = mute0 = stream = ac = null;
  }

  // voice activity detection: records one sentence at a time
  function onChunk(e) {
    if (!active || muted || (status !== 'listening' && status !== 'hearing')) { micLevel *= .8; return; }
    var d = e.inputBuffer.getChannelData(0), n = d.length, sum = 0, i;
    for (i = 0; i < n; i++) sum += d[i] * d[i];
    var rms = Math.sqrt(sum / n);
    micLevel = micLevel * .55 + rms * .45;
    var ms = n / e.inputBuffer.sampleRate * 1000;
    var thr = Math.max(0.015, noise * 3.5);
    var copy = new Float32Array(d);

    if (status === 'listening') {
      if (rms < thr) noise = noise * .95 + rms * .05;
      pre.push(copy); if (pre.length > 4) pre.shift();
      loud = rms > thr ? loud + 1 : 0;
      if (loud >= 2) {
        setStatus('hearing', '');
        utter = pre.slice(); pre = [];
        speechMs = loud * ms; silenceMs = 0; totalMs = utter.length * ms;
      }
    } else {
      utter.push(copy); totalMs += ms;
      if (rms > thr) { silenceMs = 0; speechMs += ms; } else { silenceMs += ms; }
      if (silenceMs >= SPEECH_END_MS || totalMs >= MAX_UTTER_MS) finishUtterance(e.inputBuffer.sampleRate);
    }
  }

  function finishUtterance(rate) {
    var chunks = utter; utter = []; pre = []; loud = 0;
    if (speechMs < MIN_SPEECH_MS) { setStatus('listening', ''); return; }   // just noise
    var blob = encodeWav(chunks, rate);
    if (uploadClip(blob)) {
      setStatus('thinking', '');
      W.clearTimeout(watchdog);
      // never get stuck on "Thinking": give up after 2.5 minutes
      watchdog = W.setTimeout(function () {
        if (active && status === 'thinking') { setStatus('listening', ''); }
      }, 150000);
    } else {
      setStatus('listening', '');
    }
  }

  // 16 kHz, mono, 16-bit WAV (what Gemini transcription expects)
  function encodeWav(chunks, rate) {
    var total = 0, i, j;
    chunks.forEach(function (c) { total += c.length; });
    var buf = new Float32Array(total), off = 0;
    chunks.forEach(function (c) { buf.set(c, off); off += c.length; });
    var OUT = 16000, ratio = rate / OUT, len = Math.floor(total / ratio);
    var pcm = new Int16Array(len);
    for (i = 0; i < len; i++) {
      var a = Math.floor(i * ratio), b = Math.min(total, Math.max(a + 1, Math.floor((i + 1) * ratio)));
      var acc = 0;
      for (j = a; j < b; j++) acc += buf[j];
      var v = acc / (b - a);
      v = Math.max(-1, Math.min(1, v));
      pcm[i] = v < 0 ? v * 0x8000 : v * 0x7FFF;
    }
    var out = new ArrayBuffer(44 + pcm.length * 2), dv = new DataView(out);
    function str(p, s) { for (var k = 0; k < s.length; k++) dv.setUint8(p + k, s.charCodeAt(k)); }
    str(0, 'RIFF'); dv.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
    dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, OUT, true); dv.setUint32(28, OUT * 2, true); dv.setUint16(32, 2, true);
    dv.setUint16(34, 16, true); str(36, 'data'); dv.setUint32(40, pcm.length * 2, true);
    for (i = 0; i < pcm.length; i++) dv.setInt16(44 + i * 2, pcm[i], true);
    return new W.Blob([out], { type: 'audio/wav' });
  }

  // hand the recording to the hidden Streamlit file box
  function uploadClip(blob) {
    var inp = D.querySelector(UPLOAD_SEL);
    if (!inp) { setStatus('paused', 'The voice upload box was not found. Please refresh the page.'); return false; }
    try {
      var dt = new W.DataTransfer();
      dt.items.add(new W.File([blob], 'voice-' + Date.now() + '.wav', { type: 'audio/wav' }));
      inp.files = dt.files;
      inp.dispatchEvent(new W.Event('change', { bubbles: true }));
      return true;
    } catch (e) {
      setStatus('paused', 'Could not send the recording.');
      return false;
    }
  }

  // ================= speaking =================
  function stopSpeech() {
    token++;
    if (synth) { try { synth.cancel(); } catch (e) {} }
    if (player) { try { player.pause(); } catch (e) {} }
  }

  // stop the per-message "Read aloud" voice too
  function stopReadAloud() {
    try {
      W.__pearlSpeakId = null; W.__pearlLoadingId = null;
      if (W.__pearlAudio) { W.__pearlAudio.pause(); W.__pearlAudio = null; }
    } catch (e) {}
  }

  // iPhone / Safari only play sound that was "unlocked" by a tap
  function unlockAudio() {
    try {
      if (!player) player = new W.Audio();
      player.src = SILENT;
      var p = player.play(); if (p && p.catch) p.catch(function () {});
    } catch (e) {}
    try {
      if (synth) { var u = new W.SpeechSynthesisUtterance(' '); u.volume = 0; synth.speak(u); }
    } catch (e) {}
  }

  var SCRIPTS = [
    ['ta-IN', /[\u0B80-\u0BFF]/g], ['hi-IN', /[\u0900-\u097F]/g], ['te-IN', /[\u0C00-\u0C7F]/g],
    ['kn-IN', /[\u0C80-\u0CFF]/g], ['ml-IN', /[\u0D00-\u0D7F]/g], ['bn-IN', /[\u0980-\u09FF]/g],
    ['gu-IN', /[\u0A80-\u0AFF]/g], ['pa-IN', /[\u0A00-\u0A7F]/g], ['ar-SA', /[\u0600-\u06FF]/g],
    ['ru-RU', /[\u0400-\u04FF]/g], ['ja-JP', /[\u3040-\u30FF]/g], ['ko-KR', /[\uAC00-\uD7AF]/g],
    ['zh-CN', /[\u4E00-\u9FFF]/g]
  ];

  function detectLang(text) {
    var letters = (text.match(/\p{L}/gu) || []).length, best = '', bestN = 0;
    SCRIPTS.forEach(function (s) {
      var n = (text.match(s[1]) || []).length;
      if (n > bestN) { best = s[0]; bestN = n; }
    });
    return letters && bestN / letters > 0.08 ? best : 'en-IN';
  }

  function chunksOf(text) {
    var parts = text.match(/[^.!?\n\u0964\u0965\u3002]+[.!?\u0964\u0965\u3002]*\s*/g) || [text];
    var out = [], cur = '';
    parts.forEach(function (p) {
      if (cur && (cur + p).length > 200) { out.push(cur); cur = p; } else { cur += p; }
    });
    if (cur.trim()) out.push(cur);
    return out;
  }

  function pickVoice(want) {
    var voices = synth ? (synth.getVoices() || []) : [];
    var norm = function (v) { return (v.lang || '').replace('_', '-').toLowerCase(); };
    var w = want.toLowerCase(), base = w.split('-')[0];
    var same = voices.filter(function (v) { return norm(v) === w; });
    var lang = voices.filter(function (v) { return norm(v).split('-')[0] === base; });
    var pool = same.length ? same : lang;
    // prefer the natural / online voices when the device has them
    return pool.find(function (v) { return /natural|neural|google/i.test(v.name); }) || pool[0] || null;
  }

  function browserSpeak(text, myToken, done) {
    if (!synth) { done(); return; }
    var want = detectLang(text), voice = pickVoice(want);
    if (want.indexOf('en') !== 0 && !voice) {
      txEl.textContent = txEl.textContent + '  (no voice for this language on this device)';
      later(done, 1200); return;
    }
    var list = chunksOf(text), i = 0;
    (function next() {
      if (myToken !== token) return;
      if (i >= list.length) { done(); return; }
      var u = new W.SpeechSynthesisUtterance(list[i++]);
      u.lang = voice ? voice.lang : want;
      if (voice) { try { u.voice = voice; } catch (e) {} }
      u.onend = next;
      u.onerror = function () { if (myToken === token) done(); };
      synth.speak(u);
    })();
  }

  function serverSpeak(p, myToken, done) {
    try {
      var bin = W.atob(p.audio), n = bin.length, bytes = new W.Uint8Array(n), i;
      for (i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
      var url = W.URL.createObjectURL(new W.Blob([bytes], { type: p.mime || 'audio/wav' }));
      if (!player) player = new W.Audio();
      var a = player;
      a.onended = function () { W.URL.revokeObjectURL(url); if (myToken === token) done(); };
      a.onerror = function () { if (myToken === token) browserSpeak(p.text, myToken, done); };
      a.src = url;
      var pr = a.play();
      if (pr && pr.catch) pr.catch(function () { if (myToken === token) browserSpeak(p.text, myToken, done); });
    } catch (e) { browserSpeak(p.text, myToken, done); }
  }

  function backToListening() {
    if (!active) return;
    pre = []; utter = []; loud = 0;
    if (muted) setStatus('paused'); else setStatus('listening', '');
  }

  function speak(p) {
    if (!active || !p || p.id === lastId) return;      // closed meanwhile / duplicate
    lastId = p.id;
    W.clearTimeout(watchdog);
    stopReadAloud();
    stopSpeech();
    var my = token;
    if (!p.text) { backToListening(); return; }
    setStatus('speaking', p.text);
    var done = function () {
      if (my !== token || !active) return;
      later(backToListening, 350);
    };
    if (p.audio) serverSpeak(p, my, done); else browserSpeak(p.text, my, done);
  }

  // ================= open / close =================
  async function open() {
    if (active) return;
    active = true; muted = false;
    stopReadAloud();
    unlockAudio();
    // create the audio engine inside this tap (needed by iPhone / Safari)
    var AC = W.AudioContext || W.webkitAudioContext;
    if (AC && !ac) { ac = new AC(); try { ac.resume(); } catch (e) {} }
    muteBtn.classList.remove('off'); muteBtn.innerHTML = ICON_MIC;
    btn.style.display = 'none';
    ov.classList.add('open');
    setStatus('listening', '');
    raf = W.requestAnimationFrame(frame);
    await startMic();
  }

  function close() {
    var wasActive = active;
    active = false;
    stopSpeech();
    W.clearTimeout(watchdog);
    timers.forEach(function (t) { W.clearTimeout(t); }); timers = [];
    W.cancelAnimationFrame(raf);
    stopMicTracks();
    pre = []; utter = []; loud = 0; lvl = 0;
    ov.classList.remove('open');
    ov.style.setProperty('--lvl', '0');
    setStatus('idle', '');
    if (wasActive) mount();
  }

  btn.addEventListener('click', open);
  endBtn.addEventListener('click', close);

  muteBtn.addEventListener('click', async function () {
    if (!muted) {
      muted = true; muteBtn.classList.add('off'); muteBtn.innerHTML = ICON_MIC_OFF;
      pre = []; utter = []; loud = 0;
      if (status === 'listening' || status === 'hearing') setStatus('paused', '');
    } else {
      muted = false; muteBtn.classList.remove('off'); muteBtn.innerHTML = ICON_MIC;
      if (!stream) { var ok = await startMic(); if (!ok) return; }
      if (status === 'paused') setStatus('listening', '');
    }
  });

  orb.addEventListener('click', async function () {
    if (status === 'speaking') { stopSpeech(); backToListening(); }
    else if (status === 'paused' && muted) { muteBtn.click(); }
  });

  D.addEventListener('keydown', function (e) { if (active && e.key === 'Escape') close(); });

  W.__pearlVoice = {
    version: VERSION,
    speak: speak,
    open: open,
    close: close,
    destroy: function () {
      close();
      W.clearInterval(placer);
      [btn, ov, style].forEach(function (n) { if (n && n.parentNode) n.parentNode.removeChild(n); });
      W.__pearlVoice = null;
    }
  };
})();
"""

VOICE_VERSION = 4


def _controller_code() -> str:
    return _CONTROLLER_JS.replace("__VERSION__", str(VOICE_VERSION))


# Runs in the hidden iframe: puts the controller into the PARENT page (once),
# so the voice screen keeps running across Streamlit reruns.
CONTROLLER_LOADER = (
    "(function () {\n"
    "  var W; try { W = window.parent; void W.document.body; } catch (e) { return; }\n"
    "  if (W.__pearlVoice && W.__pearlVoice.version === %d) return;\n"
    "  var s = W.document.createElement('script');\n"
    "  s.textContent = %s;\n"
    "  W.document.head.appendChild(s);\n"
    "})();\n"
) % (VOICE_VERSION, json.dumps(_controller_code(), ensure_ascii=True))

"""
voice_mode.py
-------------
Hands-free "Voice mode" for Pearl.Ai (like ChatGPT's "Start Voice").

    1. Press the waveform button next to the mic -> a full-screen orb opens.
    2. You speak. The browser turns your speech into text (free, no API key).
    3. Pearl answers. The answer is spoken aloud:
         - English  -> the browser's own voice (free, instant, unlimited)
         - Tamil / Hindi / other languages -> Gemini text-to-speech
           (tts_service.py, same GEMINI_API_KEY). If that fails, the
           browser voice is tried instead.
    4. Pearl starts listening again, so you can just keep talking.

How it plugs into app.py (all four hooks are tiny):
    voice_mode.split_tag(prompt)         -> (clean_prompt, came_from_voice)
    voice_mode.agent_prompt(prompt)      -> adds "answer short, speakable"
    voice_mode.build_payload(...)        -> text + (optional) server audio
    voice_mode.speak_script(payload)     -> JS that makes the browser speak it
    voice_mode.CONTROLLER_LOADER         -> installs the orb + button once

No new Python packages are needed.
"""

import base64
import json
import re
import uuid

import tts_service

# An invisible marker the browser puts in front of a message that was SPOKEN,
# so Python knows this turn must be answered by voice. It is removed before
# the message is shown or sent to the AI.
VOICE_TAG = "\u2063\u2063"

# longest reply that is read aloud in voice mode (keeps the answer snappy)
MAX_SPOKEN_CHARS = 700

VOICE_HINT = (
    "\n\n[VOICE CONVERSATION] The user is talking to you by voice and your "
    "answer will be read aloud. Reply in the same language the user spoke, in "
    "1 to 4 short, natural, spoken sentences. No markdown, no bullet points, "
    "no emojis, no URLs and no code. If more detail is needed, give the key "
    "point and offer to continue."
)


# ------------------------------------------------------------------
# Python side
# ------------------------------------------------------------------

def split_tag(prompt: str):
    """'<tag>hello' -> ('hello', True);  'hello' -> ('hello', False)."""
    if prompt and prompt.startswith(VOICE_TAG):
        return prompt[len(VOICE_TAG):].strip(), True
    return prompt, False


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


def build_payload(reply: str, strip_fn, synth_fn) -> dict:
    """
    reply     the assistant's answer (Markdown)
    strip_fn  app.strip_markdown_for_speech
    synth_fn  app.cached_speech  (text -> (wav_bytes, shortened))
    Returns what the browser needs to speak the answer.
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

    return {
        "id": uuid.uuid4().hex,
        "text": speech,
        "audio": audio,
        "mime": "audio/wav",
    }


def speak_script(payload: dict) -> str:
    """JS (run in the hidden iframe) that hands the answer to the orb."""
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
# Browser side  (installed once into the PARENT page, so it survives
# every Streamlit rerun)
# ------------------------------------------------------------------

_CONTROLLER_JS = r"""
(function () {
  var TAG = __TAG__;
  var VERSION = __VERSION__;
  var D = document, W = window;

  if (W.__pearlVoice) { try { W.__pearlVoice.destroy(); } catch (e) {} }

  var LANGS = [
    ['en-IN', 'English'], ['ta-IN', 'தமிழ் (Tamil)'], ['hi-IN', 'हिन्दी (Hindi)'],
    ['te-IN', 'తెలుగు (Telugu)'], ['ml-IN', 'മലയാളം (Malayalam)'],
    ['kn-IN', 'ಕನ್ನಡ (Kannada)'], ['en-US', 'English (US)']
  ];

  var SR = W.SpeechRecognition || W.webkitSpeechRecognition;
  var synth = W.speechSynthesis;

  var active = false, muted = false, status = 'idle';
  var rec = null, audio = null, token = 0, lastId = '';
  var noSpeech = 0, watchdog = null, timers = [];
  var lang = 'en-IN';
  try { lang = W.localStorage.getItem('pearlVoiceLang') || 'en-IN'; } catch (e) {}

  // ---------------- styles ----------------
  var style = D.createElement('style');
  style.id = 'pearl-voice-style';
  style.textContent = [
    '#pearl-voice-btn{position:fixed;z-index:1000;width:36px;height:36px;border:0;border-radius:50%;',
    'display:none;align-items:center;justify-content:center;cursor:pointer;color:#fff;',
    'background:linear-gradient(135deg,#6d5efc,#a855f7);box-shadow:0 2px 10px rgba(109,94,252,.45);}',
    '#pearl-voice-btn:hover{filter:brightness(1.12);}',
    '#pearl-voice-ov{position:fixed;inset:0;z-index:999999;display:none;flex-direction:column;',
    'align-items:center;justify-content:center;gap:22px;color:#e8ecff;font-family:inherit;',
    'background:radial-gradient(ellipse at 50% 35%,#1b2554 0%,#0b1030 60%,#070a1f 100%);}',
    '#pearl-voice-ov.open{display:flex;}',
    '#pearl-voice-orb{width:170px;height:170px;border-radius:50%;cursor:pointer;position:relative;',
    'background:conic-gradient(from 0deg,#ff5fa2,#ff9a5a,#ffd36e,#ff5fa2);',
    'box-shadow:0 0 60px rgba(255,95,162,.55),0 0 0 10px rgba(255,255,255,.04);transition:transform .2s;}',
    '#pearl-voice-ov[data-s=listening] #pearl-voice-orb{animation:pvPulse 1.6s ease-in-out infinite;}',
    '#pearl-voice-ov[data-s=thinking] #pearl-voice-orb{animation:pvSpin 1.1s linear infinite;filter:saturate(.7);}',
    '#pearl-voice-ov[data-s=speaking] #pearl-voice-orb{animation:pvTalk .7s ease-in-out infinite;}',
    '@keyframes pvPulse{0%,100%{transform:scale(1);}50%{transform:scale(1.09);}}',
    '@keyframes pvSpin{to{transform:rotate(360deg);}}',
    '@keyframes pvTalk{0%,100%{transform:scale(1);}25%{transform:scale(1.14);}60%{transform:scale(.96);}}',
    '#pearl-voice-status{font-size:20px;font-weight:600;letter-spacing:.2px;}',
    '#pearl-voice-text{max-width:min(680px,88vw);min-height:48px;text-align:center;font-size:16px;',
    'line-height:1.5;color:#aab3e6;}',
    '#pearl-voice-bar{display:flex;gap:12px;align-items:center;margin-top:8px;}',
    '#pearl-voice-bar button,#pearl-voice-bar select{height:44px;border-radius:22px;border:1px solid ',
    'rgba(255,255,255,.18);background:rgba(255,255,255,.08);color:#fff;font-size:14px;padding:0 16px;cursor:pointer;}',
    '#pearl-voice-bar select option{color:#000;}',
    '#pearl-voice-bar button.round{width:44px;padding:0;font-size:18px;}',
    '#pearl-voice-bar button.off{background:#7c2d3a;}',
    '#pearl-voice-close{background:#c0364f !important;border-color:#c0364f !important;}'
  ].join('');
  D.head.appendChild(style);

  // ---------------- launcher button (next to the chat mic) ----------------
  var btn = D.createElement('button');
  btn.id = 'pearl-voice-btn';
  btn.type = 'button';
  btn.title = 'Voice mode';
  btn.setAttribute('aria-label', 'Start voice conversation');
  btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.6" stroke-linecap="round"><path d="M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4"/></svg>';
  D.body.appendChild(btn);

  // distance (px) from the right edge of the chat box to the button; raise it
  // if the button sits on top of the mic icon, lower it if it is too far left.
  var RIGHT_OFFSET = 156;

  function place() {
    if (active) { btn.style.display = 'none'; return; }
    var box = D.querySelector('[data-testid="stChatInput"]');
    if (!box) { btn.style.display = 'none'; return; }
    var r = box.getBoundingClientRect();
    if (!r.width) { btn.style.display = 'none'; return; }
    btn.style.display = 'flex';
    btn.style.top = (r.bottom - 66) + 'px';
    btn.style.left = (r.right - RIGHT_OFFSET - 36) + 'px';
  }
  var placer = W.setInterval(place, 400);
  W.addEventListener('resize', place);
  place();

  // ---------------- overlay ----------------
  var ov = D.createElement('div');
  ov.id = 'pearl-voice-ov';
  ov.innerHTML =
    '<div id="pearl-voice-orb" role="button" aria-label="Talk"></div>' +
    '<div id="pearl-voice-status"></div>' +
    '<div id="pearl-voice-text"></div>' +
    '<div id="pearl-voice-bar">' +
    '<select id="pearl-voice-lang" title="Language you speak"></select>' +
    '<button id="pearl-voice-mute" class="round" type="button" title="Mute microphone">&#127908;</button>' +
    '<button id="pearl-voice-close" class="round" type="button" title="End voice mode">&#10005;</button>' +
    '</div>';
  D.body.appendChild(ov);

  var orb = ov.querySelector('#pearl-voice-orb');
  var stEl = ov.querySelector('#pearl-voice-status');
  var txEl = ov.querySelector('#pearl-voice-text');
  var sel = ov.querySelector('#pearl-voice-lang');
  var muteBtn = ov.querySelector('#pearl-voice-mute');
  var closeBtn = ov.querySelector('#pearl-voice-close');

  LANGS.forEach(function (l) {
    var o = D.createElement('option');
    o.value = l[0]; o.textContent = l[1];
    if (l[0] === lang) o.selected = true;
    sel.appendChild(o);
  });

  var LABELS = {
    idle: 'Ready', listening: 'Listening\u2026', thinking: 'Thinking\u2026',
    speaking: 'Speaking\u2026 tap to interrupt', paused: 'Tap the orb to talk'
  };

  function setStatus(s, text) {
    status = s;
    ov.setAttribute('data-s', s);
    stEl.textContent = LABELS[s] || s;
    if (text !== undefined) txEl.textContent = text;
  }

  function later(fn, ms) {
    var id = W.setTimeout(fn, ms);
    timers.push(id);
    return id;
  }

  // ---------------- speech -> text ----------------
  function stopRec() {
    if (rec) {
      var r = rec; rec = null;
      r.onresult = r.onerror = r.onend = null;
      try { r.abort(); } catch (e) {}
    }
  }

  function listen() {
    if (!active || muted) { if (active) setStatus('paused'); return; }
    if (status === 'thinking' || status === 'speaking') return;
    if (!SR) {
      setStatus('paused', 'This browser cannot hear you. Please use Chrome, Edge or Safari.');
      return;
    }
    stopRec();
    var r = new SR();
    rec = r;
    r.lang = lang;
    r.interimResults = true;
    r.continuous = false;
    r.maxAlternatives = 1;
    var finalText = '', handled = false;

    r.onstart = function () { if (rec === r) setStatus('listening', ''); };

    r.onresult = function (e) {
      var interim = '';
      for (var i = e.resultIndex; i < e.results.length; i++) {
        var t = e.results[i][0].transcript;
        if (e.results[i].isFinal) finalText += t; else interim += t;
      }
      txEl.textContent = (finalText + ' ' + interim).trim();
    };

    r.onerror = function (e) {
      var err = e && e.error;
      if (err === 'not-allowed' || err === 'service-not-allowed') {
        handled = true; rec = null; muted = true;
        setStatus('paused', 'Microphone is blocked. Allow it in the address bar, then tap the orb.');
      } else if (err === 'audio-capture') {
        handled = true; rec = null; muted = true;
        setStatus('paused', 'No microphone was found.');
      } else if (err === 'network') {
        handled = true; rec = null; muted = true;
        setStatus('paused', 'Speech recognition needs an internet connection. Tap the orb to retry.');
      }
    };

    r.onend = function () {
      if (rec !== r) return;
      rec = null;
      if (handled || !active) return;
      var said = finalText.trim() || txEl.textContent.trim();
      if (said) { noSpeech = 0; sendToChat(said); return; }
      noSpeech++;
      if (noSpeech >= 4) {
        muted = false; noSpeech = 0;
        setStatus('paused', 'I did not hear anything. Tap the orb to talk.');
        return;
      }
      later(listen, 250);
    };

    try { r.start(); } catch (e) { later(listen, 400); }
  }

  // ---------------- text -> Streamlit chat box ----------------
  function sendToChat(text) {
    var ta = D.querySelector('[data-testid="stChatInputTextArea"]') ||
             D.querySelector('[data-testid="stChatInput"] textarea');
    if (!ta) { setStatus('paused', 'Could not find the chat box.'); return; }
    setStatus('thinking', text);
    var setter = Object.getOwnPropertyDescriptor(W.HTMLTextAreaElement.prototype, 'value').set;
    setter.call(ta, TAG + text);
    ta.dispatchEvent(new W.Event('input', { bubbles: true }));
    later(function () {
      var b = D.querySelector('[data-testid="stChatInputSubmitButton"]');
      if (b && !b.disabled) { b.click(); return; }
      ta.dispatchEvent(new W.KeyboardEvent('keydown',
        { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
    }, 150);

    // never get stuck on "Thinking": give up after 2.5 minutes
    W.clearTimeout(watchdog);
    watchdog = W.setTimeout(function () {
      if (active && status === 'thinking') { setStatus('idle', ''); listen(); }
    }, 150000);
  }

  // ---------------- text -> speech ----------------
  function stopSpeech() {
    token++;
    if (synth) { try { synth.cancel(); } catch (e) {} }
    if (audio) { try { audio.pause(); } catch (e) {} audio = null; }
  }

  // stop the per-message "Read aloud" voice too
  function stopReadAloud() {
    try {
      W.__pearlSpeakId = null; W.__pearlLoadingId = null;
      if (W.__pearlAudio) { W.__pearlAudio.pause(); W.__pearlAudio = null; }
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
    if (letters && bestN / letters > 0.08) return best;
    return lang.indexOf('en') === 0 ? lang : 'en-IN';     // Latin letters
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
    return voices.find(function (v) { return norm(v) === w; }) ||
           voices.find(function (v) { return norm(v).split('-')[0] === base; }) || null;
  }

  function browserSpeak(text, myToken, done) {
    if (!synth) { done(); return; }
    var want = detectLang(text);
    var voice = pickVoice(want);
    var nonLatin = want.indexOf('en') !== 0;
    if (nonLatin && !voice) {
      txEl.textContent = txEl.textContent + '  (no ' + want + ' voice on this device)';
      done(); return;
    }
    var list = chunksOf(text), i = 0;
    (function next() {
      if (myToken !== token) return;
      if (i >= list.length) { done(); return; }
      var u = new W.SpeechSynthesisUtterance(list[i++]);
      u.lang = voice ? voice.lang : want;
      if (voice) u.voice = voice;
      u.onend = next;
      u.onerror = function () { if (myToken === token) done(); };
      synth.speak(u);
    })();
  }

  function serverSpeak(p, myToken, done) {
    try {
      var bin = W.atob(p.audio), n = bin.length, bytes = new W.Uint8Array(n);
      for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
      var url = W.URL.createObjectURL(new W.Blob([bytes], { type: p.mime || 'audio/wav' }));
      var a = new W.Audio(url);
      audio = a;
      a.onended = function () { W.URL.revokeObjectURL(url); if (myToken === token) done(); };
      a.onerror = function () { if (myToken === token) browserSpeak(p.text, myToken, done); };
      var pr = a.play();
      if (pr && pr.catch) pr.catch(function () { if (myToken === token) browserSpeak(p.text, myToken, done); });
    } catch (e) { browserSpeak(p.text, myToken, done); }
  }

  function speak(p) {
    if (!active || !p || p.id === lastId) return;      // closed meanwhile / duplicate
    lastId = p.id;
    W.clearTimeout(watchdog);
    stopReadAloud();
    stopSpeech();
    var my = token;
    if (!p.text) { setStatus('idle', ''); later(listen, 300); return; }
    setStatus('speaking', p.text.length > 260 ? p.text.slice(0, 260) + '\u2026' : p.text);
    var done = function () {
      if (my !== token || !active) return;
      setStatus('idle', '');
      later(listen, 400);
    };
    if (p.audio) serverSpeak(p, my, done); else browserSpeak(p.text, my, done);
  }

  // ---------------- open / close ----------------
  function open() {
    active = true; muted = false; noSpeech = 0;
    stopReadAloud();
    ov.classList.add('open');
    place();
    muteBtn.classList.remove('off');
    if (!SR) { setStatus('paused', 'This browser cannot hear you. Please use Chrome, Edge or Safari.'); return; }
    setStatus('idle', '');
    listen();
  }

  function close() {
    active = false;
    stopRec(); stopSpeech();
    W.clearTimeout(watchdog);
    timers.forEach(function (t) { W.clearTimeout(t); }); timers = [];
    ov.classList.remove('open');
    setStatus('idle', '');
    place();
  }

  btn.addEventListener('click', open);
  closeBtn.addEventListener('click', close);

  sel.addEventListener('change', function () {
    lang = sel.value;
    try { W.localStorage.setItem('pearlVoiceLang', lang); } catch (e) {}
    if (status === 'listening') { stopRec(); later(listen, 150); }
  });

  muteBtn.addEventListener('click', function () {
    muted = !muted;
    muteBtn.classList.toggle('off', muted);
    if (muted) { stopRec(); if (status === 'listening') setStatus('paused', ''); }
    else if (status === 'paused' || status === 'idle') { listen(); }
  });

  orb.addEventListener('click', function () {
    if (status === 'speaking') { stopSpeech(); setStatus('idle', ''); later(listen, 200); }
    else if (status === 'paused' || status === 'idle') {
      muted = false; muteBtn.classList.remove('off'); noSpeech = 0; listen();
    }
  });

  D.addEventListener('keydown', function (e) {
    if (active && e.key === 'Escape') close();
  });

  W.__pearlVoice = {
    version: VERSION,
    speak: speak,
    open: open,
    close: close,
    destroy: function () {
      close();
      W.clearInterval(placer);
      W.removeEventListener('resize', place);
      [btn, ov, style].forEach(function (n) { if (n && n.parentNode) n.parentNode.removeChild(n); });
      W.__pearlVoice = null;
    }
  };
})();
"""

VOICE_VERSION = 1


def _controller_code() -> str:
    return (
        _CONTROLLER_JS
        .replace("__TAG__", json.dumps(VOICE_TAG))
        .replace("__VERSION__", str(VOICE_VERSION))
    )


# Runs in the hidden iframe: puts the controller into the PARENT page (once),
# so the orb and the microphone loop keep running across Streamlit reruns.
CONTROLLER_LOADER = (
    "(function () {\n"
    "  var W; try { W = window.parent; void W.document.body; } catch (e) { return; }\n"
    "  if (W.__pearlVoice && W.__pearlVoice.version === %d) return;\n"
    "  var s = W.document.createElement('script');\n"
    "  s.textContent = %s;\n"
    "  W.document.head.appendChild(s);\n"
    "})();\n"
) % (VOICE_VERSION, json.dumps(_controller_code(), ensure_ascii=True))

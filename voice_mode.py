"""
voice_mode.py
-------------
Hands-free "Voice mode" for Pearl.Ai - works INSIDE the normal chat page,
the same way ChatGPT's voice mode does (no new page, no full screen).

    1. Tap the waveform button in the chat box. A small orb appears just
       above the chat box, and the chat box shows [mic] [X] buttons.
       The chat, the sidebar and everything else stay where they are.
    2. Just talk. The browser notices when you stop speaking and sends a
       short recording to the server (through a completely hidden box).
    3. The server transcribes it with Gemini (voice_service.py). Gemini
       detects the language by itself, so there is NO language menu.
    4. FAST REPLY: simple questions are answered by a small, fast model
       (no agent, no tools). Questions that need the web or documents are
       handed to the full agent automatically.
    5. The answer is spoken SENTENCE BY SENTENCE while it is still being
       written, so you hear the first words after about a second instead
       of after the whole answer is finished.
    6. Pearl listens again. Tap the orb to interrupt, mic to mute, X to end.

Python hooks used by app.py:
    CONTROLLER_LOADER                 installs the orb panel + button (once)
    transcribe_clip(data, fn)         recording -> (text, failed)
    agent_prompt(text)                "answer short, in the user's language"
    SpokenStream(strip, synth, push)  speaks the reply while it streams
    fast_reply(prompt, history, cb)   quick answer, or None -> use the agent
    empty_payload(text)               "nothing to answer, listen again"
    speak_script(payload)             JS that hands the answer to the page

Optional settings (environment variables):
    VOICE_FAST_MODEL   model used for the fast reply (default gemini-2.5-flash)
    VOICE_FAST=0       turn the fast reply off (always use the full agent)

No new Python packages are needed.
"""

import base64
import json
import os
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


LANG_NAMES = {
    "en": "English", "ta": "Tamil", "hi": "Hindi",
    "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
}

_CLIP_NAME = re.compile(r"voice-\d+-([a-z]+)-([01])\.wav$", re.I)


def clip_settings(filename: str):
    """voice-<time>-<lang>-<bv>.wav -> (lang code or "", browser_has_voice).
    The page puts the chosen language into the file name."""
    m = _CLIP_NAME.search(filename or "")
    if not m:
        return "", False
    lang = m.group(1).lower()
    return (lang if lang in LANG_NAMES else ""), m.group(2) == "1"


def voice_hint(lang: str = "") -> str:
    name = LANG_NAMES.get(lang or "")
    if not name:
        return VOICE_HINT
    return (
        "\n\n[VOICE CONVERSATION] The user is talking to you by voice and your "
        "answer will be read aloud. The user chose %s: ALWAYS reply in %s, "
        "written in its own script, even if a few words are English (keep "
        "technical words in English). Use 1 to 4 short, natural, spoken "
        "sentences. No markdown, no bullet points, no emojis, no URLs and no "
        "code. If more detail is needed, give the key point and offer to "
        "continue." % (name, name)
    )


# ------------------------------------------------------------------
# Python side
# ------------------------------------------------------------------

def transcribe_clip(data: bytes, transcribe_fn, lang: str = ""):
    """Recording -> (text, failed). `failed` is True only on a real error.
    With a chosen language the model does not have to guess it."""
    try:
        text = ""
        name = LANG_NAMES.get(lang or "")
        if name:
            try:
                text = transcribe_fn(data, "audio/wav", language=name)
            except TypeError:                     # transcribe() has no such option
                text = transcribe_fn(data, "audio/wav")
        else:
            text = transcribe_fn(data, "audio/wav")
        text = (text or "").strip()
    except Exception as exc:
        print(f"[voice-mode] transcription failed: {exc}")
        return "", True
    if not re.search(r"\w", text):          # only punctuation / nothing
        return "", False
    return text, False


def agent_prompt(prompt: str, lang: str = "") -> str:
    return prompt + voice_hint(lang)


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


def _payload(turn_id, start, chunks, final, total=None):
    out = {"id": turn_id, "start": start, "chunks": chunks, "final": bool(final)}
    if total is not None:
        out["total"] = total
    return out


def empty_payload(text: str = "") -> dict:
    """Nothing to answer: the page just listens again (or speaks the short
    `text`, e.g. an apology)."""
    chunks = [{"text": text, "audio": "", "mime": "audio/wav"}] if text else []
    return _payload(uuid.uuid4().hex, 0, chunks, True, len(chunks))


def build_payload(reply: str, strip_fn, synth_fn) -> dict:
    """One-shot version (whole answer at once). Kept for compatibility;
    app.py now uses SpokenStream, which starts speaking much earlier."""
    stream = SpokenStream(strip_fn, synth_fn, lambda p: None)
    return stream.finish(reply)


def speak_script(payload: dict) -> str:
    """JS (run in the hidden iframe) that hands the answer to the page."""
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
# Speak while the answer is still being written
# ------------------------------------------------------------------

_SENT_END = re.compile(r"[.!?\u0964\u0965\u3002]+[\"')\]]*\s+")


class SpokenStream:
    """
    Turns a growing answer into short spoken chunks and pushes each chunk to
    the browser the moment it is ready.

        stream = SpokenStream(strip_markdown_for_speech, cached_speech, push)
        stream.feed(text_so_far)          # call as often as you like
        replay = stream.finish(final)     # flush the rest, mark as finished

    push(payload) must run speak_script(payload) in the page. `replay` is the
    complete answer; it is played again after the page redraws, and the
    browser ignores whatever it has already spoken.
    """

    FIRST_MIN = 28      # first chunk can be short (fast start)
    NEXT_MIN = 70       # later chunks are a bit longer (smoother speech)
    HARD_MAX = 220

    def __init__(self, strip_fn, synth_fn, push_fn, lang="", browser_voice=False):
        self.lang = lang or ""
        self._browser_voice = bool(browser_voice)   # the device can speak this language
        self.id = uuid.uuid4().hex
        self._strip = strip_fn
        self._synth = synth_fn
        self._push = push_fn
        self.chunks = []
        self._anchor = ""
        self._off = 0
        self._spoken = 0
        self._last_text = ""
        self.fed = False
        self.closed = False

    # -- public ---------------------------------------------------
    def feed(self, text: str):
        if self.closed:
            return
        try:
            self.fed = True
            self._last_text = text or ""
            self._consume(self._speech(text), final=False)
        except Exception as exc:                       # never break the reply
            print(f"[voice-mode] stream feed failed: {exc}")

    def finish(self, reply: str = "") -> dict:
        if not self.closed:
            try:
                text = reply or self._last_text
                self._consume(self._speech(text), final=True)
            except Exception as exc:
                print(f"[voice-mode] stream finish failed: {exc}")
            self.closed = True
            try:
                self._push(_payload(self.id, len(self.chunks), [], True, len(self.chunks)))
            except Exception as exc:
                print(f"[voice-mode] final push failed: {exc}")
        return _payload(self.id, 0, list(self.chunks), True, len(self.chunks))

    # -- internals ------------------------------------------------
    def _speech(self, text):
        return " ".join(self._strip(text or "").split())

    def _consume(self, speech, final):
        if not speech:
            return
        # the model started a new turn (e.g. after a tool call): start over
        if self._anchor and not speech.startswith(self._anchor):
            self._off = 0
        self._anchor = speech[:24]
        if self._spoken >= MAX_SPOKEN_CHARS:
            return

        while True:
            rest = speech[self._off:]
            if not rest.strip():
                return
            cut = self._find_cut(rest, final)
            if cut is None:
                return
            piece = rest[:cut].strip()
            self._off += cut
            if piece:
                self._emit(piece)
            if self._spoken >= MAX_SPOKEN_CHARS:
                return

    def _find_cut(self, rest, final):
        """Where the next spoken chunk ends in `rest` (None = wait for more)."""
        need = self.FIRST_MIN if not self.chunks else self.NEXT_MIN
        end = 0
        for m in _SENT_END.finditer(rest):
            end = m.end()
            if end >= need:
                return end
        if final:
            return len(rest)
        # a very long sentence: cut it at a comma / space so speech can start
        if len(rest) > self.HARD_MAX:
            comma = max(rest.rfind(", ", 0, self.HARD_MAX), rest.rfind("\u060c", 0, self.HARD_MAX))
            if comma > 60:
                return comma + 1
            space = rest.rfind(" ", 0, self.HARD_MAX)
            return space if space > 60 else self.HARD_MAX
        # the first chunk: do not wait for a long first sentence to finish
        if not self.chunks and len(rest) > 90:
            comma = rest.rfind(", ", 30, 90)
            if comma > 0:
                return comma + 1
        return None

    def _emit(self, text):
        room = MAX_SPOKEN_CHARS - self._spoken
        if len(text) > room:
            text = _shorten(text, room)
            if len(text) < 20:
                self._spoken = MAX_SPOKEN_CHARS
                return
        self._spoken += len(text)
        audio = ""
        if not self._browser_voice and tts_service.prefers_server_voice(text):
            try:
                wav, _ = self._synth(text)
                audio = base64.b64encode(wav).decode("ascii")
            except Exception as exc:                  # quota, network ...
                print(f"[voice-mode] server voice failed, using browser voice: {exc}")
        chunk = {"text": text, "audio": audio, "mime": "audio/wav"}
        idx = len(self.chunks)
        self.chunks.append(chunk)
        self._push(_payload(self.id, idx, [chunk], False))


# ------------------------------------------------------------------
# Fast reply: a small model, no agent, no tools
# ------------------------------------------------------------------

ESCALATE = "__ESCALATE__"

FAST_SYSTEM = (
    "You are Pearl, a friendly, quick voice assistant. Answer conversation, "
    "general knowledge, explanations, maths, writing and advice directly and "
    "briefly. If a correct answer needs live or recent information (news, "
    "weather, prices, scores, anything after your training data), the user's "
    "uploaded documents, or searching the web, reply with exactly "
    + ESCALATE + " and nothing else."
)

_FAST_STATE = {"llm": None, "model": None, "bad": set()}


def _fast_models():
    first = os.getenv("VOICE_FAST_MODEL") or "gemini-2.5-flash"
    out = [first]
    for name in ("gemini-2.5-flash-lite", os.getenv("GEMINI_MODEL")):
        if name and name not in out:
            out.append(name)
    return [m for m in out if m not in _FAST_STATE["bad"]]


def _make_llm(model):
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs = {"model": model, "temperature": 0.6, "max_output_tokens": 420}
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if key:
        kwargs["google_api_key"] = key
    last = None
    # "thinking" off = much faster first word (older versions: no such option)
    for extra in ({"thinking_budget": 0}, {}):
        try:
            return ChatGoogleGenerativeAI(**kwargs, **extra)
        except Exception as exc:
            last = exc
    raise last


def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict) and block.get("type") in (None, "text"):
                if isinstance(block.get("text"), str):
                    out.append(block["text"])
        return "".join(out)
    return ""


def _history_tuples(history, limit=8):
    out = []
    for m in list(history or [])[-limit:]:
        try:
            role = m.get("role") if isinstance(m, dict) else getattr(m, "type", "")
            text = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        except Exception:
            continue
        text = _text_of(text) if not isinstance(text, str) else text
        if not text:
            continue
        out.append(("human" if role in ("user", "human") else "ai", text[:1500]))
    return out


def fast_reply(prompt: str, history, on_text, lang: str = ""):
    """
    Quick streamed answer from a small model.
    Returns the reply text, or None when the full agent must answer (needs
    the web / documents, fast mode is off, or anything goes wrong).
    on_text(text_so_far) is called while the answer grows.
    """
    if os.getenv("VOICE_FAST", "1").strip().lower() in ("0", "false", "no", "off"):
        return None

    messages = (
        [("system", FAST_SYSTEM + voice_hint(lang))]
        + _history_tuples(history)
        + [("human", prompt)]
    )

    for model in _fast_models():
        try:
            if _FAST_STATE["model"] != model or _FAST_STATE["llm"] is None:
                _FAST_STATE["llm"] = _make_llm(model)
                _FAST_STATE["model"] = model
            buf, shown = "", 0
            for chunk in _FAST_STATE["llm"].stream(messages):
                piece = _text_of(getattr(chunk, "content", ""))
                if not piece:
                    continue
                buf += piece
                head = buf.lstrip()
                if head.startswith("__ESC"):
                    return None                      # needs the full agent
                if len(head) < 6:
                    continue                         # could still become __ESCALATE__
                if len(buf) - shown >= 12:
                    on_text(buf)
                    shown = len(buf)
            if ESCALATE in buf:
                return None
            buf = buf.strip()
            if buf:
                on_text(buf)
                return buf
            return None
        except Exception as exc:
            text = str(exc).upper()
            print(f"[voice-mode] fast model {model} failed: {exc}")
            if "NOT_FOUND" in text or "NOT FOUND" in text or "INVALID" in text:
                _FAST_STATE["bad"].add(model)
                _FAST_STATE["llm"] = None
                continue
            return None                              # busy / network: use the agent
    return None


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
  var SPEECH_END_MS = 850;       // silence that ends your sentence (was 1300)
  var MIN_SPEECH_MS = 300;       // shorter sounds are ignored (coughs, clicks)
  var MAX_UTTER_MS = 30000;

  var synth = W.speechSynthesis;
  var active = false, muted = false, status = 'idle';
  var ac = null, stream = null, srcNode = null, proc = null, mute0 = null;
  var player = null, token = 0, watchdog = null, timers = [];
  var turn = null, doneId = '', playing = false;
  var pre = [], utter = [], loud = 0, speechMs = 0, silenceMs = 0, totalMs = 0;
  var noise = 0.004, micLevel = 0, lvl = 0, raf = 0;

  // ================= styles =================
  var style = D.createElement('style');
  style.id = 'pv-style';
  style.textContent = [
    // the hidden upload box that carries the recordings: never visible
    '[class*="st-key-micguard"]{position:fixed !important;left:-10000px !important;top:0 !important;',
    'width:1px !important;height:1px !important;min-height:0 !important;margin:0 !important;',
    'padding:0 !important;overflow:hidden !important;opacity:0 !important;pointer-events:none !important;}',
    '[class*="st-key-micguard"] *{visibility:hidden !important;}',

    '#pv-btn{display:none;align-items:center;justify-content:center;flex:0 0 auto;border:0;padding:0;',
    'border-radius:50%;cursor:pointer;color:#fff;margin:0 2px;',
    'background:linear-gradient(135deg,#ff5fa2,#a855f7);box-shadow:0 2px 10px rgba(168,85,247,.45);}',
    '#pv-btn:hover{filter:brightness(1.12);}',
    '#pv-btn.float{position:fixed;right:16px;bottom:96px;z-index:1000;width:44px;height:44px;}',

    // mute / end buttons that live inside the chat box while voice mode is on
    '.pv-b{display:none;align-items:center;justify-content:center;flex:0 0 auto;border:0;padding:0;',
    'border-radius:50%;cursor:pointer;color:#fff;margin:0 2px;transition:transform .15s,background .2s;}',
    'body.pv-on .pv-b{display:flex;}',
    '.pv-b:active{transform:scale(.92);}',
    '#pv-mute{background:rgba(255,255,255,.14);}',
    '#pv-mute.off{background:#fff;color:#0b1030;}',
    '#pv-end{background:linear-gradient(135deg,#6d5efc,#a855f7);box-shadow:0 2px 10px rgba(109,94,252,.5);}',
    'body.pv-on [data-testid="stChatInputMicButton"]{display:none !important;}',
    // leave room above the chat box so the orb never covers the last message
    'body.pv-on [data-testid="stMainBlockContainer"],body.pv-on .block-container{padding-bottom:230px !important;}',

    // the orb panel: floats just above the chat box (same page, no new screen)
    '#pv-panel{position:fixed;z-index:1001;display:none;flex-direction:column;align-items:center;',
    'left:50%;bottom:120px;transform:translateX(-50%);width:min(460px,92vw);pointer-events:none;',
    'text-align:center;color:#e9ecff;font-family:inherit;user-select:none;-webkit-tap-highlight-color:transparent;}',
    '#pv-panel.open{display:flex;}',
    '#pv-panel::before{content:"";position:absolute;left:-10%;right:-10%;top:-30px;bottom:-14px;z-index:-1;',
    'background:radial-gradient(closest-side,rgba(6,9,26,.92) 0%,rgba(6,9,26,.75) 55%,rgba(6,9,26,0) 100%);}',

    '#pv-breath{position:relative;display:flex;align-items:center;justify-content:center;',
    'animation:pvBreath 4.4s ease-in-out infinite;}',
    '#pv-glow{position:absolute;left:-45%;top:-45%;width:190%;height:190%;pointer-events:none;border-radius:50%;',
    'background:radial-gradient(circle,rgba(255,95,170,.40) 0%,rgba(168,85,247,.18) 32%,rgba(79,91,255,0) 62%);',
    'opacity:calc(.6 + var(--lvl,0) * .4);transform:scale(calc(.9 + var(--lvl,0) * .3));transition:transform .09s linear;}',
    '#pv-orb{--d:clamp(72px,11vh,104px);width:var(--d);height:var(--d);border-radius:50%;',
    'position:relative;overflow:hidden;cursor:pointer;isolation:isolate;pointer-events:auto;',
    'background:radial-gradient(circle at 50% 55%,#ff7ab6 0%,#b04df0 55%,#4a3df5 100%);',
    'transform:scale(calc(1 + var(--lvl,0) * .24));transition:transform .09s linear,filter .5s;',
    'box-shadow:inset 0 0 22px rgba(255,255,255,.22);}',
    '#pv-orb i{position:absolute;border-radius:50%;filter:blur(11px);opacity:.88;}',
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
    '@keyframes pvThink{0%,100%{transform:scale(.86);}50%{transform:scale(.96);}}',
    '#pv-panel[data-s=hearing]{--spd:2.4;}',
    '#pv-panel[data-s=thinking]{--spd:3.6;}',
    '#pv-panel[data-s=thinking] #pv-breath{animation:pvThink 1.3s ease-in-out infinite;}',
    '#pv-panel[data-s=speaking]{--spd:2;}',
    '#pv-panel[data-s=paused] #pv-orb{filter:saturate(.2) brightness(.55);}',
    '#pv-panel[data-s=paused] #pv-glow{opacity:.15;}',
    '#pv-panel[data-s=paused] #pv-breath{animation:none;}',
    '#pv-orb,#pv-orb i{--spd:inherit;}',

    '#pv-status{margin-top:8px;font-size:13px;font-weight:600;letter-spacing:.3px;color:#c9cffc;}',
    '#pv-text{margin-top:4px;max-width:88%;font-size:13px;line-height:1.45;color:#8f98c4;',
    'display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}',
    '#pv-text:empty{display:none;}',
    '#pv-langw{position:relative;margin-top:10px;pointer-events:auto;}',
    '#pv-langw::after{content:"\\25BE";position:absolute;right:14px;top:50%;transform:translateY(-50%);',
    'color:#9aa3d6;font-size:12px;pointer-events:none;}',
    '#pv-lang{appearance:none;-webkit-appearance:none;background:rgba(255,255,255,.06);color:#fff;',
    'border:1px solid rgba(255,255,255,.14);border-radius:999px;padding:7px 34px 7px 16px;',
    'font:600 13px inherit;font-family:inherit;cursor:pointer;outline:none;}',
    '#pv-lang:focus{border-color:#a855f7;}',
    '#pv-lang option{color:#0b1030;background:#fff;}',
    '#pv-fb{display:flex;gap:12px;margin-top:10px;pointer-events:auto;}',
    '#pv-fb:empty{display:none;}'
  ].join('');
  D.head.appendChild(style);

  // ================= icons =================
  var ICON_WAVE = '<svg width="55%" height="55%" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.6" stroke-linecap="round"><path d="M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4"/></svg>';
  var ICON_MIC = '<svg width="52%" height="52%" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="3" width="6" height="12" rx="3"/>' +
    '<path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>';
  var ICON_MIC_OFF = '<svg width="52%" height="52%" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="3" width="6" height="12" rx="3"/>' +
    '<path d="M5 11a7 7 0 0 0 14 0M12 18v3M3 3l18 18"/></svg>';
  var ICON_X = '<svg width="52%" height="52%" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.4" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>';

  // ================= buttons =================
  var btn = D.createElement('button');
  btn.id = 'pv-btn'; btn.type = 'button'; btn.title = 'Voice mode';
  btn.setAttribute('aria-label', 'Start voice conversation');
  btn.innerHTML = ICON_WAVE;

  var muteBtn = D.createElement('button');
  muteBtn.id = 'pv-mute'; muteBtn.className = 'pv-b'; muteBtn.type = 'button';
  muteBtn.setAttribute('aria-label', 'Mute microphone'); muteBtn.title = 'Mute microphone';
  muteBtn.innerHTML = ICON_MIC;

  var endBtn = D.createElement('button');
  endBtn.id = 'pv-end'; endBtn.className = 'pv-b'; endBtn.type = 'button';
  endBtn.setAttribute('aria-label', 'End voice mode'); endBtn.title = 'End voice mode';
  endBtn.innerHTML = ICON_X;

  // ================= the orb panel (floats above the chat box) =================
  var panel = D.createElement('div');
  panel.id = 'pv-panel';
  panel.setAttribute('role', 'status');
  panel.setAttribute('aria-label', 'Voice conversation');
  panel.innerHTML =
    '<div id="pv-breath"><div id="pv-glow"></div><div id="pv-orb" role="button" aria-label="Pearl">' +
    '<i class="a"></i><i class="b"></i><i class="c"></i></div></div>' +
    '<div id="pv-status"></div><div id="pv-text"></div>' +
    '<div id="pv-langw"><select id="pv-lang" aria-label="Voice language">' +
    '<option value="en">English</option><option value="ta">\u0BA4\u0BAE\u0BBF\u0BB4\u0BCD (Tamil)</option>' +
    '<option value="hi">\u0939\u093F\u0928\u094D\u0926\u0940 (Hindi)</option>' +
    '<option value="te">\u0C24\u0C46\u0C32\u0C41\u0C17\u0C41 (Telugu)</option>' +
    '<option value="kn">\u0C95\u0CA8\u0CCD\u0CA8\u0CA1 (Kannada)</option>' +
    '<option value="ml">\u0D2E\u0D32\u0D2F\u0D3E\u0D33\u0D02 (Malayalam)</option>' +
    '<option value="">Auto-detect</option></select></div><div id="pv-fb"></div>';
  D.body.appendChild(panel);

  var orb = panel.querySelector('#pv-orb');
  var stEl = panel.querySelector('#pv-status');
  var txEl = panel.querySelector('#pv-text');
  var fb = panel.querySelector('#pv-fb');
  var langSel = panel.querySelector('#pv-lang');
  var LANG_CODES = { en: 'en-IN', ta: 'ta-IN', hi: 'hi-IN', te: 'te-IN', kn: 'kn-IN', ml: 'ml-IN' };
  try { var saved = W.localStorage.getItem('pearlVoiceLang'); if (saved !== null) langSel.value = saved; } catch (e) {}
  if (langSel.selectedIndex < 0) langSel.value = 'en';
  langSel.addEventListener('change', function () {
    try { W.localStorage.setItem('pearlVoiceLang', langSel.value); } catch (e) {}
  });

  var LABELS = {
    idle: '', listening: 'Listening\u2026', hearing: 'Listening\u2026', thinking: 'Thinking\u2026',
    speaking: 'Tap the orb to interrupt', paused: 'Microphone is off'
  };

  function setStatus(s, text) {
    status = s;
    panel.setAttribute('data-s', s);
    stEl.textContent = LABELS[s] !== undefined ? LABELS[s] : s;
    if (text !== undefined) txEl.textContent = text;
  }

  function later(fn, ms) {
    var id = W.setTimeout(fn, ms);
    timers.push(id);
    return id;
  }

  // ---- keep the hidden upload box invisible, whatever the app's CSS does ----
  function hideUploader() {
    var inp = D.querySelector(UPLOAD_SEL);
    if (!inp) return;
    var c = inp.closest('[class*="st-key-micguard"]');
    if (!c || c.getAttribute('data-pv-hid')) return;
    c.setAttribute('data-pv-hid', '1');
    ['position:fixed', 'left:-10000px', 'top:0', 'width:1px', 'height:1px', 'overflow:hidden',
      'opacity:0', 'pointer-events:none', 'margin:0', 'padding:0'].forEach(function (rule) {
      var kv = rule.split(':');
      c.style.setProperty(kv[0], kv[1], 'important');
    });
  }

  // ---- put the buttons in the chat box row; float the orb above the box ----
  function layout() {
    if (!active) return;
    var box = D.querySelector('[data-testid="stChatInput"]');
    if (box) {
      var br = box.getBoundingClientRect();
      panel.style.bottom = Math.max(70, Math.round(W.innerHeight - br.top + 8)) + 'px';
      panel.style.left = Math.round(br.left + br.width / 2) + 'px';
    } else {
      panel.style.bottom = '110px'; panel.style.left = '50%';
    }
  }

  function mount() {
    hideUploader();
    var box = D.querySelector('[data-testid="stChatInput"]');
    var send = D.querySelector('[data-testid="stChatInputSubmitButton"]');
    var mic = D.querySelector('[data-testid="stChatInputMicButton"]');
    var host = (box && send && send.parentElement && box.contains(send.parentElement)) ? send.parentElement : null;

    var s = 36;
    if (host) {
      var r = send.getBoundingClientRect();
      var rm = mic ? mic.getBoundingClientRect() : null;
      var h = (rm && rm.height) || r.height || r.width || 36;
      s = Math.max(32, Math.min(56, Math.round(h)));
    }
    [btn, muteBtn, endBtn].forEach(function (b) {
      if (!b.classList.contains('float')) { b.style.width = s + 'px'; b.style.height = s + 'px'; }
    });

    if (active) {
      btn.style.display = 'none';
      muteBtn.style.width = muteBtn.style.height = endBtn.style.width = endBtn.style.height = s + 'px';
      if (host) {
        if (muteBtn.parentElement !== host || muteBtn.nextSibling !== endBtn || endBtn.nextSibling !== send) {
          host.insertBefore(muteBtn, send);
          host.insertBefore(endBtn, send);
        }
      } else if (muteBtn.parentElement !== fb) {
        fb.appendChild(muteBtn); fb.appendChild(endBtn);
      }
      layout();
      return;
    }

    if (host) {
      if (btn.parentElement !== host || btn.nextSibling !== send) host.insertBefore(btn, send);
      btn.classList.remove('float');
      btn.style.width = s + 'px'; btn.style.height = s + 'px';
    } else if (box || D.body) {
      if (btn.parentElement !== D.body) D.body.appendChild(btn);
      btn.classList.add('float');
      btn.style.width = btn.style.height = '';
    }
    btn.style.display = box ? 'flex' : 'none';
  }
  var placer = W.setInterval(mount, 400);
  W.addEventListener('resize', mount);
  mount();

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
    panel.style.setProperty('--lvl', lvl.toFixed(3));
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
      var lg = langSel.value || 'auto';
      var bv = (lg === 'en') ? 1 : ((LANG_CODES[lg] && pickVoice(LANG_CODES[lg])) ? 1 : 0);
      dt.items.add(new W.File([blob], 'voice-' + Date.now() + '-' + lg + '-' + bv + '.wav', { type: 'audio/wav' }));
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
    playing = false;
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
      later(done, 600); return;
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

  // The answer arrives in pieces (one per sentence) while it is still being
  // written. Each piece is spoken as soon as it arrives and the one before it
  // has finished. {id, start, chunks:[{text,audio,mime}], final, total}
  function speak(p) {
    if (!active || !p || !p.id || p.id === doneId) return;
    if (!turn || turn.id !== p.id) {              // a new answer
      W.clearTimeout(watchdog);
      stopReadAloud();
      stopSpeech();
      turn = { id: p.id, chunks: [], played: 0, final: false, total: 0, dead: false };
    }
    if (turn.dead) return;
    var list = p.chunks || [], i;
    for (i = 0; i < list.length; i++) turn.chunks[(p.start || 0) + i] = list[i];
    if (p.final) { turn.final = true; turn.total = p.total != null ? p.total : turn.chunks.length; }
    pump();
  }

  function pump() {
    if (!turn || turn.dead || playing || !active) return;
    var c = turn.chunks[turn.played];
    if (c) {
      turn.played++;
      W.clearTimeout(watchdog);
      if (!c.text) { pump(); return; }
      playing = true;
      var my = token;
      setStatus('speaking', c.text);
      var done = function () { if (my !== token || !active) return; playing = false; pump(); };
      if (c.audio) serverSpeak(c, my, done); else browserSpeak(c.text, my, done);
    } else if (turn.final && turn.played >= turn.total) {
      doneId = turn.id; turn = null;
      later(backToListening, 250);
    } else {
      // waiting for the next sentence; never wait forever
      W.clearTimeout(watchdog);
      watchdog = W.setTimeout(function () {
        if (active && turn && !playing) { doneId = turn.id; turn = null; backToListening(); }
      }, 90000);
    }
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
    D.body.classList.add('pv-on');
    mount();
    panel.classList.add('open');
    layout();
    setStatus('listening', '');
    raf = W.requestAnimationFrame(frame);
    await startMic();
  }

  function close() {
    var wasActive = active;
    active = false;
    stopSpeech();
    turn = null; doneId = ''; playing = false;
    W.clearTimeout(watchdog);
    timers.forEach(function (t) { W.clearTimeout(t); }); timers = [];
    W.cancelAnimationFrame(raf);
    stopMicTracks();
    pre = []; utter = []; loud = 0; lvl = 0;
    panel.classList.remove('open');
    D.body.classList.remove('pv-on');
    panel.style.setProperty('--lvl', '0');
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

  orb.addEventListener('click', function () {
    if (status === 'speaking') {
      if (turn) { turn.dead = true; doneId = turn.id; turn = null; }
      stopSpeech(); backToListening();
    } else if (status === 'paused' && muted) { muteBtn.click(); }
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
      W.removeEventListener('resize', mount);
      [btn, muteBtn, endBtn, panel, style].forEach(function (n) { if (n && n.parentNode) n.parentNode.removeChild(n); });
      W.__pearlVoice = null;
    }
  };
})();
"""

VOICE_VERSION = 6


def _controller_code() -> str:
    return _CONTROLLER_JS.replace("__VERSION__", str(VOICE_VERSION))


# Runs in the hidden iframe: puts the controller into the PARENT page (once),
# so the voice panel keeps running across Streamlit reruns.
CONTROLLER_LOADER = (
    "(function () {\n"
    "  var W; try { W = window.parent; void W.document.body; } catch (e) { return; }\n"
    "  if (W.__pearlVoice && W.__pearlVoice.version === %d) return;\n"
    "  var s = W.document.createElement('script');\n"
    "  s.textContent = %s;\n"
    "  W.document.head.appendChild(s);\n"
    "})();\n"
) % (VOICE_VERSION, json.dumps(_controller_code(), ensure_ascii=True))

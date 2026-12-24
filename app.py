import streamlit as st
import json
import ast
import re
import html as htmllib
import uuid
import inspect
import time
from datetime import datetime, timedelta
import os

import copy
import streamlit.components.v1 as components
import base64

from main import (
    agent,
    search_session_documents,
    build_history_messages,
    save_feedback,
)
import vector_store
import image_service
import image_store
import voice_service
import tts_service
import voice_mode

# ============================================================
# RECURSIVE TEXT EXTRACTION  (unchanged backend logic)
# ============================================================

def extract_clean_text(obj):
    """
    Extract clean text from Deep Agent responses.
    Removes unnecessary metadata and response wrappers.
    """

    if obj is None:
        return ""

    # --------------------------------------------------------
    # LANGCHAIN MESSAGE OBJECTS
    #   agent.invoke(...) returns real LangChain message objects
    #   (HumanMessage, AIMessage, ...), not plain dicts. They are
    #   not instances of dict/list/str, so without this they fall
    #   through to the raw str(obj) repr at the bottom. Unwrap
    #   them via their .content attribute instead.
    # --------------------------------------------------------

    if not isinstance(obj, (str, list, dict)) and hasattr(obj, "content"):
        return extract_clean_text(obj.content)

    # --------------------------------------------------------
    # STRING
    # --------------------------------------------------------

    if isinstance(obj, str):

        obj_str = obj.strip()

        # Try JSON string
        if (
            (obj_str.startswith("{") and obj_str.endswith("}"))
            or
            (obj_str.startswith("[") and obj_str.endswith("]"))
        ):

            try:
                parsed = json.loads(obj_str)
                return extract_clean_text(parsed)

            except Exception:

                try:
                    parsed = ast.literal_eval(obj_str)
                    return extract_clean_text(parsed)

                except Exception:
                    pass

        return obj

    # --------------------------------------------------------
    # LIST
    # --------------------------------------------------------

    if isinstance(obj, list):

        extracted_parts = []

        for item in obj:

            result = extract_clean_text(item)

            if result:
                extracted_parts.append(result)

        return "\n\n".join(extracted_parts)

    # --------------------------------------------------------
    # DICTIONARY
    # --------------------------------------------------------

    if isinstance(obj, dict):

        if "text" in obj and isinstance(obj["text"], str):
            return obj["text"]

        if (
            "messages" in obj
            and isinstance(obj["messages"], list)
            and len(obj["messages"]) > 0
        ):
            last_message = obj["messages"][-1]
            return extract_clean_text(last_message)

        if "content" in obj:
            return extract_clean_text(obj["content"])

        for key in ["output", "result", "response", "data"]:
            if key in obj:
                return extract_clean_text(obj[key])

        extracted_parts = []

        ignored_keys = ["extras", "signature", "type", "id", "role", "metadata"]

        for key, value in obj.items():
            if key not in ignored_keys:
                result = extract_clean_text(value)
                if result:
                    extracted_parts.append(result)

        return "\n\n".join(extracted_parts)

    return str(obj)


# ============================================================
# MARKDOWN-LITE RENDERER
#   Converts the assistant's Markdown-style output (bold,
#   italics, inline code, fenced code blocks, bullet/numbered
#   lists, headings, paragraphs) into safe, formally-styled
#   HTML for the chat bubbles. Text is HTML-escaped first, so
#   nothing but the recognised Markdown syntax below is ever
#   turned into a tag — this stays safe against injection.
# ============================================================

def markdown_to_html(text: str) -> str:

    if not text:
        return ""

    safe = htmllib.escape(text)

    # ---- Fenced code blocks: ```code``` ----
    code_blocks = []

    def _stash_code_block(match):
        code_blocks.append(match.group(1).strip("\n"))
        return f"@@PEARLCODEBLOCK{len(code_blocks) - 1}@@"

    safe = re.sub(r"```(?:[a-zA-Z0-9]*\n)?(.*?)```", _stash_code_block, safe, flags=re.DOTALL)

    # ---- Inline code: `code` ----
    safe = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", safe)

    # ---- Links: [text](https://...)  (only http / https) ----
    link_items = []

    def _stash_link(match):
        link_items.append((match.group(1), match.group(2)))
        return f"@@PEARLLINK{len(link_items) - 1}@@"

    safe = re.sub(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)", _stash_link, safe)

    # ---- Bold: **text** or __text__ ----
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"__(.+?)__", r"<strong>\1</strong>", safe)

    # ---- Italic: *text* or _text_ ----
    safe = re.sub(r"(?<!\*)\*(?!\*)([^*\n]+?)\*(?!\*)", r"<em>\1</em>", safe)
    safe = re.sub(r"(?<!_)_(?!_)([^_\n]+?)_(?!_)", r"<em>\1</em>", safe)

    # ---- Headings: #, ##, ### ----
    safe = re.sub(
        r"^#{1,4}\s+(.+)$",
        r'<div class="pearl-section-heading">\1</div>',
        safe,
        flags=re.MULTILINE,
    )

    # ---- Walk line by line: lists, headings, paragraphs ----
    lines = safe.split("\n")
    html_parts = []
    list_buffer = []
    list_type = None
    paragraph_buffer = []

    def flush_list():
        nonlocal list_buffer, list_type
        if list_buffer:
            tag = "ul" if list_type == "ul" else "ol"
            items = "".join(f"<li>{item}</li>" for item in list_buffer)
            html_parts.append(f"<{tag}>{items}</{tag}>")
        list_buffer = []
        list_type = None

    def flush_paragraph():
        nonlocal paragraph_buffer
        if paragraph_buffer:
            html_parts.append("<p>" + "<br>".join(paragraph_buffer) + "</p>")
        paragraph_buffer = []

    for raw_line in lines:
        stripped = raw_line.strip()

        if not stripped:
            flush_list()
            flush_paragraph()
            continue

        if stripped.startswith('<div class="pearl-section-heading">'):
            flush_list()
            flush_paragraph()
            html_parts.append(stripped)
            continue

        if stripped.startswith("@@PEARLCODEBLOCK"):
            flush_list()
            flush_paragraph()
            html_parts.append(stripped)
            continue

        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        number_match = re.match(r"^\d+[.)]\s+(.+)$", stripped)

        if bullet_match:
            flush_paragraph()
            if list_type != "ul":
                flush_list()
                list_type = "ul"
            list_buffer.append(bullet_match.group(1))
            continue

        if number_match:
            flush_paragraph()
            if list_type != "ol":
                flush_list()
                list_type = "ol"
            list_buffer.append(number_match.group(1))
            continue

        flush_list()
        paragraph_buffer.append(stripped)

    flush_list()
    flush_paragraph()

    result = "".join(html_parts) if html_parts else f"<p>{safe}</p>"

    # ---- Restore links (they open in a new tab) ----
    for idx, (label, url) in enumerate(link_items):
        label_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", label)
        result = result.replace(
            f"@@PEARLLINK{idx}@@",
            f'<a href="{url}" target="_blank" rel="noopener noreferrer">{label_html}</a>',
        )

    # ---- Restore fenced code blocks ----
    for idx, code in enumerate(code_blocks):
        result = result.replace(
            f"@@PEARLCODEBLOCK{idx}@@", f"<pre><code>{code}</code></pre>"
        )

    return result


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Pearl.Ai",
    page_icon="Logo-PTS.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DESIGN SYSTEM — "PEARL"
#   Pearl white surfaces, nacre (mother-of-pearl) gradient
#   accents, deep amethyst ink. Display face: Fraunces.
#   Body/UI face: Manrope.
# ============================================================

PEARL_CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');


/* ============================================================
   MODERN AI COLOR SYSTEM
   ============================================================ */

:root{

  --pearl-bg: #0B1020;
  --pearl-bg-alt: #11182D;

  --pearl-surface: #151D33;
  --pearl-surface-2: #1B2540;

  --ink: #F5F7FF;
  --ink-soft: #9CA8C7;

  --nacre-1: #5B5FEF;
  --nacre-2: #22D3EE;
  --nacre-3: #8B5CF6;
  --nacre-4: #38BDF8;

  --accent: #6366F1;
  --accent-deep: #A5B4FC;

  --border-pearl: rgba(148,163,184,0.16);

  --shadow-pearl:
      0 8px 30px rgba(0,0,0,0.30);

}


/* ============================================================
   GLOBAL
   ============================================================ */

html,
body,
.stApp{

  background:
    radial-gradient(
      100% 80% at 50% 0%,
      #182448 0%,
      #0B1020 55%,
      #070B16 100%
    ) !important;

  font-family:'Inter', sans-serif;

  color:var(--ink);

}


/* ============================================================
   STREAMLIT CHROME
   ============================================================ */

#MainMenu,
footer,
header[data-testid="stHeader"]{

  background:transparent !important;

}


/* ============================================================
   SIDEBAR
   ============================================================ */

section[data-testid="stSidebar"]{

  background:
    linear-gradient(
      180deg,
      #0D1427 0%,
      #0A1020 100%
    ) !important;

  border-right:
    1px solid rgba(148,163,184,0.12) !important;

}


section[data-testid="stSidebar"] .block-container{

  padding-top:1.2rem !important;

}


/* ============================================================
   SIDEBAR BRAND
   ============================================================ */

.pearl-brand{

  display:flex;
  align-items:center;
  gap:10px;

  margin-bottom:4px;

}


.pearl-orb-mini{

  width:28px;
  height:28px;

  border-radius:50%;

  flex-shrink:0;

  background:
    conic-gradient(
      from 180deg,
      #6366F1,
      #22D3EE,
      #8B5CF6,
      #38BDF8,
      #6366F1
    );

  box-shadow:

    0 0 0 3px #0D1427,

    0 0 20px rgba(99,102,241,0.45);

  animation:
    pearl-spin 8s linear infinite;

}


.pearl-brand-name{

  font-family:'Space Grotesk',sans-serif;

  font-weight:700;

  font-size:1.1rem;

  color:#F8FAFC;

}


.pearl-brand-sub{

  font-family:'Inter',sans-serif;

  font-size:0.68rem;

  color:#7180A2;

  text-transform:uppercase;

  letter-spacing:0.13em;

  margin:
    -2px 0 18px 38px;

}


/* ============================================================
   SIDEBAR HEADINGS
   ============================================================ */

.pearl-side-heading{

  font-family:'Space Grotesk',sans-serif;

  font-size:0.82rem;

  font-weight:600;

  color:#94A3B8;

  margin:
    18px 0 8px 2px;

}


/* ============================================================
   SIDEBAR FEATURES
   ============================================================ */

.pearl-feature{

  display:flex;

  gap:10px;

  align-items:flex-start;

  padding:7px 0;

  font-size:0.78rem;

  color:#8E9BB8;

  line-height:1.45;

}


.pearl-feature .dot{

  width:7px;
  height:7px;

  border-radius:50%;

  margin-top:6px;

  flex-shrink:0;

  background:
    linear-gradient(
      135deg,
      #6366F1,
      #22D3EE
    );

  box-shadow:
    0 0 10px rgba(34,211,238,0.45);

}


.pearl-feature b{

  color:#E2E8F0;

}


/* ============================================================
   STATUS CARD
   ============================================================ */

.pearl-status-card{

  background:
    linear-gradient(
      145deg,
      #151D33,
      #11182D
    );

  border:
    1px solid rgba(148,163,184,0.14);

  border-radius:12px;

  padding:12px 14px;

  margin-top:10px;

  box-shadow:
    0 8px 25px rgba(0,0,0,0.20);

  font-size:0.78rem;

}


.pearl-status-row{

  display:flex;

  justify-content:space-between;

  padding:4px 0;

  color:#8491AF;

}


.pearl-status-row b{

  color:#E2E8F0;

}


/* ============================================================
   STATUS PILLS
   ============================================================ */

.pearl-pill{

  display:inline-block;

  padding:2px 9px;

  border-radius:999px;

  font-size:0.66rem;

  font-weight:700;

}


.pearl-pill.on{

  background:
    rgba(34,197,94,0.12);

  color:#4ADE80;

  border:
    1px solid rgba(74,222,128,0.20);

}


.pearl-pill.off{

  background:
    rgba(239,68,68,0.12);

  color:#F87171;

  border:
    1px solid rgba(248,113,113,0.20);

}


/* ============================================================
   SIDEBAR INPUT
   ============================================================ */

section[data-testid="stSidebar"]
input[type="text"]{

  background:#11182D !important;

  color:#E2E8F0 !important;

  border:
    1px solid rgba(148,163,184,0.16) !important;

  border-radius:9px !important;

  font-family:'Inter',sans-serif !important;

}


section[data-testid="stSidebar"]
input[type="text"]:focus{

  border-color:
    #6366F1 !important;

  box-shadow:
    0 0 0 1px #6366F1 !important;

}


/* ============================================================
   HISTORY
   ============================================================ */

.pearl-history-wrap{

  margin-top:4px;

}


.pearl-history-empty{

  font-size:0.76rem;

  color:#687590;

  font-style:italic;

  padding:8px 2px;

}


.pearl-history-date{

  font-size:0.64rem;

  text-transform:uppercase;

  letter-spacing:0.1em;

  color:#64718C;

  margin:
    10px 0 4px 2px;

}


.pearl-hist-row .stButton > button{

  text-align:left !important;

  justify-content:flex-start !important;

  border:
    1px solid transparent !important;

  background:
    transparent !important;

  padding:
    7px 10px !important;

  font-weight:500 !important;

  color:#AAB5CD !important;

  white-space:nowrap;

  overflow:hidden;

  text-overflow:ellipsis;

}


.pearl-hist-row .stButton > button:hover{

  background:
    rgba(99,102,241,0.10) !important;

  border-color:
    rgba(99,102,241,0.18) !important;

  color:#E2E8F0 !important;

}


.pearl-hist-row.active .stButton > button{

  background:
    linear-gradient(
      135deg,
      rgba(99,102,241,0.20),
      rgba(34,211,238,0.08)
    ) !important;

  border:
    1px solid rgba(99,102,241,0.30) !important;

  color:#C7D2FE !important;

  font-weight:700 !important;

}


.pearl-hist-del .stButton > button{

  background:transparent !important;

  border:none !important;

  color:#64718C !important;

  padding:7px 4px !important;

}


.pearl-hist-del .stButton > button:hover{

  color:#F87171 !important;

  background:
    rgba(239,68,68,0.10) !important;

}


/* ============================================================
   NEW CHAT
   ============================================================ */

.pearl-new-chat .stButton > button{

  background:
    linear-gradient(
      135deg,
      #6366F1,
      #7C3AED
    ) !important;

  border:
    1px solid rgba(129,140,248,0.40) !important;

  color:#FFFFFF !important;

  font-weight:700 !important;

  box-shadow:
    0 5px 18px rgba(99,102,241,0.25);

}


.pearl-new-chat .stButton > button:hover{

  background:
    linear-gradient(
      135deg,
      #4F46E5,
      #6D28D9
    ) !important;

  box-shadow:
    0 8px 25px rgba(99,102,241,0.35);

}


/* ============================================================
   GENERAL BUTTONS
   ============================================================ */

.stButton > button{

  background:
    #151D33 !important;

  color:#C7D2FE !important;

  border:
    1px solid rgba(148,163,184,0.15) !important;

  border-radius:9px !important;

  font-weight:600 !important;

  transition:
    all 0.15s ease;

}


.stButton > button:hover{

  border-color:
    rgba(99,102,241,0.45) !important;

  background:
    #1C2744 !important;

  color:#FFFFFF !important;

}
/* =========================================================
   PEARL AI STATUS
   ========================================================= */

.pearl-status {
    display: flex;
    align-items: center;
    gap: 9px;

    padding: 12px 15px;
    margin-bottom: 12px;

    border-radius: 13px;

    font-size: 14px;
    font-weight: 600;
}

.pearl-status.connected {
    background: rgba(34, 197, 94, 0.08);
    border: 1px solid rgba(34, 197, 94, 0.12);
}

.pearl-status.offline {
    background: rgba(239, 68, 68, 0.08);
    border: 1px solid rgba(239, 68, 68, 0.12);
}


/* STATUS DOT */

.status-dot {
    width: 9px;
    height: 9px;

    min-width: 9px;

    border-radius: 50%;
}

.connected .status-dot {
    background: #22c55e;
    box-shadow: 0 0 10px rgba(34, 197, 94, 0.7);
}

.offline .status-dot {
    background: #ef4444;
    box-shadow: 0 0 10px rgba(239, 68, 68, 0.7);
}


/* =========================================================
   PEARL BACKEND CARD
   ========================================================= */

.pearl-backend-info {
    display: flex;
    align-items: flex-start;

    gap: 14px;

    padding: 17px;

    border-radius: 16px;

    margin-bottom: 5px;
}

.connected-box {
    background: rgba(15, 118, 110, 0.08);
    border: 1px solid rgba(20, 184, 166, 0.25);
}

.offline-box {
    background: rgba(239, 68, 68, 0.05);
    border: 1px solid rgba(239, 68, 68, 0.20);
}


/* =========================================================
   PEARL ICON
   ========================================================= */

.pearl-icon {
    width: 38px;
    height: 38px;

    min-width: 38px;

    display: flex;
    align-items: center;
    justify-content: center;

    border-radius: 11px;

    background: rgba(255, 255, 255, 0.08);

    font-size: 21px;
}


/* =========================================================
   TEXT
   ========================================================= */

.pearl-status-content {
    display: flex;
    flex-direction: column;

    gap: 3px;

    padding-top: 1px;
}

.pearl-status-content strong {
    font-size: 14px;
    font-weight: 700;
}

.pearl-status-content span {
    font-size: 12px;
    opacity: 0.65;
}

.pearl-status-content .ask-text {
    margin-top: 3px;
    opacity: 0.9;
    font-weight: 600;
}

.pearl-status-content .wait-text {
    margin-top: 3px;
    font-weight: 500;
}

/* ============================================================
   MAIN HEADER
   ============================================================ */

.pearl-hero{

  display:flex;

  align-items:center;

  gap:16px;

  padding:
    6px 0 2px 0;

}


.pearl-orb-hero{

  width:46px;
  height:46px;

  border-radius:50%;

  flex-shrink:0;

  background:
    conic-gradient(
      from 180deg,
      #6366F1,
      #22D3EE,
      #8B5CF6,
      #38BDF8,
      #6366F1
    );

  box-shadow:

    0 0 0 5px #11182D,

    0 0 30px rgba(99,102,241,0.40);

  animation:
    pearl-spin 10s linear infinite;

}


.pearl-hero-title{

  font-family:'Space Grotesk',sans-serif;

  font-weight:700;

  font-size:2rem;

  margin:0;

  background:
    linear-gradient(
      100deg,
      #A5B4FC,
      #22D3EE 45%,
      #C4B5FD 70%,
      #818CF8
    );

  -webkit-background-clip:text;

  background-clip:text;

  color:transparent;

}


.pearl-hero-tagline{

  font-family:'Inter',sans-serif;

  color:#8996B3;

  font-size:0.88rem;

  margin-top:3px;

}


/* ============================================================
   ANIMATIONS
   ============================================================ */

@keyframes pearl-spin{

  from{
    filter:hue-rotate(0deg);
  }

  to{
    filter:hue-rotate(360deg);
  }

}


@keyframes pearl-pulse{

  0%,100%{
    transform:scale(1);
    opacity:1;
  }

  50%{
    transform:scale(1.12);
    opacity:0.80;
  }

}


/* ============================================================
   CHAT AREA
   ============================================================ */

.block-container{

  padding-top:1.6rem;

  max-width:880px;

}


.pearl-row{

  display:flex;

  gap:12px;

  margin:18px 0;

  align-items:flex-start;

}


.pearl-row.user{

  flex-direction:row-reverse;

}


/* ============================================================
   AVATARS
   ============================================================ */

.pearl-avatar{

  width:34px;

  height:34px;

  border-radius:50%;

  flex-shrink:0;

  margin-top:2px;

}


.pearl-avatar.assistant{

  background:
    conic-gradient(
      from 180deg,
      #6366F1,
      #22D3EE,
      #8B5CF6,
      #38BDF8,
      #6366F1
    );

  box-shadow:

    0 0 0 3px #151D33,

    0 0 18px rgba(99,102,241,0.30);

}


.pearl-avatar.user{

  background:
    linear-gradient(
      135deg,
      #6366F1,
      #7C3AED
    );

  display:flex;

  align-items:center;

  justify-content:center;

  color:#FFFFFF;

  font-family:'Inter',sans-serif;

  font-weight:700;

  font-size:0.72rem;

  box-shadow:
    0 5px 15px rgba(99,102,241,0.30);

}


/* ============================================================
   CHAT BUBBLES
   ============================================================ */

.pearl-bubble{

  max-width:74%;

  padding:12px 16px;

  font-size:0.92rem;

  line-height:1.65;

  font-family:'Inter',sans-serif;

}


.pearl-bubble.assistant{

  background:
    linear-gradient(
      145deg,
      #151D33,
      #11182D
    );

  border:
    1px solid rgba(148,163,184,0.13);

  border-radius:
    4px 18px 18px 18px;

  color:#E2E8F0;

  box-shadow:
    0 7px 25px rgba(0,0,0,0.20);

}


.pearl-bubble.user{

  background:
    linear-gradient(
      135deg,
      rgba(99,102,241,0.25),
      rgba(124,58,237,0.20)
    );

  border-radius:
    18px 4px 18px 18px;

  color:#E5E7EB;

  border:
    1px solid rgba(129,140,248,0.20);

}


/* ============================================================
   MARKDOWN
   ============================================================ */

.pearl-bubble p{

  margin:
    0 0 10px 0;

}


.pearl-bubble p:last-child{

  margin-bottom:0;

}


.pearl-bubble a{

  color:#A5B4FC;

  text-decoration:underline;

  text-underline-offset:3px;

  cursor:pointer;

}


.pearl-bubble a:hover{

  color:#C7D2FE;

}


.pearl-bubble strong{

  color:#A5B4FC;

  font-weight:700;

}


.pearl-bubble em{

  font-style:italic;

  color:#CBD5E1;

}


.pearl-bubble code{

  background:
    rgba(99,102,241,0.13);

  padding:
    2px 6px;

  border-radius:5px;

  font-family:'Courier New',monospace;

  font-size:0.84em;

  color:#67E8F9;

}


.pearl-bubble pre{

  background:#080D19;

  color:#DCE4F5;

  padding:13px 15px;

  border-radius:10px;

  overflow-x:auto;

  margin:
    8px 0 12px 0;

  border:
    1px solid rgba(148,163,184,0.12);

  box-shadow:
    0 8px 25px rgba(0,0,0,0.30);

}


.pearl-bubble pre code{

  background:transparent;

  color:inherit;

  padding:0;

  font-size:0.84em;

}


.pearl-bubble ul,
.pearl-bubble ol{

  margin:
    0 0 12px 0;

  padding-left:22px;

}


.pearl-bubble li{

  margin-bottom:5px;

}


.pearl-bubble .pearl-section-heading{

  font-family:'Space Grotesk',sans-serif;

  font-weight:600;

  font-size:1rem;

  color:#A5B4FC;

  margin:
    14px 0 6px 0;

}


.pearl-bubble .pearl-section-heading:first-child{

  margin-top:0;

}


/* ============================================================
   THINKING
   ============================================================ */

.pearl-thinking{

  display:flex;

  align-items:center;

  gap:10px;

  color:#7F8DAA;

  font-size:0.86rem;

  font-style:italic;

}


.pearl-thinking .pearl-avatar.assistant{

  animation:
    pearl-pulse 1.1s ease-in-out infinite;

}


/* ============================================================
   ERROR
   ============================================================ */

.pearl-error{

  background:
    rgba(239,68,68,0.10);

  border:
    1px solid rgba(248,113,113,0.25);

  color:#FCA5A5;

  border-radius:10px;

  padding:
    12px 16px;

  font-size:0.86rem;

}


/* ============================================================
   EMPTY STATE
   ============================================================ */

.pearl-empty{

  text-align:center;

  padding:
    60px 20px;

  color:#8491AF;

}


.pearl-empty .pearl-orb-hero{

  margin:
    0 auto 18px auto;

  width:56px;

  height:56px;

}


.pearl-empty h3{

  font-family:'Space Grotesk',sans-serif;

  color:#E2E8F0;

  font-weight:600;

  margin-bottom:6px;

}


/* ============================================================
   CHAT INPUT
   ============================================================ */

div[data-testid="stBottomBlockContainer"]{
    background:
        linear-gradient(
            180deg,
            rgba(11,16,32,0) 0%,
            rgba(11,16,32,0.92) 35%,
            #0B1020 100%
        ) !important;

    padding-top:18px !important;
    padding-bottom:16px !important;
}


/* Main chat input wrapper */

div[data-testid="stChatInput"]{

    background:transparent !important;

    border-top:none !important;

    padding:0 !important;

}


/* Input outer container */

div[data-testid="stChatInput"] > div{

    background:
        linear-gradient(
            135deg,
            #151D33,
            #11182D
        ) !important;

    border:
        1px solid rgba(148,163,184,0.22) !important;

    border-radius:18px !important;

    box-shadow:
        0 8px 30px rgba(0,0,0,0.28),
        0 0 0 1px rgba(99,102,241,0.04) !important;

    min-height:58px !important;

    transition:
        border-color 0.2s ease,
        box-shadow 0.2s ease !important;

}


/* Focused input */

div[data-testid="stChatInput"] > div:focus-within{

    border-color:
        rgba(99,102,241,0.65) !important;

    box-shadow:
        0 8px 35px rgba(0,0,0,0.32),
        0 0 0 3px rgba(99,102,241,0.10),
        0 0 25px rgba(99,102,241,0.08) !important;

}


/* Textarea */

div[data-testid="stChatInput"] textarea{

    background:transparent !important;

    color:#E8ECF8 !important;

    border:none !important;

    outline:none !important;

    box-shadow:none !important;

    font-family:'Inter',sans-serif !important;

    font-size:0.92rem !important;

    line-height:1.5 !important;

    padding:
        15px 16px !important;

}


/* Placeholder */

div[data-testid="stChatInput"] textarea::placeholder{

    color:#7F8BA6 !important;

    opacity:1 !important;

}


/* Send button */

div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]{

    width:40px !important;

    height:40px !important;

    min-width:40px !important;

    min-height:40px !important;

    margin-right:8px !important;

    border:none !important;

    border-radius:12px !important;

    background:
        linear-gradient(
            135deg,
            #6366F1,
            #7C3AED
        ) !important;

    color:#FFFFFF !important;

    box-shadow:
        0 5px 15px rgba(99,102,241,0.30) !important;

    transition:
        transform 0.15s ease,
        box-shadow 0.15s ease,
        opacity 0.15s ease !important;

}


/* Send button hover */

div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:hover{

    background:
        linear-gradient(
            135deg,
            #818CF8,
            #8B5CF6
        ) !important;

    transform:
        translateY(-1px) !important;

    box-shadow:
        0 7px 20px rgba(99,102,241,0.42) !important;

}


/* Send button active */

div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:active{

    transform:
        scale(0.94) !important;

}


/* Send icon */

div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] svg{

    width:19px !important;

    height:19px !important;

}


/* Remove unnecessary inner borders */

div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] textarea:focus{

    border:none !important;

    outline:none !important;

}


/* Mobile */

@media (max-width:768px){

    div[data-testid="stChatInput"] > div{

        border-radius:15px !important;

        min-height:54px !important;

    }

    div[data-testid="stChatInput"] textarea{

        font-size:0.88rem !important;

        padding:
            13px 14px !important;

    }

    div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]{

        width:36px !important;

        height:36px !important;

        min-width:36px !important;

        min-height:36px !important;

        margin-right:7px !important;

        border-radius:10px !important;

    }

}
/* ============================================================
   HIDE DEPLOY BUTTON + TOOLBAR MENU (top-right)
   ============================================================ */

#MainMenu{
  visibility:hidden !important;
}

div[data-testid="stToolbarActions"]{
  display:none !important;
}

.stAppDeployButton{
  display:none !important;
}

div[data-testid="stStatusWidget"]{
  visibility:hidden !important;
}
/* ============================================================
   CREDIT / FOOTER LINE
   ============================================================ */

.pearl-credit{

  text-align:center;

  font-family:'Inter',sans-serif;

  font-size:0.72rem;

  color:#64718C;

  letter-spacing:0.03em;

  padding:14px 0 6px 0;

}


.pearl-credit b{

  color:#94A3B8;

  font-weight:600;

}



/* ============================================================
   CHATGPT-STYLE "+" ATTACH BUTTON (inside the message box)
   ============================================================ */

div[data-testid="stChatInputFileUploadButton"]{
  display:flex !important;
  align-items:center !important;
  margin-left:10px !important;
}

div[data-testid="stChatInputFileUploadButton"] button{
  width:38px !important;
  height:38px !important;
  min-width:38px !important;
  min-height:38px !important;
  padding:0 !important;
  border:none !important;
  border-radius:50% !important;
  background:rgba(148,163,184,0.14) !important;
  box-shadow:none !important;
  color:#E2E8F0 !important;
  display:flex !important;
  align-items:center !important;
  justify-content:center !important;
  transition:background 0.15s ease, transform 0.15s ease !important;
}

div[data-testid="stChatInputFileUploadButton"] button:hover{
  background:rgba(99,102,241,0.30) !important;
  transform:none !important;
}

/* hide Streamlit's paperclip icon and draw a "+" instead */
div[data-testid="stChatInputFileUploadButton"] button > *{
  display:none !important;
}

div[data-testid="stChatInputFileUploadButton"] button::before{
  content:"+";
  font-family:'Inter',sans-serif;
  font-size:26px;
  font-weight:400;
  line-height:1;
  color:#E2E8F0;
  margin-top:-2px;
}

/* ============================================================
   MICROPHONE BUTTON (inside the message box, next to send)
   ============================================================ */

div[data-testid="stChatInput"] button[data-testid="stChatInputMicButton"],
div[data-testid="stChatInput"] button[data-testid="stChatInputCancelButton"]{
  width:40px !important;
  height:40px !important;
  min-width:40px !important;
  min-height:40px !important;
  padding:0 !important;
  margin-right:6px !important;
  border:none !important;
  border-radius:50% !important;
  background:rgba(148,163,184,0.14) !important;
  color:#E2E8F0 !important;
  box-shadow:none !important;
  display:flex !important;
  align-items:center !important;
  justify-content:center !important;
  transition:background 0.15s ease, transform 0.15s ease !important;
}

div[data-testid="stChatInput"] button[data-testid="stChatInputMicButton"]:hover,
div[data-testid="stChatInput"] button[data-testid="stChatInputCancelButton"]:hover{
  background:rgba(99,102,241,0.30) !important;
  transform:none !important;
}

div[data-testid="stChatInput"] button[data-testid="stChatInputMicButton"] svg,
div[data-testid="stChatInput"] button[data-testid="stChatInputCancelButton"] svg{
  width:20px !important;
  height:20px !important;
}

/* "send recording" button looks like the normal send button */
div[data-testid="stChatInput"] button[data-testid="stChatInputApproveButton"]{
  width:40px !important;
  height:40px !important;
  min-width:40px !important;
  min-height:40px !important;
  margin-right:8px !important;
  border:none !important;
  border-radius:12px !important;
  background:linear-gradient(135deg,#6366F1,#7C3AED) !important;
  color:#FFFFFF !important;
  box-shadow:0 5px 15px rgba(99,102,241,0.30) !important;
}

@media (max-width:768px){
  div[data-testid="stChatInput"] button[data-testid="stChatInputMicButton"],
  div[data-testid="stChatInput"] button[data-testid="stChatInputCancelButton"]{
    width:36px !important;
    height:36px !important;
    min-width:36px !important;
    min-height:36px !important;
    margin-right:4px !important;
  }
}

/* ============================================================
   PICTURES IN THE CHAT  (ChatGPT style: picture on top,
   caption underneath, round download button on the picture)
   ============================================================ */

[class*="st-key-imgcard_"]{
  position:relative;
  width:fit-content;
  max-width:100%;
  gap:0 !important;
}

/* assistant pictures line up with the reply bubbles (avatar column = 46px) */
[class*="st-key-imgcard_asst_"]{
  margin:14px 0 6px 46px;
  max-width:calc(100% - 46px);
}

/* your own pictures sit on the right, under your avatar column */
[class*="st-key-imgcard_user_"]{
  margin:6px 46px 4px auto;
  max-width:calc(100% - 46px);
}

[class*="st-key-imgcard_"] [data-testid="stImage"] img{
  display:block;
  border-radius:18px;
  border:1px solid rgba(148,163,184,0.18);
  box-shadow:0 10px 30px rgba(0,0,0,0.35);
}

/* the avatar sits to the left of the picture, level with its top edge */
[class*="st-key-imgcard_asst_"] [data-testid="stElementContainer"]:has(.pearl-img-avatar){
  position:static;
  height:0;
  margin:0;
}

.pearl-img-avatar{
  position:absolute;
  left:-46px;
  top:2px;
}

/* round download button floating on the bottom-right of the picture */
[class*="st-key-imgdl_"]{
  position:absolute !important;
  right:12px;
  bottom:12px;
  width:auto !important;
}

[class*="st-key-imgdl_"] button{
  width:40px !important;
  height:40px !important;
  min-width:40px !important;
  min-height:40px !important;
  padding:0 !important;
  border-radius:50% !important;
  background:rgba(11,16,32,0.72) !important;
  backdrop-filter:blur(8px);
  -webkit-backdrop-filter:blur(8px);
  border:1px solid rgba(255,255,255,0.20) !important;
  color:#FFFFFF !important;
  display:flex !important;
  align-items:center !important;
  justify-content:center !important;
  box-shadow:0 4px 14px rgba(0,0,0,0.35) !important;
}

[class*="st-key-imgdl_"] button:hover{
  background:rgba(99,102,241,0.88) !important;
  border-color:rgba(255,255,255,0.35) !important;
}

/* icon only: hide the text label */
[class*="st-key-imgdl_"] button [data-testid="stMarkdownContainer"]{
  display:none !important;
}

/* caption bubble under a picture: no avatar, same column as the picture */
.pearl-avatar-spacer{
  width:34px;
  flex-shrink:0;
}

[class*="st-key-msgwrap_"] .pearl-row.noavatar{
  margin-top:6px;
}

/* ============================================================
   READ ALOUD PLAYER (server voice for non-English replies)
   ============================================================ */

/* helper button pressed by the speaker icon (never shown) */
[class*="st-key-speak_"]{
  display:none !important;
}

[class*="st-key-micguard"]{
  height:0 !important;
  min-height:0 !important;
  margin:0 !important;
  padding:0 !important;
  overflow:hidden !important;
}

[class*="st-key-ttsplayer_"]{
  height:0 !important;
  min-height:0 !important;
  margin:0 !important;
  padding:0 !important;
  overflow:hidden !important;
}

[class*="st-key-ttsplayer_"] audio{
  width:100%;
  height:40px;
  border-radius:20px;
  color-scheme:dark;
}

[class*="st-key-ttsplayer_"] [data-testid="stCaptionContainer"]{
  color:#7C88A8;
  font-size:12px;
}

/* ============================================================
   ATTACHED-FILE CHIPS (inside chat bubbles)
   ============================================================ */

.pearl-files{
  display:flex;
  flex-wrap:wrap;
  gap:8px;
  margin-bottom:8px;
}

.pearl-file-chip{
  display:inline-flex;
  align-items:center;
  gap:9px;
  max-width:100%;
  padding:7px 12px;
  border-radius:12px;
  background:rgba(11,16,32,0.55);
  border:1px solid rgba(148,163,184,0.20);
  font-size:0.8rem;
  color:#E2E8F0;
}

.pearl-file-chip .ico{ font-size:1.05rem; }

.pearl-file-chip .meta{
  display:flex;
  flex-direction:column;
  min-width:0;
}

.pearl-file-chip .name{
  font-weight:600;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
}

.pearl-file-chip .note{
  font-size:0.68rem;
  color:#9CA8C7;
}

.pearl-file-chip.ok{ border-color:rgba(74,222,128,0.35); }
.pearl-file-chip.ok .note{ color:#4ADE80; }
.pearl-file-chip.warn{ border-color:rgba(250,204,21,0.35); }
.pearl-file-chip.warn .note{ color:#FACC15; }
.pearl-file-chip.err{ border-color:rgba(248,113,113,0.40); }
.pearl-file-chip.err .note{ color:#F87171; }
.pearl-file-chip.pending .note{ color:#A5B4FC; }

/* ============================================================
   SIDEBAR (the chatgpt-* classes used by the markup)
   ============================================================ */

.chatgpt-side-header{
  display:flex;
  align-items:center;
  gap:12px;
  margin:4px 0 16px 0;
}

.chatgpt-logo-orb{
  width:34px;
  height:34px;
  border-radius:50%;
  background:conic-gradient(from 180deg,#6366F1,#22D3EE,#8B5CF6,#38BDF8,#6366F1);
  box-shadow:0 0 0 3px #0D1427, 0 0 20px rgba(99,102,241,0.45);
  animation:pearl-spin 8s linear infinite;
}

.chatgpt-brand-title{
  font-family:'Space Grotesk',sans-serif;
  font-weight:700;
  font-size:1.15rem;
  color:#F8FAFC;
  line-height:1.1;
}

.chatgpt-brand-subtitle{
  font-size:0.68rem;
  color:#7180A2;
  text-transform:uppercase;
  letter-spacing:0.13em;
  margin-top:2px;
}

.chatgpt-section-title{
  font-family:'Space Grotesk',sans-serif;
  font-size:0.78rem;
  font-weight:600;
  color:#94A3B8;
  letter-spacing:0.04em;
  margin:18px 0 6px 2px;
}

.chatgpt-empty-history{
  display:flex;
  align-items:center;
  gap:8px;
  font-size:0.78rem;
  color:#687590;
  font-style:italic;
  padding:8px 2px;
}

.chatgpt-delete-box{
  font-size:0.78rem;
  color:#FCA5A5;
  margin:4px 2px 6px 2px;
}

.chatgpt-sidebar-spacer{ height:14px; }

.chatgpt-capability{
  display:flex;
  gap:10px;
  align-items:flex-start;
  padding:7px 0;
  font-size:0.8rem;
  color:#8E9BB8;
}

.chatgpt-capability b{ color:#E2E8F0; display:block; }
.chatgpt-capability small{ color:#8491AF; font-size:0.72rem; }

/* New chat button */
section[data-testid="stSidebar"] .st-key-sidebar_new_chat button{
  background:linear-gradient(135deg,#6366F1,#7C3AED) !important;
  border:1px solid rgba(129,140,248,0.40) !important;
  color:#FFFFFF !important;
  font-weight:700 !important;
  box-shadow:0 5px 18px rgba(99,102,241,0.25) !important;
}

section[data-testid="stSidebar"] .st-key-sidebar_new_chat button:hover{
  background:linear-gradient(135deg,#4F46E5,#6D28D9) !important;
}

/* History rows: flat list; the open chat is the "primary" button */
section[data-testid="stSidebar"] [class*="st-key-open_chat_"] button{
  justify-content:flex-start !important;
  text-align:left !important;
  background:transparent !important;
  border:1px solid transparent !important;
  color:#AAB5CD !important;
  font-weight:500 !important;
  box-shadow:none !important;
}

section[data-testid="stSidebar"] [class*="st-key-open_chat_"] button:hover{
  background:rgba(99,102,241,0.10) !important;
  border-color:rgba(99,102,241,0.18) !important;
  color:#E2E8F0 !important;
}

section[data-testid="stSidebar"] [class*="st-key-open_chat_"] button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,rgba(99,102,241,0.20),rgba(34,211,238,0.08)) !important;
  border:1px solid rgba(99,102,241,0.30) !important;
  color:#C7D2FE !important;
  font-weight:700 !important;
}

section[data-testid="stSidebar"] [class*="st-key-menu_chat_"] button{
  background:transparent !important;
  border:none !important;
  color:#64718C !important;
  box-shadow:none !important;
}

section[data-testid="stSidebar"] [class*="st-key-menu_chat_"] button:hover{
  color:#F87171 !important;
  background:rgba(239,68,68,0.10) !important;
}

/* Document rows in the sidebar */
.pearl-doc-row{
  display:flex;
  align-items:center;
  gap:8px;
  font-size:0.82rem;
  color:#E2E8F0;
  word-break:break-word;
}


/* ============================================================
   MESSAGE ACTION BARS
   (copy / share / edit / versions / rate / read aloud /
    try again / more -> branch in new chat)
   ============================================================ */

/* each message = bubble + its action bar, kept close together */
[class*="st-key-msgwrap_"]{
  gap:0 !important;
}

[class*="st-key-msgwrap_"] .pearl-row{
  margin:14px 0 2px 0;
}

[class*="st-key-actbar_asst_"]{ padding-left:40px; margin-top:2px; }
[class*="st-key-actbar_user_"]{ padding-right:0; margin-top:2px; }

/* keep every icon on ONE line, sized to its content (also on phones) */
[class*="st-key-actbar_"] [data-testid="stHorizontalBlock"]{
  flex-wrap:nowrap !important;
  gap:0 !important;
  align-items:center !important;
}

[class*="st-key-actbar_user_"] [data-testid="stHorizontalBlock"]{
  justify-content:flex-end !important;
}

[class*="st-key-actbar_asst_"] [data-testid="stHorizontalBlock"]{
  justify-content:flex-start !important;
}

[class*="st-key-actbar_"] [data-testid="stColumn"],
[class*="st-key-actbar_"] [data-testid="column"]{
  flex:0 0 auto !important;
  width:auto !important;
  min-width:0 !important;
}

/* flat icon buttons */
[class*="st-key-actbar_"] button{
  background:transparent !important;
  border:none !important;
  box-shadow:none !important;
  color:#9CA8C7 !important;
  width:34px !important;
  min-width:34px !important;
  height:32px !important;
  min-height:32px !important;
  padding:0 !important;
  border-radius:8px !important;
}

[class*="st-key-actbar_"] button:hover:not(:disabled){
  background:rgba(148,163,184,0.16) !important;
  color:#F1F5F9 !important;
}

[class*="st-key-actbar_"] button:disabled{
  opacity:0.35 !important;
}

/* an active rating (thumbs up / down) */
[class*="st-key-actbar_"] button[data-testid="stBaseButton-primary"]{
  color:#A5B4FC !important;
  background:rgba(99,102,241,0.20) !important;
}

/* icon-only buttons: hide the (empty) text label */
[class*="st-key-actbar_"] button [data-testid="stMarkdownContainer"]{
  display:none !important;
}

/* popover triggers: hide the little drop-down arrow if present */
[data-testid="stPopoverButton"] > * > [aria-hidden="true"]:not(:first-child){
  display:none !important;
}

/* transparent iframes (copy / read aloud / share icons) */
[class*="st-key-actbar_"] iframe{
  color-scheme:normal !important;
  background:transparent !important;
  border:0 !important;
}

.pearl-vcount{
  font-size:0.74rem;
  color:#9CA8C7;
  padding:0 2px;
  white-space:nowrap;
}

/* popover menus (More / See versions) */
[data-testid="stPopoverBody"]{
  background:#151D33 !important;
  border:1px solid rgba(148,163,184,0.22) !important;
  border-radius:12px !important;
  min-width:230px;
}

.pearl-pop-title{
  font-size:0.78rem;
  color:#9CA8C7;
  padding:2px 4px 6px 4px;
}

[class*="st-key-branch_"] button,
[class*="st-key-verpick_"] button{
  justify-content:flex-start !important;
  text-align:left !important;
}

/* inline edit box (replaces the bubble while editing) */
[class*="st-key-editbox_"]{
  padding-left:10%;
  padding-right:46px;
  margin:14px 0 6px 0;
}

[class*="st-key-editbox_"] textarea{
  background:#11182D !important;
  color:#E8ECF8 !important;
  border:1px solid rgba(99,102,241,0.45) !important;
  border-radius:14px !important;
  font-family:'Inter',sans-serif !important;
  font-size:0.92rem !important;
}

[class*="st-key-editbox_"] button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,#6366F1,#7C3AED) !important;
  border:none !important;
  color:#FFFFFF !important;
  font-weight:700 !important;
}

</style>
"""

st.markdown(PEARL_CSS, unsafe_allow_html=True)


# ============================================================
# SESSION STATE
#   Each browser session keeps its own set of conversations,
#   the way a signed-in person would see their own chat
#   history down the left side — one entry per past chat.
# ============================================================

def new_conversation():
    conv_id = str(uuid.uuid4())
    st.session_state.conversations[conv_id] = {
        "title": "New chat",
        "messages": [],
        "created": datetime.now(),
        "thread_id": conv_id,   # agent memory thread (changes when history is rewritten)
        "seeded": True,         # False = the thread must be refilled from the screen
        "pending": False,       # True = last user message still needs an answer
        "regen": None,          # earlier replies kept by "Try again"
    }
    st.session_state.active_id = conv_id
    return conv_id


def reset_thread(conv):
    """Give the chat a fresh agent memory thread.

    Needed whenever the visible history is rewritten (edit, try again,
    switching versions, clearing, branching). The next question then
    replays the visible history into the new thread, so the model always
    sees exactly what the person sees on screen.
    """
    conv["thread_id"] = str(uuid.uuid4())
    conv["seeded"] = False


def normalize_conv(conv_id, conv):
    """Fill in the fields the message actions need (also for older chats)."""
    conv.setdefault("thread_id", conv_id)
    conv.setdefault("seeded", True)
    conv.setdefault("pending", False)
    conv.setdefault("regen", None)

    for m in conv["messages"]:
        m.setdefault("id", str(uuid.uuid4()))
        m.setdefault("time", conv.get("created") or datetime.now())
        if m.get("role") == "assistant":
            m.setdefault("variants", [m.get("content", "")])
            m.setdefault("variant_idx", 0)
            m.setdefault("ratings", {})


if "editing" not in st.session_state:
    st.session_state.editing = None


if "conversations" not in st.session_state:
    st.session_state.conversations = {}

if "active_id" not in st.session_state or st.session_state.active_id not in st.session_state.conversations:
    if st.session_state.conversations:
        # fall back to the most recently created conversation
        st.session_state.active_id = max(
            st.session_state.conversations,
            key=lambda cid: st.session_state.conversations[cid]["created"],
        )
    else:
        new_conversation()

active_conv = st.session_state.conversations[st.session_state.active_id]
normalize_conv(st.session_state.active_id, active_conv)

# one-shot message (e.g. after rating a reply) shown at the top of the next run
_toast_text = st.session_state.pop("pending_toast", None)
if _toast_text:
    st.toast(_toast_text)


# ============================================================
# HELPERS FOR RENDERING BUBBLES
# ============================================================

def render_file_chips_html(files):
    """Little ChatGPT-style attachment cards shown above a user message."""
    if not files:
        return ""

    icons = {"ok": "📄", "warn": "⚠️", "err": "❌", "pending": "⏳"}
    chips = []
    for f in files:
        state = f.get("state", "ok")
        name = htmllib.escape(f.get("name", "file"))
        note = htmllib.escape(f.get("note", ""))
        chips.append(
            f'<div class="pearl-file-chip {state}">'
            f'<span class="ico">{icons.get(state, "📄")}</span>'
            f'<span class="meta"><span class="name">{name}</span>'
            f'<span class="note">{note}</span></span>'
            f'</div>'
        )
    return '<div class="pearl-files">' + "".join(chips) + "</div>"


def render_message_html(role, content, files=None, show_avatar=True):

    avatar_html = (
        '<div class="pearl-avatar assistant"></div>'
        if role == "assistant"
        else '<div class="pearl-avatar user">You</div>'
    )
    row_class = "assistant" if role == "assistant" else "user"

    # Caption under a picture: keep the column, but the avatar is shown
    # next to the picture instead.
    if not show_avatar:
        avatar_html = '<div class="pearl-avatar-spacer"></div>'
        row_class += " noavatar"
    bubble_class = "assistant" if role == "assistant" else "user"

    # Assistant replies are rendered through the Markdown-lite
    # formatter so bold text, lists, and code display properly.
    # User messages are shown as plain, literal text.
    if role == "assistant":
        body_html = markdown_to_html(content)
    else:
        body_html = (
            "<p>" + htmllib.escape(content).replace("\n", "<br>") + "</p>"
            if content
            else ""
        )
        body_html = render_file_chips_html(files) + body_html

    if role == "user":
        html_block = f"""
        <div class="pearl-row {row_class}">
          <div class="pearl-bubble {bubble_class}">{body_html}</div>
          {avatar_html}
        </div>
        """
    else:
        html_block = f"""
        <div class="pearl-row {row_class}">
          {avatar_html}
          <div class="pearl-bubble {bubble_class}">{body_html}</div>
        </div>
        """
    return html_block


def render_thinking_html(message="Preparing a considered response&hellip;"):
    return f"""
    <div class="pearl-row assistant">
      <div class="pearl-avatar assistant"></div>
      <div class="pearl-thinking">{message}</div>
    </div>
    """


def render_error_html(message):
    safe = htmllib.escape(message)
    return f"""
    <div class="pearl-row assistant">
      <div class="pearl-avatar assistant"></div>
      <div class="pearl-error">{safe}</div>
    </div>
    """


# ============================================================
# MESSAGE ACTIONS  (ChatGPT-style toolbar under every message)
#
#   Your messages   : See versions · Copy message · Share prompt ·
#                     Edit message
#   Pearl's replies : Copy response · Rate response (👍 / 👎) ·
#                     Read aloud · Share · Try again · More
#                     (More -> time stamp + Branch in new chat)
#
#   Copy / Read aloud / Share need the browser (clipboard, speech,
#   share sheet), so they live in a tiny sandboxed HTML button strip.
#   Everything that changes the conversation (rate, edit, try again,
#   versions, branch) is a normal Streamlit button.
# ============================================================

ACTION_ICONS = {
    "copy": '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    "check": '<svg viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>',
    "share": '<svg viewBox="0 0 24 24"><path d="M4 12v7a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7"/><polyline points="16 6 12 2 8 6"/><line x1="12" y1="2" x2="12" y2="15"/></svg>',
    "speak": '<svg viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>',
    "stop": '<svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
    "loading": '<svg viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-6.2-8.55"><animateTransform attributeName="transform" type="rotate" from="0 12 12" to="360 12 12" dur="0.8s" repeatCount="indefinite"/></path></svg>',
}

ACTION_IFRAME_TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin:0; padding:0; background:transparent; overflow:hidden; }
  body { display:flex; align-items:center; justify-content:flex-start; gap:0; height:36px; }
  button {
    width:34px; height:32px; border:0; border-radius:8px; padding:0;
    background:transparent; color:#9CA8C7; cursor:pointer;
    display:flex; align-items:center; justify-content:center;
    transition:background .15s ease, color .15s ease;
  }
  button:hover { background:rgba(148,163,184,.16); color:#F1F5F9; }
  button.on   { color:#A5B4FC; background:rgba(99,102,241,.20); }
  button.done { color:#4ADE80; }
  button:disabled { opacity:.35; cursor:not-allowed; }
  svg { width:18px; height:18px; fill:none; stroke:currentColor; stroke-width:1.9;
        stroke-linecap:round; stroke-linejoin:round; pointer-events:none; }
</style>
</head>
<body>
__BUTTONS__
<script>
(function () {
  const CFG = __CFG__;
  const ICONS = __ICONS__;
  const byId = (id) => document.getElementById(id);

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (e) { /* fall through to the legacy method */ }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.cssText = 'position:fixed;top:0;left:0;opacity:0;';
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      return ok;
    } catch (e) { return false; }
  }

  function flash(btn, title) {
    if (btn.dataset.busy) return;
    btn.dataset.busy = '1';
    const oldHtml = btn.innerHTML, oldTitle = btn.title;
    btn.innerHTML = ICONS.check;
    btn.classList.add('done');
    btn.title = title;
    setTimeout(function () {
      btn.innerHTML = oldHtml;
      btn.classList.remove('done');
      btn.title = oldTitle;
      delete btn.dataset.busy;
    }, 1600);
  }

  // ---------------- Copy ----------------
  const copyBtn = byId('copy');
  if (copyBtn) {
    copyBtn.onclick = async function () {
      const ok = await copyText(CFG.text);
      flash(copyBtn, ok ? 'Copied' : 'Copy failed');
    };
  }

  // ---------------- Share ----------------
  // Uses the device share sheet when the browser has one, otherwise
  // copies the text to the clipboard.
  const shareBtn = byId('share');
  if (shareBtn) {
    shareBtn.onclick = async function () {
      try {
        if (navigator.share) {
          await navigator.share({ title: 'Pearl.Ai', text: CFG.text });
          return;
        }
      } catch (e) {
        if (e && e.name === 'AbortError') return;
      }
      const ok = await copyText(CFG.text);
      flash(shareBtn, ok ? 'Copied to clipboard' : 'Share failed');
    };
  }

  // ---------------- Read aloud ----------------
  //   1. The text is read straight away by a voice on this device when one
  //      exists for its language (instant, nothing is generated).
  //   2. Only when the device has no voice for that language (typical for
  //      Tamil on Windows / Chrome) the server voice is used: the hidden
  //      Streamlit button named in CFG.server_key is pressed.
  const speakBtn = byId('speak');
  if (speakBtn) {
    let W = window;
    try {
      // use the parent page's speech engine so the voice keeps going
      // (and can be stopped) even when Streamlit redraws this strip
      if (window.parent && window.parent.speechSynthesis && window.parent.document) {
        W = window.parent;
      }
    } catch (e) { W = window; }

    const synth = W.speechSynthesis;
    let showing = false;
    let showingWait = false;

    // server voice: the audio is created on the server and played by the
    // parent page itself (W.__pearlAudio), so no player is ever shown
    const isLoading = function () {
      return W.__pearlLoadingId === CFG.id;
    };

    const serverPlaying = function () {
      const a = W.__pearlAudio;
      return !!a && W.__pearlSpeakId === CFG.id && !a.paused && !a.ended;
    };

    const stopServerVoice = function () {
      W.__pearlLoadingId = null;
      try {
        if (W.__pearlAudio) { W.__pearlAudio.pause(); W.__pearlAudio = null; }
      } catch (e) { /* ignore */ }
    };

    const isActive = function () {
      if (isLoading() || serverPlaying()) return true;
      return !!synth && W.__pearlSpeakId === CFG.id && (synth.speaking || synth.pending);
    };

    const paint = function (on) {
      showing = on;
      const wait = on && isLoading();
      showingWait = wait;
      speakBtn.innerHTML = wait ? ICONS.loading : (on ? ICONS.stop : ICONS.speak);
      speakBtn.classList.toggle('on', on);
      speakBtn.title = on ? 'Stop' : CFG.labels.speak;
    };

    const chunksOf = function (text) {
      const parts = text.match(/[^.!?\n\u0964\u0965\u3002]+[.!?\u0964\u0965\u3002]*\s*/g) || [text];
      const out = [];
      let cur = '';
      parts.forEach(function (p) {
        if (cur && (cur + p).length > 220) { out.push(cur); cur = p; }
        else { cur += p; }
      });
      if (cur.trim()) out.push(cur);
      return out;
    };

    // language of the text, taken from its script ('' for Latin letters)
    const SCRIPTS = [
      ['ta-IN', /[\u0B80-\u0BFF]/g], ['hi-IN', /[\u0900-\u097F]/g],
      ['te-IN', /[\u0C00-\u0C7F]/g], ['kn-IN', /[\u0C80-\u0CFF]/g],
      ['ml-IN', /[\u0D00-\u0D7F]/g], ['bn-IN', /[\u0980-\u09FF]/g],
      ['gu-IN', /[\u0A80-\u0AFF]/g], ['pa-IN', /[\u0A00-\u0A7F]/g],
      ['ar-SA', /[\u0600-\u06FF]/g], ['he-IL', /[\u0590-\u05FF]/g],
      ['ru-RU', /[\u0400-\u04FF]/g], ['el-GR', /[\u0370-\u03FF]/g],
      ['th-TH', /[\u0E00-\u0E7F]/g], ['ja-JP', /[\u3040-\u30FF]/g],
      ['ko-KR', /[\uAC00-\uD7AF]/g], ['zh-CN', /[\u4E00-\u9FFF]/g]
    ];

    const detectLang = function (text) {
      const letters = (text.match(/\p{L}/gu) || []).length;
      let best = '', bestCount = 0;
      SCRIPTS.forEach(function (s) {
        const n = (text.match(s[1]) || []).length;
        if (n > bestCount) { best = s[0]; bestCount = n; }
      });
      return letters && bestCount / letters > 0.08 ? best : '';
    };

    // Chrome fills the voice list a moment after the page loads
    const loadVoices = function () {
      return new Promise(function (resolve) {
        if (!synth) { resolve([]); return; }
        const now = synth.getVoices();
        if (now && now.length) { resolve(now); return; }
        let finished = false;
        const done = function () {
          if (finished) return;
          finished = true;
          resolve(synth.getVoices() || []);
        };
        try { synth.addEventListener('voiceschanged', done, { once: true }); } catch (e) { /* ignore */ }
        setTimeout(done, 1200);
      });
    };

    const findVoice = function (voices, lang) {
      const norm = function (v) { return (v.lang || '').replace('_', '-').toLowerCase(); };
      const want = lang.toLowerCase(), base = want.split('-')[0];
      return voices.find(function (v) { return norm(v) === want; })
          || voices.find(function (v) { return norm(v).split('-')[0] === base; })
          || null;
    };

    // press the hidden Streamlit button: the server creates the voice
    const callServerVoice = function () {
      if (!CFG.server_key) return false;
      try {
        const doc = window.parent.document;
        const btn = doc.querySelector('[class*="st-key-' + CFG.server_key + '"] button');
        if (btn) { btn.click(); return true; }
      } catch (e) { /* not reachable */ }
      return false;
    };

    if (!synth && !CFG.server_key) {
      speakBtn.disabled = true;
      speakBtn.title = 'Read aloud is not supported in this browser';
    } else {
      if (isActive()) paint(true);

      speakBtn.onclick = async function () {
        if (isActive()) {
          W.__pearlSpeakId = null;
          stopServerVoice();
          if (synth) synth.cancel();
          paint(false);
          return;
        }
        stopServerVoice();
        if (synth) synth.cancel();

        const lang = detectLang(CFG.speech);
        let voice = null;

        if (synth && lang) voice = findVoice(await loadVoices(), lang);

        // a non-English message and no matching voice on this device
        if (CFG.server_key && (!lang || !voice)) {
          W.__pearlSpeakId = CFG.id;
          W.__pearlLoadingId = CFG.id;
          paint(true);                      // the speaker icon turns into a spinner
          if (callServerVoice()) return;
          W.__pearlLoadingId = null;
          paint(false);
        }
        if (!synth) return;

        W.__pearlSpeakId = CFG.id;
        chunksOf(CFG.speech).forEach(function (chunk) {
          const u = new W.SpeechSynthesisUtterance(chunk);
          if (voice) { u.voice = voice; u.lang = voice.lang; }
          else if (lang) { u.lang = lang; }
          synth.speak(u);
        });
        paint(true);
      };

      // keeps the icon right when speech ends by itself or another
      // message starts talking
      if (synth) {
        setInterval(function () {
          const active = isActive();
          if (active !== showing || (active && isLoading() !== showingWait)) paint(active);
        }, 400);
      }
    }
  }
})();
</script>
</body>
</html>
"""


def strip_markdown_for_speech(text):
    """Plain text for the voice: no asterisks, hashes, links or code."""
    t = re.sub(r"```.*?```", " (code block omitted) ", text or "", flags=re.DOTALL)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*[-*+]\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"(\*\*|__|\*)", "", t)
    return t.strip()


def action_iframe(uid, text, buttons, labels, server_key=None):
    """A small strip of browser-side buttons: copy / speak / share."""
    button_html = "".join(
        f'<button id="{name}" type="button" '
        f'title="{htmllib.escape(labels[name], quote=True)}" '
        f'aria-label="{htmllib.escape(labels[name], quote=True)}">'
        f"{ACTION_ICONS[name]}</button>"
        for name in buttons
    )

    cfg = {
        "id": uid,
        "text": text,
        "speech": strip_markdown_for_speech(text) if "speak" in buttons else "",
        "labels": labels,
        "server_key": server_key,
    }
    cfg_json = (
        json.dumps(cfg, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    page = (
        ACTION_IFRAME_TEMPLATE
        .replace("__BUTTONS__", button_html)
        .replace("__ICONS__", json.dumps(ACTION_ICONS))
        .replace("__CFG__", cfg_json)
    )

    width = 34 * len(buttons)

    # Newer Streamlit replaced components.html with st.iframe
    if hasattr(st, "iframe"):
        st.iframe(page, width=width, height=36)
    else:
        components.html(page, height=36, width=width)


# ------------------------------------------------------------
# Small widget helpers (fall back gracefully on older Streamlit)
# ------------------------------------------------------------

def icon_button(key, icon, help_text, fallback="•", **kwargs):
    try:
        return st.button("", key=key, icon=icon, help=help_text, **kwargs)
    except TypeError:
        return st.button(fallback, key=key, help=help_text, **kwargs)


def icon_popover(icon, help_text, fallback="⋯"):
    try:
        return st.popover("", icon=icon, help=help_text)
    except TypeError:
        return st.popover(fallback)


def menu_button(label, key, icon, **kwargs):
    try:
        return st.button(label, key=key, icon=icon, **kwargs)
    except TypeError:
        return st.button(label, key=key, **kwargs)


def format_msg_time(ts):
    """'Today, 4:25 PM' / 'Yesterday, 9:05 AM' / 'Oct 31, 5:03 PM'."""
    if not ts:
        return ""
    now = datetime.now()
    clock = ts.strftime("%I:%M %p").lstrip("0")
    if ts.date() == now.date():
        return f"Today, {clock}"
    if (now.date() - ts.date()).days == 1:
        return f"Yesterday, {clock}"
    return f"{ts.strftime('%b')} {ts.day}, {clock}"


def make_title(text):
    short = (text or "").replace("\n", " ").strip()
    return (short[:40] + "…") if len(short) > 40 else short


# ------------------------------------------------------------
# Building / changing messages
# ------------------------------------------------------------

def make_user_message(content, files=None, images=None):
    return {
        "id": str(uuid.uuid4()),
        "role": "user",
        "content": content,
        "files": files or [],
        "images": list(images or []),   # [{"id", "mime", "data", "kind"}]
        "time": datetime.now(),
    }


def make_assistant_message(content, variants=None, ratings=None, msg_id=None,
                           images=None, variant_images=None):
    variants = list(variants) if variants else [content]
    images = list(images or [])

    # one image list per version of the reply ("Try again" keeps older ones)
    older = list(variant_images or [])
    while len(older) < len(variants) - 1:
        older.append([])
    older = older[: len(variants) - 1]

    return {
        "id": msg_id or str(uuid.uuid4()),
        "role": "assistant",
        "content": content,
        "images": images,
        "variants": variants,
        "variant_images": older + [images],
        "variant_idx": len(variants) - 1,
        "ratings": dict(ratings or {}),
        "time": datetime.now(),
    }


def history_payload(messages):
    """Visible chat -> clean list of {role, content} for the model."""
    return build_history_messages(
        [
            {
                "role": m.get("role"),
                "content": (m.get("content") or "")
                + (" [An image was attached]" if m.get("images") and m.get("role") == "user" else ""),
            }
            for m in messages
            if m.get("content") or m.get("images")
        ]
    )


def set_rating(conv_id, conv, idx, msg, rating):
    """👍 / 👎 on a reply. Clicking the same one again removes it."""
    vidx = msg.get("variant_idx", 0)
    ratings = msg.setdefault("ratings", {})
    new_value = None if ratings.get(vidx) == rating else rating

    if new_value is None:
        ratings.pop(vidx, None)
    else:
        ratings[vidx] = new_value

    prompt = ""
    for j in range(idx - 1, -1, -1):
        if conv["messages"][j]["role"] == "user":
            prompt = conv["messages"][j].get("content", "")
            break

    try:
        save_feedback(
            conversation_id=conv_id,
            message_id=msg["id"],
            rating=new_value,
            prompt=prompt,
            response=msg.get("content", ""),
        )
    except Exception:
        pass  # feedback logging must never break the chat

    st.session_state.pending_toast = {
        "up": "Thanks for the feedback!",
        "down": "Thanks - this helps Pearl improve.",
        None: "Feedback removed.",
    }[new_value]


def apply_edit(conv, idx, new_text):
    """Replace a user message, keep the old one as a version, answer again."""
    msgs = conv["messages"]
    msg = msgs[idx]

    versions = msg.get("versions")
    if not versions:
        versions = [{"content": msg["content"], "time": msg.get("time"), "tail": []}]
        msg["version_idx"] = 0

    current = msg.get("version_idx", 0)
    versions[current]["content"] = msg["content"]
    versions[current]["tail"] = msgs[idx + 1:]

    now = datetime.now()
    versions.append({"content": new_text, "time": now, "tail": []})

    msg["versions"] = versions
    msg["version_idx"] = len(versions) - 1
    msg["content"] = new_text
    msg["time"] = now

    del msgs[idx + 1:]

    if idx == 0:
        conv["title"] = make_title(new_text)

    conv["regen"] = None
    reset_thread(conv)
    conv["pending"] = True


def switch_version(conv, idx, target):
    """Show another version of an edited message (and the replies under it)."""
    msgs = conv["messages"]
    msg = msgs[idx]
    versions = msg.get("versions") or []
    current = msg.get("version_idx", 0)

    if target == current or not (0 <= target < len(versions)):
        return

    versions[current]["content"] = msg["content"]
    versions[current]["tail"] = msgs[idx + 1:]
    del msgs[idx + 1:]

    chosen = versions[target]
    msg["content"] = chosen.get("content", "")
    msg["time"] = chosen.get("time") or msg.get("time")
    msg["version_idx"] = target

    tail = chosen.get("tail") or []
    msgs.extend(tail)
    chosen["tail"] = []

    if idx == 0:
        conv["title"] = make_title(msg["content"])

    conv["regen"] = None
    reset_thread(conv)
    # a version that never got an answer is answered now
    conv["pending"] = not tail


def start_regenerate(conv):
    """Try again: drop the last reply but remember it as an earlier version."""
    msgs = conv["messages"]
    if not msgs or msgs[-1]["role"] != "assistant":
        return

    last = msgs.pop()
    conv["regen"] = {
        "id": last.get("id"),
        "variants": list(last.get("variants") or [last.get("content", "")]),
        "ratings": dict(last.get("ratings") or {}),
        "variant_images": list(last.get("variant_images") or [last.get("images") or []]),
    }
    reset_thread(conv)
    conv["pending"] = True


def change_variant(conv, msg, delta):
    """‹ 1/2 › - flip between the replies produced by Try again."""
    variants = msg.get("variants") or [msg["content"]]
    new_idx = max(0, min(len(variants) - 1, msg.get("variant_idx", 0) + delta))
    msg["variant_idx"] = new_idx
    msg["content"] = variants[new_idx]
    vimgs = msg.get("variant_images")
    if vimgs and new_idx < len(vimgs):
        msg["images"] = vimgs[new_idx]
    reset_thread(conv)


def branch_conversation(conv, idx):
    """Copy the chat up to (and including) message idx into a NEW chat."""
    new_id = str(uuid.uuid4())

    skip = {"versions", "version_idx", "variants", "variant_images", "variant_idx", "ratings", "id"}
    copied = []
    for m in conv["messages"][: idx + 1]:
        c = {k: copy.deepcopy(v) for k, v in m.items() if k not in skip}
        c["id"] = str(uuid.uuid4())
        if c["role"] == "assistant":
            c["variants"] = [c["content"]]
            c["variant_images"] = [c.get("images") or []]
            c["variant_idx"] = 0
            c["ratings"] = {}
        copied.append(c)

    base = conv.get("title") or "New chat"
    if base.startswith("Branch · "):
        base = base[len("Branch · "):]

    st.session_state.conversations[new_id] = {
        "title": f"Branch · {base}",
        "messages": copied,
        "created": datetime.now(),
        "thread_id": new_id,
        "seeded": False,  # the first question replays the copied history
        "pending": False,
        "regen": None,
    }
    st.session_state.active_id = new_id
    st.session_state.editing = None


# ------------------------------------------------------------
# Read aloud with the server voice (any language)
#   English replies keep using the browser voice (instant). Every other
#   language is spoken by Gemini text-to-speech, because most devices have
#   no Tamil / Telugu / Hindi ... voice installed.
# ------------------------------------------------------------

def play_audio_script(speak_id, wav):
    """
    JavaScript that plays `wav` (bytes) in the main page, so it keeps playing
    when Streamlit redraws, and lets the speaker icon stop it. With wav=None
    it only clears the loading state of the icon (voice failed).
    """
    data = base64.b64encode(wav).decode("ascii") if wav else ""
    return """
(function () {
  var id = %s, b64 = "%s";
  var W = window;
  try { if (window.parent && window.parent.document) W = window.parent; } catch (e) { W = window; }

  // the visitor pressed stop (or another message) while the voice was created
  if (W.__pearlLoadingId !== id) return;

  function done() { if (W.__pearlLoadingId === id) W.__pearlLoadingId = null; }
  if (!b64) { W.__pearlSpeakId = null; done(); return; }

  try {
    var bin = W.atob(b64), n = bin.length, bytes = new W.Uint8Array(n);
    for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    var url = W.URL.createObjectURL(new W.Blob([bytes], { type: "audio/wav" }));
    var audio = new W.Audio(url);
    audio.onended = function () { W.URL.revokeObjectURL(url); if (W.__pearlSpeakId === id) W.__pearlSpeakId = null; };
    audio.onerror = function () { W.__pearlSpeakId = null; done(); };
    if (W.__pearlAudio) { try { W.__pearlAudio.pause(); } catch (e) {} }
    W.__pearlAudio = audio;
    audio.play().then(done).catch(function () { W.__pearlSpeakId = null; done(); });
  } catch (e) { W.__pearlSpeakId = null; done(); }
})();
""" % (json.dumps(id_safe(speak_id)), data)


def id_safe(value):
    return str(value)


def run_page_script(script):
    """Run JavaScript in the browser through a zero-size, invisible iframe."""
    page = "<!doctype html><html><body><script>" + script.replace("</", "<\\/") + "</script></body></html>"
    if hasattr(st, "iframe"):
        st.iframe(page, width=1, height=1)
    else:
        components.html(page, height=0, width=0)


@st.cache_data(ttl=3600, max_entries=12, show_spinner=False)
def cached_speech(text):
    """(wav bytes, was_shortened); listening again costs nothing."""
    return tts_service.synthesize(text)


# ------------------------------------------------------------
# Rendering the toolbars
# ------------------------------------------------------------

def render_user_actions(conv_id, conv, idx, msg):
    uid = f"{conv_id[:8]}_{idx}_{msg['id'][:6]}"
    versions = msg.get("versions") or []
    has_text = bool(msg.get("content"))

    slots = []
    if len(versions) > 1:
        slots.append("versions")
    if has_text:
        slots += ["clip", "edit"]
    if not slots:
        return

    with st.container(key=f"actbar_user_{uid}"):
        cols = st.columns(len(slots))

        for slot, col in zip(slots, cols):
            with col:

                if slot == "versions":
                    with icon_popover(":material/history:", "See versions", "🕘"):
                        st.markdown(
                            '<div class="pearl-pop-title">Versions of this message</div>',
                            unsafe_allow_html=True,
                        )
                        current = msg.get("version_idx", 0)
                        for vi, v in enumerate(versions):
                            text = msg["content"] if vi == current else v.get("content", "")
                            text = text.replace("\n", " ")
                            label = f"{vi + 1}. " + (text[:38] + "…" if len(text) > 38 else text)
                            if st.button(
                                label,
                                key=f"verpick_{uid}_{vi}",
                                type="primary" if vi == current else "secondary",
                                use_container_width=True,
                            ):
                                switch_version(conv, idx, vi)
                                st.rerun()

                elif slot == "clip":
                    action_iframe(
                        f"{uid}_u",
                        msg["content"],
                        ["copy", "share"],
                        {"copy": "Copy message", "share": "Share prompt"},
                    )

                elif slot == "edit":
                    if icon_button(
                        f"edit_{uid}", ":material/edit:", "Edit message", fallback="✏️"
                    ):
                        st.session_state.editing = (conv_id, idx)
                        st.rerun()


def render_assistant_actions(conv_id, conv, idx, msg, is_last):
    uid = f"{conv_id[:8]}_{idx}_{msg['id'][:6]}"
    msgs = conv["messages"]

    variants = msg.get("variants") or [msg["content"]]
    vidx = msg.get("variant_idx", 0)
    rating = (msg.get("ratings") or {}).get(vidx)

    can_retry = (
        is_last
        and idx > 0
        and msgs[idx - 1]["role"] == "user"
        and bool(msgs[idx - 1].get("content"))
    )

    slots = []
    if len(variants) > 1:
        slots += ["prev", "count", "next"]
    use_server_voice = tts_service.prefers_server_voice(msg["content"])
    slots += ["copy", "up", "down", "audio"]
    if can_retry:
        slots.append("retry")
    slots.append("more")

    with st.container(key=f"actbar_asst_{uid}"):
        cols = st.columns(len(slots))

        for slot, col in zip(slots, cols):
            with col:

                if slot == "prev":
                    if icon_button(
                        f"prev_{uid}", ":material/chevron_left:", "Previous response",
                        fallback="‹", disabled=vidx <= 0,
                    ):
                        change_variant(conv, msg, -1)
                        st.rerun()

                elif slot == "count":
                    st.markdown(
                        f'<span class="pearl-vcount">{vidx + 1}/{len(variants)}</span>',
                        unsafe_allow_html=True,
                    )

                elif slot == "next":
                    if icon_button(
                        f"next_{uid}", ":material/chevron_right:", "Next response",
                        fallback="›", disabled=vidx >= len(variants) - 1,
                    ):
                        change_variant(conv, msg, 1)
                        st.rerun()

                elif slot == "copy":
                    action_iframe(
                        f"{uid}_c", msg["content"], ["copy"], {"copy": "Copy response"}
                    )

                elif slot == "up":
                    if icon_button(
                        f"up_{uid}", ":material/thumb_up:", "Good response",
                        fallback="👍", type="primary" if rating == "up" else "secondary",
                    ):
                        set_rating(conv_id, conv, idx, msg, "up")
                        st.rerun()

                elif slot == "down":
                    if icon_button(
                        f"down_{uid}", ":material/thumb_down:", "Bad response",
                        fallback="👎", type="primary" if rating == "down" else "secondary",
                    ):
                        set_rating(conv_id, conv, idx, msg, "down")
                        st.rerun()

                elif slot == "audio":
                    action_iframe(
                        f"{uid}_a",
                        msg["content"],
                        ["speak", "share"],
                        {"speak": "Read aloud", "share": "Share"},
                        server_key=f"speak_{uid}" if use_server_voice else None,
                    )

                    if use_server_voice:
                        # Hidden. The speaker icon above presses it only when
                        # this device has no voice for the reply's language.
                        if icon_button(
                            f"speak_{uid}", ":material/volume_up:", "Read aloud",
                            fallback="\U0001F50A",
                        ):
                            st.session_state.tts_play = {"uid": uid, "autoplay": True}

                elif slot == "retry":
                    if icon_button(
                        f"retry_{uid}", ":material/refresh:", "Try again...", fallback="↻"
                    ):
                        start_regenerate(conv)
                        st.rerun()

                elif slot == "more":
                    with icon_popover(":material/more_horiz:", "More actions", "⋯"):
                        st.markdown(
                            f'<div class="pearl-pop-title">'
                            f'{htmllib.escape(format_msg_time(msg.get("time")))}</div>',
                            unsafe_allow_html=True,
                        )
                        if menu_button(
                            "Branch in new chat",
                            key=f"branch_{uid}",
                            icon=":material/call_split:",
                            use_container_width=True,
                        ):
                            branch_conversation(conv, idx)
                            st.rerun()

    # The speaker icon of the message was pressed: create the voice and let
    # the page play it (no spinner text, no audio player on screen).
    play = st.session_state.get("tts_play")
    if use_server_voice and play and play.get("uid") == uid and play.get("autoplay"):
        play["autoplay"] = False       # later reruns must not start the audio again
        with st.container(key=f"ttsplayer_{uid}"):
            try:
                wav, _shortened = cached_speech(strip_markdown_for_speech(msg["content"]))
                run_page_script(play_audio_script(f"{uid}_a", wav))
            except Exception as exc:
                print(f"[tts] {exc}")
                run_page_script(play_audio_script(f"{uid}_a", None))


def render_edit_box(conv_id, conv, idx, msg):
    """Inline editor that replaces the user's bubble while editing."""
    uid = f"{conv_id[:8]}_{idx}"

    with st.container(key=f"editbox_{uid}"):
        new_text = st.text_area(
            "Edit message",
            value=msg["content"],
            key=f"edit_text_{uid}",
            height=120,
            label_visibility="collapsed",
        )
        c_cancel, c_send, _ = st.columns([1, 1, 4])
        with c_cancel:
            cancel = st.button("Cancel", key=f"edit_cancel_{uid}", use_container_width=True)
        with c_send:
            send = st.button(
                "Send", key=f"edit_send_{uid}", type="primary", use_container_width=True
            )

    if cancel:
        st.session_state.editing = None
        st.rerun()

    if send:
        text = (new_text or "").strip()
        if not text:
            st.session_state.pending_toast = "A message can't be empty."
        elif text != msg["content"]:
            apply_edit(conv, idx, text)
        st.session_state.editing = None
        st.rerun()


def _display_width(data, max_w=560, max_h=460):
    """Pixel width that keeps a picture inside max_w x max_h (any aspect ratio)."""
    try:
        import io
        from PIL import Image

        w, h = Image.open(io.BytesIO(data)).size
        return max(140, int(min(max_w, max_h * w / h, w)))
    except Exception:
        return 380


def show_sharp_image(data, mime, width, key):
    """Picture at `width` px in the chat; click it for a FULL-SCREEN viewer.

    The original file is used as it is (no shrinking). The viewer fits the
    picture to the whole screen, and you can zoom (wheel / + / -) and drag.
    Esc, the X button, or a click on the dark area closes it.
    """
    mime = mime or "image/png"
    b64 = base64.b64encode(data).decode("ascii")
    try:
        import io
        from PIL import Image

        iw, ih = Image.open(io.BytesIO(data)).size
    except Exception:
        iw, ih = 4, 5
    height = int(width * ih / max(iw, 1))

    page = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;overflow:hidden}
#t{display:block;box-sizing:border-box;border-radius:18px;cursor:zoom-in;
   border:1px solid rgba(148,163,184,.18);box-shadow:0 10px 30px rgba(0,0,0,.35);
}
</style></head><body>
<canvas id="t" title="Click to view full screen"></canvas>
<img id="src" src="data:__M__;base64,__B__" alt="photo" style="display:none">
<script>
(function(){
  var srcImg = document.getElementById('src');
  var src = srcImg.src;
  var cv = document.getElementById('t');
  var P = window.parent, D = P.document;
  function paint(){
    var dpr = Math.max(1, Math.min(3, (P.devicePixelRatio || 1)));
    var W = __W__, H = __H__;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    cv.style.width = '100%'; cv.style.maxWidth = W + 'px'; cv.style.height = 'auto';
    var c = cv.getContext('2d');
    c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
    // step the size down by halves: much sharper than one big jump
    var cur = document.createElement('canvas');
    cur.width = srcImg.naturalWidth; cur.height = srcImg.naturalHeight;
    cur.getContext('2d').drawImage(srcImg, 0, 0);
    while (cur.width / 2 > cv.width){
      var n = document.createElement('canvas');
      n.width = Math.round(cur.width / 2); n.height = Math.round(cur.height / 2);
      var nc = n.getContext('2d'); nc.imageSmoothingQuality = 'high';
      nc.drawImage(cur, 0, 0, n.width, n.height); cur = n;
    }
    c.drawImage(cur, 0, 0, cv.width, cv.height);
  }
  if (srcImg.complete) paint(); else srcImg.onload = paint;
  var VID = 'pearl-viewer-__K__'; var old = D.getElementById(VID); if (old) old.remove();
  var st = D.getElementById('pearl-viewer-style-2');
  if (!st){
    st = D.createElement('style'); st.id = 'pearl-viewer-style-2';
    st.textContent =
      '.pearl-viewer{position:fixed;inset:0;z-index:2147483000;background:rgba(3,6,16,.96);' +
      'display:none;align-items:center;justify-content:center;overflow:hidden;touch-action:none}' +
      '.pearl-viewer.on{display:flex}' +
      '.pearl-viewer img{max-width:96vw;max-height:94vh;width:auto;height:auto;object-fit:contain;' +
      'image-rendering:auto;user-select:none;-webkit-user-drag:none;cursor:grab;' +
      'transition:transform .12s ease-out;box-shadow:0 20px 80px rgba(0,0,0,.6);border-radius:6px}' +
      '.pearl-viewer img.drag{cursor:grabbing;transition:none}' +
      '.pearl-viewer .pv-bar{position:fixed;top:14px;right:14px;display:flex;gap:8px;z-index:2}' +
      '.pearl-viewer .pv-bar button{width:44px;height:44px;border-radius:50%;border:1px solid rgba(255,255,255,.25);' +
      'background:rgba(20,26,48,.85);color:#fff;font-size:22px;line-height:1;cursor:pointer}' +
      '.pearl-viewer .pv-bar button:hover{background:rgba(99,102,241,.9)}';
    D.head.appendChild(st);
  }
  var v = D.createElement('div'); v.id = VID; v.className = 'pearl-viewer';
  window.addEventListener('pagehide', function(){ v.remove(); D.removeEventListener('keydown', onKey); });
  v.innerHTML = '<div class="pv-bar"><button data-a="in" title="Zoom in">+</button>' +
    '<button data-a="out" title="Zoom out">&minus;</button>' +
    '<button data-a="reset" title="Fit to screen">&#9635;</button>' +
    '<button data-a="x" title="Close (Esc)">&times;</button></div><img alt="photo">';
  D.body.appendChild(v);
  var im = v.querySelector('img'); im.src = src;
  var z = 1, x = 0, y = 0;
  function apply(){ im.style.transform = 'translate(' + x + 'px,' + y + 'px) scale(' + z + ')'; }
  function reset(){ z = 1; x = 0; y = 0; apply(); }
  function zoom(f){ z = Math.min(8, Math.max(1, z * f)); if (z === 1){ x = 0; y = 0; } apply(); }
  function open(){ reset(); v.classList.add('on'); }
  function close(){ v.classList.remove('on'); }
  cv.addEventListener('click', open);
  v.addEventListener('click', function(e){
    var a = e.target.getAttribute && e.target.getAttribute('data-a');
    if (a === 'in') zoom(1.4); else if (a === 'out') zoom(1/1.4);
    else if (a === 'reset') reset(); else if (a === 'x' || e.target === v) close();
  });
  v.addEventListener('wheel', function(e){ e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1/1.15); }, {passive:false});
  im.addEventListener('dblclick', function(){ if (z > 1) reset(); else { z = 2.5; apply(); } });
  var sx, sy, drag = false;
  im.addEventListener('pointerdown', function(e){ drag = true; sx = e.clientX - x; sy = e.clientY - y;
    im.classList.add('drag'); im.setPointerCapture(e.pointerId); });
  im.addEventListener('pointermove', function(e){ if (!drag || z === 1) return; x = e.clientX - sx; y = e.clientY - sy; apply(); });
  im.addEventListener('pointerup', function(){ drag = false; im.classList.remove('drag'); });
  function onKey(e){
    if (!v.classList.contains('on')) return;
    if (e.key === 'Escape') close(); else if (e.key === '+' || e.key === '=') zoom(1.4); else if (e.key === '-') zoom(1/1.4);
  }
  D.addEventListener('keydown', onKey);
  document.addEventListener('keydown', onKey);
})();
</script></body></html>"""
    page = page.replace("__W__", str(int(width))).replace("__H__", str(height)) \
               .replace("__M__", mime).replace("__K__", key).replace("__B__", b64)
    # The frame follows the picture's shape, so it shrinks cleanly on phones
    w = int(width)
    with st.container(key=key):
        st.markdown(
            f"""<style>
.st-key-{key}, .st-key-{key} [data-testid="stElementContainer"]:has(iframe){{
  width:min({w}px, calc(100vw - 86px)) !important; max-width:100% !important;
  height:auto !important; min-height:0 !important; flex:0 0 auto !important; gap:0 !important;
}}
.st-key-{key} iframe{{
  display:block; width:100% !important; height:auto !important;
  aspect-ratio:{iw} / {ih};
}}
.st-key-{key} [data-testid="stElementContainer"]:has(style){{display:none}}
</style>""",
            unsafe_allow_html=True,
        )
        components.html(page, height=height, width=w)


def render_message_images(conv_id, idx, msg):
    """Pictures attached to (or created for) a message.

    Assistant pictures: avatar + rounded picture + round download button on it.
    Your pictures: rounded, on the right.
    """
    role = msg.get("role")
    msg_tag = str(msg.get("id") or "x")[:6]

    for n, img in enumerate(msg.get("images") or []):
        tag = f"{conv_id[:8]}_{idx}_{msg_tag}_{n}"
        is_founder = img.get("kind") == "founder"
        width = _display_width(img["data"], max_w=420, max_h=460) if is_founder else _display_width(img["data"])

        if role == "assistant":
            ext = {"image/png": "png", "image/webp": "webp"}.get(img.get("mime"), "jpg")
            with st.container(key=f"imgcard_asst_{tag}"):
                if n == 0:
                    st.markdown(
                        '<div class="pearl-avatar assistant pearl-img-avatar"></div>',
                        unsafe_allow_html=True,
                    )
                show_sharp_image(img["data"], img.get("mime"), width, f"sharp_{tag}")
                if is_founder:
                    continue
                st.download_button(
                    "Download image",
                    data=img["data"],
                    file_name=f"pearl-image-{n + 1}.{ext}",
                    mime=img.get("mime") or "image/png",
                    key=f"imgdl_{tag}",
                    icon=":material/download:",
                    help="Download image",
                )
        else:
            with st.container(key=f"imgcard_user_{tag}"):
                show_sharp_image(img["data"], img.get("mime"), width, f"sharp_{tag}")


def render_history(conv_id, conv):
    """Every message with its own toolbar."""
    msgs = conv["messages"]
    busy = bool(conv.get("pending"))
    editing = st.session_state.get("editing")
    last_idx = len(msgs) - 1

    for idx, msg in enumerate(msgs):
        with st.container(key=f"msgwrap_{conv_id[:8]}_{idx}"):

            if (
                msg["role"] == "user"
                and not busy
                and editing is not None
                and tuple(editing) == (conv_id, idx)
            ):
                render_edit_box(conv_id, conv, idx, msg)
                continue

            if msg["role"] == "assistant" and msg.get("images"):
                # ChatGPT order: the picture first, its caption underneath
                render_message_images(conv_id, idx, msg)
                if (msg.get("content") or "").strip():
                    st.markdown(
                        render_message_html("assistant", msg["content"], show_avatar=False),
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    render_message_html(msg["role"], msg["content"], msg.get("files")),
                    unsafe_allow_html=True,
                )
                render_message_images(conv_id, idx, msg)

            if busy:
                continue  # no toolbar while a reply is being written

            if msg["role"] == "user":
                render_user_actions(conv_id, conv, idx, msg)
            else:
                render_assistant_actions(conv_id, conv, idx, msg, idx == last_idx)


# ============================================================
# SIDEBAR — CHATGPT STYLE
# ============================================================

# ============================================================
# DOCUMENT LIBRARY HELPERS
#   Talks to Neon directly through vector_store (same in-process
#   approach as the agent, so no FastAPI server is needed).
# ============================================================

if "doc_uploader_key" not in st.session_state:
    st.session_state.doc_uploader_key = 0

if "doc_flash" not in st.session_state:
    st.session_state.doc_flash = []

if "doc_list_cache" not in st.session_state:
    st.session_state.doc_list_cache = None

# Files THIS visitor uploaded. Only these are searched for this visitor,
# and the library is never listed, so nobody sees anyone else's documents.
if "session_docs" not in st.session_state:
    st.session_state.session_docs = []


def load_documents(force=False):
    """Read the document list from Neon once, then reuse it until it changes."""
    if force or st.session_state.doc_list_cache is None:
        try:
            st.session_state.doc_list_cache = {
                "docs": vector_store.list_documents(),
                "error": None,
            }
        except Exception as exc:
            st.session_state.doc_list_cache = {"docs": [], "error": str(exc)}
    return st.session_state.doc_list_cache


def format_size(num_bytes):
    if not num_bytes:
        return ""
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


ALLOWED_DOC_TYPES = ["pdf", "docx", "txt", "md", "csv"]
ALLOWED_IMAGE_TYPES = image_service.IMAGE_EXTENSIONS      # png, jpg, jpeg, webp

# Anonymous id for THIS visitor: images are saved and listed per visitor,
# so nobody sees anyone else's pictures.
if "visitor_id" not in st.session_state:
    st.session_state.visitor_id = str(uuid.uuid4())

if "gallery_cache" not in st.session_state:
    st.session_state.gallery_cache = None

if "gallery_view" not in st.session_state:
    st.session_state.gallery_view = None


def split_attachments(files):
    """-> (document files, image files)"""
    docs, imgs = [], []
    for f in files or []:
        ext = os.path.splitext(f.name or "")[1].lower().lstrip(".")
        (imgs if ext in ALLOWED_IMAGE_TYPES else docs).append(f)
    return docs, imgs


def ingest_images(files):
    """Validate, shrink and save uploaded pictures.

    Returns (images, errors): images are dicts kept on the chat message,
    errors are file-chip dicts shown to the user.
    """
    images, errors = [], []
    sid = st.session_state.visitor_id

    for f in files:
        try:
            with st.spinner(f"Reading {f.name}..."):
                data, mime = image_service.prepare_image(f.getvalue(), f.name)
                new_id = image_store.save_image(
                    sid, "upload", data, mime, filename=f.name
                )
            images.append(
                {"id": new_id, "mime": mime, "data": data, "kind": "upload", "name": f.name}
            )
        except image_service.ImageError as exc:
            errors.append({"name": f.name, "state": "err", "note": str(exc)})
        except Exception as exc:
            errors.append(
                {"name": f.name, "state": "err", "note": f"Image upload failed - {exc}"}
            )

    if images:
        st.session_state.gallery_cache = None
    return images, errors


def load_gallery(force=False):
    """This visitor's saved pictures (cached until a new one is saved)."""
    if force or st.session_state.gallery_cache is None:
        st.session_state.gallery_cache = image_store.list_images(
            st.session_state.visitor_id, limit=20
        )
    return st.session_state.gallery_cache

# Streamlit >= 1.43 can put a "+" attach button inside st.chat_input.
# Older versions fall back to the sidebar uploader.
CHAT_FILE_SUPPORT = "accept_file" in inspect.signature(st.chat_input).parameters


def ingest_files(files):
    """Save uploaded files into the Neon vector store.

    Returns one dict per file: {"name", "state" (ok/warn/err), "note"}.
    """
    results = []

    for f in files:
        try:
            with st.spinner(f"Processing {f.name}..."):
                result = vector_store.add_document(
                    filename=f.name,
                    data=f.getvalue(),
                    content_type=f.type,
                )
            if f.name not in st.session_state.session_docs:
                st.session_state.session_docs.append(f.name)

            if result["status"] == "duplicate":
                results.append(
                    {"name": f.name, "state": "warn", "note": "Already in knowledge base"}
                )
            else:
                results.append(
                    {
                        "name": f.name,
                        "state": "ok",
                        "note": f"Added to knowledge base \u00b7 {result['chunk_count']} sections",
                    }
                )
        except ValueError as exc:
            results.append({"name": f.name, "state": "err", "note": str(exc)})
        except Exception as exc:
            results.append(
                {"name": f.name, "state": "err", "note": f"Upload failed - {exc}"}
            )

    return results


def render_legacy_uploader():
    """Only used on old Streamlit (< 1.43) that has no + button in the chat box."""

    for kind, text in st.session_state.doc_flash:
        if kind == "success":
            st.success(text)
        elif kind == "warning":
            st.warning(text)
        else:
            st.error(text)
    st.session_state.doc_flash = []

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=ALLOWED_DOC_TYPES,
        accept_multiple_files=True,
        key=f"doc_uploader_{st.session_state.doc_uploader_key}",
        label_visibility="collapsed",
    )

    if uploaded_files and st.button(
        "💾  Add to this chat", key="doc_save_btn", use_container_width=True
    ):
        flash = []
        for r in ingest_files(uploaded_files):
            kind = {"ok": "success", "warn": "warning"}.get(r["state"], "error")
            flash.append((kind, f"{r['name']}: {r['note']}"))
        st.session_state.doc_flash = flash
        st.session_state.doc_uploader_key += 1
        st.rerun()


with st.sidebar:

    # --------------------------------------------------------
    # SIDEBAR HEADER
    # --------------------------------------------------------
    import base64

    _logo_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "Logo-Ai.png"
    )
    if os.path.exists(_logo_path):
        with open(_logo_path, "rb") as _f:
            _logo_b64 = base64.b64encode(_f.read()).decode()
        _logo_html = (
            f'<img src="data:image/png;base64,{_logo_b64}" alt="Pearl logo" '
            'style="width:40px;height:40px;object-fit:contain;border-radius:8px;">'
        )
    else:
        # fallback to the original orb if the image file is missing
        _logo_html = '<div class="chatgpt-logo-orb"></div>'

    st.markdown(
        f"""
        <div class="chatgpt-side-header">
            <div class="chatgpt-logo">
                {_logo_html}
            </div>
            <div class="chatgpt-brand">
                <div class="chatgpt-brand-title">Pearl</div>
                <div class="chatgpt-brand-subtitle">AI Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # --------------------------------------------------------
    # NEW CHAT
    # --------------------------------------------------------

    if st.button(
        "＋  New chat",
        key="sidebar_new_chat",
        use_container_width=True,
    ):
        new_conversation()
        st.rerun()

    # --------------------------------------------------------
    # SEARCH / HISTORY TITLE
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="chatgpt-section-title">
            <span>Recent chats</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # CONVERSATION HISTORY
    # --------------------------------------------------------

    ordered_ids = sorted(
        st.session_state.conversations,
        key=lambda cid: st.session_state.conversations[cid]["created"],
        reverse=True,
    )

    if not ordered_ids:

        st.markdown(
            """
            <div class="chatgpt-empty-history">
                <div class="chatgpt-empty-icon">✹</div>
                <div>No conversations yet</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        for cid in ordered_ids:

            conv = st.session_state.conversations[cid]

            is_active = cid == st.session_state.active_id

            title = conv["title"] or "New chat"

            # Keep sidebar title compact
            if len(title) > 32:
                title = title[:32] + "…"

            history_col, delete_col = st.columns([6, 1])

            with history_col:

                if st.button(
                    f"✹  {title}",
                    key=f"open_chat_{cid}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.active_id = cid
                    st.rerun()

            with delete_col:

                if st.button(
                    "⋯",
                    key=f"menu_chat_{cid}",
                    use_container_width=True,
                ):
                    st.session_state[f"delete_confirm_{cid}"] = True
                    st.rerun()

            # ------------------------------------------------
            # DELETE CONFIRMATION
            # ------------------------------------------------

            if st.session_state.get(f"delete_confirm_{cid}", False):

                st.markdown(
                    """
                    <div class="chatgpt-delete-box">
                        Delete this conversation?
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                confirm_col, cancel_col = st.columns(2)

                with confirm_col:

                    if st.button(
                        "Delete",
                        key=f"confirm_delete_{cid}",
                        use_container_width=True,
                    ):

                        del st.session_state.conversations[cid]

                        st.session_state.pop(
                            f"delete_confirm_{cid}",
                            None,
                        )

                        if not st.session_state.conversations:

                            new_conversation()

                        elif cid == st.session_state.active_id:

                            st.session_state.active_id = max(
                                st.session_state.conversations,
                                key=lambda c:
                                st.session_state.conversations[c]["created"],
                            )

                        st.rerun()

                with cancel_col:

                    if st.button(
                        "Cancel",
                        key=f"cancel_delete_{cid}",
                        use_container_width=True,
                    ):

                        st.session_state.pop(
                            f"delete_confirm_{cid}",
                            None,
                        )

                        st.rerun()

    # --------------------------------------------------------
    # SIDEBAR SPACER
    # --------------------------------------------------------

    st.markdown(
        '<div class="chatgpt-sidebar-spacer"></div>',
        unsafe_allow_html=True,
    )

 
    # --------------------------------------------------------
    # DOCUMENTS (upload -> Neon vector DB -> chat answers)
    # --------------------------------------------------------

    # Documents are attached from the + button in the message box and are
    # private to this visitor, so there is no shared document list here.
    if not CHAT_FILE_SUPPORT:
        with st.expander("📎  Attach files", expanded=False):
            render_legacy_uploader()

    # --------------------------------------------------------
    # CAPABILITIES
    # --------------------------------------------------------

    with st.expander("⚡  Capabilities", expanded=False):

        st.markdown(
            """
            <div class="chatgpt-capability">
                <span>🪄</span>
                <div>
                    <b>General Consultation</b>
                    <small>Professional questions and explanations</small>
                </div>
            </div>

            <div class="chatgpt-capability">
                <span>💻</span>
                <div>
                    <b>Technical Support</b>
                    <small>Python, FastAPI, Streamlit,AWS</small>
                </div>
            </div>

            <div class="chatgpt-capability">
                <span>📄</span>
                <div>
                    <b>Document Q&amp;A</b>
                    <small>Ask questions about your uploaded files</small>
                </div>
            </div>

            <div class="chatgpt-capability">
                <span>🌐</span>
                <div>
                    <b>Current Information</b>
                    <small>Recent information and web research</small>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # CONFIGURATION
    # --------------------------------------------------------

    with st.expander("⚙️ Settings", expanded=False):

        # --------------------------------------------------------
        # PEARL AI STATUS
        # --------------------------------------------------------

        backend_connected = False

        try:
            # Replace this with your real agent/backend check
            if agent is not None:
                backend_connected = True
        except Exception:
            backend_connected = False


        # --------------------------------------------------------
        # CONNECTED
        # --------------------------------------------------------

        if backend_connected:

            st.html("""
            <div class="pearl-status connected">
                <span class="status-dot"></span>
                <span>Pearl AI Connected</span>
            </div>

            <div class="pearl-backend-info connected-box">

                <div class="pearl-icon">
                    ✹
                </div>

                <div class="pearl-status-content">
                    <strong>Pearl AI is ready</strong>
                    <span>Backend connected successfully.</span>
                    <span class="ask-text">
                        You can start asking questions.
                    </span>
                </div>

            </div>
            """)


        # --------------------------------------------------------
        # OFFLINE
        # --------------------------------------------------------

        else:

            st.html("""
            <div class="pearl-status offline">
                <span class="status-dot"></span>
                <span>Pearl AI Offline</span>
            </div>

            <div class="pearl-backend-info offline-box">

                <div class="pearl-icon">
                    ⏳
                </div>

                <div class="pearl-status-content">
                    <strong>Waiting for Pearl AI...</strong>
                    <span>The backend is currently offline.</span>
                    <span class="wait-text">
                        Please wait while Pearl AI connects.
                    </span>
                </div>

            </div>
            """)
    # --------------------------------------------------------
    # CLEAR CURRENT CHAT
    # --------------------------------------------------------

    if st.button(
        "🗑  Clear current chat",
        key="clear_current_chat",
        use_container_width=True,
    ):

        active_conv["messages"] = []
        active_conv["pending"] = False
        active_conv["regen"] = None
        reset_thread(active_conv)
        st.session_state.editing = None

        st.rerun()
        
# ============================================================
# MAIN HEADER
# ============================================================

# ============================================================
# CHRISTMAS + NEW YEAR THEME  (on by itself from 1 Dec to 7 Jan)
# ============================================================

def festive_greeting():
    """(title, line) for the season, or None outside it. Uses India time."""
    now = datetime.utcnow() + timedelta(hours=5, minutes=30)
    if now.month == 12:
        return ("Season\u2019s greetings from Pearl.Ai",
                f"Merry Christmas and a happy New Year {now.year + 1} \U0001F384")
    if now.month == 1 and now.day <= 7:
        return (f"Happy New Year {now.year}!",
                "Pearl.Ai wishes you a bright year ahead \U0001F386")
    return None


# Runs inside the page itself, so it keeps playing across Streamlit reruns.
FESTIVE_JS = r"""
(function(){
  if (window.__pearlSnow) return;
  var D = document, c = D.createElement('canvas'), x = c.getContext('2d'), btn = D.createElement('button');
  c.style.cssText = 'position:fixed;left:0;top:0;pointer-events:none;z-index:999990';
  btn.type = 'button';
  btn.style.cssText = ('position:fixed;top:12px;right:12px;left:auto;z-index:999992;width:auto;min-width:128px;height:36px;min-height:36px;' +
    'padding:0 14px;margin:0;border-radius:18px;white-space:nowrap;line-height:34px;border:1px solid rgba(245,214,138,.45);' +
    'background:rgba(17,24,45,.92);color:#f8edd0;font:500 13px sans-serif;cursor:pointer').replace(/;/g, ' !important;') + ' !important;display:none';
  D.body.appendChild(c); D.body.appendChild(btn);
  var W, H, on = localStorage.getItem('pearlFestive') !== 'off', mode = 'off', flakes = [], items = [], bits = [], pops = [], pile = [],
      santa = null, nextSanta = 0, nextFace = 0, face = new Image(), score = 0, level = 1, last = 0, mx = -999, my = -999, STEP = 8, ball = null, balls = [];
  var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var KINDS = [['\uD83C\uDF81',10],['\uD83C\uDF81',10],['\uD83C\uDF84',15],['\uD83D\uDD14',10],['\u2B50',20],['\uD83C\uDF6C',5],
               ['\uD83E\uDDB4',-10],['\uD83D\uDC5E',-10],['\uD83D\uDCA3',0],['\uD83D\uDCA3',0]];
  function rnd(a,b){ return a + Math.random()*(b-a); }
  function live(){ return mode === 'game' && on && !still; }
  function label(){
    btn.textContent = '\u2744 Festive: ' + (on ? 'On' : 'Off');
    btn.style.display = (mode === 'game' && !still) ? 'block' : 'none';
    D.body.classList.toggle('pearl-plain', !on);
    D.body.classList.toggle('pearl-game', live());
  }
  function reset(){ santa = null; items = []; bits = []; pops = []; pile = []; ball = null; balls = []; score = 0; level = 1; nextSanta = 0; nextFace = 0; x.clearRect(0,0,W,H); }
  btn.onclick = function(){ on = !on; localStorage.setItem('pearlFestive', on ? 'on' : 'off'); reset(); label(); };
  function size(){
    var r = window.devicePixelRatio || 1; W = window.innerWidth; H = window.innerHeight;
    c.style.width = W+'px'; c.style.height = H+'px'; c.width = W*r; c.height = H*r; x.setTransform(r,0,0,r,0,0);
    flakes = []; pile = [];
    for (var i=0, n=Math.min(55, Math.max(18, Math.round(W/30))); i<n; i++)
      flakes.push({x:rnd(0,W), y:rnd(0,H), r:rnd(.6,1.3), s:rnd(.3,.8), p:rnd(0,6), vx:0, vy:0});
  }
  function text(t,px,py,sz){ x.font = sz+'px sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(t,px,py); }
  function box(){ var e = D.querySelector('div[data-testid="stChatInput"] > div'); return e && e.getBoundingClientRect(); }
  function puff(px,py,n,col){ for (var k=0;k<n;k++) bits.push({x:px, y:py, vx:rnd(-2.5,2.5), vy:rnd(-3.5,.5), l:1, c:col}); }
  function snowCap(b){
    var n = Math.max(2, Math.floor((b.width-24)/STEP)+1);
    if (pile.length !== n){ pile = []; for (var i=0;i<n;i++) pile.push(rnd(4,5)); }
    for (var i=0;i<n;i++) if (pile[i] < 4.6 + .7*Math.sin(i/6)) pile[i] += .012;   // grows back by itself
    x.fillStyle = '#e9f0ff'; x.beginPath(); x.moveTo(b.left+10, b.top+2);
    for (var j=0;j<n;j++){
      var h = (pile[Math.max(0,j-1)] + 2*pile[j] + pile[Math.min(n-1,j+1)])/4;
      x.lineTo(b.left+12+j*STEP, b.top + 1 - h);
    }
    x.lineTo(b.right-10, b.top+2); x.closePath(); x.fill();
  }
  function wipe(px,py){
    var b = box(); if (!b || Math.abs(py - (b.top-4)) > 26) return;
    var at = Math.round((px - b.left - 12)/STEP);
    for (var q=at-3;q<=at+3;q++) if (pile[q] > .5){ puff(b.left+12+q*STEP, b.top-pile[q], 1, '#e9f0ff'); pile[q] *= .2; }
  }
  function drawBall(o){
    x.fillStyle = '#eef3ff'; x.beginPath(); x.arc(o.x,o.y,o.r,0,7); x.fill();
    x.fillStyle = 'rgba(150,170,220,.3)'; x.beginPath(); x.arc(o.x+o.r*.22,o.y+o.r*.25,o.r*.6,0,7); x.fill();
  }
  function collect(px,py){
    var b = box(); if (!b || !ball || Math.abs(py - (b.top-4)) > 30) return;
    var at = Math.round((px - b.left - 12)/STEP);
    for (var q=at-2;q<=at+2;q++) if (pile[q] > .6){ ball.r = Math.min(24, ball.r + pile[q]*.11); pile[q] = .2; }
  }
  function release(){
    if (!ball) return;
    if (ball.r > 4) balls.push(ball); ball = null;
  }
  function newSanta(small){
    var d = Math.random()<.5 ? 1 : -1, dive = Math.random()<.35;
    return {d:d, x: d>0 ? -70 : W+70, base: dive ? rnd(30,70) : H*rnd(.2,.5), slope: dive ? rnd(.15,.35) : rnd(-.08,.08),
            v: (small ? 1.5 : 2.4) * rnd(.85,1.25), amp: rnd(6,30), gone:0, wait: rnd(20,50)};
  }
  function hud(b){
    var cx = b ? b.left + b.width/2 : W/2, top = W < 1100 ? 56 : 10,
        line1 = 'Score ' + score + '   \u00B7   Best ' + (+localStorage.getItem('pearlBest3') || 0) + '   \u00B7   Level ' + level,
        line2 = 'Tap to score  \u00B7  \uD83D\uDCA3 reset  \u00B7  \uD83E\uDDB4\uD83D\uDC5E minus  \u00B7  Drag box snow = snowball',
        max = Math.min(W - 20, 460), fs = 12;
    x.font = fs+'px sans-serif';
    while (x.measureText(line2).width > max - 28 && fs > 9){ fs -= .5; x.font = fs+'px sans-serif'; }
    var w = Math.min(max, Math.max(280, x.measureText(line2).width + 32));
    x.fillStyle = 'rgba(14,21,42,.94)'; x.strokeStyle = 'rgba(245,214,138,.45)'; x.lineWidth = 1;
    x.beginPath(); if (x.roundRect) x.roundRect(cx-w/2, top, w, 50, 16); else x.rect(cx-w/2, top, w, 50); x.fill(); x.stroke();
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = '#f8edd0'; x.font = '600 14px sans-serif'; x.fillText(line1, cx, top+17);
    x.fillStyle = 'rgba(203,213,240,.85)'; x.font = fs+'px sans-serif'; x.fillText(line2, cx, top+36);
  }
  function loop(t){
    requestAnimationFrame(loop);
    if (t - last < 15) return; last = t;
    if (!live()) return;
    x.clearRect(0,0,W,H);
    var small = W < 700, b = box(), floor = b ? b.top - 30 : H - 130;
    x.fillStyle = 'rgba(255,255,255,.65)';
    flakes.forEach(function(f){
      var dx = f.x-mx, dy = f.y-my, d = Math.hypot(dx,dy);
      if (d < 90 && d > 1){ f.vx += dx/d*(90-d)/220; f.vy += dy/d*(90-d)/220; }
      f.vx *= .93; f.vy *= .93; f.p += .012; f.x += Math.sin(f.p)*.25 + f.vx; f.y += f.s + f.vy;
      if (f.y > H || f.y < -10) { f.y = -3; f.x = rnd(0,W); }
      if (f.x > W) f.x = 0; if (f.x < 0) f.x = W;
      x.beginPath(); x.arc(f.x,f.y,f.r,0,7); x.fill();
    });
    if (b) snowCap(b);
    level = 1 + Math.floor(score/60);
    if (!nextFace) nextFace = t + rnd(20000,35000);
    var fast = Math.min(2.6, 1 + (level-1)*.18);
    if (!santa && t > nextSanta) santa = newSanta(small);
    if (santa){
      santa.x += santa.d*santa.v*fast; santa.gone += santa.v*fast;
      var hr = D.querySelector('.pearl-hero'), top = hr ? hr.getBoundingClientRect().bottom + 30 : 140;
      var sy = Math.max(top, Math.min(floor-80, santa.base + santa.gone*santa.slope + Math.sin(santa.gone/55)*santa.amp)), sz = small ? 28 : 36;
      x.save(); x.translate(santa.x, sy); x.scale(-santa.d, 1); x.fillStyle = '#fff';
      text('\uD83E\uDD8C', -sz, 2, sz*.8); text('\uD83D\uDEF7', 10, 8, sz); text('\uD83C\uDF85', 10, -12, sz); x.restore();
      if (--santa.wait <= 0 && santa.x > 20 && santa.x < W-20){
        santa.wait = rnd(28,60)/fast;
        var bonus = t > nextFace && face.complete && face.width > 0, k = bonus ? ['',50] : KINDS[Math.floor(Math.random()*KINDS.length)];
        if (bonus) nextFace = t + rnd(30000,55000);
        items.push({x:Math.max(40, Math.min(W-40, santa.x)), y:sy+20, v:(small ? 1.2 : 1.5)*fast*rnd(.8,1.2), e:k[0], pts:k[1], face:bonus});
      }
      if (santa.x < -100 || santa.x > W+100){ santa = null; nextSanta = t + rnd(400,1800)/fast; }
    }
    items = items.filter(function(it){
      it.y += it.v; x.fillStyle = '#fff';
      if (it.face){
        x.save(); x.beginPath(); x.arc(it.x,it.y,34,0,7); x.clip(); x.drawImage(face,it.x-34,it.y-34,68,68); x.restore();
        x.strokeStyle = '#f8d77e'; x.lineWidth = 2.5; x.beginPath(); x.arc(it.x,it.y,35,0,7); x.stroke();
      } else text(it.e, it.x, it.y, small ? 28 : 34);
      return it.y < floor;
    });
    bits = bits.filter(function(p){
      p.x += p.vx; p.y += p.vy; p.vy += .15; p.l -= .03;
      x.globalAlpha = Math.max(0,p.l); x.fillStyle = p.c; x.beginPath(); x.arc(p.x,p.y,2.2,0,7); x.fill(); x.globalAlpha = 1;
      return p.l > 0;
    });
    pops = pops.filter(function(p){
      p.y -= .7; p.l -= .016; x.globalAlpha = Math.max(0,p.l); x.fillStyle = p.c;
      x.font = 'bold 18px sans-serif'; x.textAlign = 'center'; x.fillText(p.t,p.x,p.y); x.globalAlpha = 1; return p.l > 0;
    });
    balls = balls.filter(function(o){
      o.x += o.vx; o.y += o.vy; o.vy += .45; drawBall(o);
      var hit = o.y > H - o.r || o.x < o.r || o.x > W - o.r || (b && o.vy > 0 && o.y > b.top - o.r && o.x > b.left && o.x < b.right);
      if (hit) puff(o.x, o.y, Math.round(o.r*1.6), '#eef3ff');
      return !hit;
    });
    if (ball){ ball.vx *= .85; ball.vy *= .85; drawBall(ball); }
    hud(b);
  }
  function move(px,py){
    if (ball){ ball.vx = Math.max(-16, Math.min(16, px - ball.x)); ball.vy = Math.max(-16, Math.min(16, py - ball.y)); ball.x = px; ball.y = py; }
    mx = px; my = py; if (!live()) return; if (ball) collect(px,py); else wipe(px,py); }
  D.addEventListener('pointermove', function(e){ move(e.clientX, e.clientY); }, {passive:true});
  D.addEventListener('touchmove', function(e){ if (ball) e.preventDefault(); move(e.touches[0].clientX, e.touches[0].clientY); }, {passive:false});
  D.addEventListener('touchend', function(){ release(); mx = my = -999; });
  D.addEventListener('pointerup', release);
  D.addEventListener('pointercancel', function(e){ if (e.pointerType !== 'touch') release(); });
  D.addEventListener('touchstart', function(e){
    var b = live() && box(); if (b && Math.abs(e.touches[0].clientY - (b.top-4)) < 18) e.preventDefault();
  }, {passive:false});
  D.addEventListener('pointerdown', function(e){
    if (!live()) return;
    var bb = box();
    if (bb && Math.abs(e.clientY - (bb.top-4)) < 18 && e.clientX > bb.left && e.clientX < bb.right){
      e.preventDefault(); ball = {x:e.clientX, y:e.clientY, r:4, vx:0, vy:0}; collect(e.clientX, e.clientY); return;
    }
    move(e.clientX, e.clientY);
    if (e.target.closest('button,input,textarea,a,summary,label,[data-testid="stSidebar"]')) return;
    for (var i=items.length-1; i>=0; i--){
      var it = items[i]; if (Math.hypot(it.x-e.clientX, it.y-e.clientY) > (it.face ? 40 : 32)) continue;
      var msg, col;
      if (it.pts === 0){ msg = 'Boom! Start again'; col = '#ff8a7a'; score = 0; items = []; santa = null; nextSanta = 0; }
      else { score = Math.max(0, score + it.pts); msg = it.face ? 'Surprise! +50' : (it.pts > 0 ? '+' : '') + it.pts; col = it.pts > 0 ? '#f8d77e' : '#ff8a7a'; items.splice(i,1); }
      pops.push({x:it.x, y:it.y, l:1, c:col, t:msg}); puff(it.x, it.y, 16, col);
      if (score > (+localStorage.getItem('pearlBest3') || 0)) localStorage.setItem('pearlBest3', score);
      break;
    }
  });
  function stop(){ mode = 'off'; reset(); label(); }   // the moment a message is sent
  D.addEventListener('keydown', function(e){ if (e.key === 'Enter' && !e.shiftKey && e.target.tagName === 'TEXTAREA' && e.target.value.trim()) stop(); }, true);
  D.addEventListener('click', function(e){ if (e.target.closest('[data-testid="stChatInputSubmitButton"]')) stop(); }, true);
  window.addEventListener('resize', size);
  size(); requestAnimationFrame(loop);
  window.__pearlSnow = { set: function(m, src){
    if (src && face.src !== src) face.src = src;
    if (m !== mode){ mode = m; reset(); }
    label();
  } };
})();
"""

FESTIVE_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:ital,wght@0,700;1,500&display=swap');
.pearl-hero-title.festive{font-family:'Bodoni Moda',Didot,Georgia,serif!important;font-weight:700!important;
  font-size:clamp(1.05rem,2vw,1.25rem)!important;line-height:1.35!important;letter-spacing:.3px;
  color:#f2c75c!important;-webkit-text-fill-color:#f2c75c!important;background:none!important}
.pearl-hero-tagline.festive{font-family:'Bodoni Moda',Didot,Georgia,serif!important;font-style:italic;
  color:#e9dcb8!important;font-size:clamp(.9rem,1.7vw,1.02rem)!important}
body:not(.pearl-plain) .pearl-hero:has(.pearl-fest-only) .pearl-orb-hero{
  background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cg fill='%23c4202f' stroke='%23f4cf6a' stroke-width='2' stroke-linejoin='round'%3E%3Cpath d='M28 34 14 58l8-3 5 7 9-25z'/%3E%3Cpath d='M36 34l14 24-8-3-5 7-9-25z'/%3E%3Cpath d='M30 28C18 8 3 12 4 24s14 16 26 8z'/%3E%3Cpath d='M34 28C46 8 61 12 60 24s-14 16-26 8z'/%3E%3Crect x='25' y='23' width='14' height='15' rx='5'/%3E%3C/g%3E%3C/svg%3E") center/contain no-repeat!important;box-shadow:none!important;
  animation:none!important;border:0!important;border-radius:0!important}
body.pearl-game .pearl-hero{margin-top:36px}
@media (max-width:1099px){body.pearl-game .pearl-hero{margin-top:80px}}
.pearl-plain-only{display:none}
body.pearl-plain .pearl-fest-only{display:none}
body.pearl-plain .pearl-plain-only{display:block}
</style>"""


@st.cache_data(show_spinner=False)
def festive_face():
    """Face-PTS.png, trimmed to a square for the round bonus in the game."""
    try:
        import io
        from PIL import Image

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Face-PTS.png")
        im = Image.open(path).convert("RGB")
        w, h = im.size
        half_w = half_h = int(w * .36)
        cx, cy = w // 2, int(h * .45)
        out = io.BytesIO()
        im.crop((cx - half_w, cy - half_h, cx + half_w, cy + half_h)).resize((192, 192)).save(out, "JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")
    except Exception:
        return ""


def play_festive(mode):
    """mode: 'game' (empty chat) or 'off' (chatting, or outside the season)."""
    face = festive_face() if mode == "game" else ""
    loader = (
        "var P = window.parent, D = P.document;"
        "if (!P.__pearlSnow){var s = D.createElement('script'); s.textContent = "
        + json.dumps(FESTIVE_JS) + "; D.head.appendChild(s);}"
        "if (P.__pearlSnow) P.__pearlSnow.set(" + json.dumps(mode) + "," + json.dumps(face) + ");"
    )
    with st.container(key="micguard_festive"):
        run_page_script(loader)


# Festive look only while the chat is still empty
_greeting = festive_greeting() if not active_conv["messages"] else None
_plain = (
    '<p class="pearl-hero-title">Welcome to Pearl.Ai</p>'
    '<p class="pearl-hero-tagline">AI assistant for research, technical guidance, and professional inquiries.</p>'
)
if _greeting:
    _year = (datetime.utcnow() + timedelta(hours=5, minutes=30, days=31)).year
    _hero_text = (
        '<div class="pearl-fest-only">'
        '<p class="pearl-hero-title festive">Season\u2019s Greetings from Pearl.Ai</p>'
        f'<p class="pearl-hero-tagline festive">Merry Christmas &amp; a Happy New Year {_year}</p>'
        f'</div><div class="pearl-plain-only">{_plain}</div>'
    )
else:
    _hero_text = f"<div>{_plain}</div>"

st.markdown(
    f"""<div class="pearl-hero"><div class="pearl-orb-hero"></div><div>{_hero_text}</div></div><br>""",
    unsafe_allow_html=True,
)
if _greeting:
    st.markdown(FESTIVE_CSS, unsafe_allow_html=True)


# ============================================================
# CHAT HISTORY
# ============================================================

chat_container = st.container()   # filled further down (after the helpers)


# ============================================================
# AGENT RUNNER  (streaming + automatic retry when the model is busy)
#   - Streaming: the answer appears word by word instead of
#     after a long silent wait.
#   - Retry: 503 "high demand" / 429 rate-limit errors from the
#     model provider are temporary, so we retry a few times with
#     a short back-off before showing an error.
# ============================================================

USE_STREAMING = True
# ============================================================
# SIDEBAR: MY IMAGES  (uploaded, generated and edited pictures)
# ============================================================

with st.sidebar:
    _gallery = load_gallery()

    if _gallery:
        with st.expander(f"🖼  My images ({len(_gallery)})", expanded=False):
            _icons = {"upload": "📤", "generated": "✨", "edited": "🎨"}

            for _g in _gallery:
                _label = (_g["prompt"] or _g["filename"] or "image").replace("\n", " ")[:26]
                if st.button(
                    f"{_icons.get(_g['kind'], '🖼')}  {_label}",
                    key=f"gal_open_{_g['id']}",
                    use_container_width=True,
                ):
                    st.session_state.gallery_view = _g["id"]
                    st.rerun()

            _view_id = st.session_state.gallery_view
            if _view_id:
                _item = image_store.get_image(_view_id, st.session_state.visitor_id)
                if _item:
                    show_sharp_image(_item["data"], _item["mime"], 240, f"sharp_gallery_{_item['id']}")
                    _ext = {"image/png": "png", "image/webp": "webp"}.get(_item["mime"], "jpg")
                    st.download_button(
                        "⬇  Download",
                        data=_item["data"],
                        file_name=f"pearl-image-{_item['id']}.{_ext}",
                        mime=_item["mime"],
                        key=f"gal_dl_{_item['id']}",
                        use_container_width=True,
                    )
                    if st.button(
                        "🗑  Delete from my images",
                        key=f"gal_del_{_item['id']}",
                        use_container_width=True,
                    ):
                        image_store.delete_image(_item["id"], st.session_state.visitor_id)
                        st.session_state.gallery_view = None
                        st.session_state.gallery_cache = None
                        st.rerun()
                else:
                    st.session_state.gallery_view = None


MAX_ATTEMPTS = 4

RETRYABLE_MARKERS = (
    "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
    "OVERLOADED", "HIGH DEMAND", "TIMED OUT", "TIMEOUT",
)


def is_retryable(exc):
    text = str(exc).upper()
    return any(marker in text for marker in RETRYABLE_MARKERS)


def friendly_error(exc):
    if is_retryable(exc):
        return (
            "Pearl's AI model is very busy right now (the model provider "
            "returned a temporary high-demand error, even after several "
            "retries). Please send your message again in a few seconds."
        )
    text = str(exc).upper()
    if "NOT_FOUND" in text and "MODEL" in text:
        return (
            "The configured Gemini model is not available for this API key "
            "(it may have been retired). Update GEMINI_MODEL or "
            "GEMINI_FALLBACK_MODELS in your environment settings."
        )
    return f"An unexpected error occurred: {str(exc)}"


def chunk_text(content):
    """Visible text of one streamed chunk (ignores thinking/tool blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type") in (None, "text")
                and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _run_streaming(payload, config, on_text, on_status):
    buffer = ""
    current_id = None
    tool_turn = False
    final_state = None
    last_paint = 0.0

    for mode, data in agent.stream(
        payload, config=config, stream_mode=["messages", "values"]
    ):
        if mode == "values":
            final_state = data
            continue

        if mode != "messages":
            continue

        chunk, meta = data

        # ignore sub-agent output and anything that is not model text
        if "|" in (meta or {}).get("langgraph_checkpoint_ns", ""):
            continue
        if getattr(chunk, "type", "") not in ("AIMessageChunk", "ai"):
            continue

        # a new model turn starts: forget text from the previous turn
        chunk_id = getattr(chunk, "id", None)
        if chunk_id != current_id:
            current_id = chunk_id
            buffer = ""
            tool_turn = False

        # this turn is calling a tool (search, documents...), not answering
        if getattr(chunk, "tool_call_chunks", None) or getattr(chunk, "tool_calls", None):
            if not tool_turn:
                tool_turn = True
                on_status("Searching and working on your request&hellip;")
            continue
        if tool_turn:
            continue

        text = chunk_text(chunk.content)
        if text:
            buffer += text
            now = time.monotonic()
            if now - last_paint > 0.06:
                on_text(buffer)
                last_paint = now

    reply = extract_clean_text(final_state) if final_state is not None else ""
    return reply or buffer


def run_agent(prompt, thread_id, on_text, on_status, allowed_docs=None, history=None):
    # `history` (list of {role, content}) is only given for a brand-new thread
    # whose earlier messages must be replayed (after edit / try again / branch).
    messages = list(history or []) + [{"role": "user", "content": prompt}]
    payload = {"messages": messages}
    config = {"configurable": {"thread_id": thread_id}}
    if allowed_docs is not None:
        config["configurable"]["allowed_docs"] = list(allowed_docs)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if USE_STREAMING and hasattr(agent, "stream"):
                return _run_streaming(payload, config, on_text, on_status)
            return extract_clean_text(agent.invoke(payload, config=config))

        except Exception as exc:
            if attempt == MAX_ATTEMPTS or not is_retryable(exc):
                raise
            wait = 2 ** attempt  # 2s, 4s, 8s
            on_status(
                f"The model is busy &mdash; retrying in {wait}s "
                f"(attempt {attempt + 1} of {MAX_ATTEMPTS})&hellip;"
            )
            time.sleep(wait)


# ============================================================
# DOCUMENTS FIRST
#   When the visitor has uploaded files, the best matching passages are
#   fetched here, before the model is called, and handed to it with the
#   question. The model answers from them instead of going to the web,
#   and it needs one model call instead of two (no separate tool step).
# ============================================================

_SMALL_TALK = {
    "hi", "hii", "hello", "hey", "hai", "thanks", "thank you", "thank u", "ok", "okay",
    "bye", "good morning", "good afternoon", "good evening", "good night",
}


def build_agent_prompt(prompt):
    docs = list(st.session_state.session_docs)

    if not docs:
        return prompt

    # A plain greeting never needs a document lookup (saves an embedding call
    # and a database query before the answer can start).
    if prompt.strip().lower().strip("!.?, ") in _SMALL_TALK:
        return prompt

    names = ", ".join(docs)

    try:
        passages = search_session_documents(prompt, docs, top_k=5)
    except Exception:
        passages = []

    if not passages:
        return (
            f"[DOCUMENT CONTEXT] The user uploaded these documents in this chat: "
            f"{names}. No relevant passage was found for the question below. "
            f"If the question is about their documents, say it was not found in "
            f"them; otherwise answer normally.\n[END DOCUMENT CONTEXT]\n\n"
            f"User question: {prompt}"
        )

    blocks = []
    for i, passage in enumerate(passages, 1):
        text = passage if isinstance(passage, str) else json.dumps(
            passage, ensure_ascii=False, default=str
        )
        blocks.append(f"Passage {i}: {text[:900]}")

    return (
        f"[DOCUMENT CONTEXT] Passages retrieved from the user's uploaded "
        f"documents ({names}). Answer from them when they contain the answer "
        f"and cite (Source: file, page). Do not use web_search for this "
        f"question unless the user explicitly asks for web or current "
        f"information. If the passages do not contain the answer, say it was "
        f"not found in the uploaded documents.\n"
        + "\n".join(blocks)
        + f"\n[END DOCUMENT CONTEXT]\n\nUser question: {prompt}"
    )


# ============================================================
# CHAT INPUT  (ChatGPT style: "+" button inside the message box)
# ============================================================


MIC_GUARD_JS = r"""
(function () {
  var W = window;
  try { if (window.parent && window.parent.document) W = window.parent; } catch (e) { W = window; }
  if (W.__pearlMicGuard) return;
  W.__pearlMicGuard = true;

  // the code below is evaluated in the main page so it survives Streamlit redraws
  W.eval('(' + function () {
    var D = document;

    function toast(msg) {
      var old = D.getElementById('pearl-mic-toast');
      if (old) old.remove();
      var t = D.createElement('div');
      t.id = 'pearl-mic-toast';
      t.textContent = msg;
      t.style.cssText = 'position:fixed;left:50%;bottom:96px;transform:translateX(-50%);' +
        'max-width:min(560px,90vw);padding:12px 18px;border-radius:12px;z-index:999999;' +
        'background:#1B2440;color:#E8ECF8;border:1px solid rgba(99,102,241,.55);' +
        'font:14px/1.45 Inter,sans-serif;box-shadow:0 10px 30px rgba(0,0,0,.45);';
      D.body.appendChild(t);
      setTimeout(function () { if (t.parentNode) t.remove(); }, 9000);
    }

    D.addEventListener('click', function (ev) {
      var btn = ev.target && ev.target.closest &&
        ev.target.closest('button[data-testid="stChatInputMicButton"]');
      if (!btn) return;

      if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        toast('The microphone only works on an https:// page or on localhost. ' +
              'Open the app through its https link (or http://localhost) and try again.');
        return;
      }

      // ask for the permission right now and report exactly what is wrong
      navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
        stream.getTracks().forEach(function (tr) { tr.stop(); });
      }).catch(function (err) {
        var n = (err && err.name) || '';
        if (n === 'NotAllowedError' || n === 'SecurityError') {
          toast('Microphone is blocked for this site. Click the lock icon in the address bar, ' +
                'set Microphone to Allow, then reload the page.');
        } else if (n === 'NotFoundError' || n === 'OverconstrainedError') {
          toast('No microphone was found. Plug one in or choose one in your system sound settings.');
        } else if (n === 'NotReadableError') {
          toast('The microphone is being used by another app. Close it and try again.');
        } else {
          toast('The microphone could not be started (' + (n || 'unknown error') + ').');
        }
      });
    }, true);
  }.toString() + ')()');
})();
"""

# Streamlit >= 1.47 can also put a microphone button inside st.chat_input.
CHAT_AUDIO_SUPPORT = "accept_audio" in inspect.signature(st.chat_input).parameters

_chat_input_options = {"key": "pearl_chat_input"}
if CHAT_FILE_SUPPORT:
    _chat_input_options.update(
        accept_file="multiple",
        file_type=ALLOWED_DOC_TYPES + ALLOWED_IMAGE_TYPES,
    )
if CHAT_AUDIO_SUPPORT:
    _chat_input_options["accept_audio"] = True

if CHAT_AUDIO_SUPPORT:
    with st.container(key="micguard"):
        run_page_script(MIC_GUARD_JS)

# Voice mode: the waveform button + the orb that floats above the chat box.
# Recordings travel through a hidden upload box. It is NOT something the
# visitor uses (the chat box "+" button stays the only place to attach
# files); voice_mode.py also hides it with its own CSS, so it never shows.
with st.container(key="micguard_voice"):
    run_page_script(voice_mode.CONTROLLER_LOADER)
with st.container(key="micguard_voice_up"):
    _voice_clip = st.file_uploader(
        "Voice clip", type=["wav"], key="pearl_voice_clip",
        label_visibility="collapsed",
    )
# Hidden output area: every spoken sentence is added here while the answer
# is still being written (each one is its own invisible element).
with st.container(key="micguard_voice_speak"):
    _voice_out = st.container()


def _voice_push(payload):
    with _voice_out:
        run_page_script(voice_mode.speak_script(payload))

submission = st.chat_input("Ask anything...", **_chat_input_options)

prompt = ""
attached_files = []

if submission:
    if isinstance(submission, str):
        prompt = submission.strip()
    else:
        prompt = (getattr(submission, "text", "") or "").strip()
        attached_files = list(getattr(submission, "files", []) or [])

        # Microphone: turn the recording into text and send it as the question
        voice_clip = getattr(submission, "audio", None)
        if voice_clip is not None:
            heard, voice_failed = "", False
            try:
                with chat_container:
                    with st.spinner("Listening\u2026"):
                        heard = voice_service.transcribe(
                            voice_clip.getvalue(),
                            getattr(voice_clip, "type", None) or "audio/wav",
                        )
            except Exception as exc:
                voice_failed = True
                print(f"[voice] transcription failed: {exc}")
                st.toast(
                    "Sorry, I could not process the recording. Please try again, "
                    "or type your message.",
                    icon="\U0001F3A4",
                )

            if heard:
                prompt = f"{prompt} {heard}".strip()
            elif not voice_failed and not prompt and not attached_files:
                st.toast(
                    "I could not hear anything in that recording. Please speak "
                    "closer to the microphone and try again.",
                    icon="\U0001F3A4",
                )

# Voice mode: a new recording from the voice screen -> text (the language is
# detected by Gemini) and this turn will be answered by voice.
_voice_turn = False
_voice_stream = None
if _voice_clip is not None and not (prompt or attached_files):
    _clip_id = getattr(_voice_clip, "file_id", None) or f"{_voice_clip.name}:{_voice_clip.size}"
    if _clip_id != st.session_state.get("voice_last_clip"):
        st.session_state.voice_last_clip = _clip_id
        with chat_container:
            with st.spinner("Listening\u2026"):
                _heard, _failed = voice_mode.transcribe_clip(
                    _voice_clip.getvalue(), voice_service.transcribe
                )
        if _heard:
            prompt, _voice_turn = _heard, True
            _voice_stream = voice_mode.SpokenStream(
                strip_markdown_for_speech, cached_speech, _voice_push
            )
        else:
            st.session_state.voice_speak = voice_mode.empty_payload(
                "Sorry, I could not hear that clearly. Please say it again."
                if _failed else ""
            )

# ============================================================
# GENERATING A REPLY  (shared by: new message, edit, try again,
# switching to a version that has no answer yet)
# ============================================================

def _last_image(conv):
    """Most recent picture earlier in this chat (for "make it darker")."""
    for m in reversed(conv["messages"][:-1]):
        imgs = [i for i in (m.get("images") or []) if i.get("kind") != "founder"]
        if imgs:
            return imgs[-1]
    return None


def image_error_text(exc):
    text = str(exc)
    if "kie.ai" not in text.lower() and ("429" in text or "RESOURCE_EXHAUSTED" in text.upper()):
        return (
            text + " This usually means the image model's quota is used up, or "
            "image generation is not enabled for this Gemini API key (some free "
            "keys have no image quota). Check Google AI Studio > Billing/Quota."
        )
    return text


def generate_image_reply(conv, prompt, placeholder, intent, images, previous):
    """analyze / edit / generate. Returns (text, is_error, output_images)."""
    status = {
        "analyze": "Looking at your image&hellip;",
        "edit": "Editing your image&hellip;",
        "generate": "Creating your image&hellip;",
    }[intent]
    placeholder.markdown(render_thinking_html(status), unsafe_allow_html=True)

    sid = st.session_state.visitor_id

    try:
        if intent == "analyze":
            looked_at = images or ([previous] if previous else [])
            text = image_service.analyze_images(
                prompt,
                [(i["data"], i["mime"]) for i in looked_at],
                history_payload(conv["messages"][:-1]),
            )
            outputs = []
        else:
            sources = images or ([previous] if previous else [])

            if intent == "edit":
                caption, produced = image_service.edit_image(
                    prompt, [(i["data"], i["mime"]) for i in sources]
                )
                kind = "edited"
                fallback = "Here is your edited image."
            else:
                caption, produced = image_service.generate_image(prompt)
                kind = "generated"
                fallback = "Here is the image you asked for."

            parent = next((s.get("id") for s in sources if s and s.get("id")), None)

            outputs = []
            for data, mime in produced:
                new_id = image_store.save_image(
                    sid, kind, data, mime, prompt=prompt, parent_id=parent
                )
                outputs.append({"id": new_id, "mime": mime, "data": data, "kind": kind})

            st.session_state.gallery_cache = None
            text = caption or fallback

        # The agent's own memory does not contain this turn, so the next text
        # question replays the visible chat into a fresh thread.
        reset_thread(conv)
        return text, False, outputs

    except image_service.ImageError as exc:
        return image_error_text(exc), True, []
    except Exception as exc:
        return friendly_error(exc), True, []


# ------------------------------------------------------------
# "What is your name?" -> Pearl.AI, founded by Muthuraj (with his picture)
#   Answered by the app itself, so the reply is always the same and the
#   photo can be shown with it.
# ------------------------------------------------------------

_FOUNDER_IMAGE_FILES = ("Founder-PTS.png", "Un-Background-Face-PTS.png")
FOUNDER_URL = "https://pearltechlab.onrender.com"   # opens when "Muthuraj" is clicked

_IDENTITY_PATTERNS = [
    # English
    r"\b(your|you|ur|yo)\s+(good\s+|full\s+)?name\b",
    r"\bwhat\s+(should|can|do)\s+i\s+call\s+you\b",
    r"\bwho\s+(are|r)\s+(you|u)\b",
    r"\bwho\s+(is|are)\s+(you|this)\b",
    r"\bwho\s+(made|created|built|developed|designed|trained|owns|invented|programmed)\s+(you|u)\b",
    r"\bwho\s+is\s+(your|the)\s+(founder|creator|owner|developer|maker|boss)\b(?!\s+of\s+(?!pearl|peal|this|you))",
    r"\b(founder|creator|owner)\s+of\s+(pearl|this)\b",
    r"\b(introduce|tell\s+me\s+about)\s+yourself\b",
    r"\bwhat\s+(are|is)\s+(you|pearl)\b\s*\??$",
    # Tamil
    r"(\u0b89\u0ba9\u0bcd|\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd|\u0b89\u0ba9\u0bcd\u0ba9\u0bc1\u0b9f\u0bc8\u0baf|\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bc1\u0b9f\u0bc8\u0baf)\s*\u0baa\u0bc6\u0baf\u0bb0\u0bcd",
    r"(\u0ba8\u0bc0|\u0ba8\u0bc0\u0b99\u0bcd\u0b95\u0bb3\u0bcd)\s*\u0baf\u0bbe\u0bb0\u0bcd",
    r"(\u0b89\u0ba9\u0bcd\u0ba9\u0bc8|\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bc8)\s*\u0baf\u0bbe\u0bb0\u0bcd",
    r"\u0ba8\u0bbf\u0bb1\u0bc1\u0bb5\u0ba9\u0bb0\u0bcd",
    # Hindi
    r"(\u0924\u0941\u092e\u094d\u0939\u093e\u0930\u093e|\u0906\u092a\u0915\u093e|\u0924\u0947\u0930\u093e)\s*\u0928\u093e\u092e",
    r"(\u0924\u0941\u092e|\u0906\u092a)\s*\u0915\u094c\u0928",
]
_IDENTITY_RE = [re.compile(p, re.IGNORECASE) for p in _IDENTITY_PATTERNS]

_IDENTITY_REPLIES = {
    "ta": (
        "\u0b8e\u0ba9\u0bcd \u0baa\u0bc6\u0baf\u0bb0\u0bcd **Pearl.AI**. "
        "\u0b8e\u0ba9\u0bcd\u0ba9\u0bc8 Pearl.AI-\u0baf\u0bbf\u0ba9\u0bcd \u0ba8\u0bbf\u0bb1\u0bc1\u0bb5\u0ba9\u0bb0\u0bcd "
        "[**\u0bae\u0bc1\u0ba4\u0bcd\u0ba4\u0bc1\u0bb0\u0bbe\u0b9c\u0bcd (Muthuraj)**](" + FOUNDER_URL + ") "
        "\u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0bbf\u0ba9\u0bbe\u0bb0\u0bcd. "
        "\u0ba8\u0bbe\u0ba9\u0bcd \u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bc1\u0b95\u0bcd\u0b95\u0bc1 "
        "\u0b8e\u0baa\u0bcd\u0baa\u0b9f\u0bbf \u0b89\u0ba4\u0bb5\u0bb2\u0bbe\u0bae\u0bcd?"
    ),
    "hi": (
        "\u092e\u0947\u0930\u093e \u0928\u093e\u092e **Pearl.AI** \u0939\u0948\u0964 "
        "\u092e\u0941\u091d\u0947 Pearl.AI \u0915\u0947 \u0938\u0902\u0938\u094d\u0925\u093e\u092a\u0915 "
        "[**Muthuraj**](" + FOUNDER_URL + ") \u0928\u0947 \u092c\u0928\u093e\u092f\u093e \u0939\u0948\u0964 "
        "\u092e\u0948\u0902 \u0906\u092a\u0915\u0940 \u0915\u0948\u0938\u0947 \u092e\u0926\u0926 "
        "\u0915\u0930 \u0938\u0915\u0924\u093e \u0939\u0942\u0901?"
    ),
    "en": (
        "My name is **Pearl.AI**. I was created by [**Muthuraj**](" + FOUNDER_URL + "), the founder of "
        "Pearl.AI. How can I help you today?"
    ),
}


def identity_language(text):
    if re.search(r"[\u0B80-\u0BFF]", text or ""):
        return "ta"
    if re.search(r"[\u0900-\u097F]", text or ""):
        return "hi"
    return "en"


# Founder questions in any wording: founder / creator / crafted / created ...
_ME = (r"(?:pea?r?l(?:\s*\.?\s*ai)?|perl(?:\s*\.?\s*ai)?|you|u|yours?|yourself|un|unga|"
       r"this\s+(?:app|ai|bot|chat\s*bot|assistant|site|website|project))")
_ROLE = r"(?:co-?founder|founder\w*|foun?d?er|creator|maker|owner|developer|author|boss|ceo)"
_MADE = (r"(?:made|make|created?|crafted|craft|built|build|developed|develop|designed|design|"
         r"invented|programmed|trained|founded|owns?|launched)")
_FOUNDER_RE = [re.compile(p, re.IGNORECASE) for p in (
    # "pearl.ai founder", "your creator", "founder of yours"
    rf"\b{_ME}(?:'s)?\s+(?:\w+\s+)?{_ROLE}\b",
    rf"\b{_ROLE}\s+(?:of|for|behind)\s+(?:the\s+)?{_ME}(?!\w)",
    # "who created / crafted / built you"
    rf"\bwho\b.{{0,20}}\b{_MADE}\s+(?:this\s+)?{_ME}(?!\w)",
    # "you were created by?", "pearl ai was crafted by whom"
    rf"\b{_ME}\b.{{0,20}}\b{_MADE}\s+by\b",
    rf"\bwho\b.{{0,15}}\b(?:behind)\s+{_ME}(?!\w)",
    # short generic forms: "who is the founder", "show founder photo"
    rf"^(?:who(?:'s|\s+is)?\s+)?(?:the\s+)?{_ROLE}(?:\s+(?:photo|pic|picture|image|name|details))?\s*[?.!]*$",
    rf"^(?:show|see|i\s+want\s+to\s+see)\s+(?:me\s+)?(?:the\s+|your\s+)?{_ROLE}\b(?!\s+of\b)",
    r"\bwho\s+is\s+(?:the\s+)?(?:of\s+)(?:this|yours?|pearl)\b",   # typo: "who is the of this"
    r"\b(?:who\s+is|about|show|see|photo\s+of|pic\s+of)\b.{0,20}\bmuthu\s*raj\b",
    r"^muthu\s*raj\s*[?.!]*$",
)]
# Follow-ups that only make sense right after talking about the founder
_FOLLOWUP_RE = re.compile(
    r"\b(?:who\s+is\s+(?:he|that|him)|(?:see|show)\s+(?:me\s+)?(?:him|his)|"
    r"(?:his|him)\b.{0,15}\b(?:photo|pic|picture|image|face)|(?:photo|pic|picture|image|face)\s+of\s+him|"
    r"how\s+does\s+he\s+look|tell\s+me\s+(?:more\s+)?about\s+him)\b"
    r"|^(?:show\s+(?:me\s+)?)?(?:the\s+)?(?:photo|pic|picture|image)\s*[?.!]*$",
    re.IGNORECASE,
)


def is_founder_question(text, earlier=()):
    """True when the person asks about who is behind Pearl.AI."""
    t = " ".join((text or "").lower().split())
    if not t or len(t.split()) > 16:
        return False
    if any(rx.search(t) for rx in _FOUNDER_RE):
        return True
    if _FOLLOWUP_RE.search(t):
        recent = " ".join(str(m.get("content") or "") for m in list(earlier)[-4:]).lower()
        return "muthuraj" in recent or "முத்துராஜ்" in recent
    return False


def is_identity_question(text):
    """Short messages asking Pearl's name / maker / founder."""
    t = (text or "").strip().lower()
    if not t or len(t.split()) > 8:
        return False
    return any(rx.search(t) for rx in _IDENTITY_RE)


@st.cache_resource(show_spinner=False)
def founder_image():
    """The founder's picture as an image dict (None when the file is missing)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for name in _FOUNDER_IMAGE_FILES:
        path = os.path.join(here, name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                return {"id": None, "mime": "image/png", "data": fh.read(), "kind": "founder"}
    return None


def generate_reply(conv, prompt, placeholder, images=None, voice=None):
    """Answer the last user message into `placeholder`.

    Decides what the user wants:
      picture + question    -> analyze it
      picture + instruction -> edit it
      "create an image of"  -> generate it
      anything else         -> the normal chat agent
    Returns (text, is_error, output_images). The last message of `conv`
    must be the user's message that is being answered.
    """
    images = list(images or [])

    # "What is your name?" / "Who made you?" -> Pearl.AI by Muthuraj + his picture
    if not images and (
        is_identity_question(prompt)
        or is_founder_question(prompt, conv.get("messages", [])[:-1])
    ):
        reset_thread(conv)   # the agent's memory does not contain this turn
        photo = founder_image()
        return (
            _IDENTITY_REPLIES[identity_language(prompt)],
            False,
            [photo] if photo else [],
        )

    previous = None if images else _last_image(conv)

    intent = image_service.detect_intent(prompt, bool(images), previous is not None)
    if intent != "chat":
        return generate_image_reply(conv, prompt, placeholder, intent, images, previous)

    placeholder.markdown(render_thinking_html(), unsafe_allow_html=True)

    def paint_text(text):
        placeholder.markdown(
            render_message_html("assistant", text + " ▌"),
            unsafe_allow_html=True,
        )
        if voice is not None:
            voice.feed(text)      # speak each sentence as soon as it is written

    def paint_status(message):
        placeholder.markdown(render_thinking_html(message), unsafe_allow_html=True)

    # A chat whose history was rewritten (edit / try again / branch) has a
    # fresh, empty agent thread: replay what is on screen into it first.
    history = None
    if not conv.get("seeded", True):
        history = history_payload(conv["messages"][:-1])

    try:
        if st.session_state.session_docs:
            paint_status("Searching your documents&hellip;")

        # VOICE: simple questions get a quick answer from a small model (no
        # agent, no tools). Anything that needs the web or the visitor's
        # documents returns None here and goes to the full agent below.
        if voice is not None and not images and not st.session_state.session_docs:
            try:
                quick = voice_mode.fast_reply(
                    prompt,
                    history_payload(conv["messages"][:-1]),
                    paint_text,
                )
            except Exception as exc:
                print(f"[voice-mode] fast reply failed: {exc}")
                quick = None
            if quick:
                reset_thread(conv)   # the agent's memory does not contain this turn
                return quick, False, []

        agent_text = build_agent_prompt(prompt)
        if voice is not None:
            agent_text = voice_mode.agent_prompt(agent_text)

        reply = run_agent(
            agent_text,
            conv["thread_id"],
            on_text=paint_text,
            on_status=paint_status,
            allowed_docs=st.session_state.session_docs,
            history=history,
        )

        if not reply:
            reply = "No response could be generated for this request."

        conv["seeded"] = True
        return reply, False, []

    except Exception as exc:
        reset_thread(conv)  # the thread may be half-written: start clean next time
        return friendly_error(exc), True, []


def run_pending_generation(conv):
    """Answer the last user message (after an edit / try again / version switch)."""
    prompt = conv["messages"][-1].get("content", "")
    user_images = conv["messages"][-1].get("images") or []

    placeholder = st.empty()
    reply, is_error, out_images = generate_reply(
        conv, prompt, placeholder, images=user_images
    )

    placeholder.markdown(
        render_error_html(reply) if is_error else render_message_html("assistant", reply),
        unsafe_allow_html=True,
    )

    regen = conv.get("regen")
    if regen:
        # "Try again": keep earlier replies so ‹ 1/2 › can flip between them
        conv["messages"].append(
            make_assistant_message(
                reply,
                variants=regen["variants"] + [reply],
                ratings=regen["ratings"],
                msg_id=regen.get("id"),
                images=out_images,
                variant_images=regen.get("variant_images"),
            )
        )
    else:
        conv["messages"].append(make_assistant_message(reply, images=out_images))

    conv["regen"] = None
    conv["pending"] = False


# ============================================================
# DRAW THE CONVERSATION
#   (chat_container was reserved under the header above)
# ============================================================

new_submission = bool(prompt or attached_files)
empty_placeholder = None

with chat_container:

    if not active_conv["messages"]:
        empty_placeholder = st.empty()
        empty_placeholder.markdown(
            """
            <div class="pearl-empty">
              <div class="pearl-orb-hero"></div>
              <h3>Start a new conversation</h3>
              <div>Begin below with a question, a technical issue, or a request that requires current information.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        active_conv["pending"] = False

    else:
        render_history(st.session_state.active_id, active_conv)

        if active_conv.get("pending"):
            if active_conv["messages"][-1]["role"] == "user" and not new_submission:
                run_pending_generation(active_conv)
                st.rerun()
            else:
                active_conv["pending"] = False
                active_conv["regen"] = None


# ============================================================
# NEW MESSAGE FROM THE CHAT BOX
# ============================================================

# Snow game on an empty chat; quiet snowfall once the chatting starts
play_festive("game" if _greeting and not (prompt or attached_files) else "off")

if prompt or attached_files:

    active_conv["pending"] = False
    active_conv["regen"] = None
    st.session_state.editing = None

    # Auto-title this chat from its first message (or first file)
    if active_conv["title"] in ("New chat", "", None):
        title_source = prompt or (attached_files[0].name if attached_files else "")
        active_conv["title"] = make_title(title_source)

    with chat_container:

        if empty_placeholder is not None:
            empty_placeholder.empty()

        # Show the user's message straight away, with the files marked
        # "uploading" until they are saved.
        user_placeholder = st.empty()

        pending_chips = [
            {"name": f.name, "state": "pending", "note": "Uploading…"}
            for f in attached_files
        ]
        user_placeholder.markdown(
            render_message_html("user", prompt, pending_chips), unsafe_allow_html=True
        )

        doc_files, img_files = split_attachments(attached_files)

        file_results = ingest_files(doc_files) if doc_files else []
        image_dicts, image_errors = ingest_images(img_files) if img_files else ([], [])
        file_results = file_results + image_errors

        active_conv["messages"].append(
            make_user_message(prompt, file_results, images=image_dicts)
        )
        user_placeholder.markdown(
            render_message_html("user", prompt, file_results), unsafe_allow_html=True
        )
        for _n, _img in enumerate(image_dicts):
            show_sharp_image(_img["data"], _img.get("mime"), 300, f"sharp_new_{_n}")

        thinking_placeholder = st.empty()

        if not prompt and not image_dicts:
            # Files only, no question: confirm and wait for the next message
            added = [r["name"] for r in file_results if r["state"] == "ok"]
            if added:
                names = ", ".join(f"**{n}**" for n in added)
                bot_reply = (
                    f"I've added {names} to the knowledge base. "
                    "What would you like to know about it?"
                )
            else:
                bot_reply = (
                    "I couldn't add the attached file(s) - see the status above. "
                    "Please try again."
                )

            thinking_placeholder.markdown(
                render_message_html("assistant", bot_reply), unsafe_allow_html=True
            )
            active_conv["messages"].append(make_assistant_message(bot_reply))

        else:
            # Runs the deep agent in-process (no FastAPI). Each chat keeps
            # its own thread_id so separate chats keep separate memory.
            bot_reply, reply_failed, out_images = generate_reply(
                active_conv, prompt, thinking_placeholder,
                images=image_dicts, voice=_voice_stream,
            )

            thinking_placeholder.markdown(
                render_error_html(bot_reply)
                if reply_failed
                else render_message_html("assistant", bot_reply),
                unsafe_allow_html=True,
            )

            if _voice_stream is not None:
                # speak whatever is left, then keep the full answer so the
                # page can play it again after the redraw (the browser skips
                # what it has already said)
                st.session_state.voice_speak = _voice_stream.finish(
                    "Sorry, something went wrong. Please try again."
                    if reply_failed else bot_reply
                )
            active_conv["messages"].append(
                make_assistant_message(bot_reply, images=out_images)
            )

    # Redraw once so the sidebar chat title and the message toolbars update
    st.rerun()


st.markdown(
        """
        <div class="pearl-credit">
            <span class="pearl-credit-line">Crafted by <b>Muthuraj</b></span>
            <span class="pearl-credit-line">&nbsp;•&nbsp;© 2026  Pearl Chat AI &nbsp;•&nbsp;</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Voice mode: after the redraw, hand the finished answer to the page once
# more (safety net: anything not spoken yet is spoken now, the rest is skipped)
_voice_payload = st.session_state.pop("voice_speak", None)
if _voice_payload:
    _voice_push(_voice_payload)

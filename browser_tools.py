"""Browser camera input and Arabic speech output."""

import base64
import binascii
from html import escape
from pathlib import Path

import streamlit.components.v1 as components

record_video = components.declare_component(
    "silentvoice_camera", path=str(Path(__file__).with_name("camera_component"))
)


def decode_recording(value):
    try:
        mime, encoded = value["mime"], value["data"]
        if not isinstance(encoded, str) or len(encoded) > 20_000_000:
            raise ValueError
        suffix = {"video/webm": ".webm", "video/mp4": ".mp4"}[mime.split(";")[0]]
        return base64.b64decode(encoded, validate=True), suffix
    except (KeyError, TypeError, AttributeError, ValueError, binascii.Error) as error:
        raise ValueError("تعذّر قراءة التسجيل. سجّل مرة أخرى أو ارفع ملف فيديو.") from error


def speak_button(phrase):
    components.html(f"""
    <button id="speak" dir="rtl" data-phrase="{escape(phrase, quote=True)}">انطق العبارة</button>
    <span id="status" dir="rtl" role="status" style="color:#edf3fa"></span>
    <script>
    const button = document.getElementById("speak");
    const status = document.getElementById("status");
    button.onclick = () => {{
      if (!window.speechSynthesis) {{ status.textContent = "النطق غير مدعوم في المتصفح."; return; }}
      const voice = speechSynthesis.getVoices().find(v => /^ar([-_]|$)/i.test(v.lang));
      if (!voice) {{ status.textContent = "ثبّت صوتًا عربيًا في إعدادات جهازك للنطق."; return; }}
      const message = new SpeechSynthesisUtterance(button.dataset.phrase);
      message.voice = voice;
      message.lang = voice.lang;
      message.onerror = () => {{ status.textContent = "تعذّر نطق العبارة."; }};
      status.textContent = "";
      speechSynthesis.cancel();
      speechSynthesis.speak(message);
    }};
    </script>
    """, height=52)

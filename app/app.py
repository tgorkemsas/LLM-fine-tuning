"""Streamlit interface for the simulated smart light."""

import sys
from textwrap import dedent
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.data_preparation import TARGET_INTENTS
from src.inference import LightClassifier
from src.light_state import apply_intent, reset_light

DESCRIPTIONS = {
    "iot_hue_lighton": "Turn the light on",
    "iot_hue_lightoff": "Turn the light off",
    "iot_hue_lightdim": "Decrease brightness",
    "iot_hue_lightup": "Increase brightness",
}
EXAMPLES = {
    "Turn on": "Lambayı yakar mısın?",
    "Turn off": "Işığı kapat lütfen.",
    "Dim": "Parlaklığı biraz azalt.",
    "Brighten": "Işığın parlaklığını artır.",
}


@st.cache_resource
def get_classifier():
    return LightClassifier.load()


def light_svg(on: bool, brightness: int) -> str:
    """Draw a self-contained lamp whose glow follows stored brightness."""
    glow = brightness / 100 if on else 0
    bulb = "#ffe299" if on else "#778493"
    return dedent(f"""
    <div style="border-radius:20px;background:#182535;padding:12px;text-align:center">
    <svg viewBox="0 0 360 225" width="100%" role="img" aria-label="Virtual light {'on' if on else 'off'}">
      <defs>
        <radialGradient id="glow"><stop offset="0%" stop-color="#ffdf83" stop-opacity="{glow * .85}"/>
        <stop offset="100%" stop-color="#ffdf83" stop-opacity="0"/></radialGradient>
      </defs>
      <circle cx="180" cy="102" r="100" fill="url(#glow)"/>
      <path d="M180 12 V42" stroke="#a7b4c2" stroke-width="5"/>
      <path d="M139 43 Q180 31 221 43 L249 104 Q180 120 111 104 Z" fill="{bulb}" stroke="#b7a477" stroke-width="2"/>
      <ellipse cx="180" cy="104" rx="69" ry="10" fill="{bulb}" opacity=".8"/>
      <path d="M151 111 L162 173 H198 L209 111" fill="#b7c4d1" opacity=".75"/>
      <rect x="147" y="173" width="66" height="10" rx="5" fill="#8391a0"/>
      <ellipse cx="180" cy="194" rx="78" ry="8" fill="#0d1724" opacity=".6"/>
    </svg></div>""")


st.set_page_config(page_title="Smart Home Control", page_icon="💡", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2.4rem;}
.panel-kicker {font-size:.76rem;letter-spacing:.16em;font-weight:700;color:#687d91}
.panel-title {font-size:2.4rem;font-weight:700;letter-spacing:-.045em;line-height:1.2}
.panel-sub {color:#66788a;margin:.35rem 0 1.4rem}
</style>
<div class="panel-kicker">SMART HOME · CONTROL PANEL</div>
<div class="panel-title">Turkish Light Control</div>
<div class="panel-sub">One virtual light · DistilBERTurk intent recognition</div>
""", unsafe_allow_html=True)

if "light" not in st.session_state:
    st.session_state.light = reset_light()
if "history" not in st.session_state:
    st.session_state.history = []

left, right = st.columns([1, 1.2], gap="large")
with left:
    st.subheader("Virtual Light")
    state = st.session_state.light
    st.markdown(light_svg(state.on, state.brightness), unsafe_allow_html=True)
    status, level = st.columns(2)
    status.metric("Light status", "ON" if state.on else "OFF")
    level.metric("Stored brightness", f"{state.brightness}%")
    st.progress(state.brightness / 100, text="Stored brightness")
    if st.button("Reset light", width="stretch"):
        st.session_state.light = reset_light()
        st.session_state.pop("last_result", None)
        st.rerun()

with right:
    st.subheader("Command Input")
    with st.form("command_form"):
        command = st.text_input("Turkish command", placeholder="Örneğin: Işığı kapat lütfen")
        submitted = st.form_submit_button("Execute Command", type="primary", width="stretch")
    if submitted:
        if not command.strip():
            st.warning("Enter a Turkish command first.")
        else:
            try:
                with st.spinner("Classifying command..."):
                    prediction = get_classifier().predict(command)
                new_state, action = apply_intent(st.session_state.light, prediction.intent)
                st.session_state.light = new_state
                st.session_state.last_result = (prediction, action)
                st.session_state.history.insert(0, {
                    "Command": command, "Intent": prediction.intent,
                    "Confidence": f"{prediction.confidence:.1%}",
                    "Light": "ON" if new_state.on else "OFF",
                    "Brightness": f"{new_state.brightness}%",
                })
                st.rerun()
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
    with st.expander("Example Turkish commands"):
        for label, example in EXAMPLES.items():
            st.write(f"**{label}** · {example}")
    st.caption("Supports four light intents. Ambiguous or unsupported commands can still be assigned to one of them.")
    st.subheader("Model Prediction")
    if "last_result" in st.session_state:
        prediction, action = st.session_state.last_result
        st.write(f"**{DESCRIPTIONS[prediction.intent]}** · `{prediction.intent}`")
        st.metric("Prediction confidence", f"{prediction.confidence:.1%}")
        for label in TARGET_INTENTS:
            probability = prediction.probabilities[label]
            st.progress(probability, text=f"{DESCRIPTIONS[label]} · {probability:.1%}")
        st.info(action)
        st.caption("Softmax confidence is not a calibrated guarantee of correctness.")
    else:
        st.info("Execute a command to see the model prediction.")

st.divider()
st.subheader("Command History")
if st.session_state.history:
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
else:
    st.caption("Commands executed in this session will appear here.")

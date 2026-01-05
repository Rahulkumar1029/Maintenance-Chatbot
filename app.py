import streamlit as st
from src.pipeline import ask
import time

st.set_page_config(page_title="Maintenance-Bot", page_icon="🤖", layout="wide")

# ---------------------------
# Session state
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_user_input" not in st.session_state:
    st.session_state.pending_user_input = None
if "awaiting_response" not in st.session_state:
    st.session_state.awaiting_response = False

# ---------------------------
# Title and Clear button
# ---------------------------
st.markdown("<h1>🤖 Maintenance-Bot</h1>", unsafe_allow_html=True)
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.pending_user_input = None
    st.session_state.awaiting_response = False

# ---------------------------
# Display chat messages
# ---------------------------
st.markdown('<div class="chat-container" id="chat-container">', unsafe_allow_html=True)
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-box"><div class="user-msg">{msg["content"]}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-box"><div class="ai-msg">{msg["content"]}</div></div>', unsafe_allow_html=True)

if st.session_state.awaiting_response:
    st.markdown('<div class="chat-box"><div class="ai-typing"><em>AI is typing…</em></div></div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------
# Process pending user input
# ---------------------------
if st.session_state.pending_user_input:
    time.sleep(0.3)
    response = ask(st.session_state.pending_user_input)
    st.session_state.messages.append({"role": "ai", "content": response})
    st.session_state.awaiting_response = False
    st.session_state.pending_user_input = None

# ---------------------------
# Submit handler
# ---------------------------
def submit_message():
    text = st.session_state.user_input
    if text.strip():
        st.session_state.messages.append({"role": "user", "content": text})
        st.session_state.pending_user_input = text
        st.session_state.awaiting_response = True
    st.session_state.user_input = ""

# ---------------------------
# Custom CSS for fixed input and arrow button
# ---------------------------
st.markdown("""
<style>
/* Chat container */
.chat-container {
    max-width: 760px;
    margin: 80px auto 120px auto;
    height: calc(100vh - 160px);
    overflow-y: auto;
}

/* Chat bubbles */
.chat-box { margin: 8px 0; }
.user-msg { align-self: flex-end; background: #3b3b3b; color: white; padding: 12px 16px; border-radius: 18px; max-width: 75%; font-size: 16px; line-height: 1.4; }
.ai-msg { align-self: flex-start; background: transparent; color: white; padding: 12px 16px; max-width: 75%; font-size: 16px; line-height: 1.4; }
.ai-typing { color: white; font-style: italic; padding: 12px 16px; }

/* Fixed input container */
div[data-testid="stTextInput"] {
    position: fixed !important;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%);
    width: 600px !important;
    background: rgba(30,30,30,0.85) !important;
    border-radius: 30px !important;
    padding: 10px 50px 10px 20px !important;
}

/* Input field */
div[data-testid="stTextInput"] input {
    background: transparent !important;
    color: white !important;
    border: none !important;
    width: 100% !important;
    font-size: 16px !important;
    outline: none !important;
}

/* Send button inside the box */
.send-btn {
    position: absolute;
    right: 12px;
    top: 50%;
    transform: translateY(-50%);
    width: 40px;
    height: 40px;
    border-radius: 50%;
    border: none;
    background: #4CAF50;
    display: flex;
    justify-content: center;
    align-items: center;
    cursor: pointer;
}
.send-btn:hover { background: #43a047; }
.send-btn svg { width: 20px; height: 20px; fill: white; }
</style>

<div style="position:fixed; bottom:20px; left:50%; transform:translateX(-50%); z-index:999;">
    <button class="send-btn" onclick="document.querySelector('input[data-testid=stTextInput]').dispatchEvent(new KeyboardEvent('keydown', {'key':'Enter', 'bubbles':true}))">
        <svg viewBox="0 0 24 24">
            <path d="M2 21l21-9L2 3v7l15 2-15 2z"/>
        </svg>
    </button>
</div>
""", unsafe_allow_html=True)

# ---------------------------
# The actual Streamlit input
# ---------------------------
st.text_input(
    "Ask something...",
    key="user_input",
    placeholder="Type your message...",
    label_visibility="collapsed",
    on_change=submit_message
)

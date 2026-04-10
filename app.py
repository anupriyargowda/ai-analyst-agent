import streamlit as st
import pandas as pd
import tempfile
import os
from agent import create_agent, ask_agent_with_memory

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="🤖",
    layout="wide",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

/* Header */
.hero-header {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a0a2e 50%, #0a1628 100%);
    border: 1px solid #2a2a4a;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.3rem 0;
}
.hero-subtitle {
    color: #6b7280;
    font-size: 0.95rem;
    margin: 0;
}

/* Chat container */
.chat-container {
    background: #0f0f1a;
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 0.8rem;
    max-height: 480px;
    overflow-y: auto;
}

/* Messages */
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 1rem;
}
.msg-user .bubble {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    padding: 0.75rem 1.1rem;
    border-radius: 18px 18px 4px 18px;
    max-width: 75%;
    font-size: 0.92rem;
    line-height: 1.5;
}
.msg-agent {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 1rem;
    gap: 0.6rem;
    align-items: flex-start;
}
.agent-avatar {
    width: 32px;
    height: 32px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    flex-shrink: 0;
}
.msg-agent .bubble {
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    color: #d1d5db;
    padding: 0.75rem 1.1rem;
    border-radius: 4px 18px 18px 18px;
    max-width: 75%;
    font-size: 0.92rem;
    line-height: 1.6;
    font-family: 'Space Grotesk', sans-serif;
}

/* Dataset preview */
.dataset-card {
    background: #0f0f1a;
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}
.dataset-title {
    font-size: 0.8rem;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
}
.stat-badge {
    display: inline-block;
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    color: #a78bfa;
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    margin-right: 0.4rem;
    margin-bottom: 0.4rem;
}

/* Suggestion chips */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 1rem;
}
.chip {
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    color: #9ca3af;
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-size: 0.8rem;
    cursor: pointer;
    transition: all 0.2s;
}
.chip:hover {
    border-color: #6366f1;
    color: #a78bfa;
}

/* Streamlit overrides */
.stTextInput > div > div > input {
    background: #1a1a2e !important;
    border: 1px solid #2a2a4a !important;
    border-radius: 10px !important;
    color: #e8e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-weight: 600 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.85 !important;
}
.stFileUploader {
    background: #0f0f1a !important;
    border: 1px dashed #2a2a4a !important;
    border-radius: 12px !important;
}
div[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}
.stSpinner > div {
    border-top-color: #6366f1 !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "filepath" not in st.session_state:
    st.session_state.filepath = None
if "df" not in st.session_state:
    st.session_state.df = None
if "agent" not in st.session_state:
    st.session_state.agent = None

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <p class="hero-title">🤖 AI Data Analyst Agent</p>
    <p class="hero-subtitle">Upload any CSV and have a conversation with your data — powered by LLM + memory</p>
</div>
""", unsafe_allow_html=True)

# ─── Layout ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 2], gap="large")

# ─── LEFT: Upload + Dataset Info ───────────────────────────────────────────────
with left_col:
    st.markdown("#### 📂 Dataset")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], label_visibility="collapsed")

    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(uploaded_file.read())
            st.session_state.filepath = tmp.name

        df = pd.read_csv(st.session_state.filepath)
        st.session_state.df = df

        if st.session_state.agent is None:
            with st.spinner("Initializing agent..."):
                st.session_state.agent = create_agent()  # returns (llm_with_tools, tools)

        # Dataset stats
        st.markdown(f"""
        <div class="dataset-card">
            <div class="dataset-title">Dataset Overview</div>
            <span class="stat-badge">📊 {df.shape[0]} rows</span>
            <span class="stat-badge">🗂 {df.shape[1]} cols</span>
            <span class="stat-badge">🔢 {df.select_dtypes(include='number').shape[1]} numeric</span>
            <span class="stat-badge">❓ {df.isnull().sum().sum()} nulls</span>
        </div>
        """, unsafe_allow_html=True)

        # Column list
        with st.expander("📋 Columns"):
            for col in df.columns:
                dtype = str(df[col].dtype)
                color = "#34d399" if "float" in dtype or "int" in dtype else "#60a5fa"
                st.markdown(f"<span style='color:{color};font-family:JetBrains Mono,monospace;font-size:0.82rem'>{col}</span> <span style='color:#4b5563;font-size:0.75rem'>({dtype})</span>", unsafe_allow_html=True)

        # Data preview
        with st.expander("👀 Preview"):
            st.dataframe(df.head(5), use_container_width=True)

        # Clear chat
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()

    else:
        st.markdown("""
        <div style="color:#4b5563;font-size:0.88rem;padding:1rem;text-align:center;border:1px dashed #1e1e3a;border-radius:10px">
            Upload a CSV file to get started
        </div>
        """, unsafe_allow_html=True)

# ─── RIGHT: Chat Interface ──────────────────────────────────────────────────────
with right_col:
    st.markdown("#### 💬 Chat with your Data")

    # Suggestion chips
    suggestions = [
        "Summarize this dataset",
        "Any missing values?",
        "What are the key trends?",
        "Show correlation insights",
        "What's the data distribution?"
    ]
    st.markdown('<div class="chip-row">' +
        ''.join([f'<span class="chip">💡 {s}</span>' for s in suggestions]) +
        '</div>', unsafe_allow_html=True)

    # Chat history display
    chat_html = '<div class="chat-container">'
    if not st.session_state.messages:
        chat_html += '<div style="color:#374151;text-align:center;padding:2rem;font-size:0.9rem">Upload a dataset and ask your first question ✨</div>'
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_html += f'<div class="msg-user"><div class="bubble">{msg["content"]}</div></div>'
        else:
            chat_html += f'<div class="msg-agent"><div class="agent-avatar">🤖</div><div class="bubble">{msg["content"]}</div></div>'
    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

    # Input area
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "Ask anything...",
            placeholder="e.g. What are the top 3 insights from this data?",
            label_visibility="collapsed",
            key="user_input"
        )
    with col_btn:
        send = st.button("Send →")

    # Handle send
    if send and user_input:
        if not st.session_state.filepath:
            st.warning("⚠️ Please upload a CSV file first.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})

            with st.spinner("Thinking..."):
                response = ask_agent_with_memory(
    st.session_state.agent,
    filepath=st.session_state.filepath,
    question=user_input,
    chat_history=st.session_state.chat_history
)

            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.chat_history.append((user_input, response))
            st.rerun()

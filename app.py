import streamlit as st
import pandas as pd
from pipeline import verify_claim, load_claims, chat_followup

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RumorExplain",
    page_icon="🔍",
    layout="centered"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0e0e11;
    color: #f0f0f0;
}
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }
.block-container { padding-top: 2.5rem; max-width: 820px; }

/* hero */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem; font-weight: 800; letter-spacing: -1px; line-height: 1.1;
    background: linear-gradient(135deg, #e0e0e0 0%, #888 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}
.hero-sub { color: #666; font-size: 0.95rem; margin-bottom: 2rem; }

/* verdict cards */
.verdict-fake {
    background: linear-gradient(135deg, #2a0a0a, #1a0000);
    border: 1px solid #ff4444; border-radius: 12px;
    padding: 1.25rem 1.5rem; margin: 1rem 0;
}
.verdict-real {
    background: linear-gradient(135deg, #0a1a0a, #001200);
    border: 1px solid #44cc44; border-radius: 12px;
    padding: 1.25rem 1.5rem; margin: 1rem 0;
}
.verdict-label-fake { font-family:'Syne',sans-serif; font-size:1.6rem; font-weight:800; color:#ff4444; letter-spacing:2px; }
.verdict-label-real { font-family:'Syne',sans-serif; font-size:1.6rem; font-weight:800; color:#44cc44; letter-spacing:2px; }
.explanation-text { margin-top: 0.5rem; color: #ccc; line-height: 1.6; }

/* evidence boxes */
.evidence-box {
    background: #16161a; border: 1px solid #2a2a2a;
    border-radius: 10px; padding: 1rem 1.25rem; margin-top: 0.75rem;
}
.evidence-title { font-family:'Syne',sans-serif; font-size:0.7rem; letter-spacing:2px; text-transform:uppercase; margin-bottom:0.6rem; }
.evidence-title-db  { color: #5588ff; }
.evidence-title-web { color: #ff9944; }
.evidence-item { color:#aaa; font-size:0.88rem; padding:0.35rem 0; border-bottom:1px solid #1f1f1f; line-height:1.4; }
.evidence-item:last-child { border-bottom: none; }

/* propagation panel */
.prop-panel {
    background: #111118; border: 1px solid #2a2044;
    border-radius: 12px; padding: 1.25rem 1.5rem; margin-top: 1rem;
}
.prop-title {
    font-family: 'Syne', sans-serif; font-size: 0.75rem;
    letter-spacing: 2px; text-transform: uppercase;
    color: #aa88ff; margin-bottom: 1rem;
}
.prop-stat {
    display: inline-block; background: #1a1530; border: 1px solid #3a2a66;
    border-radius: 8px; padding: 0.5rem 0.9rem; margin: 0.25rem;
    text-align: center;
}
.prop-stat-num { font-family:'Syne',sans-serif; font-size:1.4rem; font-weight:800; color:#bb99ff; }
.prop-stat-label { font-size:0.72rem; color:#777; display:block; margin-top:0.1rem; }
.prop-bar-outer { background:#1a1530; border-radius:6px; height:10px; margin:0.2rem 0 0.6rem 0; overflow:hidden; }
.prop-bar-inner { background: linear-gradient(90deg, #6633cc, #bb99ff); height:100%; border-radius:6px; }

/* psychology panel */
.psych-panel {
    background: #111a18; border: 1px solid #1a4a3a;
    border-radius: 12px; padding: 1.25rem 1.5rem; margin-top: 1rem;
}
.psych-title {
    font-family: 'Syne', sans-serif; font-size: 0.75rem;
    letter-spacing: 2px; text-transform: uppercase;
    color: #44ccaa; margin-bottom: 0.75rem;
}
.psych-text { color: #aaddcc; line-height: 1.65; font-size: 0.92rem; }

/* chat */
.chat-bubble-user {
    background: #1e1e2a; border: 1px solid #2e2e44;
    border-radius: 12px 12px 4px 12px; padding: 0.7rem 1rem;
    margin: 0.5rem 0; color: #ddd; font-size: 0.9rem;
    max-width: 85%; margin-left: auto; text-align: right;
}
.chat-bubble-ai {
    background: #111118; border: 1px solid #222233;
    border-radius: 12px 12px 12px 4px; padding: 0.7rem 1rem;
    margin: 0.5rem 0; color: #bbb; font-size: 0.9rem;
    max-width: 88%;
}
.chat-wrap { max-height: 380px; overflow-y: auto; padding: 0.5rem 0; }

/* tabs */
.section-tab {
    display: inline-block; font-family:'Syne',sans-serif;
    font-size:0.7rem; letter-spacing:1.5px; text-transform:uppercase;
    padding:0.3rem 0.8rem; border-radius:6px; margin-right:0.4rem;
    border:1px solid #2e2e3e; color:#888; cursor:default;
}
.section-tab-active { background:#1e1e2a; border-color:#4444aa; color:#aabbff; }

/* misc */
textarea { background-color:#16161a !important; color:#f0f0f0 !important; border:1px solid #2e2e2e !important; border-radius:8px !important; }
div.stButton > button {
    background:#f0f0f0; color:#0e0e11; font-family:'Syne',sans-serif;
    font-weight:700; border:none; border-radius:8px;
    padding:0.6rem 2rem; font-size:1rem; width:100%; transition:opacity 0.2s;
}
div.stButton > button:hover { opacity:0.85; color:#0e0e11; }
div[data-testid="column"] div.stButton > button {
    background:#1e1e24; color:#aaa; border:1px solid #2e2e2e;
    font-size:0.8rem; padding:0.4rem 0.75rem; width:100%;
}
.divider { border:none; border-top:1px solid #1e1e1e; margin:1.5rem 0; }
.source-tag { display:inline-block; font-size:0.65rem; font-family:'Syne',sans-serif; letter-spacing:1px; text-transform:uppercase; padding:0.15rem 0.5rem; border-radius:4px; margin-bottom:0.5rem; }
.tag-db  { background:#1a2244; color:#5588ff; border:1px solid #2233aa; }
.tag-web { background:#2a1a00; color:#ff9944; border:1px solid #aa5500; }
.no-prop-note { color:#444; font-size:0.82rem; font-style:italic; padding:0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ── session state ──────────────────────────────────────────────────────────────
if "result"        not in st.session_state: st.session_state["result"]        = None
if "chat_history"  not in st.session_state: st.session_state["chat_history"]  = []
if "claim_input"   not in st.session_state: st.session_state["claim_input"]   = ""
if "chat_pending"  not in st.session_state: st.session_state["chat_pending"]  = ""

# ── header ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">RumorExplain</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">'
    'Hybrid RAG · FakeNewsNet + LIAR-2 + Live Web · '
    'Propagation Analysis · Conversational Follow-up · Groq Llama3'
    '</div>',
    unsafe_allow_html=True
)

# ── sample claims ──────────────────────────────────────────────────────────────
SAMPLE_CLAIMS = [
    "The COVID-19 vaccine contains microchips to track people",
    "NASA confirms alien signal detected from deep space",
    "5G towers cause cancer and spread viruses",
    "Drinking bleach cures COVID-19",
    "The moon landing was staged by Hollywood",
]

st.markdown("**Try a sample claim:**")
cols = st.columns(len(SAMPLE_CLAIMS))
for i, sample in enumerate(SAMPLE_CLAIMS):
    with cols[i]:
        label = sample[:22] + "…" if len(sample) > 22 else sample
        if st.button(label, key=f"sample_{i}"):
            st.session_state["claim_input"] = sample
            st.session_state["result"]       = None
            st.session_state["chat_history"] = []

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── input ──────────────────────────────────────────────────────────────────────
claim_text = st.text_area(
    "Enter a news claim to verify:",
    value=st.session_state.get("claim_input", ""),
    placeholder="e.g. Scientists discover a cure for cancer using coffee",
    height=90,
    key="claim_input"
)

verify_btn = st.button("🔍  Verify Claim")

# ── verify ─────────────────────────────────────────────────────────────────────
if verify_btn:
    claim = claim_text.strip()
    if not claim:
        st.warning("Please enter a claim first.")
    else:
        st.session_state["chat_history"] = []
        with st.spinner("Retrieving evidence · Analysing with Llama3 · Generating psychological insights..."):
            result = verify_claim(claim)
            result["claim"] = claim
            st.session_state["result"] = result

# ── display result ─────────────────────────────────────────────────────────────
result = st.session_state.get("result")
if result:
    verdict     = result["verdict"]
    explanation = result["explanation"]
    faiss_ev    = result["faiss_evidence"]
    web_ev      = result["web_evidence"]
    prop        = result.get("propagation")
    psych       = result.get("psych_explanation", "")
    has_prop    = result.get("has_propagation", False)

    # ── verdict card ────────────────────────────────────────────────────────────
    card_class  = "verdict-fake" if verdict == "FAKE" else "verdict-real"
    label_class = "verdict-label-fake" if verdict == "FAKE" else "verdict-label-real"
    icon        = "✗" if verdict == "FAKE" else "✓"

    st.markdown(f"""
    <div class="{card_class}">
        <div class="{label_class}">{icon} {verdict}</div>
        <div class="explanation-text">{explanation}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── evidence — two columns ──────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        faiss_items = "".join(
            f'<div class="evidence-item">📰 {e}</div>' for e in faiss_ev
        ) if faiss_ev else '<div class="evidence-item" style="color:#444">None retrieved</div>'
        st.markdown(f"""
        <div class="evidence-box">
            <div class="source-tag tag-db">🗄 FakeNewsNet + LIAR-2</div>
            <div class="evidence-title evidence-title-db">Dataset Evidence</div>
            {faiss_items}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        web_items = "".join(
            f'<div class="evidence-item">🌐 {e}</div>' for e in web_ev
        ) if web_ev else '<div class="evidence-item" style="color:#444">None retrieved</div>'
        st.markdown(f"""
        <div class="evidence-box">
            <div class="source-tag tag-web">🔎 Live Web Search</div>
            <div class="evidence-title evidence-title-web">Web Evidence</div>
            {web_items}
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── OPTION 1: propagation analysis ─────────────────────────────────────────
    if has_prop and prop:
        total    = prop["total_responses"]
        retweets = prop["retweets"]
        users    = prop["unique_users"]
        hours    = prop["spread_hours"]
        depth    = prop["max_depth"]
        buckets  = prop["depth_buckets"]
        max_b    = max(buckets.values()) if buckets else 1

        def bar_pct(v): return int(v / max_b * 100) if max_b else 0

        # build stats HTML
        stats_html = (
            f'<span class="prop-stat"><span class="prop-stat-num">{total}</span><span class="prop-stat-label">Total Responses</span></span>'
            f'<span class="prop-stat"><span class="prop-stat-num">{retweets}</span><span class="prop-stat-label">Re-shares</span></span>'
            f'<span class="prop-stat"><span class="prop-stat-num">{users}</span><span class="prop-stat-label">Unique Users</span></span>'
            f'<span class="prop-stat"><span class="prop-stat-num">{hours}h</span><span class="prop-stat-label">Spread Duration</span></span>'
            f'<span class="prop-stat"><span class="prop-stat-num">{depth}</span><span class="prop-stat-label">Max Reply Depth</span></span>'
        )

        # build timeline bars HTML
        bars_html = ""
        for bucket_label, bucket_val in buckets.items():
            pct = bar_pct(bucket_val)
            bars_html += (
                '<div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:0.35rem;">'
                f'<div style="font-size:0.75rem;color:#666;width:48px;flex-shrink:0;">{bucket_label}</div>'
                '<div class="prop-bar-outer" style="flex:1;">'
                f'<div class="prop-bar-inner" style="width:{pct}%;"></div>'
                '</div>'
                f'<div style="font-size:0.75rem;color:#aa88ff;width:28px;text-align:right;">{bucket_val}</div>'
                '</div>'
            )

        st.markdown(
            '<div class="prop-panel">'
            '<div class="prop-title">📡 Rumor Propagation on Twitter (Real Data · Twitter15)</div>'
            f'<div>{stats_html}</div>'
            '<div style="margin-top:1rem;">'
            '<div style="font-size:0.72rem;color:#666;letter-spacing:1px;text-transform:uppercase;margin-bottom:0.4rem;">Response Timeline</div>'
            + bars_html +
            '</div></div>',
            unsafe_allow_html=True
        )
    else:
        tweet_id_found = result.get("tweet_id")
        if tweet_id_found:
            st.markdown(
                f'<div class="no-prop-note">📡 This claim was found in the Twitter15 dataset '
                f'(tweet ID: {tweet_id_found}), but its propagation tree file is not available '
                'in the current dataset version.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="no-prop-note">📡 Propagation data is only available for claims '
                'in the Twitter15 dataset. This claim was not found in that dataset.</div>',
                unsafe_allow_html=True
            )

    # ── OPTION 1: psychological explanation ────────────────────────────────────
    if psych:
        st.markdown(f"""
        <div class="psych-panel">
            <div class="psych-title">🧠 Why People Believe This</div>
            <div class="psych-text">{psych}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── OPTION 2: conversational follow-up ─────────────────────────────────────
    st.markdown("### 💬 Ask Follow-up Questions")
    st.markdown(
        '<div style="color:#555;font-size:0.85rem;margin-bottom:0.75rem;">'
        'The AI has full context of the verdict, evidence, propagation, and psychology. '
        'Ask anything about this claim.'
        '</div>',
        unsafe_allow_html=True
    )

    # Chat history display
    chat_history = st.session_state["chat_history"]
    if chat_history:
        chat_html = '<div class="chat-wrap">'
        for msg in chat_history:
            if msg["role"] == "user":
                chat_html += f'<div class="chat-bubble-user">🧑 {msg["content"]}</div>'
            else:
                chat_html += f'<div class="chat-bubble-ai">🤖 {msg["content"]}</div>'
        chat_html += "</div>"
        st.markdown(chat_html, unsafe_allow_html=True)

    # Suggested follow-ups
    followup_suggestions = [
        "Why is this FAKE?",
        "What sources confirm this?",
        "How fast did it spread?",
        "What bias makes people believe this?",
        "Is there any truth in it?",
    ]
    st.markdown("**Quick questions:**")
    fcols = st.columns(len(followup_suggestions))
    for i, fq in enumerate(followup_suggestions):
        with fcols[i]:
            if st.button(fq, key=f"fq_{i}"):
                st.session_state["chat_pending"] = fq
                st.rerun()

    # Input — value driven entirely by session state, no widget key
    user_q = st.text_input(
        "Your question:",
        value=st.session_state.get("chat_pending", ""),
        placeholder="e.g. What specific evidence contradicts this claim?",
    )
    # Keep chat_pending in sync with whatever the user types
    st.session_state["chat_pending"] = user_q

    ask_btn = st.button("➤  Ask")

    if ask_btn and user_q.strip():
        q = user_q.strip()
        chat_history.append({"role": "user", "content": q})

        with st.spinner("Thinking..."):
            answer = chat_followup(
                messages=chat_history,
                context=result
            )

        chat_history.append({"role": "assistant", "content": answer})
        st.session_state["chat_history"] = chat_history
        st.session_state["chat_pending"] = ""
        st.rerun()

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── browse dataset ─────────────────────────────────────────────────────────────
with st.expander("📂  Browse Twitter15 Claims Dataset"):
    try:
        df = load_claims()
        col1, col2 = st.columns([3, 1])
        with col1:
            search = st.text_input("Search claims:", placeholder="Type to filter...")
        with col2:
            label_filter = st.selectbox("Label", ["all", "fake", "real"])

        filtered = df.copy()
        if search:
            filtered = filtered[filtered["claim"].str.contains(search, case=False, na=False)]
        if label_filter != "all":
            filtered = filtered[filtered["label"] == label_filter]

        st.dataframe(
            filtered[["tweet_id", "claim", "label"]].head(50),
            use_container_width=True, hide_index=True
        )
        st.caption(f"Showing {min(50, len(filtered))} of {len(filtered)} claims · "
                   f"Propagation data available for {len(filtered[filtered['tweet_id'].astype(str).isin([str(x) for x in filtered['tweet_id']])])} claims")

        # Click to verify from dataset
        st.markdown("**Paste a claim from above and click Verify Claim**")
    except Exception as e:
        st.info(f"claims.csv not found. Run `python pipeline.py` first.\n\n`{e}`")

# ── footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#333; font-size:0.78rem; margin-top:2rem;">
    RumorExplain · Niharika Pabelkar & C Janveetha Reddy · PES University
</div>
""", unsafe_allow_html=True)
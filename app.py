"""
Chatbot Informasi UAJY - Streamlit App
Menggunakan data uajy_all.csv + Qwen2.5-0.5B-Instruct + LoRA Adapter (final_lora)

Struktur folder:
    project/
    ├── streamlit_uajy_app.py
    ├── uajy_all.csv
    ├── uajy_train.jsonl
    ├── uajy_val.jsonl
    ├── uajy_test.jsonl
    └── final_lora/
        ├── final_adapter/
        └── checkpoint-500/

Jalankan dengan:
    streamlit run streamlit_uajy_app.py
"""

import streamlit as st
import os
import json
import time
import pandas as pd

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chatbot Informasi UAJY",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── STYLING ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stDeployButton {display:none;}
.stApp { background: #FAFAFA; }

/* ── Sidebar ── */
[data-testid="stSidebar"] { background: #1A1D2E !important; border-right: 1px solid #2D3150; }
[data-testid="stSidebar"] * { color: #E8EAFF !important; }
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #A8B4FF !important; font-size: 0.74rem !important;
    text-transform: uppercase; letter-spacing: 0.12em; font-weight: 700; margin-top: 1.5rem;
}
.sidebar-metric {
    background: rgba(108,99,255,0.15); border: 1px solid rgba(108,99,255,0.3);
    border-radius: 12px; padding: 14px 16px; margin: 8px 0;
}
.sidebar-metric .label { font-size: 0.7rem; color: #8B92C9 !important; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; }
.sidebar-metric .value { font-size: 2.2rem; font-weight: 800; color: #FFFFFF !important; line-height: 1.1; }
.sidebar-metric .sub { font-size: 0.78rem; color: #8B92C9 !important; margin-top: 6px; line-height: 1.7; }

/* ── Header ── */
.main-title { font-size: 2.2rem; font-weight: 800; color: #1A1D2E; line-height: 1.1; }
.main-subtitle { font-size: 0.9rem; color: #6B7280; max-width: 780px; line-height: 1.6; margin-bottom: 24px; }
.main-subtitle code, .inline-code {
    background: #EEF2FF; color: #6C63FF; padding: 2px 7px;
    border-radius: 5px; font-family: 'JetBrains Mono', monospace; font-size: 0.84em;
}
.section-header { font-size: 1.2rem; font-weight: 700; color: #1A1D2E; margin: 24px 0 6px 0; }

/* ── Chat ── */
.chat-container {
    background: white; border-radius: 14px; border: 1px solid #E5E7EB;
    padding: 18px; min-height: 180px; max-height: 460px; overflow-y: auto;
    margin-bottom: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.04);
}
.chat-bubble { display: flex; gap: 10px; margin-bottom: 14px; align-items: flex-start; }
.chat-bubble.user { flex-direction: row-reverse; }
.bubble-content { max-width: 78%; padding: 11px 15px; border-radius: 14px; font-size: 0.9rem; line-height: 1.6; }
.bubble-content.user { background: #6C63FF; color: white; border-bottom-right-radius: 3px; }
.bubble-content.bot  { background: #F3F4F6; color: #1A1D2E; border-bottom-left-radius: 3px; }
.bubble-avatar { width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.9rem; flex-shrink: 0; }
.bubble-avatar.user { background: #6C63FF; }
.bubble-avatar.bot  { background: #E8EAFF; }

/* ── Buttons ── */
.stButton > button {
    background: #6C63FF !important; color: white !important; border: none !important;
    border-radius: 9px !important; font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important; font-size: 0.88rem !important; padding: 9px 22px !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover { background: #5A52E0 !important; transform: translateY(-1px) !important; box-shadow: 0 4px 14px rgba(108,99,255,0.32) !important; }

/* ── Input ── */
.stTextArea textarea {
    border: 1.5px solid #E5E7EB !important; border-radius: 11px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important; font-size: 0.9rem !important;
    color: #1A1D2E !important; background: white !important;
}
.stTextArea textarea:focus { border-color: #6C63FF !important; box-shadow: 0 0 0 3px rgba(108,99,255,0.1) !important; }

/* ── FAQ card ── */
.faq-card {
    background: white; border: 1px solid #E5E7EB; border-radius: 13px;
    padding: 15px 18px; margin-bottom: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.03);
}
.faq-q { font-weight: 600; color: #1A1D2E; font-size: 0.9rem; margin-bottom: 5px; }
.faq-a { color: #6B7280; font-size: 0.84rem; line-height: 1.55; margin-bottom: 7px; }
.faq-meta { font-size: 0.73rem; color: #9CA3AF; }
.faq-tag { display: inline-block; background: #EEF2FF; color: #6C63FF; font-size: 0.71rem; font-weight: 600; padding: 2px 8px; border-radius: 20px; }

/* ── Insight card ── */
.insight-card {
    background: linear-gradient(135deg, #6C63FF 0%, #8B5CF6 100%);
    border-radius: 16px; padding: 22px 24px; color: white; margin-bottom: 16px;
    box-shadow: 0 8px 24px rgba(108,99,255,0.28);
}
.insight-cat  { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 700; opacity: 0.75; margin-bottom: 9px; }
.insight-q    { font-size: 1rem; font-weight: 700; line-height: 1.4; margin-bottom: 10px; }
.insight-a    { font-size: 0.87rem; line-height: 1.6; opacity: 0.92; }

/* ── Footer / info ── */
.info-box {
    background: #EEF2FF; border: 1px solid #C7D2FE; border-radius: 11px;
    padding: 13px 17px; font-size: 0.84rem; color: #3730A3; line-height: 1.6;
}
.info-box code { background: #C7D2FE; color: #312E81; padding: 2px 5px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.86em; }

hr { border-color: #E5E7EB !important; margin: 24px 0 !important; }
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #D1D5DB; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ─── PATHS ────────────────────────────────────────────────────────────────────
CSV_PATH        = "uajy_all.csv"
LORA_ROOT       = "final_lora"
ADAPTER_PATH    = os.path.join(LORA_ROOT, "final_adapter")
CHECKPOINT_PATH = os.path.join(LORA_ROOT, "checkpoint-500")
TRAINER_STATE   = os.path.join(CHECKPOINT_PATH, "trainer_state.json")


# ─── LOAD DATA ────────────────────────────────────────────────────────────────
@st.cache_data
def load_csv():
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return None

@st.cache_data
def load_trainer_state():
    if os.path.exists(TRAINER_STATE):
        with open(TRAINER_STATE) as f:
            return json.load(f)
    return None

df_all        = load_csv()
trainer_state = load_trainer_state()
adapter_exists = os.path.exists(os.path.join(ADAPTER_PATH, "adapter_config.json"))


# ─── MODEL LOADING ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        with open(os.path.join(ADAPTER_PATH, "adapter_config.json")) as f:
            cfg = json.load(f)
        base_model_name = cfg["base_model_name_or_path"]
        tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16,
            trust_remote_code=True,
        ).to(device)
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        model.eval()
        return model, tokenizer, device, base_model_name, None
    except Exception as e:
        return None, None, None, None, str(e)

def generate_answer(model, tokenizer, device, question: str) -> str:
    import torch
    messages = [
        {"role": "system", "content": "Kamu adalah asisten informasi kampus Universitas Atma Jaya Yogyakarta (UAJY). Jawab pertanyaan mahasiswa dengan jelas, ramah, dan akurat dalam Bahasa Indonesia."},
        {"role": "user",   "content": question},
    ]
    text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=256, do_sample=True,
            temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ─── CSV-based answer search ──────────────────────────────────────────────────
def search_csv_answer(question: str) -> str:
    """Cari jawaban terbaik dari dataset CSV pakai simple keyword matching."""
    if df_all is None:
        return "Dataset tidak tersedia."
    q = question.lower()
    words = [w for w in q.split() if len(w) > 3]
    best_row, best_score = None, 0
    for _, row in df_all.iterrows():
        row_q = str(row["user"]).lower()
        score = sum(1 for w in words if w in row_q)
        if score > best_score:
            best_score, best_row = score, row
    if best_row is not None and best_score > 0:
        return str(best_row["assistant"])
    return ("Maaf, saya tidak menemukan jawaban yang sesuai untuk pertanyaan ini. "
            "Coba aktifkan model LLM atau kunjungi https://www.uajy.ac.id untuk info lebih lengkap.")


# ─── SESSION STATE ────────────────────────────────────────────────────────────
if "chat_history"  not in st.session_state: st.session_state.chat_history  = []
if "mode"          not in st.session_state: st.session_state.mode          = "Chat Demo"
if "insight_idx"   not in st.session_state: st.session_state.insight_idx   = 0


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Data UAJY")
    n_train = len(df_all[df_all["split"] == "train"]) if df_all is not None else 4000
    n_val   = len(df_all[df_all["split"] == "val"])   if df_all is not None else 500
    n_test  = len(df_all[df_all["split"] == "test"])  if df_all is not None else 500
    total   = n_train + n_val + n_test
    st.markdown(f"""
    <div class="sidebar-metric">
        <div class="label">Total contoh</div>
        <div class="value">{total:,}</div>
        <div class="sub">
            • Train: {n_train:,}<br>
            &nbsp;&nbsp;- Validation: {n_val:,}<br>
            &nbsp;&nbsp;- Test: {n_test:,}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🤖 Model")
    if adapter_exists:
        with open(os.path.join(ADAPTER_PATH, "adapter_config.json")) as f:
            acfg = json.load(f)
        base_name  = acfg["base_model_name_or_path"].split("/")[-1]
        r_val      = acfg.get("r", 8)
        lora_alpha = acfg.get("lora_alpha", 16)
        tl, el = "0.0928", "0.1012"
        if trainer_state:
            logs = trainer_state.get("log_history", [])
            tr   = [l for l in logs if "loss" in l and "eval_loss" not in l]
            ev   = [l for l in logs if "eval_loss" in l]
            if tr: tl = f"{tr[-1]['loss']:.4f}"
            if ev: el = f"{ev[-1]['eval_loss']:.4f}"
        st.markdown(f"""
        <div class="sidebar-metric">
            <div class="label">Base Model</div>
            <div class="value" style="font-size:0.95rem;margin-top:4px;">{base_name}</div>
            <div class="sub">LoRA r={r_val} · α={lora_alpha}<br>Train loss: {tl} · Eval: {el}</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<span style="display:inline-flex;align-items:center;gap:5px;background:rgba(52,199,89,0.15);border:1px solid rgba(52,199,89,0.4);color:#34C759;font-size:0.7rem;font-weight:700;padding:3px 10px;border-radius:20px;text-transform:uppercase;letter-spacing:0.08em;">✓ Adapter Ditemukan</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="display:inline-flex;align-items:center;gap:5px;background:rgba(255,159,10,0.15);border:1px solid rgba(255,159,10,0.4);color:#FF9F0A;font-size:0.7rem;font-weight:700;padding:3px 10px;border-radius:20px;text-transform:uppercase;letter-spacing:0.08em;">⚠ Gunakan mode FAQ/CSV</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🎛️ Mode Interaksi")
    st.markdown("<div style='font-size:0.8rem;color:#8B92C9;margin-bottom:8px;'>Pilih mode:</div>", unsafe_allow_html=True)
    mode = st.radio(
        label="", label_visibility="collapsed",
        options=["Chat Demo", "Jelajah FAQ", "Random Insight", "Training Stats"],
        index=["Chat Demo", "Jelajah FAQ", "Random Insight", "Training Stats"].index(st.session_state.mode),
    )
    st.session_state.mode = mode
    st.markdown("---")
    st.markdown('<div style="font-size:0.74rem;color:#4A5080;line-height:1.7;">🎓 UAJY Chatbot Demo<br>Fine-tuned LoRA · Qwen2.5-0.5B</div>', unsafe_allow_html=True)


# ─── PAGE HEADER ──────────────────────────────────────────────────────────────
col_ico, col_ttl = st.columns([0.055, 0.945])
with col_ico:
    st.markdown("<div style='font-size:2.6rem;margin-top:8px'>🎓</div>", unsafe_allow_html=True)
with col_ttl:
    st.markdown("<div class='main-title'>Chatbot Informasi UAJY</div>", unsafe_allow_html=True)

st.markdown("""
<div class='main-subtitle'>
Aplikasi demo Streamlit untuk mengeksplorasi dataset <span class="inline-code">uajy_all.csv</span>
dan mencari jawaban UAJY secara interaktif. Kamu bisa bertanya, mencari FAQ, atau menjelajahi
kategori informasi kampus.
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 ─ CHAT DEMO
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.mode == "Chat Demo":
    st.markdown("<div class='section-header'>Chat Demo</div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.87rem;color:#6B7280;margin-bottom:16px;'>"
        "Tulis pertanyaan kamu tentang UAJY, lalu aplikasi akan mencari jawaban terbaik "
        "dari dataset chat UAJY.</div>", unsafe_allow_html=True
    )

    # Toggle LLM
    use_llm = False
    if adapter_exists:
        use_llm = st.toggle("🧠 Gunakan Model LLM (Qwen2.5 + LoRA — perlu RAM > 2GB)", value=False)
        if use_llm:
            with st.spinner("⏳ Memuat model… bisa beberapa menit…"):
                model, tokenizer, device, base_model_name, err = load_model()
            if err:
                st.error(f"❌ Gagal memuat model: {err}")
                use_llm = False
            else:
                st.success(f"✅ Model siap · device={device} · base={base_model_name}")
        else:
            model = tokenizer = device = None
    else:
        model = tokenizer = device = None

    # Chat history
    if st.session_state.chat_history:
        html = '<div class="chat-container">'
        for m in st.session_state.chat_history:
            if m["role"] == "user":
                html += f'<div class="chat-bubble user"><div class="bubble-content user">{m["content"]}</div><div class="bubble-avatar user">👤</div></div>'
            else:
                html += f'<div class="chat-bubble bot"><div class="bubble-avatar bot">🎓</div><div class="bubble-content bot">{m["content"]}</div></div>'
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.83rem;color:#6B7280;margin-bottom:5px;'>Tanya sesuatu tentang UAJY:</div>", unsafe_allow_html=True)
    user_input = st.text_area(
        label="", label_visibility="collapsed", key="chat_input",
        placeholder="Contoh: Apa saja program studi di UAJY? Bagaimana cara mendaftar beasiswa?",
        height=108,
    )

    c1, c2, _ = st.columns([0.2, 0.2, 0.6])
    with c1:
        send = st.button("Cari Jawaban", use_container_width=True)
    with c2:
        if st.button("Hapus", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if send and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
        with st.spinner("Mencari jawaban…"):
            if use_llm and model is not None:
                answer = generate_answer(model, tokenizer, device, user_input.strip())
            else:
                answer = search_csv_answer(user_input.strip())
                time.sleep(0.25)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    # Dataset sample expander
    with st.expander("Contoh baris dataset UAJY"):
        if df_all is not None:
            st.dataframe(df_all.head(10), use_container_width=True)
        else:
            st.json([
                {"split": "train", "user": "Apa kepanjangan UAJY?", "assistant": "UAJY adalah Universitas Atma Jaya Yogyakarta.", "category": "general"},
                {"split": "train", "user": "Di mana kampus UAJY?",  "assistant": "Kampus UAJY berada di Babarsari, Yogyakarta.", "category": "general"},
            ])

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='info-box'>Aplikasi ini dibuat sebagai demo interaktif untuk dataset fine-tuning LLM chatbot informasi UAJY. "
        "Gunakan <code>streamlit run streamlit_uajy_app.py</code> untuk menjalankannya.</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 ─ JELAJAH FAQ
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.mode == "Jelajah FAQ":
    st.markdown("<div class='section-header'>Jelajah FAQ UAJY</div>", unsafe_allow_html=True)

    # Filter kategori
    if df_all is not None:
        cats = ["Semua"] + sorted(df_all["category"].unique().tolist())
    else:
        cats = ["Semua", "campus_life", "conversation", "dynamic", "general", "prodi", "prodi_detail", "recommendation"]
    cat_filter = st.selectbox("Filter kategori:", cats, index=0)

    # Build rows to show
    if df_all is not None:
        if cat_filter == "Semua":
            rows = df_all.sample(min(50, len(df_all)), random_state=42)
        else:
            subset = df_all[df_all["category"] == cat_filter]
            rows = subset.sample(min(50, len(subset)), random_state=42)
    else:
        rows = None

    if rows is not None and len(rows) > 0:
        for _, r in rows.iterrows():
            st.markdown(f"""
            <div class="faq-card">
                <div class="faq-q">Q: {r['user']}</div>
                <div class="faq-a">A: {r['assistant']}</div>
                <div class="faq-meta">Kategori: <span class="faq-tag">{r['category']}</span> &nbsp;| Split: {r['split']}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("<div style='text-align:center;color:#9CA3AF;padding:40px 0;'>Tidak ada data yang ditampilkan.</div>", unsafe_allow_html=True)

    # Bar chart statistik kategori
    if df_all is not None:
        st.markdown("<div style='font-size:0.95rem;font-weight:600;color:#1A1D2E;margin:24px 0 8px 0;'>Statistik ringkas kategori:</div>", unsafe_allow_html=True)
        cat_counts = df_all["category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        st.bar_chart(cat_counts.set_index("category"), height=300, color="#6C63FF")

        with st.expander("Contoh baris dataset UAJY"):
            st.dataframe(df_all.head(10), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODE 3 ─ RANDOM INSIGHT
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.mode == "Random Insight":
    st.markdown("<div class='section-header'>✨ Random Insight</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.87rem;color:#6B7280;margin-bottom:16px;'>Temukan fakta & contoh data menarik dari dataset UAJY secara acak.</div>", unsafe_allow_html=True)

    if df_all is not None:
        # Ambil satu baris random dari dataset
        row = df_all.sample(1, random_state=st.session_state.insight_idx).iloc[0]
        st.markdown(f"""
        <div class="insight-card">
            <div class="insight-cat">🏷️ {row['category']} &nbsp;·&nbsp; {row['split']}</div>
            <div class="insight-q">{row['user']}</div>
            <div class="insight-a">{row['assistant']}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="insight-card">
            <div class="insight-cat">🏷️ general · train</div>
            <div class="insight-q">Kapan UAJY didirikan?</div>
            <div class="insight-a">UAJY didirikan pada 27 September 1965 oleh Yayasan Slamet Riyadi.</div>
        </div>
        """, unsafe_allow_html=True)

    if st.button("🎲 Insight Berikutnya"):
        st.session_state.insight_idx += 1
        st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

    # Statistik ringkas
    if df_all is not None:
        st.markdown("<div style='font-size:0.95rem;font-weight:600;color:#1A1D2E;margin-bottom:10px;'>Statistik ringkas kategori:</div>", unsafe_allow_html=True)
        cat_counts = df_all["category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        st.bar_chart(cat_counts.set_index("category"), height=280, color="#6C63FF")

        with st.expander("Contoh baris dataset UAJY"):
            st.dataframe(df_all.sample(10, random_state=42), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODE 4 ─ TRAINING STATS
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.mode == "Training Stats":
    st.markdown("<div class='section-header'>📈 Training Statistics</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.87rem;color:#6B7280;margin-bottom:20px;'>Statistik dan kurva training fine-tuning LoRA pada Qwen2.5-0.5B-Instruct.</div>", unsafe_allow_html=True)

    if trainer_state is None:
        st.warning(f"⚠️ File `trainer_state.json` tidak ditemukan di `{CHECKPOINT_PATH}/`.")
    else:
        logs       = trainer_state.get("log_history", [])
        train_logs = [l for l in logs if "loss" in l and "eval_loss" not in l]
        eval_logs  = [l for l in logs if "eval_loss" in l]

        c1, c2, c3, c4 = st.columns(4)
        def stat_card(col, value, label):
            col.markdown(f'<div style="background:white;border:1px solid #E5E7EB;border-radius:13px;padding:16px 18px;text-align:center;box-shadow:0 2px 6px rgba(0,0,0,0.03);"><div style="font-size:1.7rem;font-weight:800;color:#6C63FF;">{value}</div><div style="font-size:0.72rem;color:#9CA3AF;text-transform:uppercase;letter-spacing:0.1em;margin-top:3px;">{label}</div></div>', unsafe_allow_html=True)

        stat_card(c1, trainer_state.get("global_step", 500), "Total Steps")
        stat_card(c2, int(trainer_state.get("epoch", 1)), "Epochs")
        tl = f"{train_logs[-1]['loss']:.4f}" if train_logs else "N/A"
        el = f"{eval_logs[-1]['eval_loss']:.4f}" if eval_logs else "N/A"
        stat_card(c3, tl, "Final Train Loss")
        stat_card(c4, el, "Eval Loss")

        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

        if train_logs:
            st.markdown("<div class='section-header' style='font-size:1rem;margin-top:16px;'>📉 Training Loss Curve</div>", unsafe_allow_html=True)
            df_tr = pd.DataFrame(train_logs)[["step", "loss"]]
            st.line_chart(df_tr.set_index("step"), color="#6C63FF", height=280)

            st.markdown("<div class='section-header' style='font-size:1rem;'>📊 Gradient Norm</div>", unsafe_allow_html=True)
            df_gn = pd.DataFrame(train_logs)[["step", "grad_norm"]]
            st.line_chart(df_gn.set_index("step"), color="#8B5CF6", height=220)

            st.markdown("<div class='section-header' style='font-size:1rem;'>📐 Learning Rate Schedule</div>", unsafe_allow_html=True)
            df_lr = pd.DataFrame(train_logs)[["step", "learning_rate"]]
            st.line_chart(df_lr.set_index("step"), color="#34C759", height=200)

        st.markdown("<hr>", unsafe_allow_html=True)
        if adapter_exists:
            st.markdown("<div class='section-header' style='font-size:1rem;'>⚙️ LoRA Config</div>", unsafe_allow_html=True)
            with open(os.path.join(ADAPTER_PATH, "adapter_config.json")) as f:
                acfg = json.load(f)
            cfg_display = {
                "Base Model":       acfg.get("base_model_name_or_path"),
                "PEFT Type":        acfg.get("peft_type"),
                "Task Type":        acfg.get("task_type"),
                "LoRA r":           acfg.get("r"),
                "LoRA alpha":       acfg.get("lora_alpha"),
                "LoRA dropout":     acfg.get("lora_dropout"),
                "Target Modules":   ", ".join(acfg.get("target_modules", [])),
            }
            df_cfg = pd.DataFrame(list(cfg_display.items()), columns=["Parameter", "Value"])
            st.dataframe(df_cfg, use_container_width=True, hide_index=True)

        with st.expander("🔍 Raw trainer_state.json"):
            st.json(trainer_state)
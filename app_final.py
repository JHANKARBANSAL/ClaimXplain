"""
ClaimXplain - Streamlit App
Video File Upload -> Transcribe -> Extract Claims -> Verify with HoVer-trained model
"""

# -- IMPORTS -------------------------------------------------------------------
import os, re, json, uuid, sqlite3, warnings, tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import torch

warnings.filterwarnings("ignore")

# -- PAGE CONFIG ---------------------------------------------------------------
st.set_page_config(
    page_title="ClaimXplain",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- PATHS ---------------------------------------------------------------------
DB_DIR      = Path("/content/drive/MyDrive/ClaimXplain_db")
CHROMA_DIR  = DB_DIR / "chroma_claims"
SQLITE_PATH = Path("/content/claimxplain_history.sqlite3")
AUDIO_DIR   = Path("/content/audio_temp")

for d in [DB_DIR, CHROMA_DIR, AUDIO_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -- CONFIG --------------------------------------------------------------------
# Pointing directly to local Drive path instead of HuggingFace
ADAPTER_HF_REPO = "/content/drive/MyDrive/ClaimXplain_Adapter"
BASE_MODEL_ID   = os.environ.get("BASE_MODEL",   "mistralai/Mistral-7B-Instruct-v0.3")

# -- CUSTOM CSS (DARK THEME) ---------------------------------------------------
st.markdown("""
<style>
/* ── Base ── */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #161b27 !important; border-right: 1px solid #2a2f3e; }
[data-testid="stSidebar"] * { color: #94a3b8 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e2e8f0 !important; }
.block-container { padding-top: 1.5rem !important; }

/* ── Typography ── */
h1, h2, h3, p, label, div { color: #e2e8f0; }
.stMarkdown p { color: #94a3b8; }

/* ── Tabs ── */
[data-testid="stTabs"] button {
    background: transparent; color: #64748b !important;
    border: none; font-size: 13px; padding: 8px 16px;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #818cf8 !important; border-bottom: 2px solid #818cf8 !important;
    background: transparent;
}
[data-testid="stTabPanel"] { padding-top: 1.2rem; }

/* ── Inputs ── */
[data-testid="stFileUploader"] {
    background: #161b27; border: 1px dashed #2a2f3e;
    border-radius: 10px; padding: 1rem;
}
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
    background: #161b27 !important; border: 1px solid #2a2f3e !important;
    color: #e2e8f0 !important; border-radius: 8px;
}
[data-testid="stSelectbox"] > div { background: #161b27 !important; border: 1px solid #2a2f3e !important; }

/* ── Buttons ── */
[data-testid="stButton"] button {
    background: #818cf8 !important; color: #fff !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 500 !important;
}
[data-testid="stButton"] button:hover { background: #6366f1 !important; }

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: #161b27; border: 1px solid #2a2f3e;
    border-radius: 10px; padding: 0.8rem 1rem;
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 11px !important; }
[data-testid="stMetricValue"] { color: #e2e8f0 !important; font-size: 22px !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #161b27 !important; border: 1px solid #2a2f3e !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary { color: #94a3b8 !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { background: #161b27; border-radius: 8px; }

/* ── Verdict cards ── */
.verdict-supported {
    background: rgba(34,197,94,0.08); border-left: 3px solid #22c55e;
    padding: 0.9rem 1rem; border-radius: 8px; margin: 0.5rem 0;
    color: #e2e8f0 !important;
}
.verdict-not-supported {
    background: rgba(239,68,68,0.08); border-left: 3px solid #ef4444;
    padding: 0.9rem 1rem; border-radius: 8px; margin: 0.5rem 0;
    color: #e2e8f0 !important;
}
.claim-card {
    background: rgba(245,158,11,0.08); border-left: 3px solid #f59e0b;
    padding: 0.9rem 1rem; border-radius: 8px; margin: 0.5rem 0;
    color: #e2e8f0 !important;
}
.verdict-supported strong, .verdict-not-supported strong, .claim-card strong { color: #e2e8f0 !important; }
.verdict-supported em, .verdict-not-supported em, .claim-card em { color: #94a3b8 !important; }

/* ── Status/alerts ── */
[data-testid="stAlert"] { background: #161b27 !important; border-radius: 8px !important; }
[data-testid="stStatusWidget"] { background: #161b27 !important; border: 1px solid #2a2f3e !important; border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# DATABASE
# =============================================================================

@st.cache_resource
def get_db_connection():
    conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=DELETE")
    _init_schema(conn)
    return conn

def _init_schema(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY, source_url TEXT, transcript TEXT,
        num_claims INTEGER DEFAULT 0, created_at TEXT
    );
    CREATE TABLE IF NOT EXISTS verifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT, claim_text TEXT, retrieved_context TEXT,
        model_used TEXT, verdict TEXT, confidence REAL, explanation TEXT,
        created_at TEXT, FOREIGN KEY(run_id) REFERENCES runs(run_id)
    );
    CREATE TABLE IF NOT EXISTS evaluation_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT,
        f1 REAL, accuracy REAL, bleu REAL, rouge_l REAL, created_at TEXT
    );
    """)
    conn.commit()

def save_run(conn, run_id, source_url, transcript, num_claims):
    conn.execute(
        "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?)",
        (run_id, source_url, transcript, num_claims, datetime.utcnow().isoformat())
    )
    conn.commit()

def save_verification(conn, run_id, claim_text, retrieved_context,
                       model_used, verdict, confidence, explanation):
    conn.execute(
        "INSERT INTO verifications (run_id,claim_text,retrieved_context,model_used,verdict,confidence,explanation,created_at) VALUES (?,?,?,?,?,?,?,?)",
        (run_id, claim_text, retrieved_context, model_used, verdict, confidence, explanation, datetime.utcnow().isoformat())
    )
    conn.commit()

def get_history(conn, limit=50):
    return pd.read_sql_query(
        "SELECT v.claim_text, v.verdict, v.confidence, v.model_used, v.created_at, r.source_url "
        "FROM verifications v JOIN runs r ON v.run_id=r.run_id "
        "ORDER BY v.created_at DESC LIMIT ?", conn, params=(limit,)
    )

# =============================================================================
# CHROMADB / RAG
# =============================================================================

@st.cache_resource
def get_chroma_collection():
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ef = embedding_functions.DefaultEmbeddingFunction()
    collection = client.get_or_create_collection("claimxplain_claims", embedding_function=ef)
    return collection

def retrieve_evidence(claim_text: str, n_results: int = 3) -> str:
    try:
        collection = get_chroma_collection()
        results = collection.query(query_texts=[claim_text], n_results=n_results)
        docs  = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        if not docs:
            return "No similar claims found in knowledge base."
        parts = []
        for doc, meta in zip(docs, metas):
            label = meta.get("label", "?")
            parts.append(f"[{label}] {doc[:120]}")
        return " | ".join(parts)
    except Exception as e:
        return f"ChromaDB unavailable: {e}"

# =============================================================================
# VIDEO INGESTION PIPELINE
# =============================================================================

def transcribe_uploaded_video(uploaded_file, whisper_model_size: str = "base") -> tuple:
    import whisper as openai_whisper
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    try:
        model = openai_whisper.load_model(whisper_model_size)
        result = model.transcribe(tmp_path)
        transcript = result["text"].strip()
        os.remove(tmp_path)
        return transcript, None
    except Exception as e:
        os.remove(tmp_path)
        return None, f"Transcription failed: {str(e)[:300]}"

def is_supported_url(url: str) -> bool:
    patterns = [
        r"youtube\.com/watch", r"youtu\.be/", r"youtube\.com/shorts/",
        r"instagram\.com/reel", r"instagram\.com/p/", r"instagram\.com/tv/"
    ]
    return any(re.search(p, url) for p in patterns)

@st.cache_data(show_spinner=False, ttl=3600)
def download_and_transcribe(video_url: str, whisper_model_size: str = "base") -> tuple:
    import yt_dlp
    import whisper as openai_whisper

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": os.path.join(tmpdir, "%(id)s.%(ext)s"),
                "quiet": True,
                "no_warnings": True,
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "128",
                }],
                "cookiefile": "/content/cookies",
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.extract_info(video_url, download=True)

            candidates = list(Path(tmpdir).glob("*.mp3"))
            if not candidates:
                candidates = list(Path(tmpdir).glob("*.*"))
            if not candidates:
                return None, "Audio download succeeded but no file found."
            audio_path = str(candidates[0])

        except Exception as e:
            return None, f"Download failed: {str(e)[:300]}"

        try:
            model = openai_whisper.load_model(whisper_model_size)
            result = model.transcribe(audio_path)
            transcript = result["text"].strip()
            return transcript, None
        except Exception as e:
            return None, f"Transcription failed: {str(e)[:300]}"

# =============================================================================
# CLAIM EXTRACTION
# =============================================================================

CLAIM_KEYWORDS = {
    "causes", "prevents", "cures", "cure", "increases", "decreases", "reduces",
    "improves", "kills", "proves", "shows", "found", "study", "research", "percent",
    "million", "billion", "always", "never", "risk", "rate", "data", "government",
    "vaccine", "medicine", "doctor", "scientists", "economy", "inflation", "cancer",
    "virus", "bacteria", "chemical", "toxic", "safe", "dangerous", "confirmed",
    "proven", "disproven", "false", "true", "fake", "real", "official"
}

FILLER_RE    = re.compile(r"\b(um+|uh+|erm+|ah+|like|you know|i mean|sort of|kind of)\b", re.I)
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")

def clean_sentence(s: str) -> str:
    s = TIMESTAMP_RE.sub(" ", s)
    s = FILLER_RE.sub(" ", s)
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"[^A-Za-z0-9%$.,;:!?()'\" -]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def extract_claims(transcript: str, min_words: int = 6) -> list:
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    try:
        sentences = nltk.sent_tokenize(transcript)
    except Exception:
        sentences = re.split(r"(?<=[.!?])\s+", transcript)

    claims = []
    seen = set()
    for raw in sentences:
        cleaned = clean_sentence(raw)
        key = cleaned.lower()
        if len(cleaned.split()) < min_words:
            continue
        if key in seen:
            continue
        seen.add(key)

        tokens  = set(re.findall(r"[a-zA-Z]+", cleaned.lower()))
        score   = 0.1
        score  += 0.35 if tokens & CLAIM_KEYWORDS else 0
        score  += 0.25 if re.search(r"\d", cleaned) else 0
        score  += 0.15 if tokens & {"more","less","higher","lower","better","worse"} else 0
        score  -= 0.20 if cleaned.strip().endswith("?") else 0
        score   = max(0.01, min(0.99, score))

        if score >= 0.45:
            claims.append({"sentence": cleaned, "claim_score": round(score, 3)})

    return claims

# =============================================================================
# VERIFICATION MODELS
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_finetuned_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_4bit = device == "cuda"

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, torch_dtype=torch.float32,
            device_map={"": "cpu"}, trust_remote_code=True
        )

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_HF_REPO, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = PeftModel.from_pretrained(base, ADAPTER_HF_REPO)
    model.eval()
    return model, tokenizer, device

def build_verification_prompt(claim: str, evidence_context: str) -> str:
    return (
        f"[INST] You are a fact-checking assistant. "
        f"Verify the following claim using the provided Wikipedia evidence titles. "
        f"Respond with exactly: Label: SUPPORTED or Label: NOT_SUPPORTED, "
        f"followed by a one-sentence explanation citing the evidence.\n\n"
        f"Claim: {claim}\n"
        f"Evidence titles: {evidence_context} [/INST] "
    )

def parse_verdict(text: str):
    text_upper = text.upper()
    if "NOT_SUPPORTED" in text_upper or "NOT SUPPORTED" in text_upper:
        return "NOT_SUPPORTED", 0.85
    if "SUPPORTED" in text_upper:
        return "SUPPORTED", 0.85
    return "UNCERTAIN", 0.5

def verify_claim_finetuned(claim: str, evidence_context: str) -> dict:
    try:
        model, tokenizer, device = load_finetuned_model()
        prompt = build_verification_prompt(claim, evidence_context)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=480)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        verdict, confidence = parse_verdict(generated)
        return {"verdict": verdict, "confidence": confidence,
                "explanation": generated, "model": "RAG + Fine-Tuned QLoRA"}
    except Exception as e:
        return {"verdict": "ERROR", "confidence": 0.0,
                "explanation": str(e)[:200], "model": "RAG + Fine-Tuned QLoRA"}

def verify_claim_claude_api(claim: str, evidence_context: str) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            prompt = (
                f"You are a fact-checker. Verify this claim using the evidence titles below.\n\n"
                f"Claim: {claim}\n"
                f"Evidence titles (from Wikipedia): {evidence_context}\n\n"
                f"Respond with EXACTLY:\n"
                f"Label: SUPPORTED or Label: NOT_SUPPORTED\n"
                f"Explanation: [one sentence]\n"
            )
            message = client.messages.create(
                model="claude-3-5-sonnet-20240620", max_tokens=120,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = message.content[0].text.strip()
            verdict, confidence = parse_verdict(raw)
            return {"verdict": verdict, "confidence": confidence,
                    "explanation": raw, "model": "RAG + Claude API"}
        except Exception:
            pass

    tokens = set(re.findall(r"[a-zA-Z]+", claim.lower()))
    negative_words = {"not", "false", "fake", "incorrect", "wrong", "hoax", "myth",
                      "debunked", "disproven", "never", "no", "without"}
    verdict = "NOT_SUPPORTED" if tokens & negative_words else "SUPPORTED"
    return {"verdict": verdict, "confidence": 0.55,
            "explanation": f"Heuristic fallback (no API key). Evidence: {evidence_context[:150]}",
            "model": "RAG + Heuristic"}

# =============================================================================
# PIPELINE
# =============================================================================
def run_full_pipeline(source_url: str, model_choice: str, whisper_size: str) -> dict:
    run_id = str(uuid.uuid4())
    steps  = []

    steps.append("Downloading audio...")
    transcript, err = download_and_transcribe(source_url, whisper_size)
    if err:
        return {"success": False, "error": err, "steps": steps}
    steps.append(f"Transcribed ({len(transcript)} chars)")

    steps.append("Extracting claims from transcript...")
    claim_items = extract_claims(transcript)
    steps.append(f"Found {len(claim_items)} checkable claims")

    if not claim_items:
        return {
            "success": True, "run_id": run_id, "transcript": transcript,
            "claims": [], "steps": steps,
            "message": "No fact-checkable claims detected in this video."
        }

    conn = get_db_connection()
    save_run(conn, run_id, source_url, transcript, len(claim_items))

    verified_claims = []
    steps.append("Verifying claims...")

    for item in claim_items:
        claim_text = item["sentence"]

        evidence_context = retrieve_evidence(claim_text, n_results=3)

        if model_choice == "Fine-Tuned QLoRA":
            result = verify_claim_finetuned(claim_text, evidence_context)
        else:
            result = verify_claim_claude_api(claim_text, evidence_context)

        save_verification(
            conn, run_id, claim_text, evidence_context,
            result["model"], result["verdict"],
            result["confidence"], result["explanation"]
        )

        verified_claims.append({
            "claim":            claim_text,
            "claim_score":      item["claim_score"],
            "evidence_context": evidence_context,
            "verdict":          result["verdict"],
            "confidence":       result["confidence"],
            "explanation":      result["explanation"],
            "model":            result["model"],
        })

    steps.append(f"Done. {len(verified_claims)} claims verified.")
    return {
        "success": True, "run_id": run_id,
        "transcript": transcript, "claims": verified_claims, "steps": steps
    }

# =============================================================================
# DISPLAY RESULTS
# =============================================================================

def _display_results(result, source_url):
    claims = result.get("claims", [])
    if not claims:
        st.info("No fact-checkable claims found in this video.")
        return

    st.markdown(f"---\n### Results for: `{source_url[:80]}`")
    st.caption(f"Run ID: {result['run_id']} | Claims found: {len(claims)}")

    supported     = sum(1 for c in claims if c["verdict"] == "SUPPORTED")
    not_supported = sum(1 for c in claims if c["verdict"] == "NOT_SUPPORTED")
    uncertain     = len(claims) - supported - not_supported

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Claims", len(claims))
    c2.metric("Supported", supported)
    c3.metric("Not Supported", not_supported)
    c4.metric("Uncertain", uncertain)

    st.markdown("---")
    for i, claim in enumerate(claims, 1):
        verdict = claim["verdict"]
        css_class = "verdict-supported" if verdict == "SUPPORTED" else (
                    "verdict-not-supported" if verdict == "NOT_SUPPORTED" else "claim-card")
        label = "SUPPORTED" if verdict == "SUPPORTED" else (
                "NOT SUPPORTED" if verdict == "NOT_SUPPORTED" else "UNCERTAIN")

        with st.container():
            st.markdown(f"""
            <div class="{css_class}">
                <strong>Claim {i}:</strong> {claim['claim']}<br>
                <strong>Verdict:</strong> {label} &nbsp;|&nbsp;
                <strong>Confidence:</strong> {claim['confidence']:.0%} &nbsp;|&nbsp;
                <strong>Model:</strong> {claim['model']}<br>
                <em>{claim['explanation']}</em>
            </div>
            """, unsafe_allow_html=True)

            with st.expander(f"Show evidence context - Claim {i}"):
                st.caption("Retrieved from ChromaDB (HoVer knowledge base):")
                st.write(claim.get("evidence_context", "N/A"))

    with st.expander("Full Transcript"):
        st.write(result.get("transcript", "N/A"))

# =============================================================================
# UI
# =============================================================================

st.markdown("## ClaimXplain")
st.caption("Upload a video · extract claims · verify with fine-tuned Mistral 7B + ChromaDB RAG")

# -- SIDEBAR -------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ClaimXplain")
    st.caption("Fact verification engine")
    st.markdown("---")

    whisper_size = st.selectbox(
        "Whisper model",
        ["base", "small", "medium"],
        index=0,
        help="base = fastest; medium = most accurate"
    )

    model_choice = "Fine-Tuned QLoRA"
    st.markdown("**Model**")
    st.markdown("Mistral 7B · QLoRA · HoVer")

    st.markdown("---")
    st.markdown("**Pipeline**")
    st.caption("1. Whisper transcription")
    st.caption("2. Claim extraction")
    st.caption("3. ChromaDB RAG retrieval")
    st.caption("4. Fine-tuned Mistral verification")

    st.markdown("---")
    if torch.cuda.is_available():
        st.success(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.warning("CPU mode")

# -- MAIN TABS -----------------------------------------------------------------
tab_verify, tab_history, tab_search, tab_metrics = st.tabs([
    "Verify Video", "History", "Similar Claims", "Metrics"
])

# -- TAB 1: VERIFY -------------------------------------------------------------
with tab_verify:
    uploaded_video = st.file_uploader(
        "Upload a video file", type=["mp4", "mov"]
    )
    run_btn = st.button("Fact-Check", type="primary", use_container_width=True)
    video_url = None

    with st.expander("Or paste transcript directly"):
        manual_transcript = st.text_area(
            "Transcript text", height=120,
            placeholder="Paste the video transcript here..."
        )
        run_manual_btn = st.button("Fact-check transcript", use_container_width=True)

    if run_btn and uploaded_video:
        with st.status("Processing video...", expanded=True) as status:
            result = {}
            transcript, err = transcribe_uploaded_video(uploaded_video, whisper_size)
            if err:
                st.error(f"Transcription failed: {err}")
                status.update(label="Failed", state="error")
            else:
                st.write("Transcription done. Extracting claims...")
                run_id = str(uuid.uuid4())
                claim_items = extract_claims(transcript)
                conn = get_db_connection()
                save_run(conn, run_id, uploaded_video.name, transcript, len(claim_items))
                verified = []
                for item in claim_items:
                    evidence = retrieve_evidence(item["sentence"])
                    if model_choice == "Fine-Tuned QLoRA":
                        res = verify_claim_finetuned(item["sentence"], evidence)
                    else:
                        res = verify_claim_claude_api(item["sentence"], evidence)
                    save_verification(conn, run_id, item["sentence"], evidence,
                                      res["model"], res["verdict"], res["confidence"], res["explanation"])
                    verified.append({
                        "claim": item["sentence"],
                        "claim_score": item["claim_score"],
                        "evidence_context": evidence,
                        "verdict": res["verdict"],
                        "confidence": res["confidence"],
                        "explanation": res["explanation"],
                        "model": res["model"]
                    })
                result = {"success": True, "run_id": run_id,
                          "transcript": transcript, "claims": verified, "steps": []}
                status.update(label="Done", state="complete")
                
        if result.get("success"):
            _display_results(result, uploaded_video.name)
            
    elif run_btn and not uploaded_video:
        st.warning("Please upload a video file first.")

    elif run_manual_btn and manual_transcript:
        with st.spinner("Extracting and verifying claims..."):
            run_id = str(uuid.uuid4())
            claim_items = extract_claims(manual_transcript)
            conn = get_db_connection()
            save_run(conn, run_id, "manual_transcript", manual_transcript, len(claim_items))

            verified = []
            for item in claim_items:
                evidence = retrieve_evidence(item["sentence"])
                if model_choice == "Fine-Tuned QLoRA":
                    res = verify_claim_finetuned(item["sentence"], evidence)
                else:
                    res = verify_claim_claude_api(item["sentence"], evidence)
                save_verification(conn, run_id, item["sentence"], evidence,
                                  res["model"], res["verdict"], res["confidence"], res["explanation"])
                verified.append({**item, **res, "evidence_context": evidence})

            result = {"success": True, "run_id": run_id,
                      "transcript": manual_transcript, "claims": verified, "steps": []}
            _display_results(result, "manual_transcript")

# -- TAB 2: HISTORY ------------------------------------------------------------
with tab_history:
    st.subheader("Recent Verifications")
    try:
        conn = get_db_connection()
        hist = get_history(conn, limit=100)
        if hist.empty:
            st.info("No verifications yet.")
        else:
            st.dataframe(hist, use_container_width=True)
            csv = hist.to_csv(index=False).encode("utf-8")
            st.download_button("Download history CSV", csv, "claimxplain_history.csv", "text/csv")
    except Exception as e:
        st.error(f"Could not load history: {e}")

# -- TAB 3: SIMILAR CLAIMS -----------------------------------------------------
with tab_search:
    st.subheader("Find Similar Claims in Knowledge Base")
    query_text = st.text_input("Enter any claim or topic:", placeholder="e.g. vaccines cause autism")
    n_results  = st.slider("Number of results", 1, 10, 5)

    if st.button("Search", use_container_width=True) and query_text:
        try:
            collection = get_chroma_collection()
            results = collection.query(query_texts=[query_text], n_results=n_results)
            docs  = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

            if not docs:
                st.info("No similar claims found.")
            else:
                for doc, meta, dist in zip(docs, metas, dists):
                    label = meta.get("label", "?")
                    similarity = max(0, 1 - dist)
                    verdict_class = "verdict-supported" if label == "SUPPORTED" else "verdict-not-supported"
                    st.markdown(f"""
                    <div class="{verdict_class}">
                        <strong>{label}</strong> &nbsp;|&nbsp; Similarity: {similarity:.2f}<br>
                        {doc}
                    </div>
                    """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Search failed: {e}")

# -- TAB 4: METRICS ------------------------------------------------------------
with tab_metrics:
    st.subheader("Model Evaluation Metrics")
    st.caption("Metrics from fine-tuning evaluation on HoVer test set")

    adapter_local = Path("/content/drive/MyDrive/ClaimXplain_Adapter/eval_metrics.json")
    if adapter_local.exists():
        metrics = json.loads(adapter_local.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F1 (macro)", f"{metrics.get('f1_macro', 0):.3f}")
        c2.metric("Accuracy",   f"{metrics.get('accuracy', 0):.3f}")
        c3.metric("BLEU",       f"{metrics.get('bleu', 0):.3f}")
        c4.metric("ROUGE-L",    f"{metrics.get('rougeL', 0):.3f}")
        st.json(metrics)
    else:
        st.info("Evaluation metrics will appear here after running the fine-tuning notebook.")

    st.markdown("---")
    st.subheader("Session Statistics")
    try:
        conn = get_db_connection()
        total = conn.execute("SELECT COUNT(*) FROM verifications").fetchone()[0]
        supported_count = conn.execute(
            "SELECT COUNT(*) FROM verifications WHERE verdict='SUPPORTED'"
        ).fetchone()[0]
        not_supported_count = conn.execute(
            "SELECT COUNT(*) FROM verifications WHERE verdict='NOT_SUPPORTED'"
        ).fetchone()[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Verifications", total)
        c2.metric("Supported", supported_count)
        c3.metric("Not Supported", not_supported_count)
    except Exception as e:
        st.error(f"Could not load session stats: {e}")
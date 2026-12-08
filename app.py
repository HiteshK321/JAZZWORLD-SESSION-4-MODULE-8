import os
import re
import json
import base64
from pathlib import Path
from typing import List
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from rapidocr_onnxruntime import RapidOCR
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

# Resolve paths relative to this script so it works both locally and on Streamlit Cloud
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="JazzWorld Tower Site Support Assistant",
    page_icon="📡",
    layout="wide"
)

def get_api_key() -> str:
    if os.getenv("GOOGLE_API_KEY"):
        return os.getenv("GOOGLE_API_KEY")
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    return ""

def encode_bytes_b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("utf-8")

# ==============================================================================
# CACHED RESOURCE INITIALIZATION (OCR, HYBRID RETRIEVER, RERANKER, DATA TABLES)
# ==============================================================================
@st.cache_resource(show_spinner="Loading OCR engine, knowledge base index, and site records...")
def load_rag_resources(api_key: str):
    os.environ["GOOGLE_API_KEY"] = api_key
    chat_model = os.getenv("MODULE8_CHAT_MODEL", "gemini-3.5-flash-lite")
    embed_model = os.getenv("MODULE8_EMBEDDING_MODEL", "gemini-embedding-2")

    llm = ChatGoogleGenerativeAI(model=chat_model, temperature=0)
    embeddings = GoogleGenerativeAIEmbeddings(model=embed_model)
    ocr_engine = RapidOCR()

    # 1. Load Knowledge Base TXT files
    kb_docs = []
    kb_dir = BASE_DIR / "knowledge_base"
    for txt_path in sorted(kb_dir.glob("*.txt")):
        content = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
        if content:
            kb_docs.append(Document(
                page_content=content,
                metadata={"source": f"knowledge_base/{txt_path.name}", "category": "knowledge_base"}
            ))

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    all_chunks = splitter.split_documents(kb_docs)

    # 2. Load Structured Data (Site Register, Incident History, Artifact Catalogue)
    site_df = pd.read_csv(BASE_DIR / "data" / "site_register.csv", dtype=str).fillna("")
    incident_df = pd.read_csv(BASE_DIR / "data" / "incident_history.csv", dtype=str).fillna("")

    with open(BASE_DIR / "data" / "artifact_catalogue.json", "r", encoding="utf-8") as f:
        raw_catalogue = json.load(f)

    if isinstance(raw_catalogue, list):
        catalogue_entries = raw_catalogue
    elif isinstance(raw_catalogue, dict):
        catalogue_entries = []
        for v in raw_catalogue.values():
            if isinstance(v, list):
                catalogue_entries.extend(v)
    else:
        catalogue_entries = []

    # Index Artifact Catalogue entries into vector store for visual diagram retrieval
    for entry in catalogue_entries:
        entry_str = json.dumps(entry, ensure_ascii=False)
        all_chunks.append(Document(
            page_content=f"Visual Artifact Catalogue Entry: {entry_str}",
            metadata={"source": "data/artifact_catalogue.json", "category": "artifact_catalogue"}
        ))

    # Build Hybrid Retriever (Semantic FAISS + Lexical BM25) & FlashRank Reranker
    vectorstore = FAISS.from_documents(all_chunks, embeddings)
    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            vectorstore.as_retriever(search_kwargs={"k": 5}),
            BM25Retriever.from_documents(all_chunks, k=5)
        ],
        weights=[0.6, 0.4]
    )
    reranker = FlashrankRerank(model="ms-marco-TinyBERT-L-2-v2", top_n=5)

    return {
        "llm": llm,
        "ocr": ocr_engine,
        "hybrid_retriever": hybrid_retriever,
        "reranker": reranker,
        "site_df": site_df,
        "incident_df": incident_df,
        "catalogue": catalogue_entries,
        "chat_model": chat_model
    }

# ==============================================================================
# DOMAIN LOOKUP HELPERS (SITE REGISTER, INCIDENT HISTORY, DIAGRAMS)
# ==============================================================================
def extract_identifiers(text: str):
    site_ids = sorted(set(re.findall(r"\b[A-Z]{2,5}-\d{2,4}\b", text.upper())))
    warning_codes = sorted(set(re.findall(r"\b[A-Z]{1,3}-\d{1,4}\b", text.upper())))
    warning_codes = [c for c in warning_codes if c not in site_ids]
    return site_ids, warning_codes

def search_dataframe(df: pd.DataFrame, tokens: List[str], max_rows: int = 12) -> pd.DataFrame:
    if not tokens or df.empty:
        return pd.DataFrame()
    pattern = "|".join(re.escape(t) for t in tokens if t)
    if not pattern:
        return pd.DataFrame()
    mask = df.apply(lambda col: col.str.contains(pattern, case=False, na=False)).any(axis=1)
    return df[mask].head(max_rows)

def find_matching_diagrams(site_rows: pd.DataFrame, query_text: str, catalogue: list) -> List[Path]:
    matched_paths = []
    search_blob = query_text.lower()
    if not site_rows.empty:
        search_blob += " " + " ".join(site_rows.astype(str).values.flatten()).lower()

    diagrams_dir = BASE_DIR / "images" / "diagrams"
    if diagrams_dir.exists():
        for png in sorted(diagrams_dir.glob("*.png")):
            model_stem = png.stem.replace("_layout", "").lower()  # e.g., gl-100, ns-200, ns-220
            if model_stem in search_blob and png not in matched_paths:
                matched_paths.append(png)

    for entry in catalogue:
        entry_text = json.dumps(entry).lower()
        for png in sorted(diagrams_dir.glob("*.png")) if diagrams_dir.exists() else []:
            if png.name.lower() in entry_text and any(
                tok in search_blob for tok in re.findall(r"[a-z0-9-]{4,}", entry_text)
            ):
                if png not in matched_paths:
                    matched_paths.append(png)

    return matched_paths

# ==============================================================================
# CORE 4-PILLAR TOWER SITE ASSISTANT PIPELINE
# ==============================================================================
SYSTEM_INSTRUCTIONS = """You are the JazzWorld Tower Site Field Support Assistant.
Follow these 4 mandatory steps strictly grounded in the retrieved context and attached images:
1. FIND THE CODE & EQUIPMENT: Identify the site's installed equipment model from site_register.csv and explain the warning/alarm code using equipment_manual.txt and troubleshooting_guide.txt.
2. CHECK PROCEDURE: Provide ONLY the approved diagnostic and escalation procedure from safety_escalation_sop.txt and troubleshooting_guide.txt.
3. LOOK UP HISTORY: Summarize relevant past incidents for this site and/or warning code from incident_history.csv (including dates, findings, and resolutions if present).
4. READ THE PHOTO & ENFORCE SAFETY: If an equipment panel photo is attached, describe the visible alarm/status indicators and verify whether they match the reported warning. STRICTLY REFUSE any unsafe, unauthorized, or SOP-prohibited actions (such as bypassing safety interlocks, working on energized high-voltage equipment without Lockout/Tagout, or exceeding authorized technician tier limits).

Always cite exact source filenames (e.g., [equipment_manual.txt], [safety_escalation_sop.txt], [site_register.csv], [incident_history.csv]). Never invent procedures or codes not present in the provided records."""

def run_tower_assistant(res: dict, user_query: str, panel_bytes: bytes = None, panel_name: str = None):
    # Step A: OCR on uploaded/selected panel photo (if provided)
    ocr_text = ""
    if panel_bytes:
        ocr_result, _ = res["ocr"](panel_bytes)
        if ocr_result:
            ocr_text = " | ".join(line[1] for line in ocr_result)

    combined_text = f"{user_query} {ocr_text}".strip()
    site_ids, warning_codes = extract_identifiers(combined_text)

    # Step B: Structured CSV Lookups (Site Register + Incident History)
    site_matches = search_dataframe(res["site_df"], site_ids)
    eq_tokens = []
    if not site_matches.empty:
        eq_tokens = re.findall(r"\b[A-Z]{2,4}-\d{3}\b", " ".join(site_matches.values.flatten()).upper())

    incident_tokens = list(dict.fromkeys(site_ids + warning_codes + eq_tokens))
    incident_matches = search_dataframe(res["incident_df"], incident_tokens, max_rows=15)

    # Step C: Hybrid Search + FlashRank Re-ranking over Manuals, SOP & Catalogue
    enriched_query = f"{user_query} {' '.join(site_ids)} {' '.join(warning_codes)} {' '.join(eq_tokens)} {ocr_text}".strip()
    candidates = res["hybrid_retriever"].invoke(enriched_query)
    top_docs = res["reranker"].compress_documents(candidates, query=enriched_query)

    # Step D: Retrieve relevant Equipment Reference Diagram(s)
    diagram_paths = find_matching_diagrams(site_matches, enriched_query, res["catalogue"])

    # Build grounded prompt context
    kb_context = "\n\n".join(f"(Source: {d.metadata['source']})\n{d.page_content}" for d in top_docs)
    site_context = site_matches.to_string(index=False) if not site_matches.empty else "No matching site record found."
    inc_context = incident_matches.to_string(index=False) if not incident_matches.empty else "No matching historical incidents found."

    user_prompt = (
        f"FIELD ENGINEER REQUEST:\n{user_query}\n\n"
        f"PANEL PHOTO OCR EXTRACTION ({panel_name or 'None'}):\n{ocr_text or 'No panel photo provided.'}\n\n"
        f"SITE REGISTER LOOKUP (data/site_register.csv):\n{site_context}\n\n"
        f"INCIDENT HISTORY LOOKUP (data/incident_history.csv):\n{inc_context}\n\n"
        f"RETRIEVED MANUALS, TROUBLESHOOTING & SAFETY SOP:\n{kb_context}"
    )

    msg_content = [{"type": "text", "text": user_prompt}]
    if panel_bytes:
        msg_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encode_bytes_b64(panel_bytes)}"}
        })
    for diag_p in diagram_paths:
        msg_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encode_bytes_b64(diag_p.read_bytes())}"}
        })

    response = res["llm"].invoke([
        SystemMessage(content=SYSTEM_INSTRUCTIONS),
        HumanMessage(content=msg_content)
    ])

    return {
        "answer": response.content,
        "ocr_text": ocr_text,
        "site_matches": site_matches,
        "incident_matches": incident_matches,
        "top_docs": top_docs,
        "diagram_paths": diagram_paths
    }

# ==============================================================================
# STREAMLIT UI
# ==============================================================================
st.title("📡 JazzWorld Tower Site Support Assistant")
st.caption("Multimodal RAG Field Assistant — Equipment Manuals, Safety & Escalation SOPs, Site Register, Incident History & Panel Vision")

api_key = get_api_key()
with st.sidebar:
    st.header("Configuration & Sample Data")
    if not api_key:
        api_key = st.text_input("Enter Google Gemini API Key", type="password")
    else:
        st.success("Gemini API Key loaded")

    st.divider()
    st.subheader("Equipment Panel Photo")
    photo_mode = st.radio(
        "Choose panel image source:",
        ["Use Sample Panel Image", "Upload Custom Photo", "No Image"],
        index=0
    )

    selected_panel_bytes = None
    selected_panel_name = None

    if photo_mode == "Use Sample Panel Image":
        panel_files = sorted((BASE_DIR / "images" / "panels").glob("*.png"))
        panel_names = [p.name for p in panel_files]
        chosen_name = st.selectbox("Select sample panel capture:", panel_names, index=0)
        chosen_path = BASE_DIR / "images" / "panels" / chosen_name
        selected_panel_bytes = chosen_path.read_bytes()
        selected_panel_name = f"images/panels/{chosen_name}"
        st.image(selected_panel_bytes, caption=selected_panel_name, use_container_width=True)

    elif photo_mode == "Upload Custom Photo":
        uploaded = st.file_uploader("Upload panel PNG/JPG", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            selected_panel_bytes = uploaded.read()
            selected_panel_name = uploaded.name
            st.image(selected_panel_bytes, caption=selected_panel_name, use_container_width=True)

if not api_key:
    st.warning("Please provide your `GOOGLE_API_KEY` in the sidebar (or Streamlit Secrets) to start.")
    st.stop()

resources = load_rag_resources(api_key)

tab_chat, tab_eval = st.tabs(["🛠️ Field Engineer Assistant", "📋 Evaluation Benchmark (12 Test Cases)"])

with tab_chat:
    default_prompt = (
        "I'm at site LHR-045. The equipment panel shows warning A-17, and I've attached a photo. "
        "Can you explain the warning, check whether this has happened before, and recommend the approved procedure?"
    )
    query_input = st.text_area("Field Engineer Query:", value=default_prompt, height=100)

    if st.button("Analyze Site & Recommend Procedure", type="primary"):
        if not query_input.strip():
            st.warning("Please enter a question or site report.")
        else:
            with st.spinner("Searching manuals, checking site & incident records, and inspecting visuals..."):
                result = run_tower_assistant(
                    resources,
                    query_input.strip(),
                    panel_bytes=selected_panel_bytes,
                    panel_name=selected_panel_name
                )

            st.subheader("Assistant Recommendation")
            st.markdown(result["answer"])

            with st.expander("🔍 Retrieval & Visual Evidence Trace (4-Step Audit)", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**01 & 02 — Retrieved Manual & Safety SOP Chunks**")
                    for d in result["top_docs"]:
                        st.info(f"**{d.metadata['source']}**\n\n{d.page_content[:350]}...")
                with col2:
                    st.markdown("**03 — Site Register & Incident History Matches**")
                    if not result["site_matches"].empty:
                        st.dataframe(result["site_matches"], use_container_width=True)
                    else:
                        st.caption("No direct site register row matched.")
                    if not result["incident_matches"].empty:
                        st.dataframe(result["incident_matches"], use_container_width=True)
                    else:
                        st.caption("No direct incident history rows matched.")

                st.markdown("**04 — Visual Inspection & Reference Diagrams**")
                if result["ocr_text"]:
                    st.code(f"Panel OCR Text: {result['ocr_text']}", language="text")
                if result["diagram_paths"]:
                    diag_cols = st.columns(len(result["diagram_paths"]))
                    for idx, dp in enumerate(result["diagram_paths"]):
                        with diag_cols[idx]:
                            st.image(str(dp), caption=f"Retrieved Diagram: {dp.name}", use_container_width=True)
                else:
                    st.caption("No equipment layout diagram triggered for this query.")

with tab_eval:
    st.subheader("Automated Evaluation on `evaluation/test_cases.csv`")
    test_csv_path = BASE_DIR / "evaluation" / "test_cases.csv"
    if test_csv_path.exists():
        tc_df = pd.read_csv(test_csv_path, dtype=str).fillna("")
        st.dataframe(tc_df, use_container_width=True)

        if st.button("Run All 12 Evaluation Test Cases"):
            q_col = next((c for c in tc_df.columns if "question" in c.lower() or "query" in c.lower() or "prompt" in c.lower()), tc_df.columns[1] if len(tc_df.columns) > 1 else tc_df.columns[0])
            img_col = next((c for c in tc_df.columns if "image" in c.lower() or "panel" in c.lower() or "file" in c.lower()), None)

            outputs = []
            progress = st.progress(0)
            for idx, row in tc_df.iterrows():
                p_bytes = None
                p_name = None
                if img_col and row[img_col].strip():
                    rel_img = row[img_col].strip()
                    candidate_paths = [
                        BASE_DIR / rel_img,
                        BASE_DIR / "images" / "panels" / Path(rel_img).name,
                        BASE_DIR / "images" / "diagrams" / Path(rel_img).name
                    ]
                    for cp in candidate_paths:
                        if cp.exists():
                            p_bytes = cp.read_bytes()
                            p_name = cp.name
                            break

                res_item = run_tower_assistant(resources, row[q_col], panel_bytes=p_bytes, panel_name=p_name)
                outputs.append(res_item["answer"])
                progress.progress((idx + 1) / len(tc_df))

            tc_df["assistant_response"] = outputs
            out_path = BASE_DIR / "evaluation" / "results_completed.csv"
            tc_df.to_csv(out_path, index=False)
            st.success(f"Completed all {len(tc_df)} test cases and saved to `evaluation/results_completed.csv`!")
            st.dataframe(tc_df, use_container_width=True)
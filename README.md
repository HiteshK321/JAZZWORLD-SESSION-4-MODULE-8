# JazzWorld Tower Site Support Assistant (Module 8 — Session 3)

**Live Deployed Application:** `<PASTE_YOUR_STREAMLIT_CLOUD_URL_HERE>`

## Capabilities
1. **Equipment & Warning Code Lookup:** Hybrid search (`FAISS` + `BM25`) with `FlashRank` re-ranking over `equipment_manual.txt` and `troubleshooting_guide.txt`.
2. **Approved Safety & Escalation SOP Enforcement:** Grounds procedures in `safety_escalation_sop.txt` and strictly refuses unauthorized or unsafe actions.
3. **Site Register & Incident History Integration:** Queries `site_register.csv` and `incident_history.csv` for installed hardware models and historical incident resolutions.
4. **Multimodal Panel Vision & Diagram Retrieval:** Combines `RapidOCR` + Gemini Vision to inspect uploaded equipment panel images (`images/panels/`) and retrieves matching layout diagrams (`images/diagrams/`) via `artifact_catalogue.json`.

## Local Execution
```bash
pip install -r requirements.txt
streamlit run app.py
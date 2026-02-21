# 🌾 KrishiSahay
### Generative AI–Powered Agricultural Query Resolution System

KrishiSahay is a RAG (Retrieval-Augmented Generation) system that answers farmers' queries on crops, pests, fertilizers, irrigation, and government schemes — with **multilingual support** (7 Indian languages) and **voice input**.

---

## 🚀 Quick Start (10 minutes)

### 1. Clone / Extract Project
```bash
cd krishisahay
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env — set IBM_API_KEY and IBM_PROJECT_ID if you have them
# Or leave DEMO_MODE=true to run without IBM credentials
```

### 4. Build FAISS Index
```bash
python build_index.py
```

### 5. Start Server
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Open Browser
Visit: **http://localhost:8000**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FRONTEND (HTML/JS)                   │
│  Language Selector │ Text Input │ Voice Input (Web API) │
└──────────────────────────┬──────────────────────────────┘
                           │ POST /query
                           ▼
┌─────────────────────────────────────────────────────────┐
│                  FASTAPI BACKEND                        │
│                                                         │
│  Language Detection ──► Translate to English            │
│                                  │                      │
│                          RAG Pipeline                   │
│                    ┌─────────────┴──────────────┐       │
│                    │  sentence-transformers      │       │
│                    │  all-MiniLM-L6-v2           │       │
│                    └─────────────┬──────────────┘       │
│                                  │ embed query           │
│                    ┌─────────────▼──────────────┐       │
│                    │   FAISS Vector Store        │       │
│                    │   Agricultural Knowledge    │       │
│                    └─────────────┬──────────────┘       │
│                                  │ top-3 chunks          │
│                    ┌─────────────▼──────────────┐       │
│                    │  IBM Watsonx / Granite LLM  │       │
│                    │  (or knowledge base fallback│       │
│                    └─────────────┬──────────────┘       │
│                                  │                       │
│              Translate back to user's language           │
│              Log to SQLite ──► Return JSON               │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
krishisahay/
├── backend/
│   ├── __init__.py
│   ├── main.py          # FastAPI app + all endpoints
│   ├── retriever.py     # FAISS semantic search
│   ├── llm.py           # IBM Watsonx + fallback
│   ├── translator.py    # Multilingual translation
│   └── database.py      # SQLite logging
├── frontend/
│   └── index.html       # Complete single-page UI
├── data/
│   ├── knowledge_base.json   # Agricultural Q&A (20 entries)
│   └── queries.db            # Auto-created SQLite DB
├── models/
│   ├── faiss.index      # Auto-created after build_index.py
│   └── metadata.pkl     # Auto-created after build_index.py
├── build_index.py       # Build FAISS index (run once)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔑 IBM Watsonx Setup

1. Sign up at https://cloud.ibm.com
2. Create a Watsonx.ai project at https://dataplatform.cloud.ibm.com
3. Generate API key at https://cloud.ibm.com/iam/apikeys
4. Copy Project ID from your project settings
5. Add to `.env`:
   ```
   IBM_API_KEY=your_api_key
   IBM_PROJECT_ID=your_project_id
   DEMO_MODE=false
   ```

**Recommended model**: `ibm/granite-13b-instruct-v2` (good for Indian languages)

---

## 🌐 API Endpoints

| Method | Endpoint   | Description                    |
|--------|------------|--------------------------------|
| POST   | /query     | Main query endpoint            |
| GET    | /health    | Server status                  |
| GET    | /stats     | Query statistics               |
| GET    | /history   | Recent query history           |
| GET    | /languages | Supported languages list       |
| POST   | /feedback  | Submit answer feedback         |

### Example Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What fertilizer for wheat?", "language": "en"}'
```

---

## 🗣️ Supported Languages

| Code | Language  |
|------|-----------|
| en   | English   |
| hi   | Hindi     |
| ta   | Tamil     |
| te   | Telugu    |
| mr   | Marathi   |
| bn   | Bengali   |
| pa   | Punjabi   |

---

## 📊 Knowledge Base

Currently includes 20 curated entries covering:
- **Crop Diseases**: wheat yellowing, rice blast, potato late blight, powdery mildew
- **Pest Control**: bollworm, whitefly, brown planthopper, fall armyworm
- **Fertilizers**: rice, wheat, sugarcane, DAP vs urea comparison
- **Government Schemes**: PM-KISAN, PMFBY, Kisan Credit Card, SMAM machinery
- **Irrigation**: drip irrigation, PMKSY subsidy
- **Soil Health**: organic matter, green manuring, soil testing

To add more entries, edit `data/knowledge_base.json` and re-run `python build_index.py`.

---

## 🔧 Extending the System

### Add more knowledge
Edit `data/knowledge_base.json` following the existing schema, then run:
```bash
python build_index.py
```

### Use a different LLM
Edit `backend/llm.py` — replace the `WatsonxLLM.generate()` with any other LLM:
```python
# HuggingFace example:
from transformers import pipeline
pipe = pipeline("text2text-generation", model="google/flan-t5-large")
answer = pipe(prompt)[0]["generated_text"]
```

---

## 🆘 Troubleshooting

**FAISS index not found** → Run `python build_index.py` first

**IBM API error** → Set `DEMO_MODE=true` in `.env` to use knowledge base fallback

**Translation not working** → `googletrans` can be flaky; the system falls back to English output

**Voice not working** → Only supported in Chrome/Edge on HTTPS or localhost

---

## 📞 Farmer Support Resources
- Kisan Call Centre: **1800-180-1551** (toll-free)
- PM-KISAN: pmkisan.gov.in
- PMFBY: pmfby.gov.in
- mKisan Portal: mkisan.gov.in

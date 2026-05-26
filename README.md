# IntelliHire

AI-powered recruitment screening. Upload a job description and candidate CVs — IntelliHire ranks every candidate, explains the match, and generates a ready-to-use interview kit in minutes.

---

## Local Setup Guide

### Prerequisites

- Python 3.12 or higher
- A [Chutes AI](https://chutes.ai) API key (or any OpenAI-compatible LLM endpoint)
- Git

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/intellihire.git
cd intellihire
```

---

### Step 2 — Create a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` appear at the start of your terminal prompt.

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs Streamlit, pdfplumber, sentence-transformers, scikit-learn, pandas, and the OpenAI client. On first run, `sentence-transformers` will also download the `all-MiniLM-L6-v2` embedding model (~90 MB) and cache it locally.

---

### Step 4 — Configure environment variables

Copy the example environment file and fill in your API key:

**Windows**
```bash
copy .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Open `.env` in any text editor and set your values:

```
CHUTES_API_KEY=your_api_key_here
CHUTES_BASE_URL=https://llm.chutes.ai/v1
CHUTES_MODEL=Qwen/Qwen3-32B-TEE
```

| Variable | Required | Description |
|---|---|---|
| `CHUTES_API_KEY` | Yes | Your Chutes AI (or OpenAI-compatible) API key |
| `CHUTES_BASE_URL` | No | LLM endpoint base URL. Defaults to `https://llm.chutes.ai/v1` |
| `CHUTES_MODEL` | No | Model identifier. Defaults to `Qwen/Qwen3-32B-TEE` |

> **Using a different LLM?** You can point IntelliHire at any OpenAI-compatible endpoint by changing `CHUTES_BASE_URL` and `CHUTES_MODEL`. For example, to use OpenAI's API set `CHUTES_BASE_URL=https://api.openai.com/v1` and `CHUTES_MODEL=gpt-4o-mini`.

---

### Step 5 — Run the application

```bash
python -m streamlit run app.py
```

Streamlit will start a local server and open the app in your browser automatically. If it does not open, navigate to:

```
http://localhost:8501
```

---

### Step 6 — Use the app

1. **Paste a job description** into the text area on the left. Any sector works — tech, retail, banking, construction, F&B, healthcare, etc.
2. **Upload candidate CVs** on the right. Accepts `.pdf` and `.txt` files. Multiple files can be uploaded at once.
3. **Set how many top candidates** to analyse in depth using the slider (1–10).
4. Click **Run IntelliHire Agent**.
5. Review the ranked shortlist, score breakdowns, AI recruiter analysis, and interview kits on the results page.
6. Download the full **Recruiter Report CSV** for use in your ATS or spreadsheet.

---

## Project Structure

```
intellihire/
├── app.py              # Streamlit application entry point
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── src/
│   ├── ingest.py       # Document parsing and text extraction
│   ├── match.py        # Scoring engine and candidate ranking
│   └── explain.py      # LLM-powered recruiter report generation
├── candidates/         # Auto-created — stores uploaded CVs per run
├── data/               # Auto-created — stores job description text files
└── outputs/            # Auto-created — stores recruiter report CSVs
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'streamlit'`**
Your virtual environment is not activated. Run `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS/Linux) before running the app.

**`Missing CHUTES_API_KEY`**
The `.env` file is missing or `CHUTES_API_KEY` is not set. Follow Step 4 above.

**Blank results after uploading a PDF**
The PDF is likely image-based or scanned. IntelliHire requires machine-readable (text-layer) PDFs. Convert the file to a text-layer PDF or use a `.txt` version of the CV.

**Port 8501 already in use**
Run on a different port:
```bash
python -m streamlit run app.py --server.port 8502
```

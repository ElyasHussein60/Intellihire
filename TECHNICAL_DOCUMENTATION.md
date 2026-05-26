# IntelliHire — Technical Documentation

**Version:** 1.0  
**Last updated:** 2026-05-27  
**Stack:** Python 3.12 · Streamlit · sentence-transformers · OpenAI-compatible LLM API

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Repository Structure](#2-repository-structure)
3. [Architecture](#3-architecture)
4. [Environment & Configuration](#4-environment--configuration)
5. [Installation & Running](#5-installation--running)
6. [Module Reference — `src/ingest.py`](#6-module-reference--srcingestpy)
7. [Module Reference — `src/match.py`](#7-module-reference--srcmatchpy)
8. [Module Reference — `src/explain.py`](#8-module-reference--srcexplainpy)
9. [Application Layer — `app.py`](#9-application-layer--apppy)
10. [Scoring Algorithm — Deep Dive](#10-scoring-algorithm--deep-dive)
11. [LLM Integration](#11-llm-integration)
12. [Data Models](#12-data-models)
13. [File Management & Persistence](#13-file-management--persistence)
14. [Error Handling & Resilience](#14-error-handling--resilience)
15. [UI & Frontend](#15-ui--frontend)
16. [CSV Export Schema](#16-csv-export-schema)
17. [Constants & Tunable Parameters](#17-constants--tunable-parameters)
18. [End-to-End Data Flow](#18-end-to-end-data-flow)
19. [Extension Points](#19-extension-points)

---

## 1. System Overview

IntelliHire is a sector-agnostic AI recruitment screening platform. Given a plain-text job description (JD) and a set of candidate CVs in PDF or TXT format, it:

1. Parses and cleans all documents.
2. Extracts a structured role profile (requirements, responsibilities, competencies) from the JD using an LLM, with a regex-based heuristic fallback.
3. Scores every candidate across five weighted dimensions using a combination of semantic embeddings and lexical matching.
4. Sends the top-N ranked candidates to an LLM to generate a structured recruiter report: pros/cons, interview questions, practical tests, risk level, and a hiring verdict.
5. Renders an interactive Streamlit dashboard and exports results to a CSV.

The system is designed to degrade gracefully at every failure point: if the LLM is unavailable the scoring pipeline continues using heuristics, and if the LLM returns malformed JSON it attempts an auto-repair call before falling back to score-derived explanations.

---

## 2. Repository Structure

```
intellihire/
├── app.py                   # Streamlit application entry point
├── requirements.txt         # Python dependencies
├── .env                     # Runtime secrets (not committed)
├── .env.example             # Environment variable template
│
├── src/
│   ├── ingest.py            # Document parsing, text extraction, validation
│   ├── match.py             # Scoring engine, role profile extraction, ranking
│   └── explain.py           # LLM-powered recruiter report generation
│
├── candidates/              # Auto-created. Stores uploaded CVs per run.
│   └── job_<YYYYMMDD_HHMMSS>/
│       └── <candidate_filename>.(pdf|txt)
│
├── data/                    # Auto-created. Stores JD text files per run.
│   ├── job_description_latest.txt
│   └── <run_id>_job_description.txt
│
├── outputs/                 # Auto-created. Stores recruiter report CSVs.
│   ├── intellihire_recruiter_report_latest.csv
│   └── <run_id>_recruiter_report.csv
│
└── tests/                   # Reserved for future test suite
```

---

## 3. Architecture

IntelliHire follows a linear four-stage pipeline. Each stage is encapsulated in its own module or layer.

```
┌──────────────────────────────────────────────────────────────┐
│                        User (Browser)                        │
│             Pastes JD  ·  Uploads CVs  ·  Sets top-N        │
└────────────────────────────┬─────────────────────────────────┘
                             │  Streamlit form submit
┌────────────────────────────▼─────────────────────────────────┐
│                     app.py  (UI Layer)                       │
│  • Validates inputs          • Orchestrates pipeline calls   │
│  • Manages session state     • Renders results               │
│  • Persists files            • Exports CSV                   │
└──────┬──────────────────────────────────────────────┬────────┘
       │ validate_job_description()                    │ explain_top_candidates()
       │ parse_uploaded_files()                        │
┌──────▼────────────────┐              ┌───────────────▼──────────────────┐
│   src/ingest.py        │              │         src/explain.py           │
│  (Ingest Layer)        │              │        (Explain Layer)           │
│                        │              │                                  │
│  • PDF text extract    │              │  • Builds batch LLM prompt       │
│  • TXT text extract    │              │  • Calls Chutes AI / OpenAI API  │
│  • Text cleaning       │              │  • Parses JSON response          │
│  • Word count          │              │  • Repairs malformed JSON        │
│  • Validation          │              │  • Normalises explanation fields │
│  → CandidateDocument   │              │  • Falls back to score-derived   │
└──────┬────────────────┘              │    explanations on failure        │
       │ List[CandidateDocument]        │  → Dict[filename, Explanation]   │
┌──────▼────────────────────────────┐  └──────────────────────────────────┘
│           src/match.py            │
│          (Match Layer)            │
│                                   │
│  • extract_role_profile()         │
│    ├─ LLM extraction (primary)    │
│    └─ Regex fallback              │
│  • load_embedding_model()         │
│  • Batch encode JD + all CVs      │
│  • cosine_similarity() for each   │
│  • 5-dimension scoring            │
│  • apply_score_caps()             │
│  • apply_experience_cap()         │
│  • Sort by final_score desc       │
│  → List[MatchResult]              │
└───────────────────────────────────┘
```

### Dependency graph

```
app.py
  └── src.ingest  (validate_job_description, parse_uploaded_files)
  └── src.match   (rank_candidates)
  └── src.explain (explain_top_candidates)

src.match
  └── src.ingest  (CandidateDocument)

src.explain
  └── src.match   (MatchResult)
```

---

## 4. Environment & Configuration

All runtime configuration is loaded from a `.env` file at the project root via `python-dotenv`.

| Variable | Required | Default | Description |
|---|---|---|---|
| `CHUTES_API_KEY` | **Yes** | — | API key for the Chutes AI LLM endpoint (OpenAI-compatible) |
| `CHUTES_BASE_URL` | No | `https://llm.chutes.ai/v1` | Base URL for the LLM API |
| `CHUTES_MODEL` | No | `Qwen/Qwen3-32B-TEE` | LLM model identifier used for both role extraction and explanations |

**Example `.env`:**
```
CHUTES_API_KEY=your_api_key_here
CHUTES_BASE_URL=https://llm.chutes.ai/v1
CHUTES_MODEL=Qwen/Qwen3-32B-TEE
```

The `CHUTES_BASE_URL` and `CHUTES_MODEL` fields follow the OpenAI client interface, so any OpenAI-compatible endpoint (e.g. OpenAI, Together AI, Ollama with an OpenAI wrapper) can be substituted without code changes.

If `CHUTES_API_KEY` is missing at runtime:
- `src/match.py::get_chutes_client()` returns `None`, causing `extract_role_profile()` to skip LLM extraction and use the heuristic fallback.
- `src/explain.py::get_chutes_client()` raises `ValueError`, which `app.py` catches and surfaces as a Streamlit error before the explain step runs.

---

## 5. Installation & Running

**Prerequisites:** Python 3.12+

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env        # Windows
cp .env.example .env          # macOS / Linux
# Then edit .env with your CHUTES_API_KEY

# 4. Run the application
streamlit run app.py
```

The app is served at `http://localhost:8501` by default.

**First run note:** On first execution `sentence-transformers` will download the `all-MiniLM-L6-v2` model (~90 MB) and cache it locally. Subsequent runs load from cache immediately.

---

## 6. Module Reference — `src/ingest.py`

Responsible for all document I/O: reading raw file bytes, extracting text, cleaning, and validating inputs.

### `CandidateDocument` (dataclass)

The canonical data structure for a parsed candidate.

| Field | Type | Description |
|---|---|---|
| `filename` | `str` | Original uploaded filename |
| `text` | `str` | Cleaned extracted text |
| `word_count` | `int` | Word count after cleaning |
| `source` | `str` | `"upload"` or `"seed"` |
| `warning` | `str \| None` | Parse-quality warning, if any |

### `clean_text(text: str) → str`

Normalises raw extracted text before any downstream processing.

Operations (in order):
1. Replace null bytes (`\x00`) with space.
2. Normalise all line endings to `\n`.
3. Collapse consecutive spaces/tabs to a single space.
4. Collapse three or more consecutive newlines to two.
5. Strip leading/trailing whitespace.

### `count_words(text: str) → int`

Returns the number of word tokens using `\b\w+\b` regex matching.

### `validate_job_description(jd_text: str, min_words: int = 50) → dict`

Validates the JD before the pipeline runs.

**Returns:**
```python
{
    "is_valid": bool,
    "cleaned_text": str,
    "word_count": int,
    "warnings": list[str]
}
```

Warnings are generated if the text is empty or below `min_words`. The `is_valid` flag is `True` only when `warnings` is empty. `app.py` checks `word_count == 0` to hard-stop the pipeline.

### `extract_text_from_txt(file_bytes: bytes) → str`

Decodes bytes as UTF-8; falls back to latin-1 with `errors="ignore"` on `UnicodeDecodeError`.

### `extract_text_from_pdf(file_bytes: bytes) → str`

Opens a PDF from in-memory bytes using `pdfplumber`. Iterates over all pages, calls `page.extract_text()`, and joins non-empty results with double newlines.

**Limitation:** Image-only or scanned PDFs will return empty text; `parse_resume_file` sets a warning in this case.

### `parse_resume_file(filename, file_bytes, source="upload") → CandidateDocument`

Dispatches to the correct extractor based on file extension (`.txt` or `.pdf`). Cleans and counts words. Sets warnings for:
- Unsupported file type
- Empty extraction (likely scanned/image PDF)
- Very low word count (< 30 words)
- Any exception during parsing

Always returns a `CandidateDocument` — never raises.

### `parse_uploaded_files(uploaded_files) → list[CandidateDocument]`

Iterates over Streamlit `UploadedFile` objects, calling `parse_resume_file` for each. The `uploaded_file.getvalue()` call reads the full in-memory byte buffer.

### `load_seed_candidates(folder_path="candidates") → list[CandidateDocument]`

Loads all `.txt` and `.pdf` files from a local folder on disk. Used for demos and development seeding. Not called by `app.py` in normal operation.

---

## 7. Module Reference — `src/match.py`

The core intelligence layer. Handles role profile extraction, embedding generation, multi-dimensional scoring, score capping, and candidate ranking.

### Constants

#### `MODEL_NAME`
```python
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
```
The embedding model used for all semantic comparisons. Cached in `_model_cache` after first load to avoid repeated disk I/O across Streamlit reruns.

#### `ACTION_EVIDENCE_TERMS`
A list of 43 action verbs (e.g. `"managed"`, `"led"`, `"deployed"`, `"optimised"`) scanned across CV text to detect competency evidence. Used by `extract_competency_evidence`.

#### `WEAK_WORDS`
A set of 45 low-information words (e.g. `"skill"`, `"experience"`, `"good"`, `"the"`) excluded from meaningful-word tokenisation. Prevents noise from inflating match scores.

#### `SECTION_HEADINGS`, `NOISE_REQUIREMENTS`, `BAD_REQUIREMENT_PHRASES`
Filter lists used by `clean_requirement_item` to discard section headers, generic people/group nouns, and phrases that read as JD boilerplate rather than actual requirements.

#### `COMMON_REQUIREMENT_KEYWORDS`
A curated list of ~80 domain-specific keywords spanning Technology, Finance, Construction, Retail/F&B, and General skills. Used by the heuristic fallback extractor to directly scan JD lines for known skill terms.

---

### Data Models

#### `RoleProfile` (dataclass)

Structured representation of what the JD asks for.

| Field | Type | Description |
|---|---|---|
| `role_title` | `str` | Short role title (e.g. "Backend Engineer") |
| `industry` | `str` | Inferred industry (e.g. "Technology", "Construction") |
| `must_have_requirements` | `list[str]` | Essential hard skills and qualifications |
| `nice_to_have_requirements` | `list[str]` | Preferred but optional requirements |
| `responsibilities` | `list[str]` | Key responsibilities extracted from JD |
| `competencies` | `list[str]` | Soft skills and behavioural competencies |

**Method `all_requirements() → list[str]`:** Returns a deduped union of must-haves + nice-to-haves + responsibilities. Used to build the full requirements display in the UI.

#### `MatchResult` (dataclass)

Complete scoring result for one candidate.

| Field | Type | Description |
|---|---|---|
| `rank` | `int` | Position in sorted results (1 = best) |
| `filename` | `str` | CV filename |
| `score` / `final_score` | `float` | Composite score (0–1, both fields hold the same value) |
| `semantic_score` | `float` | JD↔CV cosine similarity (0–1) |
| `skill_match_score` | `float` | Requirement match score (0–1) |
| `competency_score` | `float` | Competency evidence score (0–0.75) |
| `parse_quality_score` | `float` | CV text quality score (0–1) |
| `domain_score` | `float` | Role focus / domain alignment score (0–1) |
| `required_skills` | `list[str]` | All requirements extracted from JD |
| `matched_skills` | `list[str]` | Requirements found in this CV |
| `missing_skills` | `list[str]` | Requirements absent from this CV |
| `competency_evidence` | `list[str]` | Action verbs / responsibilities found |
| `role_title` | `str` | Role title from the RoleProfile |
| `industry` | `str` | Industry from the RoleProfile |
| `word_count` | `int` | CV word count |
| `source` | `str` | `"upload"` or `"seed"` |
| `text` | `str` | Full cleaned CV text |
| `warning` | `str \| None` | Parse warning inherited from CandidateDocument |

**Method `to_dict() → dict`:** Serialises the result to a flat dictionary for CSV export.

---

### Role Profile Extraction

#### `extract_role_profile(jd_text: str) → RoleProfile`

Top-level entry point for role extraction. Attempts LLM extraction; merges result with heuristic fallback; returns a `RoleProfile`.

```
extract_role_profile(jd_text)
  ├─ try: extract_role_profile_with_llm(jd_text)  →  llm_profile
  │        (returns None on any exception or missing API key)
  └─ merge_role_profiles(jd_text, llm_profile)
       ├─ extract_role_profile_fallback(jd_text)   →  fallback_profile
       └─ merges and dedupes both profiles
```

#### `extract_role_profile_with_llm(jd_text: str) → RoleProfile | None`

Sends up to 5 500 characters of the JD to the LLM with a structured JSON schema prompt. Returns `None` if the API key is absent or on any exception.

**Prompt strategy:**
- Temperature `0.1` for deterministic, factual extraction.
- `max_tokens=650` to keep the response bounded.
- First attempts `response_format={"type": "json_object"}` (supported by some endpoints); falls back to plain completion if that raises an exception.
- Instructs the model to return only atomic 2–6 word requirements and to avoid inventing or restating section headings.

#### `extract_role_profile_fallback(jd_text: str) → RoleProfile`

Pure heuristic extraction:
1. `get_section_lines()` locates lines under `required skills`, `requirements`, `must have`, `qualifications` headings.
2. Falls back to all bullet-pointed lines (`^\s*[-•]`) if no headings found.
3. Scans each line for entries from `COMMON_REQUIREMENT_KEYWORDS`.
4. Extracts experience-year phrases (e.g. "3+ years of experience") as requirements.
5. Applies `clean_requirement_item` and `split_requirement_candidates` to normalise items.
6. Extracts `role_title` from the first short non-bullet line in the JD header.

#### `merge_role_profiles(jd_text, llm_profile) → RoleProfile`

Combines LLM and fallback profiles:
- Dedupes `must_have_requirements` from both sources (fallback + LLM).
- If merged list has < 4 items, trusts fallback exclusively (guards against LLM under-extraction).
- Caps must-haves at 14 items, nice-to-haves at 8, responsibilities at 8.
- Uses LLM values for `role_title` and `industry` if available, else fallback.

---

### Requirement Cleaning Pipeline

All extracted requirements pass through this chain:

```
split_requirement_candidates(item)   →  list of atomic parts
  └─ clean_requirement_item(part)    →  str | None
       └─ applied in clean_requirement_list() with deduplication and max_items cap
```

#### `split_requirement_candidates(item: str) → list[str]`
Normalises `and/or` and ` / ` separators, then splits on `,`, `;`, or `or` if the item is short enough (≤ 18 words). Prevents one compound sentence from counting as one requirement.

#### `clean_requirement_item(item: str) → str | None`
Strips list markers (`-`, `•`, numbers), collapses whitespace, and returns `None` if the item:
- Is a recognised section heading
- Is a noise people/group noun
- Matches a bad-phrase prefix
- Is fewer than 3 characters
- Exceeds 10 words (too long to be atomic)
- Contains zero meaningful words after filtering `WEAK_WORDS`

---

### Embedding & Semantic Scoring

#### `load_embedding_model(model_name=MODEL_NAME) → SentenceTransformer`

Loads the model into a module-level `_model_cache` dict on first call. Subsequent calls return the cached instance with no I/O overhead. Raises a descriptive `ImportError` if `sentence-transformers` is not installed.

#### `rank_candidates(jd_text, candidates, top_n=None) → list[MatchResult]`

The main orchestration function of `src/match.py`.

**Steps:**
1. Filter out candidates with empty text (`filter_valid_candidates`).
2. Extract role profile (`extract_role_profile`).
3. Extract required years from JD (`extract_required_years_from_jd`).
4. Load embedding model.
5. **Single batch encode** of `[jd_text] + [cv.text for cv in candidates]` — all documents encoded together for efficiency.
6. Compute pairwise `cosine_similarity(jd_embedding, candidate_embeddings)` for semantic scores.
7. For each candidate, compute the remaining four scoring dimensions (see §10).
8. Compute `final_score` using weighted formula.
9. Apply `apply_score_caps` and `apply_experience_cap`.
10. Sort by `final_score` descending and assign `rank`.
11. Return all results (or `results[:top_n]` if specified).

---

### Requirement Match Scoring

#### `calculate_requirement_match_score(role_profile, candidate_text, model) → tuple[float, list[str], list[str]]`

Returns `(score, matched_requirements, missing_requirements)`.

Calls `calculate_group_match_score` three times:
- **Must-haves** — semantic threshold `0.61`, weight `0.75`
- **Nice-to-haves** — semantic threshold `0.58`, weight `0.10`
- **Responsibilities** — semantic threshold `0.57`, weight `0.15`

Weights are renormalised to the available groups (e.g. if there are no nice-to-haves, the remaining weights are rescaled to sum to 1.0).

#### `calculate_group_match_score(requirements, candidate_text, model, semantic_threshold) → tuple[float, list[str], list[str]]`

Per-requirement hybrid matching:

1. Splits candidate text into chunks using `split_candidate_text_into_chunks` (splits on newlines, periods, semicolons, bullet characters; caps at 90 chunks of max 350 chars each).
2. Encodes requirements and chunks together with `model.encode(..., normalize_embeddings=True)`.
3. Builds a `cosine_similarity` matrix of shape `(n_requirements × n_chunks)`.
4. For each requirement:
   - Runs `lexical_requirement_match` (exact substring or ≥75% keyword overlap).
   - Takes the max cosine score across all chunks.
   - If lexical match: `adjusted_score = max(semantic_best, 0.92)` (boosts to near-perfect).
   - If no lexical match: `adjusted_score = semantic_best`.
   - Marks as matched if lexical match OR `semantic_best ≥ threshold`.
5. Group score: `(0.78 × matched_ratio) + (0.22 × mean_item_scores)`.

#### `lexical_requirement_match(requirement: str, candidate_text: str) → bool`

Returns `True` if:
- The full normalised requirement string appears as a substring in the normalised candidate text, **or**
- ≥ 75% of the requirement's meaningful words (filtered by `WEAK_WORDS`) appear in the candidate text.

---

### Role Focus Score

#### `calculate_role_focus_score(role_profile, candidate_text, model) → float`

Measures how well the candidate's background aligns with the overall role profile (not individual requirements).

Constructs a composite `role_profile_text` string including title, industry, must-haves, nice-to-haves, and responsibilities. Encodes this alongside the CV (truncated to 4 500 chars).

Final score:
```
role_focus_score = 0.70 × semantic_role_focus + 0.30 × lexical_role_focus
```

Where `lexical_role_focus = matched_role_words / total_role_words`.

---

### Competency Score

#### `calculate_competency_score(candidate_text, role_profile) → tuple[float, list[str]]`

Returns `(score, evidence_list)`.

Evidence is collected from two sources:
1. **Role-specific:** Items from `role_profile.responsibilities` and `role_profile.competencies` that pass `lexical_requirement_match` against the CV.
2. **Generic actions:** Up to 4 terms from `ACTION_EVIDENCE_TERMS` found in the CV text (regex word-boundary match).

Score: `min(len(evidence) / 10, 0.75)` — capped at 0.75 to prevent generic action verbs from dominating the final score.

---

### Parse Quality Score

#### `calculate_parse_quality_score(candidate: CandidateDocument) → float`

| Condition | Score |
|---|---|
| Any parse warning present | 0.55 |
| `word_count ≥ 180` | 1.00 |
| `word_count ≥ 100` | 0.85 |
| `word_count ≥ 50` | 0.70 |
| `word_count < 50` | 0.45 |

---

### Experience Scoring

#### `extract_required_years_from_jd(jd_text: str) → int | None`
Scans for patterns like "3+ years of experience", "minimum of 5 years", "at least 2 years". Returns the **maximum** year figure found, or `None`.

#### `extract_candidate_years_from_cv(cv_text: str) → int | None`
Same patterns applied to CV text. Returns the maximum stated experience figure.

#### `calculate_experience_score(required_years, candidate_years) → float`

| Condition | Score |
|---|---|
| No years required | 0.75 |
| Years required but not stated in CV | 0.35 |
| Candidate meets or exceeds requirement | 1.00 |
| Otherwise | `max(0.15, candidate_years / required_years)` |

---

### Score Capping

Two capping functions apply after the raw weighted average is computed to prevent inflated scores for clearly unsuitable candidates.

#### `apply_score_caps(final_score, role_profile, matched_requirements, requirement_match_score) → float`

Caps the score based on how many **must-have** requirements are matched:

| Must-have coverage | Cap |
|---|---|
| 0 matched | 0.42 |
| < 25% matched | 0.55 |
| < 50% matched | 0.68 |
| `requirement_match_score < 0.45` | 0.72 |
| Otherwise | Uncapped |

#### `apply_experience_cap(final_score, required_years, candidate_years) → float`

Caps the score based on the experience ratio `candidate_years / required_years`:

| Experience ratio | Cap |
|---|---|
| No requirement stated | Uncapped |
| Candidate years unknown | 0.58 |
| ratio < 0.30 | 0.60 |
| ratio < 0.50 | 0.68 |
| ratio < 0.75 | 0.76 |
| ratio ≥ 0.75 | Uncapped |

---

## 8. Module Reference — `src/explain.py`

Generates structured AI recruiter reports for top-ranked candidates using an LLM.

### `CandidateExplanation` (dataclass)

| Field | Type | Description |
|---|---|---|
| `pros` | `dict[str, list[str]]` | Keys: `skills`, `competency`, `personality_work_style`. Each value is a list of up to 2 short advantage statements. |
| `cons` | `dict[str, list[str]]` | Same structure as `pros`. Lists gaps or concerns. |
| `interview_questions` | `list[dict[str, str]]` | Up to 2 questions. Each dict has `question`, `purpose`, `good_answer_signals`. |
| `practical_tests` | `list[dict[str, str]]` | Up to 1 test. Dict has `test_title`, `task`, `time_limit`, `what_it_checks`, `scoring_guide`. |
| `verdict` | `str` | Short hiring recommendation sentence. |
| `risk_level` | `str` | `"Low"`, `"Medium"`, or `"High"`. |

**Method `to_dict() → dict`:** Full serialisation for export.

---

### `explain_top_candidates(jd_text, results, model=DEFAULT_MODEL) → dict[str, CandidateExplanation]`

Main entry point. Sends all top-N candidates in a **single batch LLM call** and returns a `filename → CandidateExplanation` mapping.

```
explain_top_candidates(jd_text, results)
  │
  ├─ build_batch_prompt(jd_text, results)
  │    ├─ System: expert recruiter persona, strict JSON-only instructions
  │    └─ User: JD + per-candidate summaries + required output schema
  │
  ├─ call_llm_json(client, model, messages, max_tokens=1000)
  │    ├─ Tries response_format={"type": "json_object"}
  │    └─ Falls back to plain completion on exception
  │
  ├─ safe_parse_json(raw_output)
  │    └─ On JSONDecodeError:
  │         └─ build_repair_prompt(broken_json)
  │              └─ call_llm_json (second call to repair)
  │                   └─ On failure: build_fallback_explanation() for all candidates
  │
  └─ For each parsed candidate:
       ├─ normalize_explanation(item)
       └─ If filename missing from response: build_fallback_explanation(result)
```

### `build_candidate_summary(result: MatchResult) → str`

Serialises a `MatchResult` into a plain-text block for inclusion in the LLM prompt. Includes all scores, matched/missing requirements, competency evidence, and the first 700 characters of the CV text.

### `build_batch_prompt(jd_text, results) → list[dict[str, str]]`

Constructs the `[system, user]` message array. The system prompt:
- Instructs JSON-only output (no markdown, no code fences, no trailing commas).
- Prohibits inventing experience, education, or personality.
- Prohibits inferring protected characteristics.

The user message includes the JD (first 1 800 chars) and all candidate summaries, with the exact required JSON schema inline.

### JSON Repair Flow

`build_repair_prompt(broken_json: str) → list[dict[str, str]]` passes up to 4 000 chars of malformed JSON to a second LLM call with a minimal repair-focused system prompt. This handles common failure modes like unclosed brackets, unescaped quotes, or truncated output.

### Normalisation Functions

These functions ensure the parsed LLM output conforms to the expected schema regardless of minor structural deviations:

- **`normalize_pros_cons(section)`** — Ensures the pros/cons dict has exactly the three expected keys; caps each list at 2 items.
- **`normalize_questions(value)`** — Ensures each question dict has `question`, `purpose`, `good_answer_signals`; caps at 2 questions.
- **`normalize_tests(value)`** — Ensures each test dict has the five required fields; caps at 1 test.
- **`ensure_list(value)`** — Coerces scalars or `None` to a list.
- **`clean_json_text(raw_text)`** — Strips markdown fences, extracts the outermost `{...}` block, and normalises smart quotes to ASCII quotes.

### `build_fallback_explanation(result: MatchResult) → CandidateExplanation`

Score-derived explanations used when the LLM is completely unavailable. Derives risk level and verdict from `result.final_score`:

| Score range | Risk | Verdict |
|---|---|---|
| ≥ 0.75 | Low | Strong candidate to shortlist for interview. |
| 0.50 – 0.74 | Medium | Suitable for interview if gaps can be tested. |
| < 0.50 | High | Weaker fit based on current evidence. |

Populates pros/cons from `matched_skills` and `missing_skills`; generates two generic interview questions and one scenario-based practical test.

---

## 9. Application Layer — `app.py`

The Streamlit application. Handles all UI rendering, user input, pipeline orchestration, file persistence, and result display.

### Session State

Streamlit's session state is used to hold results across reruns without re-executing the pipeline:

| Key | Type | Description |
|---|---|---|
| `show_results` | `bool` | Controls whether to show the input form or results view |
| `result_payload` | `dict \| None` | Full pipeline output, stored after first successful run |

`result_payload` contains: `run_id`, `jd_result`, `saved_jd_path`, `saved_candidate_paths`, `job_candidate_dir`, `all_results`, `top_results`, `explanations`, `export_df`, `saved_report_path`.

### Pipeline Execution Flow (inside `app.py`)

On form submit, `show_results` is set to `True` and the app reruns. On the next render cycle, if `result_payload` is `None`, the pipeline executes:

```python
run_id = create_run_id()               # "job_YYYYMMDD_HHMMSS"
jd_result = validate_job_description(jd_text)
save_job_description(...)
save_uploaded_candidates(...)
candidates = parse_uploaded_files(uploaded_files)
all_results = rank_candidates(jd_text, candidates, top_n=None)
top_results = all_results[:top_n]
explanations = explain_top_candidates(jd_text, top_results, model)
export_df = pd.DataFrame([...])
save_report_csv(export_df, run_id)
st.session_state.result_payload = {...}
```

After `result_payload` is populated, subsequent reruns skip the pipeline and render directly from cache.

### Helper Functions

#### `create_run_id() → str`
Returns a timestamp-based ID: `"job_YYYYMMDD_HHMMSS"`. Used as a namespace for all files saved during a run.

#### `safe_filename(filename: str) → str`
Strips leading/trailing whitespace and replaces characters illegal in Windows/Unix filenames (`<>:"/\|?*`) with underscores. Collapses whitespace to underscores.

#### `get_unique_path(folder: Path, filename: str) → Path`
Applies `safe_filename`, then appends `_1`, `_2`, etc. until a non-existing path is found. Prevents silent overwrites when the same filename appears twice.

#### `extract_candidate_name(text: str, filename: str) → str`
Attempts to extract a display name from the CV text:
1. Scans the first 8 lines for a `"name: ..."` or `"candidate name: ..."` label.
2. Uses the first line if it is ≤ 7 words, contains no digits, and is not a contact/document header line.
3. Falls back to the filename stem (underscores and hyphens replaced with spaces, title-cased).

#### `extract_years_experience(text: str) → str`
Scans the CV for experience-year phrases using four regex patterns. Returns `"<max> years"` or `"Not clearly stated"`.

#### `percentage(value: float) → str`
Converts a 0–1 float to a display string: `f"{value * 100:.0f}%"`.

#### `get_score_label(score: float) → str`
- `≥ 0.75` → `"Strong Match"`
- `≥ 0.50` → `"Moderate Match"`
- `< 0.50` → `"Weak Match"`

#### `get_score_icon(score: float) → str`
Returns `"🟢"`, `"🟡"`, or `"🔴"` corresponding to the same thresholds.

#### `flatten_explanation_for_export(explanation) → dict`
Converts a `CandidateExplanation` to flat CSV-compatible fields, joining lists with `" | "` as a delimiter.

---

## 10. Scoring Algorithm — Deep Dive

### Final Score Formula

```
final_score = (
    0.18 × semantic_score
  + 0.52 × requirement_match_score
  + 0.10 × role_focus_score
  + 0.05 × competency_score
  + 0.10 × experience_score
  + 0.05 × parse_quality_score
)
```

Followed by `apply_score_caps()` and `apply_experience_cap()`, each of which can only reduce the score.

### Weight Rationale

| Dimension | Weight | Rationale |
|---|---|---|
| Requirement Match | 52% | Hard-skill coverage is the primary hiring signal. |
| Semantic Similarity | 18% | Holistic language similarity catches requirements not explicitly extracted. |
| Role Focus | 10% | Rewards candidates whose overall background aligns with the role domain, not just individual keywords. |
| Experience | 10% | Years of experience is a common shortlisting filter; absent by default if JD doesn't specify. |
| Competency | 5% | Action-verb evidence is a useful supporting signal but too easily gamed by verbose CVs. |
| Parse Quality | 5% | Penalises CVs that parse poorly; prevents image-based or empty CVs from appearing competitive. |

### Requirement Match Sub-Weights

```
requirement_match_score = (
    0.75 × must_have_score
  + 0.10 × nice_to_have_score
  + 0.15 × responsibility_score
) / total_weight_of_available_groups
```

### Group Score Formula

```
group_score = 0.78 × matched_ratio + 0.22 × mean_adjusted_similarity
```

Where `matched_ratio = matched_count / total_requirements` and `mean_adjusted_similarity` is the average per-requirement score (boosted to ≥ 0.92 when lexical match is confirmed).

### Score Cap Logic

Score caps are applied in sequence — the most restrictive cap wins.

```
Caps from apply_score_caps:
  0 must-haves matched     → cap at 0.42
  <25% must-haves matched  → cap at 0.55
  <50% must-haves matched  → cap at 0.68
  req_match_score < 0.45   → cap at 0.72

Caps from apply_experience_cap:
  candidate years unknown  → cap at 0.58
  ratio < 0.30             → cap at 0.60
  ratio < 0.50             → cap at 0.68
  ratio < 0.75             → cap at 0.76
```

---

## 11. LLM Integration

### API Client

Both `src/match.py` and `src/explain.py` use the `openai.OpenAI` client pointed at `CHUTES_BASE_URL`. The client is OpenAI-compatible, so any endpoint that implements the `/v1/chat/completions` interface can be used.

**Client settings:**
- `match.py` timeout: 45 seconds (role extraction is a smaller task)
- `explain.py` timeout: 120 seconds (batch candidate analysis can be slow)

### LLM Call 1 — Role Profile Extraction (`src/match.py`)

**Purpose:** Convert a free-form JD into a structured `RoleProfile`.

| Parameter | Value |
|---|---|
| Model | `CHUTES_MODEL` env var |
| Temperature | 0.1 |
| Max tokens | 650 |
| Input | Up to 5 500 chars of JD |
| Output schema | `{role_title, industry, must_have_requirements[], nice_to_have_requirements[], responsibilities[], competencies[]}` |

### LLM Call 2 — Candidate Explanation (`src/explain.py`)

**Purpose:** Generate recruiter reports for top-N candidates in a single call.

| Parameter | Value |
|---|---|
| Model | `CHUTES_MODEL` env var |
| Temperature | 0.1 |
| Max tokens | 1 000 |
| Input | JD (first 1 800 chars) + candidate summaries (all top-N) |
| Output schema | `{candidates: [{filename, pros, cons, interview_questions[], practical_tests[], verdict, risk_level}]}` |

### LLM Call 3 — JSON Repair (conditional, `src/explain.py`)

Only fires when the explanation call returns unparseable JSON.

| Parameter | Value |
|---|---|
| Temperature | 0.1 |
| Max tokens | 1 000 |
| Input | First 4 000 chars of broken JSON |

---

## 12. Data Models

### Complete Type Hierarchy

```
CandidateDocument          (src/ingest.py)
  filename: str
  text: str
  word_count: int
  source: "upload" | "seed"
  warning: str | None

RoleProfile                (src/match.py)
  role_title: str
  industry: str
  must_have_requirements: list[str]
  nice_to_have_requirements: list[str]
  responsibilities: list[str]
  competencies: list[str]
  .all_requirements() → list[str]

MatchResult                (src/match.py)
  rank: int
  filename: str
  score: float              # alias for final_score
  final_score: float
  semantic_score: float
  skill_match_score: float
  competency_score: float
  parse_quality_score: float
  domain_score: float
  required_skills: list[str]
  matched_skills: list[str]
  missing_skills: list[str]
  competency_evidence: list[str]
  role_title: str
  industry: str
  word_count: int
  source: str
  text: str
  warning: str | None
  .to_dict() → dict

CandidateExplanation       (src/explain.py)
  pros: {
    skills: list[str],         # max 2 items
    competency: list[str],     # max 2 items
    personality_work_style: list[str]  # max 2 items
  }
  cons: {
    skills: list[str],
    competency: list[str],
    personality_work_style: list[str]
  }
  interview_questions: [
    {question, purpose, good_answer_signals}  # max 2 items
  ]
  practical_tests: [
    {test_title, task, time_limit, what_it_checks, scoring_guide}  # max 1 item
  ]
  verdict: str
  risk_level: "Low" | "Medium" | "High"
  .to_dict() → dict
```

---

## 13. File Management & Persistence

All persistence happens in `app.py`. Three directories are auto-created on startup by `ensure_project_folders()`.

### Directory Layout

```
candidates/
  job_20260527_143022/          ← one folder per run
    john_doe_cv.pdf
    jane_smith_cv.pdf

data/
  job_description_latest.txt    ← always overwritten with most recent JD
  job_20260527_143022_job_description.txt

outputs/
  intellihire_recruiter_report_latest.csv
  job_20260527_143022_recruiter_report.csv
```

### Run ID

`create_run_id()` produces `"job_YYYYMMDD_HHMMSS"`. All files within a run share this prefix, making it easy to match JD, CVs, and report for any historical run.

### File Deduplication

`get_unique_path()` ensures that if the same filename is uploaded twice within a run, the second copy is saved as `filename_1.pdf`, `filename_2.pdf`, etc. — no silent overwrites.

---

## 14. Error Handling & Resilience

### Layer-by-layer failure modes

| Layer | Failure | Behaviour |
|---|---|---|
| **Ingest** | Unsupported file type | Warning in `CandidateDocument.warning`; candidate proceeds with empty text |
| **Ingest** | PDF parse exception | Warning set; `text=""`, `word_count=0`; excluded by `filter_valid_candidates` |
| **Ingest** | Scanned/image PDF | Warning set; CV scores very low (parse quality 0.55, no matches) |
| **Match** | LLM API key missing | `get_chutes_client()` returns `None`; falls back to heuristic `extract_role_profile_fallback` |
| **Match** | LLM extraction exception | `extract_role_profile_with_llm` catches all exceptions; returns `None`; heuristic fallback used |
| **Match** | LLM returns bad JSON | `safe_parse_json` attempts to extract the outermost `{...}` block before failing |
| **Explain** | API key missing | `ValueError` raised; `app.py` shows Streamlit error before explain step |
| **Explain** | LLM returns bad JSON | JSON repair call attempted; on second failure: `build_fallback_explanation` for all candidates |
| **Explain** | Candidate missing from LLM response | `build_fallback_explanation(result)` inserted for that specific candidate |
| **UI** | No candidates uploaded | Streamlit warning shown; `st.stop()` halts execution |
| **UI** | Empty JD | Streamlit error shown; `st.stop()` halts execution |

### `filter_valid_candidates`

Any `CandidateDocument` with `text == ""` or `word_count == 0` is silently excluded before scoring. This prevents division-by-zero in embedding or matching operations.

---

## 15. UI & Frontend

The UI is a single-page Streamlit application with custom CSS injected via `st.markdown(..., unsafe_allow_html=True)`.

### Layout — Input View

```
┌─────────────────── Hero Banner ───────────────────┐
│   "IntelliHire" title  ·  kicker  ·  subtitle    │
└───────────────────────────────────────────────────┘
┌─────────────────── Input Form ────────────────────┐
│  Left column (1.25):     Right column (0.85):     │
│  • JD text area          • CV file uploader       │
│                          • Top-N slider (1–10)    │
│                          • Run button             │
└───────────────────────────────────────────────────┘
```

### Layout — Results View

```
[← New Run]  Results

[Best Match] [Best Score] [Detected Role] [Detected Sector]  ← 4 st.metric()

[Extracted Role Requirements — chip list]

[Ranked Shortlist — st.dataframe()]

## Candidate Cards (for each top-N candidate)

  ┌───────────────────────────────────────────────┐
  │ #rank  |  Name · File · Experience · Role     │
  │         |  Status pill                         │
  │         ─────────────────────── Score: 78%    │
  │  Score Breakdown (5 columns with progress bars)│
  │  Requirement Evidence (matched | missing chips)│
  │  Competency Evidence chips                     │
  │  AI Recruiter Analysis (pros/cons — 3 cols each)│
  │  Interview Kit (questions | tests — 2 cols)    │
  │  Verdict                                       │
  │  [Preview candidate CV text — expander]        │
  └───────────────────────────────────────────────┘

[Export Recruiter Report — download button]
```

### CSS Design System

The app uses a dark glassmorphism aesthetic. Key custom classes:

| Class | Purpose |
|---|---|
| `.hero` | Full-width hero banner with layered gradient background |
| `.hero-title` | 3.5rem gradient text (white → teal → purple) |
| `.chip.good` | Teal-tinted tag for matched requirements |
| `.chip.bad` | Red-tinted tag for missing requirements |
| `.chip.neutral` | Grey tag for general items |
| `.score-row` | Flex row pairing a label with a percentage value |
| `.big-score` | Gradient card for the large final score display |
| `.rank-pill` | Circular gradient badge for candidate rank number |
| `.status-pill` | Teal pill for "Strong Match / Moderate Match / Weak Match" |

Background: three-layer radial + linear gradient using `#020617` → `#0f172a` → `#111827` with teal (`#14b8a6`) and purple (`#8b5cf6`) accent glows.

Standard Streamlit UI elements (header, toolbar, menu, footer, sidebar) are hidden via CSS selectors.

---

## 16. CSV Export Schema

The recruiter report CSV has one row per top-N candidate. All 30+ fields:

| Column | Source | Notes |
|---|---|---|
| `run_id` | `app.py` | Timestamp-based run identifier |
| `rank` | `MatchResult.rank` | 1 = best match |
| `candidate_name` | `extract_candidate_name()` | Best-effort name extraction |
| `filename` | `MatchResult.filename` | Original uploaded filename |
| `experience` | `extract_years_experience()` | E.g. "5 years" or "Not clearly stated" |
| `role_title` | `MatchResult.role_title` | From RoleProfile |
| `industry` | `MatchResult.industry` | From RoleProfile |
| `final_score` | `MatchResult.final_score` | Formatted as percentage string |
| `semantic_score` | `MatchResult.semantic_score` | Formatted as percentage string |
| `requirement_match_score` | `MatchResult.skill_match_score` | Formatted as percentage string |
| `role_focus_score` | `MatchResult.domain_score` | Formatted as percentage string |
| `competency_score` | `MatchResult.competency_score` | Formatted as percentage string |
| `parse_quality_score` | `MatchResult.parse_quality_score` | Formatted as percentage string |
| `match_label` | `get_score_label()` | "Strong / Moderate / Weak Match" |
| `extracted_requirements` | `MatchResult.required_skills` | Comma-separated |
| `matched_requirements` | `MatchResult.matched_skills` | Comma-separated |
| `missing_requirements` | `MatchResult.missing_skills` | Comma-separated |
| `competency_evidence` | `MatchResult.competency_evidence` | Comma-separated |
| `word_count` | `MatchResult.word_count` | Integer |
| `source` | `MatchResult.source` | "upload" or "seed" |
| `warning` | `MatchResult.warning` | Empty string if none |
| `risk_level` | `CandidateExplanation.risk_level` | Low / Medium / High |
| `pros_role_requirements` | `CandidateExplanation.pros["skills"]` | `\|`-delimited |
| `pros_competency` | `CandidateExplanation.pros["competency"]` | `\|`-delimited |
| `pros_personality_work_style` | `CandidateExplanation.pros["personality_work_style"]` | `\|`-delimited |
| `cons_role_requirements` | `CandidateExplanation.cons["skills"]` | `\|`-delimited |
| `cons_competency` | `CandidateExplanation.cons["competency"]` | `\|`-delimited |
| `cons_personality_work_style` | `CandidateExplanation.cons["personality_work_style"]` | `\|`-delimited |
| `interview_questions` | `CandidateExplanation.interview_questions` | Question text only, `\|`-delimited |
| `practical_tests` | `CandidateExplanation.practical_tests` | Test title only, `\|`-delimited |
| `verdict` | `CandidateExplanation.verdict` | Full verdict string |

---

## 17. Constants & Tunable Parameters

The following values are hardcoded and can be adjusted to tune system behaviour:

### Scoring Weights (`src/match.py :: calculate_final_score`)

```python
0.18  # semantic_score
0.52  # requirement_match_score
0.10  # role_focus_score
0.05  # competency_score
0.10  # experience_score
0.05  # parse_quality_score
```

### Requirement Match Sub-weights (`calculate_requirement_match_score`)

```python
0.75  # must_have_score
0.10  # nice_to_have_score
0.15  # responsibility_score
```

### Group Score Blend (`calculate_group_match_score`)

```python
0.78  # matched_ratio weight
0.22  # mean_adjusted_similarity weight
```

### Role Focus Blend (`calculate_role_focus_score`)

```python
0.70  # semantic_role_focus
0.30  # lexical_role_focus
```

### Semantic Thresholds

```python
0.61  # must-haves semantic match threshold
0.58  # nice-to-haves semantic match threshold
0.57  # responsibilities semantic match threshold
```

### Lexical Match Threshold

```python
0.75  # fraction of meaningful words required for lexical match
```

### Score Caps

See §10 for the full cap table.

### List Size Limits

```python
max_items=12   # must_have_requirements (LLM path)
max_items=8    # nice_to_have, responsibilities, competencies
max_items=14   # must_have_requirements (heuristic path)
max_items=10   # competency evidence list
2              # max pros/cons items per category
2              # max interview questions
1              # max practical tests
90             # max CV text chunks for embedding
350            # max characters per CV chunk
5500           # max JD characters sent to LLM for role extraction
1800           # max JD characters included in explanation prompt
700            # max CV text characters included per candidate in explanation prompt
```

---

## 18. End-to-End Data Flow

Below is the complete sequence from user input to rendered output.

```
1. User pastes JD + uploads CVs + sets top_n → form submit

2. app.py:
   └─ create_run_id()  →  "job_20260527_143022"
   └─ validate_job_description(jd_text)
        → {cleaned_text, word_count, warnings}
   └─ save_job_description(cleaned_text, run_id)
        → writes data/job_20260527_143022_job_description.txt
        → writes data/job_description_latest.txt
   └─ save_uploaded_candidates(uploaded_files, run_id)
        → writes candidates/job_20260527_143022/<each file>
   └─ parse_uploaded_files(uploaded_files)
        → [CandidateDocument, ...]

3. rank_candidates(cleaned_jd, candidates, top_n=None)  [src/match.py]
   └─ filter_valid_candidates(candidates)
   └─ extract_role_profile(jd_text)
        ├─ extract_role_profile_with_llm(jd_text)   [LLM call #1]
        │    → RoleProfile {title, industry, must_haves, nice_to_haves,
        │                   responsibilities, competencies}
        └─ merge_role_profiles(jd_text, llm_profile)
             └─ extract_role_profile_fallback(jd_text)  [heuristics]
   └─ extract_required_years_from_jd(jd_text)
   └─ load_embedding_model()  [loads all-MiniLM-L6-v2 from cache]
   └─ model.encode([jd] + [cv.text for cv in candidates])
        → numpy array shape (1 + n_candidates, 384)
   └─ cosine_similarity(jd_embedding, candidate_embeddings)
        → semantic_scores array of shape (n_candidates,)
   └─ For each candidate:
        ├─ calculate_requirement_match_score(role_profile, cv, model)
        │    └─ calculate_group_match_score(...) × 3 (must, nice, resp)
        │         └─ model.encode(requirements) + model.encode(chunks)
        │         └─ cosine_similarity matrix
        │         └─ lexical_requirement_match() per requirement
        ├─ calculate_role_focus_score(role_profile, cv, model)
        │    └─ model.encode([role_profile_text, cv[:4500]])
        │    └─ cosine_similarity + lexical overlap
        ├─ calculate_competency_score(cv, role_profile)
        │    └─ lexical search for responsibilities/competencies
        │    └─ regex scan for ACTION_EVIDENCE_TERMS
        ├─ calculate_parse_quality_score(candidate)
        ├─ extract_candidate_years_from_cv(cv)
        ├─ calculate_experience_score(required_years, candidate_years)
        └─ calculate_final_score(...)
             └─ apply_score_caps(...)
             └─ apply_experience_cap(...)
   └─ sort by final_score desc → assign ranks
   └─ return List[MatchResult]

4. app.py slices all_results[:top_n] → top_results

5. explain_top_candidates(jd_text, top_results, model)  [src/explain.py]
   └─ build_batch_prompt(jd_text, top_results)
        └─ build_candidate_summary() for each result
   └─ call_llm_json(client, model, messages, max_tokens=1000)  [LLM call #2]
   └─ safe_parse_json(raw_output)
        └─ On failure → call_llm_json(repair_messages)  [LLM call #3, optional]
   └─ normalize_explanation() for each parsed candidate
   └─ build_fallback_explanation() for any candidate missing from response
   └─ return Dict[filename, CandidateExplanation]

6. app.py builds export_df:
   └─ For each result in top_results:
        ├─ extract_candidate_name(text, filename)
        ├─ extract_years_experience(text)
        ├─ get_score_label(final_score)
        ├─ flatten_explanation_for_export(explanation)
        └─ build export row dict
   └─ pd.DataFrame(export_rows)
   └─ save_report_csv(export_df, run_id)

7. app.py stores result_payload in st.session_state
   └─ Streamlit rerenders from cache (pipeline does not re-execute)

8. UI renders:
   └─ 4 metric cards (best match, score, role, sector)
   └─ Extracted requirements chip list
   └─ Full ranked shortlist table (all candidates)
   └─ Per-candidate cards (only top_n)
        ├─ Score breakdown bars
        ├─ Matched/missing requirement chips
        ├─ Competency evidence chips
        ├─ AI pros/cons (3 columns each)
        ├─ Interview questions (expandable)
        ├─ Practical tests (expandable)
        ├─ Verdict text
        └─ CV text preview (expandable)
   └─ Export section + download button
```

---

## 19. Extension Points

### Swapping the LLM

Set `CHUTES_BASE_URL` and `CHUTES_MODEL` in `.env`. Any OpenAI-compatible endpoint works without code changes. For example:

```
# OpenAI
CHUTES_BASE_URL=https://api.openai.com/v1
CHUTES_MODEL=gpt-4o-mini

# Local Ollama
CHUTES_BASE_URL=http://localhost:11434/v1
CHUTES_MODEL=llama3
```

### Swapping the Embedding Model

Change `MODEL_NAME` at the top of `src/match.py`. Any `sentence-transformers`-compatible model can be used. Larger models (e.g. `all-mpnet-base-v2`) will produce higher-quality embeddings at the cost of slower inference and higher memory usage.

### Adding New Scoring Dimensions

1. Write a `calculate_<new>_score(...)` function in `src/match.py`.
2. Add its output to the `scored_items` dict inside `rank_candidates`.
3. Update `calculate_final_score` to include the new weight (ensure weights sum to 1.0).
4. Add the field to `MatchResult` and its `to_dict()` method.
5. Update `app.py` to include the new score in the UI bars and CSV export.

### Adding a New File Type

In `src/ingest.py::parse_resume_file`, add a new `elif file_extension == ".docx":` branch calling a new extraction function (e.g. using `python-docx`). Also update the `type=["pdf", "txt"]` parameter in `app.py`'s `st.file_uploader`.

### Adding Multi-Job Support

The pipeline is stateless and run-scoped. To support multiple simultaneous job analyses, the key change is introducing a job selection step in the UI and namespacing session state by job ID.

### Running Without a UI (Batch / API Mode)

The pipeline can be invoked headlessly:

```python
from src.ingest import parse_resume_file, validate_job_description
from src.match import rank_candidates
from src.explain import explain_top_candidates

jd_text = open("my_jd.txt").read()
cv_bytes = open("candidate.pdf", "rb").read()

jd = validate_job_description(jd_text)
candidate = parse_resume_file("candidate.pdf", cv_bytes)
results = rank_candidates(jd["cleaned_text"], [candidate])
explanations = explain_top_candidates(jd["cleaned_text"], results[:3])
```

`app.py` is purely a presentation layer; all business logic lives in `src/`.

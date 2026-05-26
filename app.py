import os
import re
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ingest import (
    validate_job_description,
    parse_uploaded_files,
)
from src.match import rank_candidates
from src.explain import explain_top_candidates


load_dotenv()


CANDIDATES_DIR = Path("candidates")
DATA_DIR = Path("data")
OUTPUTS_DIR = Path("outputs")


def ensure_project_folders():
    CANDIDATES_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)


def create_run_id() -> str:
    return f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def safe_filename(filename: str) -> str:
    filename = filename.strip()
    filename = re.sub(r'[<>:"/\\|?*]', "_", filename)
    filename = re.sub(r"\s+", "_", filename)
    return filename


def get_unique_path(folder: Path, filename: str) -> Path:
    filename = safe_filename(filename)
    path = folder / filename

    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    counter = 1

    while True:
        new_path = folder / f"{stem}_{counter}{suffix}"
        if not new_path.exists():
            return new_path
        counter += 1


def save_uploaded_candidates(uploaded_files, run_id: str) -> tuple[list[Path], Path]:
    saved_paths = []
    job_candidate_dir = CANDIDATES_DIR / run_id
    job_candidate_dir.mkdir(parents=True, exist_ok=True)

    if not uploaded_files:
        return saved_paths, job_candidate_dir

    for uploaded_file in uploaded_files:
        save_path = get_unique_path(job_candidate_dir, uploaded_file.name)
        save_path.write_bytes(uploaded_file.getvalue())
        saved_paths.append(save_path)

    return saved_paths, job_candidate_dir


def save_job_description(jd_text: str, run_id: str) -> Path | None:
    if not jd_text.strip():
        return None

    latest_path = DATA_DIR / "job_description_latest.txt"
    run_path = DATA_DIR / f"{run_id}_job_description.txt"

    latest_path.write_text(jd_text, encoding="utf-8")
    run_path.write_text(jd_text, encoding="utf-8")

    return run_path


def save_report_csv(export_df: pd.DataFrame, run_id: str) -> Path:
    latest_path = OUTPUTS_DIR / "intellihire_recruiter_report_latest.csv"
    run_path = OUTPUTS_DIR / f"{run_id}_recruiter_report.csv"

    export_df.to_csv(latest_path, index=False, encoding="utf-8")
    export_df.to_csv(run_path, index=False, encoding="utf-8")

    return run_path


def percentage(value: float) -> str:
    return f"{value * 100:.0f}%"


def get_score_label(score: float) -> str:
    if score >= 0.75:
        return "Strong Match"
    elif score >= 0.50:
        return "Moderate Match"
    return "Weak Match"


def get_score_icon(score: float) -> str:
    if score >= 0.75:
        return "🟢"
    elif score >= 0.50:
        return "🟡"
    return "🔴"


def extract_candidate_name(text: str, filename: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    for line in lines[:8]:
        name_match = re.search(
            r"^(candidate\s+name|name)\s*[:\-]\s*(.+)$",
            line,
            flags=re.IGNORECASE,
        )
        if name_match:
            name = name_match.group(2).strip()
            if name:
                return name

    if lines:
        first_line = lines[0].strip()

        if (
            len(first_line.split()) <= 7
            and not any(char.isdigit() for char in first_line)
            and "email" not in first_line.lower()
            and "phone" not in first_line.lower()
            and "resume" not in first_line.lower()
            and "curriculum" not in first_line.lower()
        ):
            return first_line

    return Path(filename).stem.replace("_", " ").replace("-", " ").title()


def extract_years_experience(text: str) -> str:
    patterns = [
        r"(\d+)\+?\s+years?\s+of\s+experience",
        r"(\d+)\+?\s+years?\s+experience",
        r"(\d+)\+?\s+years?\s+in\s+[A-Za-z\s]+",
        r"experienced\s+.+?\s+(\d+)\+?\s+years?",
    ]

    years = []

    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        for match in matches:
            try:
                years.append(int(match))
            except ValueError:
                pass

    if years:
        highest_year = max(years)
        return f"{highest_year} years"

    return "Not clearly stated"


def render_chip_list(items: list[str], kind: str = "neutral"):
    if not items:
        st.markdown(
            '<span class="chip neutral">None detected</span>',
            unsafe_allow_html=True,
        )
        return

    css_class = f"chip {kind}"
    chips = " ".join(f'<span class="{css_class}">{item}</span>' for item in items)
    st.markdown(chips, unsafe_allow_html=True)


def render_score_bar(label: str, value: float):
    value = max(0.0, min(float(value), 1.0))

    st.markdown(
        f"""
        <div class="score-row">
            <div class="score-row-label">{label}</div>
            <div class="score-row-value">{percentage(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(value)


def render_bullet_section(title: str, items: list[str]):
    st.markdown(f'<div class="mini-heading">{title}</div>', unsafe_allow_html=True)

    if not items:
        st.markdown(
            '<div class="soft-text">Not enough evidence found.</div>',
            unsafe_allow_html=True,
        )
        return

    for item in items:
        st.markdown(
            f'<div class="bullet-item">• {item}</div>',
            unsafe_allow_html=True,
        )


def flatten_explanation_for_export(explanation) -> dict:
    return {
        "risk_level": explanation.risk_level,
        "pros_role_requirements": " | ".join(explanation.pros.get("skills", [])),
        "pros_competency": " | ".join(explanation.pros.get("competency", [])),
        "pros_personality_work_style": " | ".join(
            explanation.pros.get("personality_work_style", [])
        ),
        "cons_role_requirements": " | ".join(explanation.cons.get("skills", [])),
        "cons_competency": " | ".join(explanation.cons.get("competency", [])),
        "cons_personality_work_style": " | ".join(
            explanation.cons.get("personality_work_style", [])
        ),
        "interview_questions": " | ".join(
            question.get("question", "")
            for question in explanation.interview_questions
        ),
        "practical_tests": " | ".join(
            test.get("test_title", "")
            for test in explanation.practical_tests
        ),
        "verdict": explanation.verdict,
    }


def reset_app():
    st.session_state.show_results = False
    st.session_state.result_payload = None


ensure_project_folders()


st.set_page_config(
    page_title="IntelliHire",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


if "show_results" not in st.session_state:
    st.session_state.show_results = False

if "result_payload" not in st.session_state:
    st.session_state.result_payload = None


st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {
        display: none;
    }

    div[data-testid="stToolbar"] {
        visibility: hidden;
        height: 0%;
        position: fixed;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(20, 184, 166, 0.18), transparent 34%),
            radial-gradient(circle at top right, rgba(139, 92, 246, 0.22), transparent 36%),
            linear-gradient(135deg, #020617 0%, #0f172a 45%, #111827 100%);
        color: #f8fafc;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 4rem;
        max-width: 1280px;
    }

    h1, h2, h3, h4, h5, h6, p, label, span {
        color: #f8fafc;
    }

    .hero {
        padding: 2.4rem 2rem;
        border-radius: 32px;
        background:
            linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.82)),
            linear-gradient(135deg, rgba(20, 184, 166, 0.24), rgba(139, 92, 246, 0.22));
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 28px 90px rgba(0, 0, 0, 0.48);
        margin-bottom: 1.6rem;
        text-align: center;
    }

    .hero-kicker {
        color: #5eead4;
        font-weight: 900;
        letter-spacing: 0.14rem;
        text-transform: uppercase;
        font-size: 0.78rem;
        margin-bottom: 0.65rem;
    }

    .hero-title {
        font-size: 3.5rem;
        line-height: 1.04;
        font-weight: 950;
        margin-bottom: 0.7rem;
        background: linear-gradient(90deg, #ffffff, #99f6e4, #c4b5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
    }

    .hero-subtitle {
        font-size: 1.08rem;
        color: #cbd5e1;
        max-width: 880px;
        margin: 0 auto;
        line-height: 1.6;
        text-align: center;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 28px !important;
        background:
            linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.65)) !important;
        border: 1px solid rgba(148, 163, 184, 0.20) !important;
        box-shadow: 0 18px 60px rgba(0, 0, 0, 0.34) !important;
    }

    .candidate-title {
        font-size: 1.65rem;
        font-weight: 900;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }

    .candidate-meta {
        color: #cbd5e1;
        font-size: 0.95rem;
        margin-bottom: 0.18rem;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 850;
        color: #f8fafc;
        margin-top: 0.5rem;
        margin-bottom: 0.55rem;
    }

    .mini-heading {
        font-weight: 850;
        color: #99f6e4;
        margin-bottom: 0.35rem;
    }

    .soft-text {
        color: #94a3b8;
        font-size: 0.92rem;
    }

    .bullet-item {
        color: #dbeafe;
        font-size: 0.92rem;
        margin-bottom: 0.25rem;
        line-height: 1.45;
    }

    .chip {
        display: inline-block;
        padding: 0.33rem 0.68rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 750;
        margin: 0.14rem 0.18rem 0.14rem 0;
    }

    .chip.good {
        background: rgba(20, 184, 166, 0.16);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.34);
    }

    .chip.bad {
        background: rgba(244, 63, 94, 0.14);
        color: #fda4af;
        border: 1px solid rgba(253, 164, 175, 0.30);
    }

    .chip.neutral {
        background: rgba(148, 163, 184, 0.14);
        color: #cbd5e1;
        border: 1px solid rgba(203, 213, 225, 0.24);
    }

    .score-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.25rem;
    }

    .score-row-label {
        color: #cbd5e1;
        font-size: 0.88rem;
        font-weight: 750;
    }

    .score-row-value {
        color: #5eead4;
        font-size: 0.9rem;
        font-weight: 900;
    }

    .big-score {
        text-align: center;
        padding: 1rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.20), rgba(139, 92, 246, 0.16));
        border: 1px solid rgba(94, 234, 212, 0.24);
    }

    .big-score-value {
        font-size: 2.25rem;
        font-weight: 950;
        color: #5eead4;
        line-height: 1;
    }

    .big-score-label {
        color: #cbd5e1;
        font-size: 0.85rem;
        margin-top: 0.35rem;
    }

    .rank-pill {
        display: inline-flex;
        justify-content: center;
        align-items: center;
        width: 3rem;
        height: 3rem;
        border-radius: 999px;
        background: linear-gradient(135deg, #14b8a6, #8b5cf6);
        color: white;
        font-size: 1.1rem;
        font-weight: 950;
        box-shadow: 0 10px 30px rgba(20, 184, 166, 0.24);
    }

    .status-pill {
        display: inline-block;
        padding: 0.42rem 0.82rem;
        border-radius: 999px;
        background: rgba(20, 184, 166, 0.14);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.26);
        font-weight: 800;
        font-size: 0.85rem;
        margin-top: 0.25rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.56);
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 0.9rem;
        border-radius: 18px;
    }

    div[data-testid="stMetricValue"] {
        color: #5eead4;
    }

    .stButton > button,
    .stDownloadButton > button,
    button[kind="primary"],
    button[kind="secondary"] {
        border-radius: 18px !important;
        border: 1px solid rgba(94, 234, 212, 0.32) !important;
        padding: 0.82rem 1.15rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #14b8a6, #8b5cf6) !important;
        color: #ffffff !important;
        box-shadow: 0 16px 45px rgba(139, 92, 246, 0.25) !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-1px);
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.65) !important;
        box-shadow: 0 20px 55px rgba(20, 184, 166, 0.25) !important;
    }

    .stButton > button p,
    .stDownloadButton > button p,
    button p {
        color: #ffffff !important;
        font-weight: 900 !important;
    }

    div[data-testid="stFormSubmitButton"] button {
        width: 100% !important;
        border-radius: 18px !important;
        border: 1px solid rgba(94, 234, 212, 0.45) !important;
        padding: 0.85rem 1.2rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #14b8a6, #8b5cf6) !important;
        color: #ffffff !important;
        box-shadow: 0 16px 45px rgba(139, 92, 246, 0.28) !important;
    }

    div[data-testid="stFormSubmitButton"] button p,
    div[data-testid="stFormSubmitButton"] button span,
    div[data-testid="stFormSubmitButton"] button div {
        color: #ffffff !important;
        font-weight: 900 !important;
        font-size: 1rem !important;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: linear-gradient(135deg, #0d9488, #7c3aed) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.75) !important;
        transform: translateY(-1px);
        box-shadow: 0 20px 55px rgba(20, 184, 166, 0.30) !important;
    }

    div[data-testid="stFileUploader"] section {
        background: rgba(248, 250, 252, 0.96) !important;
        border-radius: 18px !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
    }

    div[data-testid="stFileUploader"] section * {
        color: #0f172a !important;
    }

    div[data-testid="stFileUploader"] button {
        background: linear-gradient(135deg, #14b8a6, #8b5cf6) !important;
        color: white !important;
        border-radius: 12px !important;
        border: none !important;
        font-weight: 850 !important;
    }

    div[data-testid="stFileUploader"] button * {
        color: white !important;
    }

    textarea {
        background: rgba(248, 250, 252, 0.96) !important;
        color: #0f172a !important;
        border-radius: 18px !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
    }

    textarea::placeholder {
        color: #64748b !important;
    }

    input {
        background: rgba(248, 250, 252, 0.96) !important;
        color: #0f172a !important;
        border-radius: 14px !important;
    }

    .stSlider label {
        color: #f8fafc !important;
        font-weight: 750 !important;
    }

    div[data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.55);
        border-radius: 18px;
        border: 1px solid rgba(148, 163, 184, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI Recruitment Agent</div>
        <div class="hero-title">IntelliHire</div>
        <div class="hero-subtitle">
            Upload a job description and candidate CVs. IntelliHire parses, ranks, explains,
            and generates interview kits using sector-agnostic AI matching.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


if not st.session_state.show_results:
    with st.container(border=True):
        st.markdown("## Start a New Screening Run")

        with st.form("intellihire_input_form"):
            left_col, right_col = st.columns([1.25, 0.85])

            with left_col:
                st.subheader("Job Description")
                jd_text = st.text_area(
                    "Paste the job description",
                    height=360,
                    placeholder="Paste any job description here: tech, construction, banking, retail, cashier, F&B, logistics, etc.",
                    key="jd_text",
                    label_visibility="collapsed",
                )

            with right_col:
                st.subheader("Candidate CVs")
                uploaded_files = st.file_uploader(
                    "Upload candidate resumes",
                    type=["pdf", "txt"],
                    accept_multiple_files=True,
                    key="uploaded_files",
                    label_visibility="collapsed",
                )

                st.subheader("Settings")
                top_n = st.slider(
                    "Top candidates to analyze",
                    min_value=1,
                    max_value=10,
                    value=3,
                    key="top_n",
                )

                st.markdown(
                    '<div class="soft-text">Scores are shown as percentages. Uploaded CVs and reports are saved automatically.</div>',
                    unsafe_allow_html=True,
                )

                submitted = st.form_submit_button(
                    "Run IntelliHire Agent",
                    use_container_width=True,
                )

            if submitted:
                st.session_state.result_payload = None
                st.session_state.show_results = True
                st.rerun()


else:
    top_bar_col1, top_bar_col2 = st.columns([0.75, 0.25])

    with top_bar_col1:
        st.markdown("## Results")

    with top_bar_col2:
        if st.button("← New Run", use_container_width=True):
            reset_app()
            st.rerun()

    if st.session_state.result_payload is None:
        jd_text = st.session_state.get("jd_text", "")
        uploaded_files = st.session_state.get("uploaded_files", [])
        top_n = st.session_state.get("top_n", 3)
        chutes_model = os.getenv("CHUTES_MODEL", "Qwen/Qwen3-32B-TEE")

        with st.spinner("Running IntelliHire agent..."):
            run_id = create_run_id()
            jd_result = validate_job_description(jd_text)

            saved_jd_path = save_job_description(
                jd_text=jd_result["cleaned_text"],
                run_id=run_id,
            )

            saved_candidate_paths, job_candidate_dir = save_uploaded_candidates(
                uploaded_files=uploaded_files,
                run_id=run_id,
            )

            candidates = []

            if uploaded_files:
                candidates.extend(parse_uploaded_files(uploaded_files))

            if not candidates:
                st.warning("No candidate CVs uploaded. Please upload at least one `.pdf` or `.txt` resume.")
                st.stop()

            if jd_result["word_count"] == 0:
                st.error("Cannot run matching because the job description is empty.")
                st.stop()

            all_results = rank_candidates(
                jd_text=jd_result["cleaned_text"],
                candidates=candidates,
                top_n=None,
            )

            top_results = all_results[:top_n]

            if not os.getenv("CHUTES_API_KEY"):
                st.error("Missing CHUTES_API_KEY. Add your Chutes API key to the .env file.")
                st.stop()

            explanations = explain_top_candidates(
                jd_text=jd_result["cleaned_text"],
                results=top_results,
                model=chutes_model,
            )

            export_rows = []

            for result in top_results:
                explanation = explanations.get(result.filename)

                if explanation is None:
                    st.error(f"No AI explanation was generated for {result.filename}.")
                    st.stop()

                candidate_name = extract_candidate_name(result.text, result.filename)
                years_experience = extract_years_experience(result.text)
                score_label = get_score_label(result.final_score)

                export_base = {
                    "run_id": run_id,
                    "rank": result.rank,
                    "candidate_name": candidate_name,
                    "filename": result.filename,
                    "experience": years_experience,
                    "role_title": result.role_title,
                    "industry": result.industry,
                    "final_score": percentage(result.final_score),
                    "semantic_score": percentage(result.semantic_score),
                    "requirement_match_score": percentage(result.skill_match_score),
                    "role_focus_score": percentage(result.domain_score),
                    "competency_score": percentage(result.competency_score),
                    "parse_quality_score": percentage(result.parse_quality_score),
                    "match_label": score_label,
                    "extracted_requirements": ", ".join(result.required_skills),
                    "matched_requirements": ", ".join(result.matched_skills),
                    "missing_requirements": ", ".join(result.missing_skills),
                    "competency_evidence": ", ".join(result.competency_evidence),
                    "word_count": result.word_count,
                    "source": result.source,
                    "warning": result.warning or "",
                }

                export_base.update(flatten_explanation_for_export(explanation))
                export_rows.append(export_base)

            export_df = pd.DataFrame(export_rows)

            saved_report_path = save_report_csv(
                export_df=export_df,
                run_id=run_id,
            )

            st.session_state.result_payload = {
                "run_id": run_id,
                "jd_result": jd_result,
                "saved_jd_path": saved_jd_path,
                "saved_candidate_paths": saved_candidate_paths,
                "job_candidate_dir": job_candidate_dir,
                "all_results": all_results,
                "top_results": top_results,
                "explanations": explanations,
                "export_df": export_df,
                "saved_report_path": saved_report_path,
            }

    payload = st.session_state.result_payload

    run_id = payload["run_id"]
    all_results = payload["all_results"]
    top_results = payload["top_results"]
    explanations = payload["explanations"]
    export_df = payload["export_df"]
    saved_report_path = payload["saved_report_path"]

    best_candidate = top_results[0]
    best_name = extract_candidate_name(best_candidate.text, best_candidate.filename)

    overview_col1, overview_col2, overview_col3, overview_col4 = st.columns(4)

    with overview_col1:
        st.metric("Best Match", best_name)

    with overview_col2:
        st.metric("Best Score", percentage(best_candidate.final_score))

    with overview_col3:
        st.metric("Detected Role", best_candidate.role_title)

    with overview_col4:
        st.metric("Detected Sector", best_candidate.industry)

    with st.container(border=True):
        st.markdown("### Extracted Role Requirements")
        render_chip_list(best_candidate.required_skills, kind="neutral")

    with st.container(border=True):
        st.markdown("### Ranked Shortlist")

        ranking_rows = []

        for result in all_results:
            candidate_name = extract_candidate_name(result.text, result.filename)
            years_experience = extract_years_experience(result.text)

            ranking_rows.append(
                {
                    "rank": result.rank,
                    "candidate_name": candidate_name,
                    "experience": years_experience,
                    "final_score": percentage(result.final_score),
                    "requirement_match": percentage(result.skill_match_score),
                    "role_focus": percentage(result.domain_score),
                    "competency": percentage(result.competency_score),
                    "match_label": get_score_label(result.final_score),
                    "matched_requirements": ", ".join(result.matched_skills),
                    "missing_requirements": ", ".join(result.missing_skills),
                }
            )

        ranking_df = pd.DataFrame(ranking_rows)
        st.dataframe(ranking_df, use_container_width=True, hide_index=True)

    st.markdown("## Candidate Cards")

    for result in top_results:
        explanation = explanations.get(result.filename)

        candidate_name = extract_candidate_name(result.text, result.filename)
        years_experience = extract_years_experience(result.text)

        score_label = get_score_label(result.final_score)
        score_icon = get_score_icon(result.final_score)

        with st.container(border=True):
            header_col1, header_col2, header_col3 = st.columns([0.7, 4.3, 1.8])

            with header_col1:
                st.markdown(
                    f'<div class="rank-pill">#{result.rank}</div>',
                    unsafe_allow_html=True,
                )

            with header_col2:
                st.markdown(
                    f'<div class="candidate-title">{score_icon} {candidate_name}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="candidate-meta"><b>File:</b> {result.filename}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="candidate-meta"><b>Experience:</b> {years_experience}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="candidate-meta"><b>Role:</b> {result.role_title} &nbsp; | &nbsp; <b>Sector:</b> {result.industry}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<span class="status-pill">{score_label}</span>',
                    unsafe_allow_html=True,
                )

            with header_col3:
                st.markdown(
                    f"""
                    <div class="big-score">
                        <div class="big-score-value">{percentage(result.final_score)}</div>
                        <div class="big-score-label">Final Score</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="candidate-meta" style="text-align:center; margin-top:0.65rem;"><b>Risk:</b> {explanation.risk_level}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="section-title">Score Breakdown</div>', unsafe_allow_html=True)

            score_col1, score_col2, score_col3, score_col4, score_col5 = st.columns(5)

            with score_col1:
                render_score_bar("Semantic", result.semantic_score)

            with score_col2:
                render_score_bar("Requirements", result.skill_match_score)

            with score_col3:
                render_score_bar("Role Focus", result.domain_score)

            with score_col4:
                render_score_bar("Competency", result.competency_score)

            with score_col5:
                render_score_bar("Parse Quality", result.parse_quality_score)

            st.markdown('<div class="section-title">Requirement Evidence</div>', unsafe_allow_html=True)

            req_col1, req_col2 = st.columns(2)

            with req_col1:
                st.markdown('<div class="mini-heading">Matched Requirements</div>', unsafe_allow_html=True)
                render_chip_list(result.matched_skills, kind="good")

            with req_col2:
                st.markdown('<div class="mini-heading">Missing / Weak Requirements</div>', unsafe_allow_html=True)
                render_chip_list(result.missing_skills, kind="bad")

            if result.competency_evidence:
                st.markdown('<div class="mini-heading">Competency Evidence</div>', unsafe_allow_html=True)
                render_chip_list(result.competency_evidence, kind="good")

            if result.warning:
                st.warning(result.warning)

            st.markdown('<div class="section-title">AI Recruiter Analysis</div>', unsafe_allow_html=True)

            pros_col1, pros_col2, pros_col3 = st.columns(3)

            with pros_col1:
                render_bullet_section("Pros: Role Requirements", explanation.pros.get("skills", []))

            with pros_col2:
                render_bullet_section("Pros: Competency", explanation.pros.get("competency", []))

            with pros_col3:
                render_bullet_section(
                    "Pros: Work Style",
                    explanation.pros.get("personality_work_style", []),
                )

            cons_col1, cons_col2, cons_col3 = st.columns(3)

            with cons_col1:
                render_bullet_section("Cons: Role Requirements", explanation.cons.get("skills", []))

            with cons_col2:
                render_bullet_section("Cons: Competency", explanation.cons.get("competency", []))

            with cons_col3:
                render_bullet_section(
                    "Cons: Work Style",
                    explanation.cons.get("personality_work_style", []),
                )

            st.markdown('<div class="section-title">Interview Kit</div>', unsafe_allow_html=True)

            question_col, test_col = st.columns([1, 1])

            with question_col:
                st.markdown('<div class="mini-heading">Interview Questions</div>', unsafe_allow_html=True)

                for index, question in enumerate(explanation.interview_questions, start=1):
                    with st.expander(f"Question {index}: {question.get('question', '')}"):
                        st.write(f"**Purpose:** {question.get('purpose', '')}")
                        st.write(
                            f"**Good answer signals:** {question.get('good_answer_signals', '')}"
                        )

            with test_col:
                st.markdown('<div class="mini-heading">Practical Test</div>', unsafe_allow_html=True)

                for index, test in enumerate(explanation.practical_tests, start=1):
                    with st.expander(f"Test {index}: {test.get('test_title', '')}"):
                        st.write(f"**Task:** {test.get('task', '')}")
                        st.write(f"**Time limit:** {test.get('time_limit', '')}")
                        st.write(f"**What it checks:** {test.get('what_it_checks', '')}")
                        st.write(f"**Scoring guide:** {test.get('scoring_guide', '')}")

            st.markdown('<div class="section-title">Verdict</div>', unsafe_allow_html=True)
            st.info(explanation.verdict)

            with st.expander("Preview candidate CV text"):
                st.write(result.text[:2500])

    with st.container(border=True):
        st.markdown("### Export Recruiter Report")
        st.success(f"Recruiter report saved to: `{saved_report_path}`")
        st.info("A latest copy is also saved as `outputs/intellihire_recruiter_report_latest.csv`.")

        csv_data = export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download IntelliHire Recruiter Report CSV",
            data=csv_data,
            file_name=f"{run_id}_intellihire_recruiter_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("Preview exported report"):
            st.dataframe(export_df, use_container_width=True, hide_index=True)
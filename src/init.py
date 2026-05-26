from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import re
import pdfplumber


@dataclass
class CandidateDocument:
    filename: str
    text: str
    word_count: int
    source: str
    warning: str | None = None


def clean_text(text: str) -> str:
    """
    Clean extracted text from JD or CV.
    Removes weird spacing, excessive new lines, and empty content.
    """
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def validate_job_description(jd_text: str, min_words: int = 50) -> dict:
    """
    Validate JD before processing.
    """
    cleaned = clean_text(jd_text)
    word_count = count_words(cleaned)

    warnings = []

    if not cleaned:
        warnings.append("Job description is empty.")

    if word_count < min_words:
        warnings.append(
            f"Job description looks short. Current word count: {word_count}. Recommended minimum: {min_words} words."
        )

    return {
        "is_valid": len(warnings) == 0,
        "cleaned_text": cleaned,
        "word_count": word_count,
        "warnings": warnings,
    }


def extract_text_from_txt(file_bytes: bytes) -> str:
    """
    Extract text from uploaded TXT file.
    """
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore")


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from uploaded PDF file using pdfplumber.
    """
    text_parts = []

    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    return "\n\n".join(text_parts)


def parse_resume_file(filename: str, file_bytes: bytes, source: str = "upload") -> CandidateDocument:
    """
    Parse one resume file. Supports .txt and .pdf.
    """
    file_extension = Path(filename).suffix.lower()
    warning = None

    try:
        if file_extension == ".txt":
            raw_text = extract_text_from_txt(file_bytes)
        elif file_extension == ".pdf":
            raw_text = extract_text_from_pdf(file_bytes)
        else:
            raw_text = ""
            warning = f"Unsupported file type: {file_extension}"

        cleaned = clean_text(raw_text)
        word_count = count_words(cleaned)

        if not cleaned:
            warning = "No readable text found. The file may be scanned, image-based, or empty."
        elif word_count < 30:
            warning = f"Very little text extracted. Word count: {word_count}."

        return CandidateDocument(
            filename=filename,
            text=cleaned,
            word_count=word_count,
            source=source,
            warning=warning,
        )

    except Exception as error:
        return CandidateDocument(
            filename=filename,
            text="",
            word_count=0,
            source=source,
            warning=f"Failed to parse file: {error}",
        )


def parse_uploaded_files(uploaded_files) -> list[CandidateDocument]:
    """
    Parse files uploaded through Streamlit file_uploader.
    """
    candidates = []

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        candidate = parse_resume_file(
            filename=uploaded_file.name,
            file_bytes=file_bytes,
            source="upload",
        )
        candidates.append(candidate)

    return candidates


def load_seed_candidates(folder_path: str = "candidates") -> list[CandidateDocument]:
    """
    Load demo candidates from local candidates folder.
    Useful for hackathon demo speed.
    """
    folder = Path(folder_path)
    candidates = []

    if not folder.exists():
        return candidates

    for file_path in folder.glob("*"):
        if file_path.suffix.lower() not in [".txt", ".pdf"]:
            continue

        file_bytes = file_path.read_bytes()
        candidate = parse_resume_file(
            filename=file_path.name,
            file_bytes=file_bytes,
            source="seed",
        )
        candidates.append(candidate)

    return candidates
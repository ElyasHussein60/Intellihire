import json
import os
import re
from dataclasses import dataclass
from typing import Any, List

from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

from src.ingest import CandidateDocument


load_dotenv()


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model_cache = {}

CHUTES_BASE_URL = os.getenv("CHUTES_BASE_URL", "https://llm.chutes.ai/v1")
CHUTES_MODEL = os.getenv("CHUTES_MODEL", "Qwen/Qwen3-32B-TEE")


ACTION_EVIDENCE_TERMS = [
    "managed", "led", "supervised", "coordinated", "handled", "assisted",
    "prepared", "reported", "analyzed", "reviewed", "checked", "verified",
    "processed", "monitored", "maintained", "improved", "resolved", "served",
    "supported", "communicated", "documented", "operated", "planned",
    "organized", "delivered", "trained", "implemented", "developed",
    "created", "built", "designed", "tested", "inspected", "calculated",
    "advised", "tracked", "updated", "controlled", "audited", "deployed",
    "integrated", "debugged", "optimized",
]


WEAK_WORDS = {
    "job", "role", "candidate", "required", "preferred", "must", "should",
    "work", "working", "skill", "skills", "experience", "knowledge",
    "ability", "good", "strong", "basic", "excellent", "responsible",
    "responsibilities", "team", "related", "relevant", "field", "task",
    "tasks", "daily", "support", "using", "tools", "system", "systems",
    "the", "and", "for", "with", "from", "that", "this", "will", "our",
    "your", "you", "are", "is", "to", "of", "in", "on", "a", "an",
}


SECTION_HEADINGS = {
    "required skills",
    "preferred skills",
    "requirements",
    "job requirements",
    "key requirements",
    "responsibilities",
    "key responsibilities",
    "duties",
    "qualifications",
    "preferred qualifications",
    "candidate requirements",
    "about the role",
    "ideal candidate",
}


NOISE_REQUIREMENTS = {
    "project managers",
    "product managers",
    "designers",
    "team members",
    "stakeholders",
    "clients",
    "customers",
    "suppliers",
    "vendors",
    "management",
    "team",
    "users",
}


BAD_REQUIREMENT_PHRASES = [
    "this role is suitable",
    "the ideal candidate",
    "we are looking",
    "will be responsible",
    "responsible for",
    "about the role",
    "job description",
    "you will work closely",
    "used by over",
    "across southeast asia",
]


COMMON_REQUIREMENT_KEYWORDS = [
    # Technology
    "python", "java", "javascript", "typescript", "node.js", "nodejs",
    "react", "next.js", "vue", "angular", "html", "css", "sql", "mysql",
    "postgresql", "mongodb", "database", "api", "rest api", "graphql",
    "backend", "frontend", "full stack", "fastapi", "django", "flask",
    "streamlit", "machine learning", "data analysis", "pandas", "numpy",
    "scikit-learn", "docker", "kubernetes", "aws", "azure", "gcp",
    "cloud deployment", "testing", "unit testing", "git", "github",
    "ci/cd", "microservices", "saas", "scalable systems",

    # Finance / Banking
    "financial analysis", "accounting", "audit", "tax", "risk management",
    "kyc", "aml", "compliance", "banking operations", "credit analysis",
    "loan processing", "excel", "financial reporting",

    # Construction / Engineering
    "site supervision", "construction drawings", "autocad", "civil engineering",
    "quantity measurement", "material checking", "safety compliance",
    "qa/qc", "defect inspection", "site reporting", "cidb",

    # Retail / F&B / Customer Service
    "cash handling", "pos system", "customer service", "stock control",
    "inventory", "sales", "food handling", "hygiene", "shift work",

    # General
    "communication", "teamwork", "leadership", "problem solving",
    "attention to detail", "reporting", "documentation", "coordination",
]


@dataclass
class RoleProfile:
    role_title: str
    industry: str
    must_have_requirements: list[str]
    nice_to_have_requirements: list[str]
    responsibilities: list[str]
    competencies: list[str]

    def all_requirements(self) -> list[str]:
        return dedupe_list(
            self.must_have_requirements
            + self.nice_to_have_requirements
            + self.responsibilities
        )


@dataclass
class MatchResult:
    rank: int
    filename: str

    score: float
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
    warning: str | None = None

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "filename": self.filename,
            "final_score": round(self.final_score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "requirement_match_score": round(self.skill_match_score, 4),
            "role_focus_score": round(self.domain_score, 4),
            "competency_score": round(self.competency_score, 4),
            "parse_quality_score": round(self.parse_quality_score, 4),
            "role_title": self.role_title,
            "industry": self.industry,
            "extracted_requirements": ", ".join(self.required_skills),
            "matched_requirements": ", ".join(self.matched_skills),
            "missing_requirements": ", ".join(self.missing_skills),
            "competency_evidence": ", ".join(self.competency_evidence),
            "word_count": self.word_count,
            "source": self.source,
            "warning": self.warning or "",
        }


def dedupe_list(items: list[str]) -> list[str]:
    cleaned = []

    for item in items:
        item = str(item).strip()

        if not item:
            continue

        if item.lower() not in [existing.lower() for existing in cleaned]:
            cleaned.append(item)

    return cleaned


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize_meaningful_words(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9+#.]+", text.lower())

    return [
        word
        for word in words
        if len(word) >= 2 and word not in WEAK_WORDS
    ]


def load_embedding_model(model_name: str = MODEL_NAME):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Run this command: python -m pip install sentence-transformers"
        ) from error

    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)

    return _model_cache[model_name]


def get_chutes_client() -> OpenAI | None:
    api_key = os.getenv("CHUTES_API_KEY")

    if not api_key:
        return None

    return OpenAI(
        base_url=CHUTES_BASE_URL,
        api_key=api_key,
        timeout=45,
    )


def safe_parse_json(raw_text: str) -> dict[str, Any]:
    raw_text = raw_text.strip()

    if raw_text.startswith("```"):
        raw_text = raw_text.replace("```json", "")
        raw_text = raw_text.replace("```", "")
        raw_text = raw_text.strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")

        if start != -1 and end != -1 and end > start:
            possible_json = raw_text[start:end + 1]
            return json.loads(possible_json)

        raise ValueError("Model did not return valid JSON.")


def clean_requirement_item(item: str) -> str | None:
    item = str(item).strip()

    if not item:
        return None

    item = re.sub(r"^[\-•\d\.\)\s]+", "", item)
    item = re.sub(r"\s+", " ", item)
    item = item.strip(" .,:;-")

    if not item:
        return None

    lower = item.lower()

    if lower in SECTION_HEADINGS:
        return None

    if lower in NOISE_REQUIREMENTS:
        return None

    if any(bad_phrase in lower for bad_phrase in BAD_REQUIREMENT_PHRASES):
        return None

    if len(item) < 3:
        return None

    words = item.split()

    # Keep short, atomic requirements only.
    if len(words) > 10:
        return None

    meaningful_words = tokenize_meaningful_words(item)

    if len(meaningful_words) == 0:
        return None

    return item


def split_requirement_candidates(item: str) -> list[str]:
    item = str(item).strip()

    if not item:
        return []

    item = item.replace(" and/or ", ", ")
    item = item.replace(" / ", ", ")

    parts = []

    # Split only obvious list separators.
    if "," in item and len(item.split()) <= 18:
        parts.extend(re.split(r",|;|\bor\b", item, flags=re.IGNORECASE))
    else:
        parts.append(item)

    cleaned_parts = []

    for part in parts:
        part = part.strip(" .,:;-")
        if part:
            cleaned_parts.append(part)

    return cleaned_parts


def clean_requirement_list(value: Any, max_items: int = 12) -> list[str]:
    if not isinstance(value, list):
        return []

    cleaned = []

    for raw_item in value:
        for candidate_item in split_requirement_candidates(str(raw_item)):
            item = clean_requirement_item(candidate_item)

            if not item:
                continue

            if item.lower() not in [existing.lower() for existing in cleaned]:
                cleaned.append(item)

    return cleaned[:max_items]


def extract_role_profile_with_llm(jd_text: str) -> RoleProfile | None:
    client = get_chutes_client()

    if client is None:
        return None

    system_message = """
You are an expert recruiter. Extract clean, atomic hiring requirements from a JD.

Return valid JSON only.

Rules:
- Work across any sector.
- Do not invent requirements.
- Do not return section headings.
- Do not return full sentences.
- Do not return people/groups as requirements, such as project managers or stakeholders.
- Each requirement should be short, specific, and atomic.
- Prefer 2 to 6 words per item.
"""

    user_message = f"""
Job Description:
{jd_text[:5500]}

Return JSON only:

{{
  "role_title": "short role title",
  "industry": "likely industry",
  "must_have_requirements": [
    "short essential requirement"
  ],
  "nice_to_have_requirements": [
    "short preferred requirement"
  ],
  "responsibilities": [
    "short responsibility"
  ],
  "competencies": [
    "short competency"
  ]
}}

Bad examples:
- Required Skills
- Preferred Skills
- project managers
- You will work closely with frontend engineers and product managers
- building scalable, high-performance backend systems that power our SaaS product used by users

Good examples:
- backend engineering
- scalable backend systems
- API development
- database design
- cloud deployment
- unit testing
- Python
- Node.js
- communication
"""

    try:
        response = client.chat.completions.create(
            model=CHUTES_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=650,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=CHUTES_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=650,
        )

    raw_output = response.choices[0].message.content
    parsed = safe_parse_json(raw_output)

    return RoleProfile(
        role_title=str(parsed.get("role_title", "Unknown Role")),
        industry=str(parsed.get("industry", "General")),
        must_have_requirements=clean_requirement_list(
            parsed.get("must_have_requirements", []),
            max_items=12,
        ),
        nice_to_have_requirements=clean_requirement_list(
            parsed.get("nice_to_have_requirements", []),
            max_items=8,
        ),
        responsibilities=clean_requirement_list(
            parsed.get("responsibilities", []),
            max_items=8,
        ),
        competencies=clean_requirement_list(
            parsed.get("competencies", []),
            max_items=8,
        ),
    )


def get_section_lines(jd_text: str, heading_keywords: list[str]) -> list[str]:
    lines = [line.strip() for line in jd_text.splitlines()]
    collected = []
    capture = False

    stop_headings = [
        "responsibilities", "key responsibilities", "preferred skills",
        "preferred requirements", "about the role", "ideal candidate",
        "benefits", "salary", "company", "location", "employment type",
    ]

    for line in lines:
        clean = line.strip(" :").lower()

        if any(keyword in clean for keyword in heading_keywords):
            capture = True
            continue

        if capture and any(stop == clean for stop in stop_headings):
            break

        if capture and line:
            collected.append(line)

    return collected


def extract_requirements_from_jd_text(jd_text: str) -> list[str]:
    requirement_lines = get_section_lines(
        jd_text,
        ["required skills", "requirements", "must have", "qualifications"],
    )

    if not requirement_lines:
        requirement_lines = [
            line.strip()
            for line in jd_text.splitlines()
            if re.match(r"^\s*[-•]", line)
        ]

    extracted = []

    for line in requirement_lines:
        line = re.sub(r"^[\-•\d\.\)\s]+", "", line).strip()

        # Extract years separately as requirement text.
        year_match = re.search(
            r"(\d+)\+?\s*(?:years|yrs).*?(?:experience|engineering|development|management|supervision)",
            line,
            flags=re.IGNORECASE,
        )
        if year_match:
            extracted.append(year_match.group(0))

        # Extract direct tool/skill keywords from each line.
        line_lower = line.lower()

        for keyword in COMMON_REQUIREMENT_KEYWORDS:
            if keyword.lower() in line_lower:
                extracted.append(keyword)

        # Keep short bullet if it is already clean.
        cleaned = clean_requirement_item(line)
        if cleaned:
            extracted.append(cleaned)

    return clean_requirement_list(extracted, max_items=14)


def extract_responsibilities_from_jd_text(jd_text: str) -> list[str]:
    responsibility_lines = get_section_lines(
        jd_text,
        ["responsibilities", "key responsibilities", "duties"],
    )

    extracted = []

    for line in responsibility_lines:
        line = re.sub(r"^[\-•\d\.\)\s]+", "", line).strip()

        cleaned = clean_requirement_item(line)
        if cleaned:
            extracted.append(cleaned)

    return clean_requirement_list(extracted, max_items=8)


def extract_role_title_fallback(jd_text: str) -> str:
    for line in jd_text.splitlines()[:10]:
        line = line.strip()

        if not line:
            continue

        if "job title" in line.lower():
            return line.split(":", 1)[-1].strip()

        if len(line.split()) <= 6 and not line.startswith("-"):
            return line

    return "General Role"


def extract_role_profile_fallback(jd_text: str) -> RoleProfile:
    must_have = extract_requirements_from_jd_text(jd_text)
    responsibilities = extract_responsibilities_from_jd_text(jd_text)

    role_title = extract_role_title_fallback(jd_text)

    return RoleProfile(
        role_title=role_title,
        industry="General",
        must_have_requirements=must_have,
        nice_to_have_requirements=[],
        responsibilities=responsibilities,
        competencies=[],
    )


def merge_role_profiles(
    jd_text: str,
    llm_profile: RoleProfile | None,
) -> RoleProfile:
    fallback_profile = extract_role_profile_fallback(jd_text)

    if llm_profile is None:
        return fallback_profile

    must_have = dedupe_list(
        fallback_profile.must_have_requirements
        + llm_profile.must_have_requirements
    )

    responsibilities = dedupe_list(
        fallback_profile.responsibilities
        + llm_profile.responsibilities
    )

    # If LLM extraction is too weak, trust fallback more.
    if len(must_have) < 4:
        must_have = fallback_profile.must_have_requirements

    return RoleProfile(
        role_title=llm_profile.role_title or fallback_profile.role_title,
        industry=llm_profile.industry or fallback_profile.industry,
        must_have_requirements=must_have[:14],
        nice_to_have_requirements=llm_profile.nice_to_have_requirements[:8],
        responsibilities=responsibilities[:8],
        competencies=llm_profile.competencies[:8],
    )


def extract_role_profile(jd_text: str) -> RoleProfile:
    llm_profile = None

    try:
        llm_profile = extract_role_profile_with_llm(jd_text)
    except Exception:
        llm_profile = None

    return merge_role_profiles(jd_text, llm_profile)


def extract_required_years_from_jd(jd_text: str) -> int | None:
    patterns = [
        r"(\d+)\+?\s*(?:years|yrs)\s+of\s+experience",
        r"minimum\s+of\s+(\d+)\+?\s*(?:years|yrs)",
        r"at\s+least\s+(\d+)\+?\s*(?:years|yrs)",
        r"(\d+)\+?\s*(?:years|yrs)\s+experience",
        r"(\d+)\+?\s*(?:years|yrs)\s+in\s+",
    ]

    years = []

    for pattern in patterns:
        matches = re.findall(pattern, jd_text, flags=re.IGNORECASE)
        for match in matches:
            try:
                years.append(int(match))
            except ValueError:
                pass

    if not years:
        return None

    return max(years)


def extract_candidate_years_from_cv(cv_text: str) -> int | None:
    patterns = [
        r"(\d+)\+?\s*(?:years|yrs)\s+of\s+experience",
        r"(\d+)\+?\s*(?:years|yrs)\s+experience",
        r"(\d+)\+?\s*(?:years|yrs)\s+in\s+",
        r"experienced\s+.+?\s+(\d+)\+?\s*(?:years|yrs)",
    ]

    years = []

    for pattern in patterns:
        matches = re.findall(pattern, cv_text, flags=re.IGNORECASE)
        for match in matches:
            try:
                years.append(int(match))
            except ValueError:
                pass

    if not years:
        return None

    return max(years)


def calculate_experience_score(
    required_years: int | None,
    candidate_years: int | None,
) -> float:
    if required_years is None:
        return 0.75

    if candidate_years is None:
        return 0.35

    if candidate_years >= required_years:
        return 1.0

    return max(0.15, candidate_years / required_years)


def split_candidate_text_into_chunks(text: str) -> list[str]:
    raw_parts = re.split(r"\n|\.|;|\u2022|- ", text)

    chunks = []

    for part in raw_parts:
        part = part.strip()

        if len(part) < 12:
            continue

        if len(part) > 350:
            part = part[:350]

        chunks.append(part)

    if not chunks and text.strip():
        chunks.append(text[:500])

    return chunks[:90]


def lexical_requirement_match(requirement: str, candidate_text: str) -> bool:
    requirement_norm = normalize_text(requirement)
    candidate_norm = normalize_text(candidate_text)

    if requirement_norm and requirement_norm in candidate_norm:
        return True

    important_words = tokenize_meaningful_words(requirement_norm)

    if not important_words:
        return False

    matched_words = sum(1 for word in important_words if word in candidate_norm)

    return matched_words / len(important_words) >= 0.75


def calculate_group_match_score(
    requirements: list[str],
    candidate_text: str,
    model,
    semantic_threshold: float,
) -> tuple[float, list[str], list[str]]:
    if not requirements:
        return 0.5, [], []

    chunks = split_candidate_text_into_chunks(candidate_text)

    if not chunks:
        return 0.0, [], requirements

    requirement_embeddings = model.encode(
        requirements,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    chunk_embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    similarity_matrix = cosine_similarity(requirement_embeddings, chunk_embeddings)

    matched = []
    missing = []
    item_scores = []

    for index, requirement in enumerate(requirements):
        lexical_match = lexical_requirement_match(requirement, candidate_text)
        semantic_best = float(similarity_matrix[index].max())

        if lexical_match:
            adjusted_score = max(semantic_best, 0.92)
        else:
            adjusted_score = semantic_best

        item_scores.append(adjusted_score)

        if lexical_match or semantic_best >= semantic_threshold:
            matched.append(requirement)
        else:
            missing.append(requirement)

    matched_ratio = len(matched) / len(requirements)
    average_similarity = sum(item_scores) / len(item_scores)

    group_score = (0.78 * matched_ratio) + (0.22 * average_similarity)

    return max(0.0, min(group_score, 1.0)), matched, missing


def calculate_requirement_match_score(
    role_profile: RoleProfile,
    candidate_text: str,
    model,
) -> tuple[float, list[str], list[str]]:
    must_score, must_matched, must_missing = calculate_group_match_score(
        requirements=role_profile.must_have_requirements,
        candidate_text=candidate_text,
        model=model,
        semantic_threshold=0.61,
    )

    nice_score, nice_matched, nice_missing = calculate_group_match_score(
        requirements=role_profile.nice_to_have_requirements,
        candidate_text=candidate_text,
        model=model,
        semantic_threshold=0.58,
    )

    responsibility_score, responsibility_matched, responsibility_missing = (
        calculate_group_match_score(
            requirements=role_profile.responsibilities,
            candidate_text=candidate_text,
            model=model,
            semantic_threshold=0.57,
        )
    )

    weighted_scores = []

    if role_profile.must_have_requirements:
        weighted_scores.append((must_score, 0.75))

    if role_profile.nice_to_have_requirements:
        weighted_scores.append((nice_score, 0.10))

    if role_profile.responsibilities:
        weighted_scores.append((responsibility_score, 0.15))

    if not weighted_scores:
        return 0.5, [], []

    total_weight = sum(weight for _, weight in weighted_scores)

    final_score = (
        sum(score * weight for score, weight in weighted_scores)
        / total_weight
    )

    matched = dedupe_list(
        must_matched
        + nice_matched
        + responsibility_matched
    )

    missing = dedupe_list(
        must_missing
        + nice_missing
        + responsibility_missing
    )

    return max(0.0, min(final_score, 1.0)), matched, missing


def calculate_role_focus_score(
    role_profile: RoleProfile,
    candidate_text: str,
    model,
) -> float:
    role_profile_text = f"""
Role title: {role_profile.role_title}
Industry: {role_profile.industry}
Must-have requirements: {", ".join(role_profile.must_have_requirements)}
Nice-to-have requirements: {", ".join(role_profile.nice_to_have_requirements)}
Responsibilities: {", ".join(role_profile.responsibilities)}
"""

    embeddings = model.encode(
        [role_profile_text, candidate_text[:4500]],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    semantic_role_focus = float(
        cosine_similarity(
            embeddings[0].reshape(1, -1),
            embeddings[1].reshape(1, -1),
        )[0][0]
    )

    role_words = tokenize_meaningful_words(role_profile_text)
    role_words = dedupe_list(role_words)
    candidate_norm = normalize_text(candidate_text)

    if not role_words:
        lexical_role_focus = 0.5
    else:
        matched_role_words = [
            word for word in role_words
            if word in candidate_norm
        ]

        lexical_role_focus = len(matched_role_words) / len(role_words)

    role_focus_score = (
        0.70 * semantic_role_focus
        + 0.30 * lexical_role_focus
    )

    return max(0.0, min(role_focus_score, 1.0))


def extract_competency_evidence(
    candidate_text: str,
    role_profile: RoleProfile,
) -> list[str]:
    text = normalize_text(candidate_text)
    evidence = []

    for item in role_profile.responsibilities + role_profile.competencies:
        if lexical_requirement_match(item, candidate_text):
            evidence.append(item)

    # Generic action words are useful evidence, but not enough to dominate ranking.
    generic_actions = []

    for term in ACTION_EVIDENCE_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", text):
            generic_actions.append(term)

    evidence.extend(generic_actions[:4])

    return dedupe_list(evidence)[:10]


def calculate_competency_score(
    candidate_text: str,
    role_profile: RoleProfile,
) -> tuple[float, list[str]]:
    evidence = extract_competency_evidence(candidate_text, role_profile)

    if not evidence:
        return 0.0, []

    # Generic competency should not overpower hard requirements.
    score = min(len(evidence) / 10, 0.75)

    return score, evidence


def calculate_parse_quality_score(candidate: CandidateDocument) -> float:
    if candidate.warning:
        return 0.55

    if candidate.word_count >= 180:
        return 1.0

    if candidate.word_count >= 100:
        return 0.85

    if candidate.word_count >= 50:
        return 0.70

    return 0.45


def apply_score_caps(
    final_score: float,
    role_profile: RoleProfile,
    matched_requirements: list[str],
    requirement_match_score: float,
) -> float:
    must_haves = role_profile.must_have_requirements

    if not must_haves:
        return final_score

    matched_must_haves = [
        item
        for item in must_haves
        if item in matched_requirements
    ]

    must_have_ratio = len(matched_must_haves) / len(must_haves)

    if len(matched_must_haves) == 0:
        return min(final_score, 0.42)

    if must_have_ratio < 0.25:
        return min(final_score, 0.55)

    if must_have_ratio < 0.50:
        return min(final_score, 0.68)

    if requirement_match_score < 0.45:
        return min(final_score, 0.72)

    return final_score


def apply_experience_cap(
    final_score: float,
    required_years: int | None,
    candidate_years: int | None,
) -> float:
    if required_years is None:
        return final_score

    if candidate_years is None:
        return min(final_score, 0.58)

    experience_ratio = candidate_years / required_years

    if experience_ratio < 0.30:
        return min(final_score, 0.60)

    if experience_ratio < 0.50:
        return min(final_score, 0.68)

    if experience_ratio < 0.75:
        return min(final_score, 0.76)

    return final_score


def calculate_final_score(
    semantic_score: float,
    requirement_match_score: float,
    role_focus_score: float,
    competency_score: float,
    parse_quality_score: float,
    experience_score: float,
    role_profile: RoleProfile,
    matched_requirements: list[str],
    required_years: int | None,
    candidate_years: int | None,
) -> float:
    final_score = (
        0.18 * semantic_score
        + 0.52 * requirement_match_score
        + 0.10 * role_focus_score
        + 0.05 * competency_score
        + 0.10 * experience_score
        + 0.05 * parse_quality_score
    )

    final_score = apply_score_caps(
        final_score=final_score,
        role_profile=role_profile,
        matched_requirements=matched_requirements,
        requirement_match_score=requirement_match_score,
    )

    final_score = apply_experience_cap(
        final_score=final_score,
        required_years=required_years,
        candidate_years=candidate_years,
    )

    return max(0.0, min(final_score, 1.0))


def filter_valid_candidates(
    candidates: List[CandidateDocument],
) -> List[CandidateDocument]:
    return [
        candidate
        for candidate in candidates
        if candidate.text and candidate.word_count > 0
    ]


def rank_candidates(
    jd_text: str,
    candidates: List[CandidateDocument],
    top_n: int | None = None,
) -> List[MatchResult]:
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description is empty.")

    valid_candidates = filter_valid_candidates(candidates)

    if not valid_candidates:
        raise ValueError("No valid candidate CV text found.")

    role_profile = extract_role_profile(jd_text)
    all_requirements = role_profile.all_requirements()
    required_years = extract_required_years_from_jd(jd_text)

    model = load_embedding_model()

    documents = [jd_text] + [candidate.text for candidate in valid_candidates]

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    jd_embedding = embeddings[0].reshape(1, -1)
    candidate_embeddings = embeddings[1:]

    semantic_scores = cosine_similarity(jd_embedding, candidate_embeddings)[0]

    scored_items = []

    for candidate, semantic_score in zip(valid_candidates, semantic_scores):
        requirement_match_score, matched_requirements, missing_requirements = (
            calculate_requirement_match_score(
                role_profile=role_profile,
                candidate_text=candidate.text,
                model=model,
            )
        )

        role_focus_score = calculate_role_focus_score(
            role_profile=role_profile,
            candidate_text=candidate.text,
            model=model,
        )

        competency_score, competency_evidence = calculate_competency_score(
            candidate_text=candidate.text,
            role_profile=role_profile,
        )

        parse_quality_score = calculate_parse_quality_score(candidate)

        candidate_years = extract_candidate_years_from_cv(candidate.text)

        experience_score = calculate_experience_score(
            required_years=required_years,
            candidate_years=candidate_years,
        )

        final_score = calculate_final_score(
            semantic_score=float(semantic_score),
            requirement_match_score=requirement_match_score,
            role_focus_score=role_focus_score,
            competency_score=competency_score,
            parse_quality_score=parse_quality_score,
            experience_score=experience_score,
            role_profile=role_profile,
            matched_requirements=matched_requirements,
            required_years=required_years,
            candidate_years=candidate_years,
        )

        scored_items.append(
            {
                "candidate": candidate,
                "final_score": final_score,
                "semantic_score": float(semantic_score),
                "requirement_match_score": requirement_match_score,
                "role_focus_score": role_focus_score,
                "competency_score": competency_score,
                "parse_quality_score": parse_quality_score,
                "matched_requirements": matched_requirements,
                "missing_requirements": missing_requirements,
                "competency_evidence": competency_evidence,
            }
        )

    scored_items.sort(key=lambda item: item["final_score"], reverse=True)

    results = []

    for index, item in enumerate(scored_items, start=1):
        candidate = item["candidate"]

        results.append(
            MatchResult(
                rank=index,
                filename=candidate.filename,
                score=item["final_score"],
                final_score=item["final_score"],
                semantic_score=item["semantic_score"],
                skill_match_score=item["requirement_match_score"],
                competency_score=item["competency_score"],
                parse_quality_score=item["parse_quality_score"],
                domain_score=item["role_focus_score"],
                required_skills=all_requirements,
                matched_skills=item["matched_requirements"],
                missing_skills=item["missing_requirements"],
                competency_evidence=item["competency_evidence"],
                role_title=role_profile.role_title,
                industry=role_profile.industry,
                word_count=candidate.word_count,
                source=candidate.source,
                text=candidate.text,
                warning=candidate.warning,
            )
        )

    if top_n is not None:
        return results[:top_n]

    return results
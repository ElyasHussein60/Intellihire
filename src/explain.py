import json
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.match import MatchResult


load_dotenv()


DEFAULT_MODEL = os.getenv("CHUTES_MODEL", "Qwen/Qwen3-32B-TEE")
DEFAULT_BASE_URL = os.getenv("CHUTES_BASE_URL", "https://llm.chutes.ai/v1")


@dataclass
class CandidateExplanation:
    pros: dict[str, list[str]]
    cons: dict[str, list[str]]
    interview_questions: list[dict[str, str]]
    practical_tests: list[dict[str, str]]
    verdict: str
    risk_level: str

    def to_dict(self) -> dict:
        return {
            "pros": self.pros,
            "cons": self.cons,
            "interview_questions": self.interview_questions,
            "practical_tests": self.practical_tests,
            "verdict": self.verdict,
            "risk_level": self.risk_level,
        }


def get_chutes_client() -> OpenAI:
    api_key = os.getenv("CHUTES_API_KEY")

    if not api_key:
        raise ValueError("Missing CHUTES_API_KEY. Add it to your .env file.")

    return OpenAI(
        base_url=DEFAULT_BASE_URL,
        api_key=api_key,
        timeout=120,
    )


def clean_json_text(raw_text: str) -> str:
    raw_text = raw_text.strip()

    if raw_text.startswith("```"):
        raw_text = raw_text.replace("```json", "")
        raw_text = raw_text.replace("```", "")
        raw_text = raw_text.strip()

    start = raw_text.find("{")
    end = raw_text.rfind("}")

    if start != -1 and end != -1 and end > start:
        raw_text = raw_text[start:end + 1]

    raw_text = raw_text.replace("“", '"').replace("”", '"')
    raw_text = raw_text.replace("’", "'").replace("‘", "'")

    return raw_text.strip()


def safe_parse_json(raw_text: str) -> dict[str, Any]:
    cleaned = clean_json_text(raw_text)
    return json.loads(cleaned)


def ensure_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value:
        return [str(value).strip()]
    return []


def normalize_pros_cons(section: Any) -> dict[str, list[str]]:
    if not isinstance(section, dict):
        section = {}

    return {
        "skills": ensure_list(section.get("skills", []))[:2],
        "competency": ensure_list(section.get("competency", []))[:2],
        "personality_work_style": ensure_list(
            section.get("personality_work_style", [])
        )[:2],
    }


def normalize_questions(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []

    normalized = []

    for item in value[:2]:
        if not isinstance(item, dict):
            continue

        normalized.append(
            {
                "question": str(item.get("question", "")).strip(),
                "purpose": str(item.get("purpose", "")).strip(),
                "good_answer_signals": str(item.get("good_answer_signals", "")).strip(),
            }
        )

    return normalized


def normalize_tests(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []

    normalized = []

    for item in value[:1]:
        if not isinstance(item, dict):
            continue

        normalized.append(
            {
                "test_title": str(item.get("test_title", "")).strip(),
                "task": str(item.get("task", "")).strip(),
                "time_limit": str(item.get("time_limit", "")).strip(),
                "what_it_checks": str(item.get("what_it_checks", "")).strip(),
                "scoring_guide": str(item.get("scoring_guide", "")).strip(),
            }
        )

    return normalized


def normalize_explanation(data: dict[str, Any]) -> CandidateExplanation:
    return CandidateExplanation(
        pros=normalize_pros_cons(data.get("pros", {})),
        cons=normalize_pros_cons(data.get("cons", {})),
        interview_questions=normalize_questions(data.get("interview_questions", [])),
        practical_tests=normalize_tests(data.get("practical_tests", [])),
        verdict=str(data.get("verdict", "No verdict provided.")).strip(),
        risk_level=str(data.get("risk_level", "Medium")).strip(),
    )


def build_candidate_summary(result: MatchResult) -> str:
    return f"""
filename: {result.filename}
role_title: {result.role_title}
industry: {result.industry}

final_score: {result.final_score:.2f}
semantic_score: {result.semantic_score:.2f}
requirement_match_score: {result.skill_match_score:.2f}
role_focus_score: {result.domain_score:.2f}
competency_score: {result.competency_score:.2f}
parse_quality_score: {result.parse_quality_score:.2f}

matched_requirements:
{", ".join(result.matched_skills) if result.matched_skills else "None"}

missing_requirements:
{", ".join(result.missing_skills) if result.missing_skills else "None"}

competency_evidence:
{", ".join(result.competency_evidence) if result.competency_evidence else "Limited evidence"}

cv_excerpt:
{result.text[:700]}
"""


def build_batch_prompt(
    jd_text: str,
    results: list[MatchResult],
) -> list[dict[str, str]]:
    system_message = """
You are an expert recruiter and interview designer.

Return valid JSON only.
Do not use markdown.
Do not use code fences.
Do not include comments.
Do not include trailing commas.
Every string must be properly quoted.

Evaluate candidates for any sector.
Use only the JD and candidate evidence provided.
Do not invent experience, skills, education, personality, or achievements.
Do not infer protected characteristics.
Keep every sentence short.
"""

    candidate_blocks = "\n".join(build_candidate_summary(result) for result in results)

    user_message = f"""
Job Description:
{jd_text[:1800]}

Candidates:
{candidate_blocks}

Return exactly this JSON structure:

{{
  "candidates": [
    {{
      "filename": "exact filename here",
      "pros": {{
        "skills": ["short advantage", "short advantage"],
        "competency": ["short advantage", "short advantage"],
        "personality_work_style": ["short evidence-based note", "short evidence-based note"]
      }},
      "cons": {{
        "skills": ["short gap", "short gap"],
        "competency": ["short concern", "short concern"],
        "personality_work_style": ["short limitation", "short limitation"]
      }},
      "interview_questions": [
        {{
          "question": "short question",
          "purpose": "what this checks",
          "good_answer_signals": "what strong answer includes"
        }},
        {{
          "question": "short question",
          "purpose": "what this checks",
          "good_answer_signals": "what strong answer includes"
        }}
      ],
      "practical_tests": [
        {{
          "test_title": "short title",
          "task": "specific task",
          "time_limit": "time",
          "what_it_checks": "what it checks",
          "scoring_guide": "how to evaluate"
        }}
      ],
      "verdict": "short recommendation",
      "risk_level": "Low"
    }}
  ]
}}

Rules:
- Use the exact filename from each candidate.
- risk_level must be only Low, Medium, or High.
- Do not put quotation marks inside values.
- Avoid long sentences.
"""

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def call_llm_json(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> str:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=max_tokens,
        )

    return response.choices[0].message.content


def build_repair_prompt(broken_json: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You fix malformed JSON. Return valid JSON only. "
                "Do not add markdown. Do not explain."
            ),
        },
        {
            "role": "user",
            "content": f"""
Fix this malformed JSON and return valid JSON only:

{broken_json[:4000]}
""",
        },
    ]


def build_fallback_explanation(result: MatchResult) -> CandidateExplanation:
    matched = result.matched_skills[:2]
    missing = result.missing_skills[:2]

    if result.final_score >= 0.75:
        risk = "Low"
        verdict = "Strong candidate to shortlist for interview."
    elif result.final_score >= 0.50:
        risk = "Medium"
        verdict = "Candidate is suitable for interview if gaps can be tested."
    else:
        risk = "High"
        verdict = "Candidate is a weaker fit based on the current evidence."

    return CandidateExplanation(
        pros={
            "skills": matched or ["Some relevant requirements are partially reflected."],
            "competency": result.competency_evidence[:2] or ["Limited competency evidence found."],
            "personality_work_style": [
                "Work style evidence is limited and should be verified in interview."
            ],
        },
        cons={
            "skills": missing or ["No major missing requirement detected from the extracted evidence."],
            "competency": ["Depth of experience should be verified during interview."],
            "personality_work_style": [
                "CV provides limited evidence about working style."
            ],
        },
        interview_questions=[
            {
                "question": f"Can you explain your experience with {missing[0] if missing else 'the main requirements of this role'}?",
                "purpose": "Checks whether the candidate can address a weaker or unclear requirement.",
                "good_answer_signals": "Gives a specific example, explains actions taken, and shows measurable outcome.",
            },
            {
                "question": "Describe a situation where you had to solve a work-related problem under pressure.",
                "purpose": "Checks problem solving and practical judgment.",
                "good_answer_signals": "Explains the problem, decision process, action, and result clearly.",
            },
        ],
        practical_tests=[
            {
                "test_title": "Role Scenario Test",
                "task": f"Give the candidate a realistic task related to {missing[0] if missing else 'the role requirements'} and ask them to explain their approach.",
                "time_limit": "20 minutes",
                "what_it_checks": "Practical role understanding and ability to apply experience.",
                "scoring_guide": "Score based on relevance, clarity, practical reasoning, and awareness of risks or constraints.",
            }
        ],
        verdict=verdict,
        risk_level=risk,
    )


def explain_top_candidates(
    jd_text: str,
    results: list[MatchResult],
    model: str = DEFAULT_MODEL,
) -> dict[str, CandidateExplanation]:
    if not results:
        return {}

    client = get_chutes_client()

    messages = build_batch_prompt(
        jd_text=jd_text,
        results=results,
    )

    raw_output = call_llm_json(
        client=client,
        model=model,
        messages=messages,
        max_tokens=1000,
    )

    try:
        parsed = safe_parse_json(raw_output)
    except json.JSONDecodeError:
        repair_messages = build_repair_prompt(raw_output)

        try:
            repaired_output = call_llm_json(
                client=client,
                model=model,
                messages=repair_messages,
                max_tokens=1000,
            )
            parsed = safe_parse_json(repaired_output)
        except Exception:
            return {
                result.filename: build_fallback_explanation(result)
                for result in results
            }

    candidates_data = parsed.get("candidates", [])

    if not isinstance(candidates_data, list):
        return {
            result.filename: build_fallback_explanation(result)
            for result in results
        }

    explanations = {}

    for item in candidates_data:
        if not isinstance(item, dict):
            continue

        filename = str(item.get("filename", "")).strip()

        if not filename:
            continue

        explanations[filename] = normalize_explanation(item)

    for result in results:
        if result.filename not in explanations:
            explanations[result.filename] = build_fallback_explanation(result)

    return explanations


def explain_candidate(
    jd_text: str,
    result: MatchResult,
    model: str = DEFAULT_MODEL,
) -> CandidateExplanation:
    explanations = explain_top_candidates(
        jd_text=jd_text,
        results=[result],
        model=model,
    )

    return explanations[result.filename]
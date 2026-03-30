from __future__ import annotations

import re
from typing import Dict, Iterable, List, Set, Tuple


# A small, predefined keyword dictionary. We keep this intentionally lightweight;
# the model decides the role, and this dictionary drives skill extraction.
SKILL_KEYWORDS: Dict[str, List[str]] = {
    "python": ["python"],
    "sql": ["sql"],
    "excel": ["excel", "vlookup", "pivot table"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "pytorch": ["pytorch", "torch"],
    "react": ["react"],
    "javascript": ["javascript", "js"],
    "django": ["django"],
    "flask": ["flask"],
    "aws": ["aws", "s3", "ec2"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "jira": ["jira"],
    "agile": ["agile", "scrum", "kanban"],
    "marketing": ["marketing", "seo", "sem", "google ads", "content marketing", "email marketing"],
    "hr": ["hr", "human resources", "recruit", "recruitment", "onboarding", "payroll", "benefits"],
    "communication": ["communication", "stakeholder", "present", "presentation", "training"],
}


# Map role "signals" (from the predicted label text) to required skills.
ROLE_SIGNAL_TO_REQUIRED: Dict[str, List[str]] = {
    "developer": ["python", "sql", "javascript", "pandas", "numpy", "pytorch"],
    "engineer": ["python", "sql", "pandas", "numpy", "aws", "gcp", "azure"],
    "data": ["sql", "excel", "pandas", "numpy", "tableau", "power bi"],
    "analyst": ["sql", "excel", "tableau", "power bi"],
    "manager": ["agile", "jira", "communication"],
    "marketing": ["marketing", "excel", "communication"],
    "hr": ["hr", "communication"],
    "recruit": ["hr", "communication"],
    "designer": ["communication"],
}


def _compile_patterns(keywords: Iterable[str]) -> List[re.Pattern[str]]:
    patterns = []
    for kw in keywords:
        # Use word boundaries for simple single words; allow multi-word phrases via escaping.
        escaped = re.escape(kw.lower())
        if " " in kw.strip():
            patterns.append(re.compile(escaped, flags=re.IGNORECASE))
        else:
            patterns.append(re.compile(rf"\b{escaped}\b", flags=re.IGNORECASE))
    return patterns


def extract_skills(text: str) -> List[str]:
    t = (text or "").lower()
    found: Set[str] = set()
    for skill, keywords in SKILL_KEYWORDS.items():
        for pat in _compile_patterns(keywords):
            if pat.search(t):
                found.add(skill)
                break
    # Keep stable ordering
    return sorted(found)


def get_required_skills_for_role(role_label: str) -> List[str]:
    role = (role_label or "").lower()

    # Roles in the dataset sometimes contain multiple parts like "HR ADMINISTRATOR/MARKETING ASSOCIATE".
    role_parts = [p.strip() for p in re.split(r"[\/&]+", role) if p.strip()]

    required: Set[str] = set()
    for part in role_parts:
        for signal, skills in ROLE_SIGNAL_TO_REQUIRED.items():
            if signal in part:
                required.update(skills)

    # If we can't map the role reliably, return an empty list instead of inventing requirements.
    return sorted(required)


def missing_skills(role_label: str, extracted_skills_list: List[str]) -> List[str]:
    required = get_required_skills_for_role(role_label)
    extracted_set = set(extracted_skills_list)
    missing = [s for s in required if s not in extracted_set]
    return sorted(missing)


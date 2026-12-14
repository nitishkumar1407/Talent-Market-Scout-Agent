"""Pydantic schemas: everything the LLM returns goes through these (no free-text parsing)."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------- LLM-facing schemas (no defaults: keeps provider strict-mode happy) ----------
class ClarifyDecision(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search.")
    questions: list[str] = Field(description="0-3 short, targeted questions. Empty if is_clear.")
    reason: str = Field(description="One line on why.")


class SearchPlan(BaseModel):
    role: str = Field(description="Resolved, specific job title after clarification, e.g. 'Software Engineer'.")
    country: str = Field(description="Adzuna country code, lowercase (e.g. in, us, gb, au, ca, de, sg).")
    titles: list[str] = Field(description="1-4 job-title variants to search, most specific first.")
    location: str = Field(description="Location string for the API 'where' parameter.")
    max_days_old: int = Field(description="Only postings newer than this many days (e.g. 30).")
    target_postings: int = Field(description="Desired number of postings (e.g. 100).")
    assumptions: list[str] = Field(description="Assumptions made when interpreting the request.")


class PostingSkills(BaseModel):
    id: str
    is_relevant: bool = Field(description="True if this posting is genuinely for the requested role.")
    skills: list[str] = Field(description="Distinct hard skills / tools / certifications in the posting, canonical names.")
    seniority: str = Field(description="junior | mid | senior | lead | unspecified")


class BatchAnalysis(BaseModel):
    postings: list[PostingSkills]


class InsightDraft(BaseModel):
    statement: str
    n_postings: int = Field(description="How many analysed postings support this statement.")
    basis: Literal["volume", "salary", "skills", "employers", "recency", "other"]


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences.")
    insights: list[InsightDraft] = Field(description="3-6 findings, each traceable to the provided stats.")
    recommended_title: str
    outlook_rating: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line.")
    assumptions: list[str]


# ---------- Final brief (assembled in code from stats + LLM narrative) ----------
Confidence = Literal["High", "Medium", "Low"]


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    n_postings: int


class SalaryBand(BaseModel):
    low: float          # 25th percentile
    median: float
    high: float         # 75th percentile
    currency: str
    period: str = "annual"
    n_postings: int     # postings with disclosed (non-predicted) pay


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand]
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA]
    postings_fetched: int
    postings_analysed: int
    broaden_retries: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: dict      # the computed stats every number came from + sample posting URLs

"""Pydantic models: what the LLM must return at each step, and the final brief."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Adzuna country code -> currency of the salaries it reports
ADZUNA_COUNTRIES: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}


# ---------- Step 1-2: intake ----------
class ParsedRequest(BaseModel):
    role: str | None = Field(None, description="Job role as a recruiter would write it, e.g. 'Data Analyst'. None if not given.")
    location: str | None = Field(None, description="City, state or region as given/clarified, e.g. 'Bangalore' or 'Texas'.")
    location_scope: Literal["city", "region", "country", "remote", "unknown"] = "unknown"
    country_code: str | None = Field(None, description="Two-letter Adzuna country code (lowercase) for the location.")
    seniority: str | None = Field(None, description="e.g. junior, mid, senior; None if not stated.")
    work_mode: Literal["remote", "onsite", "hybrid", "any"] = "any"
    currency: str | None = Field(None, description="ISO currency the user asked for, if any.")
    is_clear: bool = Field(description="True if role and location are specific enough to search job boards.")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted clarifying questions when not clear; empty when clear.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made to fill gaps.")


# ---------- Step 3: plan ----------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job-board titles to search, most specific first.")
    must_match_keywords: list[str] = Field(description="Lowercase words; a posting title must contain at least one to count as relevant.")
    where: str = Field(description="Adzuna 'where' text: city or region. Empty string = whole country.")
    country_code: str
    max_days_old: int = 30
    target_postings: int = 120
    min_postings: int = 25


class PlanEdits(BaseModel):
    """What the user may change at the plan-approval pause."""
    title_variants: list[str] | None = None
    must_match_keywords: list[str] | None = None
    where: str | None = None
    max_days_old: int | None = None


# ---------- Step 4: per-posting extraction (one LLM call per batch) ----------
class PostingFacts(BaseModel):
    id: str
    relevant: bool = Field(description="True if the posting is really for the requested role family and seniority band.")
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools named in the posting, canonical spelling.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"] = "unknown"


class BatchExtraction(BaseModel):
    postings: list[PostingFacts]


# ---------- Step 5: brief ----------
class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "other"]
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int = Field(description="Number of postings this finding is based on.")


class SalaryBand(BaseModel):
    low: int
    high: int
    currency: str
    period: Literal["year"] = "year"
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA]
    search_queries: list[str]
    fetch_attempts: int
    postings_fetched: int
    postings_analysed: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: list[str] = Field(default_factory=list, description="Sample posting URLs behind the numbers.")


class BriefNarrative(BaseModel):
    """The only part of the brief the LLM writes; every number comes from code."""
    summary: str = Field(description="2-3 sentences. Use only numbers given in the stats.")
    recommended_title: str
    lead_skills: list[str] = Field(description="3-6 skills to lead the JD with, chosen from the top skills list.")
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line, citing the signal used.")

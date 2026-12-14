"""Deterministic analysis: every number in the brief is computed here from postings.

The LLM only tags postings (relevant? which skills?) and writes prose. Counting,
salary maths and confidence tags happen in plain Python so they can be traced.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

# ---------- skills ----------
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "reactjs": "React", "react": "React",
    "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel", "excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "ms power bi": "Power BI",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "azure": "Azure", "microsoft azure": "Azure", "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI", "nlp": "NLP",
    "golang": "Go", "go": "Go", "c sharp": "C#", "csharp": "C#", "dotnet": ".NET", ".net": ".NET",
    "sql": "SQL", "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "python": "Python", "py": "Python", "tableau": "Tableau", "autocad": "AutoCAD", "solidworks": "SolidWorks",
}


def _skill_key(s: str) -> str:
    return re.sub(r"[^a-z0-9#+.]+", " ", s.lower()).strip().rstrip(".")


def canonical_skill(s: str) -> str | None:
    key = _skill_key(s)
    if not key or len(key) > 40:
        return None
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    squashed = key.replace(" ", "").replace(".", "")
    if squashed in SKILL_ALIASES:
        return SKILL_ALIASES[squashed]
    return s.strip()


def count_skills(per_posting: list[list[str]]) -> Counter:
    """Count each skill once per posting, merging spelling variants."""
    counts: Counter = Counter()
    display: dict[str, Counter] = {}
    for skills in per_posting:
        seen = set()
        for s in skills:
            canon = canonical_skill(s)
            if not canon:
                continue
            k = _skill_key(canon).replace(" ", "")
            if k in seen:
                continue
            seen.add(k)
            counts[k] += 1
            display.setdefault(k, Counter())[canon] += 1
    return Counter({display[k].most_common(1)[0][0]: n for k, n in counts.items()})


# ---------- salary ----------
# (hourly_max, daily_max, monthly_max): values at or below each are read as that period
PERIOD_THRESHOLDS = {"INR": (2_000, 10_000, 100_000), "default": (150, 1_500, 15_000)}
ANNUAL_SANITY = {"INR": (100_000, 50_000_000), "default": (8_000, 1_500_000)}
HINTS = [
    ("hour", re.compile(r"per hour|/\s?hr\b|/\s?hour|hourly", re.I)),
    ("month", re.compile(r"per month|/\s?month|monthly|\bp\.m\.", re.I)),
    ("year", re.compile(r"per annum|per year|annual|\bLPA\b|\bp\.a\.|/\s?year", re.I)),
]
MULTIPLIER = {"hour": 2080, "day": 260, "month": 12, "year": 1}


def annualise(value: float, currency: str, text: str = "") -> tuple[float, str]:
    """Return (annual value, period guessed). Text hints beat magnitude thresholds."""
    for period, rx in HINTS:
        if rx.search(text):
            return value * MULTIPLIER[period], period
    h, d, m = PERIOD_THRESHOLDS.get(currency, PERIOD_THRESHOLDS["default"])
    period = "hour" if value <= h else "day" if value <= d else "month" if value <= m else "year"
    return value * MULTIPLIER[period], period


def salary_stats(postings: list[dict], currency: str) -> dict:
    """Median and middle 50% of advertised (not Adzuna-predicted) annual pay."""
    lo_ok, hi_ok = ANNUAL_SANITY.get(currency, ANNUAL_SANITY["default"])
    values, periods, predicted, dropped = [], Counter(), 0, 0
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        if lo is None and hi is None:
            continue
        if p.get("salary_is_predicted"):
            predicted += 1
            continue
        mid = ((lo or hi) + (hi or lo)) / 2
        annual, period = annualise(float(mid), currency, f"{p.get('title', '')} {p.get('description', '')}")
        if not lo_ok <= annual <= hi_ok:
            dropped += 1
            continue
        values.append(annual)
        periods[period] += 1
    n_total = len(postings)
    out = {
        "currency": currency, "n_disclosed": len(values), "n_total": n_total,
        "disclosure_share": round(len(values) / n_total, 3) if n_total else 0.0,
        "n_predicted_excluded": predicted, "n_outliers_dropped": dropped,
        "periods_seen": dict(periods), "median": None, "p25": None, "p75": None,
    }
    if values:
        values.sort()
        out["median"] = round(statistics.median(values))
        if len(values) >= 4:
            q = statistics.quantiles(values, n=4, method="inclusive")
            out["p25"], out["p75"] = round(q[0]), round(q[2])
        else:
            out["p25"], out["p75"] = round(values[0]), round(values[-1])
    return out


# ---------- demand ----------
def _age_days(created: str, now: datetime) -> float | None:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (now - dt).total_seconds() / 86400)


def demand_stats(postings: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.get("created", ""), now) for p in postings) if a is not None]
    employers = Counter(p["company"] for p in postings if p.get("company") and p["company"].lower() not in {"unknown", "confidential"})
    top = employers.most_common(5)
    n = len(postings)
    return {
        "n_relevant": n,
        "n_dated": len(ages),
        "share_last_7d": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
        "share_last_30d": round(sum(a <= 30 for a in ages) / len(ages), 3) if ages else None,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "distinct_employers": len(employers),
        "top_employers": [{"name": k, "postings": v} for k, v in top],
        "top5_share": round(sum(v for _, v in top) / n, 3) if n else 0.0,
    }


# ---------- confidence ----------
def confidence(n: int, high: int, medium: int) -> str:
    """High/Medium/Low from the number of postings behind a finding."""
    return "High" if n >= high else "Medium" if n >= medium else "Low"


def fmt_money(v: float | None, currency: str) -> str:
    if v is None:
        return "n/a"
    if currency == "INR":
        return f"INR {v / 100_000:.1f} lakh"
    return f"{currency} {v:,.0f}"

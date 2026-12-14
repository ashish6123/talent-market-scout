from datetime import datetime, timedelta, timezone

from scout import stats as S
from scout.nodes import _dedupe, _is_candidate


def test_skill_variants_merge_and_count_once_per_posting():
    c = S.count_skills([["Postgres", "PostgreSQL", "SQL"], ["postgresql", "Power BI"], ["PowerBI", "sql"]])
    assert c["PostgreSQL"] == 2
    assert c["SQL"] == 2
    assert c["Power BI"] == 2


def test_annualise_uses_text_hint_then_magnitude():
    assert S.annualise(40, "USD")[1] == "hour"
    assert S.annualise(90_000, "USD")[1] == "year"
    assert S.annualise(60_000, "INR")[1] == "month"
    assert S.annualise(900_000, "INR")[1] == "year"
    assert S.annualise(5_000, "USD", "paid per month")[1] == "month"


def test_salary_stats_excludes_predicted_and_missing():
    ps = [
        {"salary_min": 80_000, "salary_max": 100_000, "salary_is_predicted": False},
        {"salary_min": 45, "salary_max": 55, "salary_is_predicted": False},  # hourly -> 104k
        {"salary_min": 70_000, "salary_max": 70_000, "salary_is_predicted": True},
        {"salary_min": None, "salary_max": None},
    ]
    s = S.salary_stats(ps, "USD")
    assert s["n_disclosed"] == 2 and s["n_predicted_excluded"] == 1
    assert s["median"] == 97_000 and s["p25"] <= s["p75"]
    assert s["disclosure_share"] == 0.5


def test_demand_recency_and_employers():
    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    ps = [{"company": "A", "created": (now - timedelta(days=d)).isoformat()} for d in (1, 3, 20)]
    ps.append({"company": "", "created": "bad date"})
    d = S.demand_stats(ps, now)
    assert d["n_dated"] == 3 and d["share_last_7d"] == round(2 / 3, 3)
    assert d["top_employers"][0] == {"name": "A", "postings": 3}


def test_dedupe_and_relevance_filter():
    a = {"id": "1", "title": "Data Analyst", "company": "X", "location": "Pune"}
    b = {"id": "2", "title": "Data  Analyst!", "company": "x", "location": "pune"}  # same job, new id
    c = {"id": "1", "title": "Other", "company": "Y", "location": "Pune"}
    assert len(_dedupe([a, b, c])) == 1
    assert _is_candidate(a, ["analyst"]) and not _is_candidate({"title": "Data Entry"}, ["analyst"])


def test_confidence_thresholds():
    assert S.confidence(60, 50, 15) == "High"
    assert S.confidence(20, 50, 15) == "Medium"
    assert S.confidence(3, 50, 15) == "Low"

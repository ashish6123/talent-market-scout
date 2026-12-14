"""Adzuna jobs API client and the LangChain tool the model calls."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from langchain_core.tools import tool

from .schemas import ADZUNA_COUNTRIES

log = logging.getLogger("scout")

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PAGE_SIZE = 50
MAX_PAGES = int(os.getenv("ADZUNA_MAX_PAGES", "4"))  # pages per query; lower it on a small quota


class AdzunaError(RuntimeError):
    pass


def _get(url: str, params: dict[str, Any], tries: int = 4) -> dict:
    """GET with backoff on rate limits (429), server errors and timeouts."""
    delay = 1.5
    for attempt in range(1, tries + 1):
        try:
            r = httpx.get(url, params=params, timeout=20)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            err = f"network error: {e.__class__.__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise AdzunaError("Adzuna rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
            if r.status_code == 400:
                raise AdzunaError(f"bad request: {r.text[:200]}")
            err = f"HTTP {r.status_code}"
            if r.status_code == 429 and "retry-after" in r.headers:
                try:
                    delay = max(delay, float(r.headers["retry-after"]))
                except ValueError:
                    pass
        log.warning("Adzuna %s (try %d/%d), retrying in %.1fs", err, attempt, tries, delay)
        if attempt < tries:
            time.sleep(delay)
            delay *= 2
    raise AdzunaError(f"gave up after {tries} tries: {err}")


CACHE_DIR = Path(os.getenv("ADZUNA_CACHE_DIR", ".cache/adzuna"))
CACHE_HOURS = float(os.getenv("ADZUNA_CACHE_HOURS", "24"))


def _cached_get(url: str, params: dict[str, Any]) -> dict:
    """Disk cache per (url, query) so re-runs and debugging don't spend API quota.
    Credentials are left out of the cache key; set ADZUNA_CACHE_HOURS=0 to disable."""
    if CACHE_HOURS <= 0:
        return _get(url, params)
    public = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
    key = hashlib.sha256(json.dumps([url, public], sort_keys=True).encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.json"
    if path.exists() and time.time() - path.stat().st_mtime < CACHE_HOURS * 3600:
        return json.loads(path.read_text(encoding="utf-8"))
    data = _get(url, params)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _strip_tracking(url: str) -> str:
    """Drop utm_* params (Adzuna puts the caller's app id in utm_source)."""
    parts = urlsplit(url)
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.startswith("utm_")])
    return urlunsplit(parts._replace(query=query))


def normalise(raw: dict) -> dict:
    """Keep only the fields we use; Adzuna data is messy, so default everything."""
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "created": raw.get("created") or "",
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time") or "",
        "contract_type": raw.get("contract_type") or "",
        "category": ((raw.get("category") or {}).get("label") or ""),
        "description": (raw.get("description") or "").strip(),
        "url": _strip_tracking(raw.get("redirect_url") or ""),
    }


def fetch_adzuna(what: str, where: str, country: str, max_days_old: int, pages: int) -> dict:
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise AdzunaError("ADZUNA_APP_ID / ADZUNA_APP_KEY missing in .env")
    country = country.lower()
    if country not in ADZUNA_COUNTRIES:
        raise AdzunaError(f"country '{country}' not covered by Adzuna")
    pages = max(1, min(int(pages), MAX_PAGES))
    postings, total = [], 0
    for page in range(1, pages + 1):
        params = {
            "app_id": app_id, "app_key": app_key, "results_per_page": PAGE_SIZE,
            "what": what, "max_days_old": max_days_old, "content-type": "application/json",
        }
        if where:
            params["where"] = where
        data = _cached_get(BASE_URL.format(country=country, page=page), params)
        total = int(data.get("count") or 0)
        results = data.get("results") or []
        postings += [normalise(r) for r in results]
        if len(results) < PAGE_SIZE:
            break
    return {"total_count": total, "postings": postings}


@tool(response_format="content_and_artifact")
def search_jobs(what: str, where: str = "", country: str = "in", max_days_old: int = 30, pages: int = 1):
    """Search live job postings on Adzuna.

    Args:
        what: job title keywords, e.g. "data analyst".
        where: city or region, e.g. "Bangalore" or "Texas". Empty string searches the whole country.
        country: two-letter Adzuna country code, e.g. "in", "us", "gb".
        max_days_old: only postings newer than this many days.
        pages: pages of 50 results to fetch (1-4). Each page is one API call against a daily quota,
            so use 1 unless the role is high-volume and more postings are needed.
    """
    pages = max(1, min(int(pages), MAX_PAGES))
    query = f"{what} | {where or '(whole country)'} | {country} | {max_days_old}d | {pages}p"
    try:
        res = fetch_adzuna(what, where, country, max_days_old, pages)
    except AdzunaError as e:
        return f"ERROR for '{query}': {e}", {"query": query, "error": str(e), "total_count": 0, "postings": []}
    titles = "; ".join(p["title"] for p in res["postings"][:5])
    content = (f"Got {len(res['postings'])} postings for '{query}' "
               f"(Adzuna reports {res['total_count']} matching ads). Sample titles: {titles}")
    return content, {"query": query, **res}

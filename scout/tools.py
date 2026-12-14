"""The jobs API as a LangChain tool (Adzuna). Never raises: errors come back as data so the agent can react."""
import os
import time
import requests
from langchain_core.tools import tool

BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


def _http_get(url: str, params: dict) -> requests.Response:  # separate fn so tests can patch it
    return requests.get(url, params=params, timeout=15)


def _compact(r: dict) -> dict:
    return {
        "id": str(r.get("id")),
        "title": r.get("title", ""),
        "company": (r.get("company") or {}).get("display_name", "Unknown"),
        "location": (r.get("location") or {}).get("display_name", ""),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "created": r.get("created", ""),
        "description": (r.get("description") or "")[:700],
        "url": r.get("redirect_url", ""),
    }


@tool
def search_jobs(what: str, where: str, country: str = "us", page: int = 1, max_days_old: int = 30) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title or keywords, e.g. "data analyst".
        where: city/region, e.g. "Bangalore".
        country: Adzuna country code (in, us, gb, au, ca, de, sg, ...).
        page: 1-based result page (50 postings per page).
        max_days_old: only postings created within this many days.
    Returns a dict with 'results' (list of postings), 'total_available', and 'error' on failure.
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"results": [], "total_available": 0, "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY not set"}
    params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50, "what": what,
              "where": where, "max_days_old": max_days_old, "content-type": "application/json"}
    err = "unknown error"
    for attempt in range(3):                        # simple exponential backoff
        try:
            resp = _http_get(BASE.format(country=country.lower(), page=page), params)
            if resp.status_code == 429 or resp.status_code >= 500:
                err = f"HTTP {resp.status_code} (rate limit / server error)"
                time.sleep(2 ** attempt)
                continue
            if resp.status_code != 200:
                return {"results": [], "total_available": 0, "error": f"HTTP {resp.status_code}: {resp.text[:120]}"}
            data = resp.json()
            return {"results": [_compact(r) for r in data.get("results", [])],
                    "total_available": data.get("count", 0), "error": None}
        except (requests.Timeout, requests.ConnectionError, ValueError) as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    return {"results": [], "total_available": 0, "error": f"gave up after 3 attempts: {err}"}

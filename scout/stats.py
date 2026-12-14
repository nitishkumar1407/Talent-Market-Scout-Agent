"""Deterministic numbers. The LLM never computes counts, medians or percentages: code does,
so every figure in the brief traces back to specific postings."""
import statistics
from collections import Counter
from datetime import datetime, timezone

COUNTRY_CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR",
                    "fr": "EUR", "nl": "EUR", "it": "EUR", "at": "EUR", "es": "EUR", "sg": "SGD",
                    "nz": "NZD", "pl": "PLN", "za": "ZAR", "br": "BRL", "mx": "MXN", "ch": "CHF"}

ALIASES = {"postgres": "postgresql", "postgre sql": "postgresql", "js": "javascript", "node": "node.js",
           "nodejs": "node.js", "ms excel": "excel", "microsoft excel": "excel", "powerbi": "power bi",
           "microsoft power bi": "power bi", "py": "python", "python3": "python", "k8s": "kubernetes",
           "amazon web services": "aws", "gcp": "google cloud", "google cloud platform": "google cloud",
           "ml": "machine learning", "tf": "tensorflow", "reactjs": "react", "react.js": "react",
           "sql server": "sql server", "mssql": "sql server", "ms sql": "sql server"}

# Confidence thresholds (n = postings behind the insight)
HIGH_N, MEDIUM_N = 30, 10


def norm_skill(s: str) -> str:
    s = " ".join(s.lower().strip().split())
    return ALIASES.get(s, s)


def annualise(smin, smax):
    """Return (annual_value, was_hourly) or (None, False). Heuristic: Adzuna pay is annual; tiny values are hourly."""
    vals = [v for v in (smin, smax) if v]
    if not vals:
        return None, False
    mid = sum(vals) / len(vals)
    hourly = 0 < mid < 500
    annual = mid * 2080 if hourly else mid
    return (annual, hourly) if annual >= 1000 else (None, False)


def confidence(n: int, basis: str = "other", disclosure_share: float = 1.0) -> str:
    level = "High" if n >= HIGH_N else "Medium" if n >= MEDIUM_N else "Low"
    if basis == "salary" and disclosure_share < 0.30 and level == "High":
        level = "Medium"   # strong n but pay is disclosed by a minority: selection bias risk
    return level


def _age_days(created: str):
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - dt).days)
    except Exception:
        return None


def compute_stats(postings: list[dict], analysis: dict[str, dict], country: str) -> dict:
    currency = COUNTRY_CURRENCY.get(country, "USD")
    # relevant = heuristic pre-filter AND not rejected by the LLM (if it looked at it)
    rel = [p for p in postings if p.get("relevant") and analysis.get(p["id"], {}).get("is_relevant", True)]
    n = len(rel)

    ages = [a for a in (_age_days(p["created"]) for p in rel) if a is not None]
    employers = Counter(p["company"] for p in rel if p["company"] != "Unknown")
    titles = Counter(" ".join(p["title"].lower().split()) for p in rel)

    sal, hourly_n = [], 0
    for p in rel:
        if p.get("salary_predicted"):      # Adzuna-estimated pay is NOT employer-disclosed
            continue
        v, h = annualise(p.get("salary_min"), p.get("salary_max"))
        if v:
            sal.append(v)
            hourly_n += h
    salary = None
    if sal:
        q = statistics.quantiles(sal, n=4, method="inclusive") if len(sal) >= 2 else [sal[0]] * 3
        salary = {"n": len(sal), "median": round(statistics.median(sal)), "p25": round(q[0]),
                  "p75": round(q[2]), "currency": currency, "period": "annual",
                  "converted_from_hourly": hourly_n}

    skill_counter, skilled = Counter(), 0
    for p in rel:
        a = analysis.get(p["id"])
        if a is None:
            continue
        skilled += 1
        skill_counter.update({norm_skill(s) for s in a["skills"] if s.strip()})   # once per posting
    top_skills = [{"skill": s, "postings": c, "share": round(c / skilled, 2)}
                  for s, c in skill_counter.most_common(12)] if skilled else []

    return {
        "relevant_postings": n,
        "total_after_dedupe": len(postings),
        "recency": {"median_age_days": statistics.median(ages) if ages else None,
                    "share_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 2) if ages else None},
        "top_employers": [{"employer": e, "postings": c} for e, c in employers.most_common(8)],
        "distinct_employers": len(employers),
        "top_titles": [{"title": t, "postings": c} for t, c in titles.most_common(6)],
        "salary": salary,
        "salary_disclosure_share": round(len(sal) / n, 2) if n else 0.0,
        "skills": top_skills,
        "skills_sample_size": skilled,
        "currency": currency,
        "sample_urls": [p["url"] for p in rel[:5]],
    }

from .schemas import MarketBrief


def to_markdown(b: MarketBrief) -> str:
    r, rn = b.recommendations, b.run_notes
    L = [f"# Talent Market Brief: {b.role}, {b.location}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{b.hiring_outlook.rating}**", b.hiring_outlook.reason, "", "## Insights"]
    L += [f"- **[{i.confidence}]** {i.statement} _(n={i.n_postings} postings)_" for i in b.insights] or ["- None (insufficient data)."]
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.job_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band ({s.period}, {s.currency}):** {s.low:,.0f} – {s.high:,.0f} (median {s.median:,.0f}; "
                 f"based on {s.n_postings} postings with employer-disclosed pay)")
    else:
        L.append("- **Salary band:** not enough disclosed pay data.")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    sk = b.evidence.get("skills", [])
    if sk:
        L += ["", "### Skill demand (share of analysed postings)"] + [f"- {s['skill']}: {s['postings']} ({s['share']:.0%})" for s in sk[:10]]
    emp = b.evidence.get("top_employers", [])
    if emp:
        L += ["", "### Top hiring employers"] + [f"- {e['employer']}: {e['postings']}" for e in emp[:5]]
    L += ["", "## Run notes",
          f"- Postings fetched (deduped): {rn.postings_fetched}; relevant & analysed: {rn.postings_analysed}; broaden retries: {rn.broaden_retries}"]
    L += [f"- Q: {q.question} → A: {q.answer}" for q in rn.questions_asked] or ["- No clarifying questions were needed."]
    L += [f"- Assumption: {a}" for a in rn.assumptions] + [f"- ⚠ {w}" for w in rn.warnings]
    L += ["", "_Confidence: High ≥30 supporting postings, Medium 10–29, Low <10; salary insights capped at Medium if <30% of postings disclose pay._"]
    return "\n".join(L)

"""The specialist agents. Each takes the shared Project, does one job, writes back."""
import re
from . import llm, sources
from .state import Project

SYS = ("You are a careful research assistant. Use ONLY the information given. "
       "Never invent papers, facts, authors or numbers. If something is not stated, say 'not stated'.")


# ---------------------------------------------------------------- 1. Intake
def intake_agent(p: Project):
    r = llm.complete_json(SYS, f"""Problem statement: {p.problem}
Research type: {p.research_type}

Produce JSON with keys:
topic (short string), keywords (8-12 strings, include synonyms),
queries (4-6 search strings; use Boolean AND/OR style variants),
research_questions (3-5), inclusion (3-5 criteria), exclusion (3-5 criteria).
Tailor to the research type (e.g. SLR -> strict criteria; Qualitative -> focus on
experiences, contexts, themes; Empirical -> methods, datasets, baselines).""")
    for k in ("topic", "keywords", "queries", "research_questions", "inclusion", "exclusion"):
        setattr(p, k, r.get(k, getattr(p, k)))
    p.stage = "intake_done"
    p.note("Intake: proposed keywords, queries, RQs and criteria (awaiting approval).")


# ------------------------------------------------------------- 2. Discovery
def discovery_agent(p: Project, source_names, per_query=20, chase=True, max_papers=10,
                    progress=lambda m: None):
    raw = []
    for q in p.queries:
        for name in source_names:
            progress(f"Searching {name}: {q}")
            raw += sources.SOURCES[name](q, per_query, p.year_from)
    p.sources_used = list(source_names)
    p.note(f"Discovery: {len(raw)} records retrieved from {', '.join(source_names)}.")

    deduped = _dedupe(raw)
    p.note(f"Discovery: {len(deduped)} after removing duplicates.")

    if chase:
        progress("Chasing citations from top-cited seeds")
        seeds = sorted([x for x in deduped if x["source"] == "openalex" and x["ext_id"]],
                       key=lambda x: -x["citations"])[:5]
        extra = sources.chase_citations([s["ext_id"] for s in seeds])
        before = len(deduped)
        deduped = _dedupe(deduped + extra)
        p.note(f"Citation chasing from {len(seeds)} seeds added {len(deduped) - before} new papers.")

    if max_papers and len(deduped) > max_papers:
        # Keep papers with abstracts first (better to screen), then the most cited.
        deduped.sort(key=lambda x: (bool(x["abstract"]), x["citations"]), reverse=True)
        deduped = deduped[:max_papers]
        p.note(f"Capped to the top {max_papers} papers (abstract available, then most cited).")

    for i, paper in enumerate(deduped, 1):
        paper["id"] = f"P{i:03d}"
        p.papers[paper["id"]] = paper
    p.stage = "discovered"


def _dedupe(papers):
    seen, out = {}, []
    for x in papers:
        if not x["title"]:
            continue
        key = x["doi"] or sources.norm_title(x["title"])
        alt = sources.norm_title(x["title"])
        if key in seen or alt in seen:
            kept = seen.get(key) or seen.get(alt)  # merge: prefer the record with an abstract
            if not kept["abstract"] and x["abstract"]:
                kept["abstract"] = x["abstract"]
            continue
        seen[key] = seen[alt] = x
        out.append(x)
    return out


# ------------------------------------------------------------ 3. Screening
def screening_agent(p: Project, batch=8, progress=lambda m: None):
    ids = list(p.papers)
    crit = (f"Inclusion: {p.inclusion}\nExclusion: {p.exclusion}\nResearch questions: {p.research_questions}")
    for s in range(0, len(ids), batch):
        chunk = ids[s:s + batch]
        progress(f"Screening {s + 1}-{s + len(chunk)} of {len(ids)}")
        listing = "\n\n".join(
            f"[{i}] {p.papers[i]['title']} ({p.papers[i]['year']})\n{p.papers[i]['abstract'][:900] or '(no abstract)'}"
            for i in chunk)
        res = llm.complete_json(SYS, f"""{crit}

Screen these papers. For each give JSON object with id, score (0-10 relevance),
include (true/false), reason (one sentence citing which criterion applied).
If there is no abstract, judge on title and mark reason accordingly.
Return a JSON list.

{listing}""")
        for d in res:
            if d.get("id") in p.papers:
                p.decisions[d["id"]] = dict(score=d.get("score", 0), include=bool(d.get("include")),
                                            reason=d.get("reason", ""))
    for i in ids:  # anything the model skipped is excluded, and logged
        p.decisions.setdefault(i, dict(score=0, include=False, reason="Not screened (model omitted)"))
    p.note(f"Screening: {len(p.included_ids())} included, {len(ids) - len(p.included_ids())} excluded.")
    p.stage = "screened"


# ------------------------------------------------------------ 4. Extraction
def extraction_agent(p: Project, progress=lambda m: None):
    ids = p.included_ids()
    for n, i in enumerate(ids, 1):
        progress(f"Extracting notes {n}/{len(ids)}")
        x = p.papers[i]
        basis = "abstract" if x["abstract"] else "title only"
        r = llm.complete_json(SYS, f"""Title: {x['title']} ({x['year']})
Abstract: {x['abstract'] or '(none)'}

Return JSON with keys: problem, method, dataset_or_sample, findings, limitations,
themes (list of 1-3 short labels).
Use 'not stated' when the text does not say. Do not guess.""", max_tokens=900)
        r["basis"] = basis
        p.notes[i] = r
    p.note(f"Extraction: structured notes for {len(ids)} papers (abstract-level).")
    p.stage = "extracted"


# ------------------------------------------------------------- 5. Synthesis
def synthesis_agent(p: Project):
    digest = "\n".join(
        f"[{i}] {p.papers[i]['title']} ({p.papers[i]['year']}) | method: {n.get('method')} | "
        f"findings: {n.get('findings')} | limits: {n.get('limitations')} | themes: {n.get('themes')}"
        for i, n in p.notes.items())
    qual = p.research_type == "Qualitative"
    p.synthesis = llm.complete_json(SYS, f"""Research questions: {p.research_questions}
Papers:
{digest}

Return JSON with keys:
taxonomy: list of {{category, description, paper_ids}},
gaps: list of {{gap, evidence_paper_ids}},
contradictions: list of {{issue, paper_ids}},
comparison: list of {{paper_id, approach, key_finding, limitation}},
{'themes: list of {theme, definition, paper_ids} (thematic coding suggestions),' if qual else ''}
Every claim must cite paper ids from the list above, never others.""", max_tokens=4000)
    p.stage = "synthesized"


# --------------------------------------------------------------- 6. Outputs
def output_agents(p: Project):
    s = p.synthesis
    gaps = "; ".join(g["gap"] for g in s.get("gaps", [])[:3])
    # Research contribution figure (Mermaid so it stays editable)
    cats = s.get("taxonomy", [])[:5]
    p.figure_mermaid = llm.complete(SYS, f"""Write a Mermaid flowchart (flowchart LR) showing:
prior work categories {[c['category'] for c in cats]} -> identified gaps ({gaps}) ->
the proposed contribution for this problem: "{p.problem}".
Use short labels (max 6 words). Output only the Mermaid code, no fences.""", 900)
    p.figure_mermaid = re.sub(r"```(?:mermaid)?", "", p.figure_mermaid).strip()

    digest = "\n".join(f"[{i}] {p.papers[i]['title']}: {p.notes[i].get('findings')}" for i in p.notes)
    p.related_work = llm.complete(SYS, f"""Write a related-work section (4-6 paragraphs) for: "{p.problem}".
Organise by this taxonomy: {cats}. Cite ONLY with the bracket ids below, e.g. [P012].
Every factual claim needs a citation. Papers:
{digest}""", 3500)
    verify_citations(p)

    if p.research_type == "Qualitative":
        p.interview_guide = llm.complete(SYS, f"""Draft a semi-structured interview guide for: {p.problem}
Research questions: {p.research_questions}. Include intro script, 8-10 open questions
with probes, and closing. Base focus areas on these themes: {s.get('themes', [])}""", 2500)
    p.stage = "done"


def verify_citations(p: Project):
    """Grounding guardrail: strip any citation id that is not in our paper set."""
    valid = set(p.papers)
    bad = {c for c in re.findall(r"\[(P\d{3})\]", p.related_work) if c not in valid}
    for b in bad:
        p.related_work = p.related_work.replace(f"[{b}]", "[CITATION REMOVED: not in collected set]")
    p.note(f"Citation verifier: {len(bad)} invalid citation(s) removed.")


# ----------------------------------------------------------- export helpers
def bibtex(p: Project, only_included=True):
    out = []
    for i in (p.included_ids() if only_included else p.papers):
        x = p.papers[i]
        last = re.sub(r"\W", "", (x["authors"][0].split()[-1] if x["authors"] else "anon")).lower()
        key = f"{last}{x['year'] or ''}{i.lower()}"
        out.append(f"@article{{{key},\n  title = {{{x['title']}}},\n  author = {{{' and '.join(x['authors'])}}},\n"
                   f"  year = {{{x['year'] or ''}}},\n  journal = {{{x['venue']}}},\n  doi = {{{x['doi']}}},\n  note = {{id {i}}}\n}}")
    return "\n\n".join(out)


def counts(p: Project):
    """PRISMA numbers, read back from the audit log so they always match what happened."""
    logs = " ".join(p.log)
    def g(pat):
        f = re.search(pat, logs)
        return int(f.group(1)) if f else None
    inc = len(p.included_ids())
    return dict(identified=g(r"(\d+) records retrieved") or len(p.papers),
                after_dedup=g(r"(\d+) after removing") or len(p.papers),
                capped=g(r"Capped to the top (\d+)"),
                screened=len(p.papers), included=inc, excluded=len(p.papers) - inc)


def prisma_mermaid(p: Project):
    logs = " ".join(p.log)
    def m(pat):
        found = re.search(pat, logs)
        return found.group(1) if found else "?"
    ident = m(r"(\d+) records retrieved")
    dedup = m(r"(\d+) after removing")
    return (f"flowchart TD\n A[\"Records identified: {ident}\"] --> "
            f"B[\"After duplicates removed: {dedup}\"]\n"
            f" B --> C[\"Screened: {len(p.papers)}\"]\n"
            f" C --> D[\"Excluded: {len(p.papers) - len(p.included_ids())}\"]\n"
            f" C --> E[\"Included: {len(p.included_ids())}\"]")


def papers_table(p: Project):
    rows = []
    for i, x in p.papers.items():
        d = p.decisions.get(i, {})
        n = p.notes.get(i, {})
        rows.append({"id": i, "include": d.get("include", False), "score": d.get("score"),
                     "reason": d.get("reason", ""), "title": x["title"], "year": x["year"],
                     "venue": x["venue"], "doi": x["doi"], "citations": x["citations"],
                     "problem": n.get("problem", ""), "method": n.get("method", ""),
                     "findings": n.get("findings", ""), "limitations": n.get("limitations", "")})
    return rows

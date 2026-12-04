# Reference check for paper/refs.bib (2 Dec 2026)

`refs.bib` here is the repository's `../refs.bib` (7 entries, checked 18 Oct 2026, see `../SOURCES.md`) plus 10 new entries. The root `refs.bib` is untouched.

Tools used: OpenAlex MCP (`resolve_references`, `get_work`, `search_works`), Perplexity MCP (`perplexity_search`, one query, as a lead only), WebFetch on the arXiv abstract pages, Context7 (pandoc manual, for `--pdf-engine=tectonic`, citeproc and figure captions). Built-in WebSearch: not used.

| Key | Check |
|---|---|
| guilbeault2026, centola2015, centola2018, baronchelli2006, ashery2025, mehdizadeh2026 | exact match in OpenAlex by DOI or arXiv id (2 Dec); earlier primary-page checks in SOURCES.md |
| yang2016 | book, not resolved in OpenAlex here; as in SOURCES.md |
| barrie2025 (arXiv 2505.23796) | OpenAlex `get_work` by arXiv id; arXiv abs page fetched: title, authors, 26 May 2025, claim read from the abstract only |
| passaro2026 (arXiv 2610.31165) | Perplexity lead; OpenAlex `get_work`; arXiv abs page fetched (title, five authors, 22 Oct 2026); abstract only |
| flint2026 (arXiv 2609.25194) | Perplexity lead; OpenAlex `get_work` (five authors, 21 Sep 2026); abstract only; arXiv page not fetched |
| tareaf2026 (arXiv 2608.28182) | Perplexity lead; OpenAlex `get_work`; arXiv abs page fetched (single author Raad Bin Tareaf; the abstract's "shared prior over the names" sentence read); the earlier outline noted it as "not found in OpenAlex", it is there now |
| binz2023, argyle2023, dillion2023 | OpenAlex `get_work` by DOI: title, authors, venue, volume, issue, pages as in the bib |
| aher2023 | OpenAlex exact title match (ICML 2023, PMLR 202); no DOI, bib uses the PMLR URL; pages not given |
| baronchelli2018 | OpenAlex `get_work` by DOI: Royal Society Open Science 5(2):172189 |
| luce1959 | book; OpenAlex holds only the 2005 Dover reprint (doi 10.1037/14396-000), so the bib cites the original Wiley edition from memory; the paper cites it once, for the Luce agent; check the edition before submission |

Only abstracts were read for the 2025 and 2026 preprints; the paper says nothing about them beyond what their abstracts state. Run `uv run academic-refchecker --paper paper/refs.bib` (as for the root bib) before submission.

## Second pass (2 Dec 2026, review of the draft)

Tools: OpenAlex MCP (`resolve_references` on 12 DOIs and arXiv ids: all exact; `get_work` for tareaf2026 and passaro2026), Europe PMC REST full text of the human study (PMC13123839, fetched with curl and read for the Models, Fig. 3 and Fig. 4 passages). Perplexity and Context7 not needed in this pass; built-in WebSearch not used.

- Introduction, rule agents: the Imitate rule is now the human study's ("choose names randomly from memory, but when an agent encounters a name previously stored in their memory, they delete their entire memory and only retain the successful repeat name"). Fig. 3 percentages (87.9, 81.1, 75.2, 53.4) and the Fig. 4 statements (only TP inside the convergence range at each size; TP and OP both consistent for critical mass; 75 rounds; 3,000 simulations) match the text.
- Introduction, related work: the draft said these studies "compare models with people at the level of the group". By their abstracts, ashery2025, mehdizadeh2026, passaro2026 and flint2026 use no human data; only tareaf2026 sets models against published human anchors and reports agreement confined to starting points (abstract). Rewritten accordingly. Full texts of ashery2025 and passaro2026 are still unread: read them before submission.
- tareaf2026: OpenAlex holds this record under DOI 10.17605/osf.io/afsdu as well as the arXiv id; the bib keeps the arXiv id.
- ashery2025: the bib has "Flint Ashery, Ariel" (as printed); OpenAlex lists "Ariel Flint". Same person; keep the printed form.

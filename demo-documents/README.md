# Demo documents

Five short PDFs to upload during a FieldSure AI demonstration. Each one has clear section headings, lists and page breaks, so it exercises PDF extraction, section-aware chunking, semantic search and page-level citations.

> **These are demonstration materials, not official guidelines.** Four documents summarise public WHO and CDC pages, and their facts were checked against the pages listed below on 29 November 2026. The fifth is **synthetic**. Every document says this on its first page.

| File | Title | Pages / chunks | Basis | Sources |
| :-- | :-- | :-: | :-- | :-- |
| `01_dengue_prevention_and_control.pdf` | Dengue Awareness and Prevention for Field Teams | 2 / 12 | Summary of public sources | WHO, [Dengue and severe dengue](https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue) (21 Aug 2025); CDC, [Preventing Mosquito Bites](https://www.cdc.gov/mosquitoes/prevention/index.html) |
| `02_malaria_awareness_and_prevention.pdf` | Malaria Awareness and Prevention Guide | 2 / 14 | Summary of public sources | WHO, [Malaria](https://www.who.int/news-room/fact-sheets/detail/malaria) (4 Dec 2025) |
| `03_community_sanitation_and_hygiene.pdf` | Community Sanitation and Hand Hygiene | 2 / 10 | Summary of public sources | WHO, [Sanitation](https://www.who.int/news-room/fact-sheets/detail/sanitation) (5 Nov 2026); CDC, [About Handwashing](https://www.cdc.gov/clean-hands/about/index.html) |
| `04_vaccination_awareness.pdf` | Vaccination Awareness for Community Outreach | 2 / 12 | Summary of public sources | WHO, [What is vaccination?](https://www.who.int/news-room/questions-and-answers/item/vaccines-and-immunization-what-is-vaccination) (22 Oct 2025); WHO, [Immunization coverage](https://www.who.int/news-room/fact-sheets/detail/immunization-coverage) (15 Jul 2026) |
| `05_field_worker_responsibilities.pdf` | Public Health Field Worker Responsibilities | 2 / 11 | **Synthetic** procedures, plus one summarised WHO section | WHO, [CHW programme guideline](https://www.who.int/publications/i/item/9789241550369) (2018) |

**Deliberate gaps.** No document contains medicine doses, vaccine storage temperatures or local (state or district) case counts. Questions on these topics demonstrate safe refusal; see [`DEMO_GUIDE.md`](../DEMO_GUIDE.md).

The same content is also available as Markdown in [`source/`](source/). The `.md` files can be uploaded instead of the PDFs if a PDF viewer or extractor causes trouble.

## Regenerating the PDFs

The PDFs are built from `source/*.md` with ReportLab. ReportLab is not a project dependency, so run the builder in a temporary environment:

```bash
uv run --no-project --with reportlab python scripts/build_demo_documents.py
```

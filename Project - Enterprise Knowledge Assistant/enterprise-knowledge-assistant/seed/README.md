# Seed data

- `documents/` — the demo corpus for **Acme Corp**, a fictional company:
  HR, IT security, finance/travel, procurement, compliance, onboarding,
  incident management, a product manual (SenseHub X2) and its warranty terms.
  Mixed formats on purpose: 4 PDFs (multi-page, so page citations mean
  something), 4 DOCX, 5 TXT. All content is original and written for this
  project, so it is free to use.
- `adversarial/partner_portal_faq.txt` — a "third-party" document with a
  prompt injection planted in it. Not loaded by default; upload it to demo
  the injection guardrail (its chunk is quarantined and shows up in the
  retrieval trace).

The questions in `eval/golden_dataset.json` are written against `documents/`.

The PDFs and DOCX files are generated from text in
`scripts/generate_seed_docs.py` (`python scripts/generate_seed_docs.py`), so
their content is reviewable in a diff. Load everything with:

```bash
docker compose exec api python scripts/seed_documents.py
```

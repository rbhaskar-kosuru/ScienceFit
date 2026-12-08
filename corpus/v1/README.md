# Corpus v1 (frozen 2026-11-30)

The library every eval number from now on is measured on. `manifest.json` lists all 137 judged papers (100 included, 37 excluded with their reason), **metadata only**: no abstract, XML or PDF text. The papers themselves are not in this repo.

| | |
|---|---|
| Papers | 100 included: 60 XML (Europe PMC), 12 PDF, 28 abstract only; 79 open access |
| Designs | 63 meta-analysis, 18 systematic review, 12 RCT, 5 narrative review, 2 position stand |
| Chunks | 6,227 |
| Embedder | `nomic-ai/nomic-embed-text-v1.5` (FastEmbed ONNX, 768 dims) |
| Chunking | `CHUNK_SIZE` 800, `CHUNK_OVERLAP` 150 characters, split by section |
| Collection | alias `corpus_v1__nomic-v1.5` (local Qdrant, `data/qdrant/`) |

**Rebuild.** Curate is not needed (search results drift). With the cached text in `data/xml/`, `data/papers/` and `data/abstracts/`:

```
cp corpus/v1/manifest.json data/curation_manifest.json
python -m src.ingest --rebuild
```

Citation counts and scores in the snapshot are as of 2026-11-30; they are payload metadata only and don't change the chunks or embeddings.

**Later growth** (new papers, scope v3, another embedder or chunking) becomes corpus v2, with its own snapshot and its own eval numbers. v1 is not edited.

**Corrections after the freeze** (recorded here; `manifest.json` stays as frozen). 2026-12-08: `behm_2017` design `narrative_review` → `meta_analysis` (score 0.7729 → 0.9829, `design_source` `override`), a payload-only change. PubMed tags this meta-analysis only `Review`. Applied in `data/curation_manifest.json` and by `DESIGN_OVERRIDES` in `src/curate.py`. A rebuild from this snapshot needs the same three fields (`design`, `score`, `design_source`) set after the `cp`. 2026-12-08 (`fix/design-labels`, design rule over title, PubMed types and text markers; `behm_2017` now caught by its title, `design_source` `title`, override removed): `arntz_2022` `systematic_review` → `meta_analysis` (score 0.7951 → 0.8301), `lea_2022` `systematic_review` → `meta_analysis` (0.7812 → 0.8162), `bazvalle_2022` `systematic_review` → `meta_analysis` (0.7699 → 0.8049), `granacher_2016` `narrative_review` → `scoping_review` (0.7709 → 0.8059; it calls itself a scoping review; new label `scoping_review`, weight 0.5, every chunk second-hand), `granacher_2022` `systematic_review` → `scoping_review` (0.8275 → 0.6875; title and PubMed say scoping review), and, excluded, `refalo_2022b` `systematic_review` → `scoping_review` (0.8335 → 0.6935). Payload-only changes. `python -m src.curate --redesign` after the `cp` sets them (and `design_evidence`, `design_conflict`) from the stored types and text.

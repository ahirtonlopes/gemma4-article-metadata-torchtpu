# Brazilian scientific metadata extraction with Gemma 4 on vLLM-TorchTPU

TorchTPU Sprint 26H4. Serve **Gemma 4 E2B** with vLLM-TorchTPU on a free **Colab TPU v5e-1** and extract title, language, authors, affiliations, abstract, keywords, funding and DOI from Brazilian Portuguese open-access articles as schema-constrained JSON.

Articles (EN and PT): [`docs/devto_p1_en.md`](docs/devto_p1_en.md) (English), [`docs/devto_p1_pt.md`](docs/devto_p1_pt.md) (Portuguese). Dev.to (English): https://dev.to/ahirtonlopes/extract-structured-metadata-from-scientific-pdfs-with-gemma-4-on-a-free-colab-tpu-4016. Portuguese version: coming.

**Open in Colab:** [Full pipeline](https://colab.research.google.com/github/ahirtonlopes/gemma4-article-metadata-torchtpu/blob/main/notebooks/01_extraction_colab_v5e1.ipynb) · [Warm timing + long-prefix test](https://colab.research.google.com/github/ahirtonlopes/gemma4-article-metadata-torchtpu/blob/main/notebooks/02_fair_round_colab_v5e1.ipynb) · [Prefix-cache correctness check](https://colab.research.google.com/github/ahirtonlopes/gemma4-article-metadata-torchtpu/blob/main/notebooks/03_prefix_cache_check_colab_v5e1.ipynb)

## What this measures (40 articles, SciELO Brazil, CC-BY, 2025+, Portuguese)

| | first-page **text** | page **image** |
|---|---|---|
| valid JSON | 100% | 88 to 95% |
| authors F1 | 0.72 | 0.40 to 0.45 |
| affiliations F1 | 0.96 | 0.76 to 0.83 |
| keywords F1 | 0.78 | 0.40 to 0.46 |
| DOI exact | 0.58 | 0.05 to 0.09 |
| speed (warm, 8 concurrent) | about 1.6 articles/s | 1.1 to 1.3 articles/s, with occasional stalls |

Also measured: nine JSON-schema features (all replies obeyed their schema), prefix caching on/off (no difference with the short instruction; with a long shared prefix it was 27% faster **but answers got worse**, cause unknown), an XProf profile, and a reference cost. The article has the details and the caveats. In short:

- Funding accuracy is **not measured**: SciELO's XML has no funding data for these articles and there is no hand annotation yet.
- One model, one chip (v5e-1, 16 GB), 40 articles, one sample. Treat the numbers as a worked example.
- The structured-output probe shows replies obeyed the schema, not that the grammar forced each one.

## Layout

| path | what |
|---|---|
| `notebooks/01_extraction_colab_v5e1.ipynb` | full pipeline on Colab: setup, gold labels, server, structured-output probe, text vs image, prefix caching, XProf |
| `notebooks/02_fair_round_colab_v5e1.ipynb` | self-contained warm-up plus three repetitions, with and without prefix caching; also saves real input/output examples and runs a long-shared-prefix experiment |
| `notebooks/03_prefix_cache_check_colab_v5e1.ipynb` | checks whether prefix caching changes the answers (same requests, cache on and off, compared text for text) |
| `src/bench.py` | harness: schema, prompts, streaming TTFT, scoring, feature probe |
| `src/collect_gold.py` | samples SciELO articles through ArticleMeta and builds gold labels from the JATS XML |
| `src/prepare_inputs.py`, `src/build_colab_inputs.py` | first-page text and PNG from the PDFs; the second builds the zip locally |
| `src/make_notebook02.py`, `src/make_notebook04.py`, `src/make_notebook05.py` | generate the notebooks (single source of truth is `src/`) |
| `data/gold_sample.jsonl`, `data/pids.txt` | the 40 articles' identifiers, DOIs and metadata |
| `results/` | raw results: `first_run_cold.csv`, `fair_round_warm.csv` (run 1, warm), `fair_round_run2_longprefix.csv` (run 2, adds the long-prefix test), `structured_output_probe.csv` |
| `docs/` | the two articles (`devto_p1_en.md`, `devto_p1_pt.md`) and their images in `docs/img/` |
| `tools/make_figures.py` | rebuilds the charts in `docs/img/` from `results/` (needs matplotlib and pandas) |
| `tools/make_diagrams.py` | rebuilds the process diagrams in `docs/img/` (needs matplotlib) |

## Reproduce

1. **Inputs.** The SciELO PDF endpoint answered 403 to Colab's addresses in our runs, so build the inputs on your machine and upload them:

   ```bash
   pip install pymupdf
   python3 src/build_colab_inputs.py --pids data/pids.txt --out data/colab_inputs
   ```

   This downloads the PDFs (not redistributed here), derives the first-page text and a 130 dpi PNG, and writes `data/colab_inputs.zip`.
2. **Colab.** Open a notebook, set the runtime to **TPU v5e-1**, run it in order and upload the zip when asked. Only one server can use the TPU at a time. The first server start takes about 10 minutes (model download included), later ones about 6.
3. **Results.** The notebooks print the tables and offer the CSVs for download.

Hugging Face token: the model downloaded without one in my runs. Check the model's license terms on Hugging Face; if a download is refused, store a token in Colab Secrets as `HF_TOKEN` and run that cell with the tab in the foreground.

Versions used (30 November 2026): `vllm-torchtpu` 0.33.0, `torch-tpu` 0.2.0, `libtpu` 0.0.50, `xgrammar` 0.2.8. The notebooks pin `vllm-torchtpu==0.33.0`.

## Disclaimer

This is an independent project. It is not affiliated with or endorsed by SciELO, Google or the vLLM project. It uses article metadata from SciELO's public ArticleMeta API for articles whose JATS XML declares a Creative Commons CC-BY license; the SciELO name appears only to say where the data comes from.

## Data and licensing

Metadata comes from SciELO's ArticleMeta API for articles whose JATS XML declares a Creative Commons CC-BY license. Each record in `data/gold_sample.jsonl` keeps the article's DOI, journal and year, so you can credit the journals and authors. That file keeps the articles' CC-BY terms; it is not covered by the code license. The PDFs and page images are **not** redistributed.

The authors' e-mail addresses that appear in the affiliation text were replaced by `[e-mail removed]`. Scoring compares institution names, so this does not change the results (one affiliation without an institution name falls back to its text, which is the only place it could matter).

Code: Apache-2.0 (see `LICENSE`).

## Citation

Ahirton Lopes, "Brazilian Scientific Metadata Extraction with Gemma 4 on vLLM-TorchTPU", TorchTPU Sprint 26H4, 2026. #TorchTPUSprint

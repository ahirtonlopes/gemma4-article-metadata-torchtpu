#!/usr/bin/env python3
"""Generate notebooks/02_fair_round_colab_v5e1.ipynb: self-contained fair round for project 1 (fresh Colab session)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(True)})


# server helpers (start/wait/stop/tail + gold) come from the notebook-02 generator: single source of truth
g2 = (root / "src" / "make_notebook02.py").read_text()
a = g2.index('code("""\nimport os, subprocess, time, json') + len('code("""\n')
b = g2.index('com PDF")\n""")', a) + len('com PDF")')
HELPERS = g2[a:b]

md("""
# Rodada justa do projeto 1 (Gemma 4 E2B, Colab TPU v5e-1), sessão nova
Notebook autocontido: instala o ambiente, sobe o zip das entradas e mede texto e imagem, com e sem prefix caching,
**com aquecimento e 3 repetições** (a rodada anterior media compilação a frio). Tempo total: cerca de 45 minutos
(instalação ~10 min, duas partidas de servidor ~6 min cada, medições ~15 min).
**Runtime:** TPU v5e-1. Mantenha a aba em primeiro plano. Tenha em mãos o arquivo `colab_inputs.zip`.
""")
code("""
import os, subprocess
print(subprocess.run("python3 --version; ls /dev | grep -E 'vfio|accel' ; free -g | head -2", shell=True,
                     capture_output=True, text=True).stdout)
!pip -q install uv
!uv venv --python 3.12 /content/venv
!UV_TORCH_BACKEND=cpu uv pip install --python /content/venv/bin/python vllm-torchtpu==0.33.0 2>&1 | tail -5
os.makedirs("/content/logs", exist_ok=True)
r = subprocess.run(["/content/venv/bin/python", "-c",
    "from vllm.platforms import current_platform; print('device_name:', current_platform.device_name)"],
    capture_output=True, text=True)
print(r.stdout[-300:])
!uv pip list --python /content/venv/bin/python 2>/dev/null | grep -iE "^(vllm|torch|xgrammar|libtpu|jax)"
""")
md("## Código do harness e entradas")
code("!mkdir -p /content/src /content/data")
code("%%writefile /content/src/bench.py\n" + (root / "src/bench.py").read_text())
code("""
from google.colab import files
files.upload()   # escolha colab_inputs.zip
!cd /content && unzip -o -q colab_inputs.zip -d data
print(len([f for f in os.listdir("/content/data/pages") if f.endswith(".txt")]), "textos")
""")
md("## Servidor")
code(HELPERS)

md("""
## Experimento opcional: prefixo longo compartilhado
Na rodada de texto normal só a instrução (curta) é compartilhada entre as requisições, e o prefix caching quase não
tem o que reaproveitar. Aqui a instrução ganha um bloco longo de regras (algumas centenas de tokens, iguais em todas as requisições; o `prompt_tokens` impresso mostra o tamanho real)
para ver o efeito quando o prefixo compartilhado é grande. A rodada de texto, com e sem cache, repete-se com esse prefixo.
""")
code("""
LONG_RULES = " Follow these extraction rules. " + " ".join(
    f"Rule {i}: " + s for i, s in enumerate([
        "Copy the title exactly as printed, keeping capitalization, accents and punctuation, and never translate it.",
        "Write each author as surname and given names separately, in the order of the byline, without titles such as Dr.",
        "Keep compound surnames together, for example Souza Filho or de Oliveira, and do not split them.",
        "List an affiliation once even if several authors share it, and use the institution name as printed.",
        "Use the country name in the language printed on the page; if it is absent, use an empty string.",
        "The abstract is the paragraph labelled Resumo or Abstract in the main language of the article; copy it whole.",
        "Do not include the English abstract when the main language is Portuguese, and the other way around.",
        "Keywords are the terms listed after the label Palavras-chave or Keywords; keep one string per term.",
        "Remove trailing periods and semicolons from keywords, but keep accents and hyphens inside a term.",
        "Funding agencies appear in notes such as Financiamento, Agradecimentos or footnotes; list only organization names.",
        "Do not list individuals as funding agencies, and do not list grant numbers as agencies.",
        "If the page states that there was no funding, return an empty list for funding.",
        "The DOI looks like 10.xxxx/yyyy; return it without the https://doi.org/ prefix and without trailing punctuation.",
        "If more than one DOI appears, return the DOI of the article itself, not of a cited reference.",
        "Never invent a value. When a field is not on the page, return an empty string or an empty list.",
        "Do not add commentary, explanations or markdown fences; return only the JSON object.",
        "Ignore running headers, page numbers, journal logos, license badges and received or accepted dates.",
        "Ignore the reference list and any text that follows the first page of the article.",
        "When two languages are printed side by side, use the language of the title as the main language.",
        "Use pt for Portuguese, en for English and es for Spanish in the language field.",
        "Keep diacritics exactly as printed, including cedillas, tildes and acute and circumflex accents.",
        "Do not merge two authors into one entry because they share the same affiliation.",
        "Do not split one affiliation into department, university and city; keep the full institution string.",
        "Treat ORCID links and e-mail addresses as noise; they are not part of any requested field.",
        "If the page is truncated, return what is visible and leave the missing fields empty.",
        "Prefer the exact wording of the page over a normalized form, even when the page contains typos.",
        "Numbers inside titles, such as years or percentages, must be preserved as printed.",
        "Quotation marks inside titles must be preserved or escaped so that the JSON stays valid.",
    ] * 1, start=1))
print(len(LONG_RULES.split()), "palavras no prefixo longo")
""")
md("## Rodada justa")
code("""
import re, pandas as pd
from google.colab import files
MODEL = "google/gemma-4-E2B-it"
EXTRA = ["--max-model-len", "8192", "--limit-mm-per-prompt", '{"image": 1}']
fair = []
for pc in (True, False):
    log = "fair_pc_on.log" if pc else "fair_pc_off.log"
    start(MODEL, EXTRA + ([] if pc else ["--no-enable-prefix-caching"]), log)
    print("prefix_caching", pc, wait())
    print(subprocess.run(f"grep -iE 'token padding|prefix cach|KV cache|Available|memory' /content/logs/{log} | head -12",
                         shell=True, capture_output=True, text=True).stdout)
    for m in ("text", "image"):          # aquecimento: compila as formas de cada modo
        bench.run(BASE, MODEL, gold, "/content/data/pages", m, True, concurrency=8, pids=pids_ok[:8])
    for m in ("text", "image"):
        for rep in range(3):
            r = bench.run(BASE, MODEL, gold, "/content/data/pages", m, True, concurrency=8, pids=pids_ok)
            r.update({"model": MODEL, "prefix_caching": pc, "rep": rep}); fair.append(r)
            print(pc, m, rep, "wall", r["wall_s"], "ttft p50/p95", r["ttft_p50_s"], r["ttft_p95_s"],
                  "lat p95", r["lat_p95_s"], "json", r["valid_json_rate"])
    # exemplos reais de entrada e saida (so uma vez, com cache ligado)
    if pc:
        ex = []
        for pid in pids_ok[:3]:
            res = bench.call(BASE, MODEL, bench.build_messages(pid, "text", "/content/data/pages", True), True)
            ex.append({"pid": pid, "input_head": open(f"/content/data/pages/{pid}.txt", encoding="utf-8").read()[:700],
                       "model_output": res.get("text"), "gold_title": list(gold[pid]["title"].values()),
                       "gold_authors": [a["surname"] for a in gold[pid]["authors"]]})
        json.dump(ex, open("/content/examples.json", "w"), ensure_ascii=False, indent=1)
        print(json.dumps(ex[0], ensure_ascii=False, indent=1)[:1800])
    # prefixo longo compartilhado: aquecimento e 3 repeticoes de texto
    orig_instruction = bench.INSTRUCTION
    bench.INSTRUCTION = orig_instruction + LONG_RULES
    bench.run(BASE, MODEL, gold, "/content/data/pages", "text", True, concurrency=8, pids=pids_ok[:8])
    for rep in range(3):
        r = bench.run(BASE, MODEL, gold, "/content/data/pages", "text", True, concurrency=8, pids=pids_ok)
        r.update({"model": MODEL, "prefix_caching": pc, "rep": rep, "mode": "text_longprefix"}); fair.append(r)
        print(pc, "text_longprefix", rep, "wall", r["wall_s"], "ttft p50/p95", r["ttft_p50_s"], r["ttft_p95_s"],
              "lat p95", r["lat_p95_s"], "prompt tokens", r["prompt_tokens_mean"])
    bench.INSTRUCTION = orig_instruction
stop()
df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("scores", "n_scored")} | r["scores"] for r in fair])
df.to_csv("/content/results_fair.csv", index=False)
print(df.to_csv(index=False))
files.download("/content/results_fair.csv")
files.download("/content/examples.json")
""")
nb = {"cells": cells, "metadata": {"accelerator": "TPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = root / "notebooks" / "02_fair_round_colab_v5e1.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(cells), "cells")

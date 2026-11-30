#!/usr/bin/env python3
"""Generate notebooks/03_prefix_cache_check_colab_v5e1.ipynb: does prefix caching change the answers?"""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(True)})


g2 = (root / "src" / "make_notebook02.py").read_text()
a = g2.index('code("""\nimport os, subprocess, time, json') + len('code("""\n')
b = g2.index('com PDF")\n""")', a) + len('com PDF")')
HELPERS = g2[a:b]
g4 = (root / "src" / "make_notebook04.py").read_text()
a = g4.index('code("""\nLONG_RULES =') + len('code("""\n')
b = g4.index('palavras no prefixo longo")', a) + len('palavras no prefixo longo")')
LONG_RULES = g4[a:b]

md("""
# O prefix caching muda as respostas? (Gemma 4 E2B, Colab TPU v5e-1)
Na rodada com prefixo longo compartilhado, o prefix caching deixou a rodada 27% mais rápida, mas as respostas pioraram
(título exato de 0,82 para 0,25). Com temperatura 0 a mesma requisição deveria dar a mesma resposta com o cache ligado ou
desligado. Este notebook confere isso diretamente: as mesmas 10 requisições, duas vezes seguidas, uma por vez (sem lote),
com o cache ligado e depois desligado, e compara as respostas texto a texto.
**Runtime:** TPU v5e-1, aba em primeiro plano, `colab_inputs.zip` em mãos. Cerca de 40 minutos (instalação, duas partidas de servidor).
""")
code("""
import os, subprocess
!pip -q install uv
!uv venv --python 3.12 /content/venv
!UV_TORCH_BACKEND=cpu uv pip install --python /content/venv/bin/python vllm-torchtpu==0.33.0 2>&1 | tail -3
os.makedirs("/content/logs", exist_ok=True)
!uv pip list --python /content/venv/bin/python 2>/dev/null | grep -iE "^(vllm|torch|xgrammar|libtpu|jax)"
""")
code("!mkdir -p /content/src /content/data")
code("%%writefile /content/src/bench.py\n" + (root / "src/bench.py").read_text())
code("""
from google.colab import files
files.upload()   # escolha colab_inputs.zip
!cd /content && unzip -o -q colab_inputs.zip -d data
print(len([f for f in os.listdir("/content/data/pages") if f.endswith(".txt")]), "textos")
""")
code(HELPERS)
md("## Prefixo longo e o teste")
code(LONG_RULES)
code("""
import difflib
MODEL = "google/gemma-4-E2B-it"
EXTRA = ["--max-model-len", "8192", "--limit-mm-per-prompt", '{"image": 1}']
orig_instruction = bench.INSTRUCTION
bench.INSTRUCTION = orig_instruction + LONG_RULES
test = pids_ok[:10]

def gen(pids):
    # uma requisicao por vez, temperatura 0: sem efeito de lote
    return {p: bench.call(BASE, MODEL, bench.build_messages(p, "text", "/content/data/pages", True), True).get("text") for p in pids}

out = {}
for name, extra in (("on", []), ("off", ["--no-enable-prefix-caching"])):
    start(MODEL, EXTRA + extra, f"check_{name}.log"); print("prefix caching", name, wait())
    gen(test[:3])                 # aquecimento (compilacao)
    out[f"{name}_1"] = gen(test)  # primeira vez: o prefixo entra no cache (se ligado)
    out[f"{name}_2"] = gen(test)  # segunda vez: o prefixo sai do cache (se ligado)
stop()
bench.INSTRUCTION = orig_instruction
json.dump(out, open("/content/prefix_check.json", "w"), ensure_ascii=False, indent=1)
""")
md("## Resultado\nQuantas respostas são **idênticas** entre as execuções. Se o cache estivesse correto, `on_2` seria igual a `off_1`.")
code("""
def same(a, b): return sum(out[a][p] == out[b][p] for p in test)
def title_ok(k):
    n = 0
    for p in test:
        o = bench.parse_json(out[k][p] or "")
        n += bool(o) and bench.norm(str(o.get("title", ""))) in [bench.norm(t) for t in gold[p]["title"].values()]
    return n
rows = [("off_1 == off_2 (sem cache, linha de base)", same("off_1", "off_2")),
        ("on_1 == on_2 (com cache, 1a e 2a vez)", same("on_1", "on_2")),
        ("on_1 == off_1", same("on_1", "off_1")),
        ("on_2 == off_1", same("on_2", "off_1"))]
for lab, n in rows: print(f"{lab:48s} {n}/10 identicas")
for k in ("off_1", "off_2", "on_1", "on_2"): print(f"titulo correto em {k}: {title_ok(k)}/10")
for p in test:
    if out["on_2"][p] != out["off_1"][p]:
        print("\\nExemplo de resposta diferente:", p); print(" sem cache:", (out["off_1"][p] or "")[:300]); print(" com cache:", (out["on_2"][p] or "")[:300]); break
from google.colab import files; files.download("/content/prefix_check.json")
""")
nb = {"cells": cells, "metadata": {"accelerator": "TPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
(root / "notebooks" / "03_prefix_cache_check_colab_v5e1.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote 03_prefix_cache_check_colab_v5e1.ipynb", len(cells), "cells")

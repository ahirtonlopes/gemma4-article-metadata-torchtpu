#!/usr/bin/env python3
"""Generate notebooks/01_extraction_colab_v5e1.ipynb from src/*.py (single source of truth)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(True)})


def writefile(path):
    return "%%writefile /content/" + path + "\n" + (root / path).read_text()


md("""
# Extração de metadados de artigos científicos brasileiros com vLLM-TorchTPU (Colab TPU v5e-1)

Versão do projeto que roda inteira no Colab, sem créditos de Google Cloud. Pipeline: coleta de gold labels no
JATS XML do SciELO (ArticleMeta), PDFs como entrada, texto da primeira página ou imagem da página, servidor
vLLM-TorchTPU, saída restrita por JSON schema, métricas por campo, vazão e latência.

**Runtime:** Ambiente de execução > Alterar tipo > **TPU v5e-1**. Só **um** processo pode usar o TPU por vez: o
kernel deste notebook nunca importa `torch`/`torch_tpu`; tudo que usa o TPU roda no servidor, dentro do venv.

Token do Hugging Face: guarde em **Secrets** do Colab com o nome `HF_TOKEN` e ative o acesso do notebook. Nunca
cole o token numa célula.
""")

md("## 1. Ambiente (Python 3.12 em venv, vllm-torchtpu)")
code("""
import os, subprocess
print(subprocess.run("python3 --version; ls /dev | grep -E 'vfio|accel' ; free -g | head -2", shell=True,
                     capture_output=True, text=True).stdout)
""")
code("""
!pip -q install uv
!uv venv --python 3.12 /content/venv
!UV_TORCH_BACKEND=cpu uv pip install --python /content/venv/bin/python vllm-torchtpu==0.33.0 2>&1 | tail -5
!pip -q install pymupdf
os.makedirs("/content/logs", exist_ok=True)
""")
code("""
r = subprocess.run(["/content/venv/bin/python", "-c",
    "from vllm.platforms import current_platform; print('device_name:', current_platform.device_name)"],
    capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
!uv pip list --python /content/venv/bin/python 2>/dev/null | grep -iE "^(vllm|torch|xgrammar|libtpu|jax)"
""")

md("""
## 2. Código do projeto
As células abaixo gravam os três arquivos do repositório (`src/`) em `/content/src/`.
""")
code("!mkdir -p /content/src /content/data")
code(writefile("src/collect_gold.py"))
code(writefile("src/prepare_inputs.py"))
code(writefile("src/bench.py"))

md("""
## 3. Gold labels e entradas
`N` artigos CC-BY **em português** (idioma principal) de `scl`, publicados em 2025 ou depois, amostra aleatória com semente fixa. Pausas entre
requisições; o SciELO às vezes devolve 502, o código tenta de novo. Os PDFs ficam só no disco do Colab.
""")
code("""
N = 40
!cd /content && python3 src/collect_gold.py --n {N} --from-date 2025-06-01 --min-year 2025 --lang pt --max-tries 250 --seed 7 --delay 1.5 --out /content/data
!cd /content && python3 src/prepare_inputs.py --gold data/gold_sample.jsonl --pages data/pages
""")

md("""
## 3b. Se os PDFs falharam (`inputs ready: 0`)
Nas nossas rodadas a API de metadados do SciELO respondeu do Colab, mas **todos** os 40 downloads de PDF falharam
(do computador local funcionam). Nesse caso gere `colab_inputs.zip` localmente (`src/build_colab_inputs.py`) e suba aqui:
o zip traz só o texto e a imagem da primeira página de cada artigo mais o gold.
""")
code("""
import os
pages_dir = "/content/data/pages"
has_inputs = os.path.isdir(pages_dir) and any(f.endswith(".txt") for f in os.listdir(pages_dir))
print("entradas ja presentes:", has_inputs)
if not has_inputs:
    from google.colab import files
    files.upload()   # escolha colab_inputs.zip
    !cd /content && unzip -o -q colab_inputs.zip -d data
    print(len([f for f in os.listdir(pages_dir) if f.endswith(".txt")]), "textos")
""")

md("""
## 4. Servidor
Funções para subir e derrubar o servidor com qualquer modelo e flags. Um modelo por vez.
""")
code("""
import os, subprocess, time, json, urllib.request, sys
sys.path.insert(0, "/content/src")
import bench
from google.colab import userdata
try:
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as exc:   # Secrets so respondem a celulas rodadas pela interface, com a aba em primeiro plano
    print("HF_TOKEN indisponivel (", type(exc).__name__, "): seguindo sem token. Gemma 4 e Apache 2.0; se o download do modelo recusar, rode esta celula de novo com a aba em primeiro plano.")
BASE = "http://localhost:8000"
_proc = None

def start(model, extra=(), log="server.log"):
    global _proc
    stop()
    cmd = ["/content/venv/bin/vllm", "serve", model, "--tensor-parallel-size", "1", "--port", "8000",
           "--structured-outputs-config", '{"backend": "xgrammar"}', *extra]
    env = dict(os.environ, PATH="/content/venv/bin:" + os.environ["PATH"])
    _proc = subprocess.Popen(cmd, stdout=open(f"/content/logs/{log}", "w"), stderr=subprocess.STDOUT, env=env)
    return _proc

def wait(timeout=2400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _proc.poll() is not None:
            return f"terminou, codigo {_proc.returncode}", round(time.time() - t0)
        try:
            urllib.request.urlopen(BASE + "/health", timeout=3)
            return "pronto", round(time.time() - t0)
        except Exception:
            time.sleep(10)
    return "timeout", round(time.time() - t0)

def stop():
    global _proc
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try: _proc.wait(60)
        except Exception: _proc.kill()
    _proc = None
    time.sleep(5)

def tail(log="server.log", n=40):
    print(subprocess.run(["tail", "-n", str(n), f"/content/logs/{log}"], capture_output=True, text=True).stdout)

gold = bench.load_gold("/content/data/gold_sample.jsonl")
pids_ok = [p for p in gold if os.path.exists(f"/content/data/pages/{p}.txt")]
print(len(gold), "gold,", len(pids_ok), "com PDF")
""")

md("""
## 5. Qual modelo cabe? (tente nesta ordem, um por vez)
A documentação do vLLM-TorchTPU valida o Gemma 4 só nos tamanhos grandes (31B e 26B-A4B FP8, em v7x). O
Gemma 4 E2B e E4B e o formato de imagem no v5e-1 são o que este experimento testa. Confirme os ids no
Hugging Face e aceite a licença se for preciso. `MODEL` é o que a rodada da seção 6 usa.
""")
code("""
MODEL = "google/gemma-4-E2B-it"   # v5e-1 tem 16 GB; em v6e-1 (32 GB) tente google/gemma-4-E4B-it
EXTRA = ["--max-model-len", "8192", "--limit-mm-per-prompt", '{"image": 1}']
start(MODEL, EXTRA, "gemma_server.log")
print(wait())
""")
code("tail('gemma_server.log', 40)")

md("""
## 5b. O que o structured output suporta neste servidor
Uma requisição pequena por recurso de JSON schema (objeto, aninhado, array, enum, faixa, pattern, anyOf,
additionalProperties). A resposta é verificada de fato, não só "veio JSON".
""")
code("""
import pandas as pd
probe = bench.probe_features(BASE, MODEL)
pd.DataFrame(probe)
""")

md("""
## 5c. Financiamento (gold manual)
O XML do ArticleMeta não traz financiamento. Anote à mão, nos artigos do `pids_ok`, as agências citadas em
"Financiamento"/"Agradecimentos" e suba `funding_gold.json` no formato `{"<PID>": ["CNPq", "CAPES"], ...}`
(lista vazia = artigo sem financiamento declarado). Sem o arquivo, o campo `funding_f1` fica de fora.
""")
code("""
funding_gold = json.load(open("/content/funding_gold.json")) if os.path.exists("/content/funding_gold.json") else {}
print(len(funding_gold), "artigos com gold de financiamento")
""")

md("""
## 6. Experimentos
Cada linha: modo de entrada (`text` ou `image`) × decodificação restrita por JSON schema (sim/não), com o
servidor já no ar. Anote a linha de `Using token paddings` e o tempo de partida do log. Repita a rodada de
prefix caching reiniciando o servidor com `--no-enable-prefix-caching` (seção 7).
""")
code("""
results = []
for mode in ("text", "image"):
    for constrained in (True, False):
        r = bench.run(BASE, MODEL, gold, "/content/data/pages", mode, constrained, concurrency=8, pids=pids_ok, funding_gold=funding_gold)
        r.update({"model": MODEL, "prefix_caching": True}); results.append(r)
        print(json.dumps(r, ensure_ascii=False))
""")

md("""
## 7. Prefix caching ligado vs desligado
Mesmas rodadas, servidor reiniciado sem prefix caching. A instrução e o schema vêm primeiro e são iguais em
todas as requisições; o conteúdo do artigo vem por último.
""")
code("""
start(MODEL, EXTRA + ["--no-enable-prefix-caching"], "gemma_nopc.log")
print(wait())
for mode in ("text", "image"):
    r = bench.run(BASE, MODEL, gold, "/content/data/pages", mode, True, concurrency=8, pids=pids_ok, funding_gold=funding_gold)
    r.update({"model": MODEL, "prefix_caching": False}); results.append(r)
    print(json.dumps(r, ensure_ascii=False))
stop()
""")

md("""
## 7b. Perfil com XProf
Reinicia o servidor com o profiler do PyTorch, liga o perfil, roda uma rodada curta de texto e desliga. As flags
do profiler variam entre as páginas da documentação: confira com `vllm serve --help | grep -i profil` se falhar.
""")
code("""
PROF_DIR = "/content/xprof"
start(MODEL, EXTRA + ["--profiler-config.profiler", "torch", "--profiler-config.torch_profiler_dir", PROF_DIR], "gemma_prof.log")
print(wait())
import urllib.request as ur
ur.urlopen(ur.Request(BASE + "/start_profile", method="POST"), timeout=60)
r = bench.run(BASE, MODEL, gold, "/content/data/pages", "text", True, concurrency=8, pids=pids_ok[:16])
ur.urlopen(ur.Request(BASE + "/stop_profile", method="POST"), timeout=300)
print(json.dumps(r, ensure_ascii=False))
!cd /content && tar czf xprof.tgz xprof && ls -la xprof.tgz
stop()
""")

md("## 8. Resultados")
code("""
import pandas as pd
df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("scores", "n_scored")} | r["scores"] for r in results])
df.to_csv("/content/results.csv", index=False)
df
""")
code("""
from google.colab import files
files.download("/content/results.csv")
pd.DataFrame(probe).to_csv("/content/structured_output_probe.csv", index=False)
files.download("/content/structured_output_probe.csv")
# files.download("/content/xprof.tgz")   # perfil do XProf, se a secao 7b rodou
""")

md("""
## O que registrar de cada rodada
Versões instaladas, o modelo que carregou, tempo de partida, `Using token paddings`, falhas (cole o final do
log), a tabela de resultados e as taxas de JSON válido. Financiamento só é pontuado nos artigos com gold manual (seção 5c).
""")

nb = {"cells": cells, "metadata": {"accelerator": "TPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = root / "notebooks" / "01_extraction_colab_v5e1.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(cells), "cells")

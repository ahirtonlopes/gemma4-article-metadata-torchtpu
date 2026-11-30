---
title: "Extraia metadados estruturados de PDFs científicos com Gemma 4 numa TPU gratuita do Colab"
published: false
description: "Transforme a primeira página de um artigo científico em português em JSON validado por schema com Gemma 4 e vLLM-TorchTPU. O que funciona, o que não funciona, texto contra imagem, prefix caching e custo."
tags: tpu, vllm, gemma, python
---

<!-- Imagens: depois que o repositório existir, troque docs/img/... por https://raw.githubusercontent.com/<USUARIO>/gemma4-article-metadata-torchtpu/main/docs/img/... -->

Todo artigo científico começa com as mesmas coisas: título, autores, afiliações, resumo, palavras-chave, financiamento, DOI. Tirar isso de um PDF e transformar em dado estruturado e limpo é um trabalho chato, e é exatamente o tipo de tarefa que um modelo de linguagem pequeno consegue fazer se você **forçar a saída dele a seguir um schema**.

Neste guia você vai servir o **Gemma 4 E2B** numa **TPU v5e-1 gratuita do Colab**, pedir um JSON que obedece a um schema e comparar as respostas com o gabarito em 40 artigos abertos do SciELO Brasil. Você também vai ver onde ele falha: ler a imagem da página, por exemplo, é muito pior do que ler o texto.

**O que você vai aprender**

- como servir o Gemma 4 com vLLM-TorchTPU e restringir a saída com um JSON schema
- como montar o gabarito de graça a partir do XML da própria editora
- como pontuar a extração campo a campo
- texto contra imagem de página: quão grande é a diferença
- quando o prefix caching ajuda, e por que você precisa conferir as respostas, não só a velocidade, ao ligá-lo; como é um perfil

**O que você precisa:** uma conta Google para o Colab e Python básico. Sem créditos de nuvem.

## A visão geral

![O experimento: o XML do SciELO dá o gabarito; a primeira página do PDF vai ao Gemma 4 no vLLM-TorchTPU com um JSON schema; a resposta é pontuada contra o gabarito](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_pipeline.png)

## 1. A tarefa, com um exemplo

Um caso real (artigo S1983-51752025000100216, Rev Bras Cir Plást 2025). O modelo recebe o texto da primeira página, que começa assim:

```
Repercussão da abdominoplastia nos relacionamentos
interpessoais e na vida social de pacientes dos Serviços
Integrados de Cirurgia Plástica de São Paulo
Repercussion of Abdominoplasty on Interpersonal ...
Flávia Mesquita Soares1
Luiz Eduardo Felipe Abla1
José Octávio Gonçalves de Freitas1
1Serviços Integrados de Cirurgia Plástica, Hospital Ipiranga, São
Paulo, SP, Brasil.
```

e devolve isto (encurtado):

```json
{"title": "Repercussão da abdominoplastia nos relacionamentos interpessoais e na vida social de pacientes dos Serviços Integrados de Cirurgia Plástica de São Paulo",
 "language": "pt",
 "authors": [{"surname": "Soares", "given_names": "Flávia Mesquita"},
             {"surname": "Abla", "given_names": "Luiz Eduardo Felipe"},
             {"surname": "Freitas", "given_names": "José Octávio Gonçalves de"}],
 "affiliations": [{"institution": "Serviços Integrados de Cirurgia Plástica, Hospital Ipiranga, São Paulo, SP, Brasil", "country": "Brasil"}],
 "abstract": "Introduction The significant increase in overweight and obesity ...", ...}
```

Título, idioma, autores e afiliação batem com o gabarito. **Onde errou:** o resumo é o em inglês, embora a instrução peça o resumo no idioma principal do artigo (português). A minha pontuação do resumo usa a melhor correspondência entre os idiomas que o XML tem, então esse erro não custa nada nos números; uma pontuação mais rigorosa o contaria (veja Limites).

![Um artigo real: título, idioma, autores e afiliação estão certos, o resumo voltou em inglês](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_example_io.png)

O modelo lê a **primeira página** (texto ou imagem) e preenche este schema:

```json
{ "title": "...", "language": "pt", "authors": [{"surname": "...", "given_names": "..."}],
  "affiliations": [{"institution": "...", "country": "..."}],
  "abstract": "...", "keywords": ["..."], "funding": ["..."], "doi": "..." }
```

> **Saída estruturada** significa que o servidor só deixa o modelo produzir tokens que mantêm o texto válido contra o seu schema, então o resultado sempre faz parse. *Prefix caching* reaproveita o trabalho feito no começo de um prompt quando muitas requisições começam igual. *TTFT* é o tempo até o primeiro token.

## 2. Passo 1: obtenha o gabarito de graça

O SciELO publica cada artigo como XML JATS pela API ArticleMeta. Amostrei 40 artigos **CC-BY**, escritos principalmente em **português** e publicados em **2025 ou depois**, e transformei o XML em gabarito com `src/collect_gold.py`. Título, autores e afiliações existem nos 40; resumo e palavras-chave em 35.

Duas armadilhas que vale conhecer:

- O parâmetro `from` da API filtra por data de *atualização*, não de publicação. O coletor, então, filtra o ano por conta própria.
- O XML **não tem dado de financiamento** em nenhum dos 40, então financiamento fica sem gabarito automático (veja Limites).

O modelo nunca vê o XML; ele vê a primeira página do PDF. O endpoint de PDF do SciELO recusou os endereços do Colab (HTTP 403), então baixo os PDFs no meu notebook, extraio o texto da primeira página (primeiros 6.000 caracteres da camada de texto) e um PNG a 130 dpi com o PyMuPDF e subo um zip. Os PDFs não são redistribuídos.

## 3. Passo 2: sirva o modelo

Abra `notebooks/01_extraction_colab_v5e1.ipynb`, troque o runtime para **TPU v5e-1** e rode em ordem. Ele instala o `vllm-torchtpu` num virtualenv Python 3.12 (o kernel do Colab é 3.13, e só um processo pode ser dono da TPU, então o notebook nunca importa o torch) e imprime as versões instaladas.

![O kernel do Colab envia requisições HTTP a um servidor vLLM num virtualenv Python 3.12, que é dono da TPU v5e-1](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_colab_architecture.png)

```bash
vllm serve google/gemma-4-E2B-it --tensor-parallel-size 1 --port 8000 \
  --structured-outputs-config '{"backend": "xgrammar"}' \
  --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'
```

**Ponto de checagem:** a primeira partida leva uns 10 minutos (570 s na minha rodada, com o download do modelo), as seguintes uns 6. O log do servidor deve informar:

- um checkpoint de 9,54 GiB e cerca de 9,96 GiB dos 15,75 GiB de HBM em uso depois de carregar (o E2B cabe com folga; não tentei o E4B)
- um cache KV de 234.382 tokens
- `Using token paddings: [16, 32, 64, 128, 256, 512, 1024, 2048]`

## 4. Passo 3: peça JSON e pontue

![O JSON schema só permite os tokens pt, en e es depois da chave language; os demais são bloqueados](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_structured_output.png)

O prompt de sistema leva a instrução; o artigo vem por último, então toda requisição começa com o mesmo texto. A requisição usa `response_format` com `json_schema`. O harness em `src/bench.py` pontua cada campo contra o gabarito:

- **autores:** F1 sobre sobrenomes normalizados
- **afiliações, financiamento:** F1 com comparação aproximada de texto
- **palavras-chave:** F1 sobre termos normalizados; **resumo:** similaridade de texto; **DOI:** correspondência exata
- um campo que o XML não tem (resumo e palavras-chave em 5 artigos) **não é pontuado**, em vez de contar como zero

## 5. Resultados: lendo o texto da página

| | JSON válido | autores F1 | afiliações F1 | keywords F1 | similaridade do resumo | DOI exato |
|---|---|---|---|---|---|---|
| schema restrito | 100% | 0,72 | 0,96 a 0,97 | 0,78 | 0,82 | 0,58 |
| schema só no prompt (uma rodada) | 100% | 0,78 | 0,97 | 0,80 | 0,81 | 0,55 |

Afiliações e resumos saem bem; autores e palavras-chave são mais fracos; o DOI é incerto (0,58). Com 40 artigos as duas linhas não se distinguem: a decodificação restrita **não custou acurácia e garantiu que a saída faz parse**, mas não posso dizer que melhorou a acurácia.

## 6. Quais recursos de JSON schema funcionam na TPU

Enviei uma requisição minúscula por recurso e conferi se a resposta obedecia ao schema:

| recurso | obedeceu |
|---|---|
| objeto simples, objeto aninhado | sim |
| array de strings, array de objetos | sim |
| enum, faixa de inteiro, padrão de string | sim |
| `anyOf` com null, `additionalProperties: false` | sim |

Os nove passaram. Leia com cuidado: meus prompts podiam levar o modelo a uma resposta válida sem a restrição, então isso mostra que as respostas obedeceram ao schema, não que a gramática forçou cada uma. No `anyOf` com null o modelo devolveu a string `"N/A"`, que o schema permite mas não prova que `null` funciona. Um probe mais duro, que force violações, é um bom próximo passo.

## 7. Camada de texto contra imagem da página

![Pontuação mediana por campo, texto da primeira página contra imagem da página: o texto é melhor em todos os campos, com o DOI em 0,57 contra 0,06](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_text_vs_image.png)

Dar a página ao modelo como **imagem** é claramente pior aqui: autores 0,43 contra 0,72, palavras-chave 0,43 contra 0,78, DOI 0,06 contra 0,57, e JSON válido em 88 a 95% dos casos (duas rodadas completas) contra 100%. O prompt de imagem tem só uns 419 tokens em média, então suspeito que a página seja bastante reduzida, mas não testei.

**Regra prática: se o PDF tem camada de texto, mande o texto.** Use imagem para escaneados.

## 8. Velocidade

![Tempo total para 40 artigos, três rodadas por configuração: o texto leva uns 25 s com todas as rodadas próximas; as imagens levam de 31 a 35 s, com uma rodada por configuração travando](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_speed_runs.png)

Depois de subir o servidor e fazer um aquecimento descartado, rodei os mesmos 40 artigos três vezes, 8 por vez:

- **texto:** uns 25 s para 40 artigos, cerca de **1,6 artigo por segundo**, latência mediana um pouco acima de 4 s
- **imagem:** uns 34 s (1,1 a 1,3 artigo por segundo), mas uma rodada por configuração travou por até 103 s (a segunda repetição, nas duas vezes, em duas rodadas completas, então é reproduzível, não aleatório). Não investiguei; meu palpite é que formatos novos de imagem disparam compilação do XLA mesmo depois do aquecimento

Custo por 1.000 artigos = segundos por artigo × 1.000 / 3.600 × preço do chip. A US$ 1,20 por chip-hora do v5e sob demanda em us-central1 (página de preços do Cloud TPU; confira a página ao vivo): **cerca de US$ 0,21 para texto**, uns US$ 0,29 para uma rodada típica de imagem e US$ 0,86 para a que travou. O Colab foi gratuito; é um preço de referência, e ele ignora os 6 a 10 minutos de cada partida de servidor.

## 9. O prefix caching ajuda? Sim, mas confira as respostas

O prefix caching reaproveita o cálculo do começo compartilhado de um prompt. Toda requisição aqui começa com a mesma instrução, então parece um bom caso.

**Teste 1: a instrução curta.** Três rodadas aquecidas com e sem `--no-enable-prefix-caching`: **sem diferença** (mediana de 25,1 s com cache, 24,0 s sem). O log explica o motivo: `Using KV cache block size: 256`. O cache trabalha em blocos completos de 256 tokens, e a minha instrução tem uns 150 tokens, menos que um bloco, então não havia o que guardar. (Isso decorre do tamanho do bloco; não medi acertos do cache.)

![O prefix caching trabalha em blocos de 256 tokens: uma instrução de 150 tokens não enche nenhum, uma de 680 enche dois](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_prefix_blocks.png)

**Teste 2: um prefixo longo compartilhado.** Acrescentei cerca de 680 tokens de regras de extração à instrução (o prompt passa de 1.064 para 1.745 tokens), o suficiente para dois blocos completos.

| prefix caching | tempo para 40 artigos (s) | artigos/s | TTFT p50 (s) |
|---|---|---|---|
| ligado | 19,8 / 30,0 / 19,0 | 2,02 / 1,33 / 2,10 | 0,07 / 0,04 / 0,04 |
| desligado | 28,1 / 27,3 / 27,3 | 1,43 / 1,47 / 1,47 | 0,08 / 0,08 / 0,08 |

Com cache, a rodada mediana leva 19,8 s contra 27,3 s, 27% menos (uma rodada de 30,0 s foi um ponto fora da curva que não investiguei).

![Prefixo longo compartilhado: com cache 19,8 s contra 27,3 s, mas título exato 0,25 contra 0,82, autores F1 0,34 contra 0,75 e DOI 0,25 contra 0,95](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/p1_long_prefix.png)

**Mas as respostas pioraram.** Com o cache ligado, o título exato caiu de 0,82 para 0,25, o F1 de autores de 0,75 para 0,34, as afiliações de 0,97 para 0,58 e o DOI de 0,95 para 0,25; uma rodada também devolveu JSON inválido num artigo. A decodificação é determinística (temperatura 0), então o mesmo prompt deveria dar uma resposta quase igual com o cache ligado ou desligado. Uma queda dessa magnitude sugere que o cache devolveu dados errados para o prefixo compartilhado.

O que não sei é a causa. Minha hipótese, não testada: o Gemma 4 mistura camadas de janela deslizante e de atenção completa (o log mostra `Applied TPU patch: hybrid KV cache`), e o prefix caching com esse layout híbrido pode reaproveitar o dado errado. Repetir o teste com um modelo sem camadas de janela deslizante resolveria. O repositório tem um notebook que verifica isso diretamente (a mesma requisição duas vezes, cache ligado contra desligado).

Mais uma coisa que as regras ensinaram: com o cache **desligado**, o prefixo longo elevou o DOI exato de 0,58 para 0,95. Suspeito da regra que manda devolver o DOI sem o prefixo `https://doi.org/` (não testado).

**Lição:** sempre que ligar o prefix caching com um modelo novo, compare as respostas com ele ligado e desligado, não só a velocidade.

## 10. O que a TPU estava fazendo: um perfil do XProf

![Página de visão geral do XProf: duty cycle da TPU de 53,7%, 98,5% do tempo de operações no dispositivo](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/xprof_overview_p1.jpg)
![Tempo do XProf por categoria de HLO: convolution fusion com 72,7%](https://raw.githubusercontent.com/ahirtonlopes/gemma4-article-metadata-torchtpu/main/docs/img/xprof_hlo_category_p1.jpg)

Perfilei uma rodada de 16 artigos (flags do profiler do PyTorch no vLLM, `/start_profile` e `/stop_profile`) e abri o `xplane.pb` no XProf 2.24 (dispositivo: TPU v5 Lite):

- **duty cycle da TPU de 53,7%**: ocupada um pouco mais da metade da janela. Não investiguei a parte ociosa.
- 98,5% do tempo de operações no dispositivo, 1,5% no host.
- Por categoria: convolution fusion 72,7%, custom calls 13,7%, o resto pequeno. Acredito que convolution fusion seja a categoria do XLA para multiplicações de matrizes fundidas, mas não conferi com uma operação específica.
- A utilização de FLOPS e de banda de HBM aparece como "unknown" porque o XProf não viu marcador de passo, então este perfil não diz se a rodada é limitada por computação ou por memória.

A rodada perfilada não vale como número de desempenho; o profiler deixa o servidor mais lento.

## 11. Limites

- **Financiamento não foi medido.** O XML não tem dado de financiamento, então não há gabarito automático. Pontuar exige anotação manual de 30 a 50 artigos, que ainda não fiz.
- 40 artigos, uma amostra, um modelo (E2B), um chip (v5e-1). Trate os números como um exemplo, não como benchmark.
- O DOI exato fica em 0,58 com a instrução curta; as regras longas o elevaram a 0,95, provavelmente porque dizem como escrever o DOI (não testado).
- As pontuações de resumo e título usam a melhor correspondência entre os idiomas que o XML tem, então um artigo em português cujo modelo devolveu o resumo em inglês ainda pontua bem. Uma pontuação mais rigorosa o contaria.
- Com um prefixo longo compartilhado, o prefix caching degradou as respostas no Gemma 4 (seção 9). Não sei a causa.
- Versões em 30 de novembro de 2026: `vllm-torchtpu` 0.33.0 (com `vllm-torchtpu-core` 0.33.0), `torch-tpu` 0.2.0, `libtpu` 0.0.50, `xgrammar` 0.2.8. Os notebooks agora instalam `vllm-torchtpu==0.33.0`, então você obtém a mesma versão; versões mais novas podem se comportar diferente.
- O probe mostra que as respostas obedeceram ao schema, não que a gramática as forçou.

## 12. Reproduza

Código, notebooks, gabarito e resultados brutos: https://github.com/ahirtonlopes/gemma4-article-metadata-torchtpu.

1. Monte as entradas na sua máquina: `python3 src/build_colab_inputs.py --pids data/pids.txt --out data/colab_inputs` (baixa os PDFs e gera o `colab_inputs.zip`).
2. Abra `notebooks/01_extraction_colab_v5e1.ipynb` (pipeline completo) ou `notebooks/02_fair_round_colab_v5e1.ipynb` (tempos aquecidos e repetidos) no Colab com runtime **TPU v5e-1** e suba o zip quando pedir.
3. Compare com `results/` e refaça os gráficos com `tools/make_figures.py`.

Dados: metadados de artigos do SciELO sob CC-BY. Dê crédito aos periódicos e autores.

## Glossário

- **Saída estruturada / decodificação restrita:** o servidor só permite tokens que mantêm a saída válida para o seu schema.
- **Prefix caching:** reaproveitar o trabalho sobre o começo compartilhado de muitos prompts.
- **TTFT:** tempo até o primeiro token.
- **F1:** o equilíbrio entre precisão e recall; 1,0 é perfeito.
- **HBM:** a memória em chip da TPU (16 GB num v5e).
- **XProf:** o profiler do Google para programas de TPU.

*#TorchTPUSprint*

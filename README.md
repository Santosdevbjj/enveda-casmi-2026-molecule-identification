# Enveda CASMI 2026 — Identificação Molecular a partir de Espectros MS/MS

**Sérgio Santos** · Ciência de Dados | Machine Learning | Química Computacional | Engenharia de Dados

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/Chemistry-RDKit-green)](https://www.rdkit.org/)
[![Scikit--learn](https://img.shields.io/badge/ML-Scikit--learn-orange)](https://scikit-learn.org/)
[![PyArrow](https://img.shields.io/badge/Data-PyArrow-blue)](https://arrow.apache.org/docs/python/)
[![Tests](https://img.shields.io/badge/Tests-557%20passed-brightgreen)](#8-resultados-e-performance)
[![Coverage](https://img.shields.io/badge/Coverage-86.48%25-brightgreen)](#8-resultados-e-performance)
[![Competition](https://img.shields.io/badge/Kaggle-Enveda%20CASMI%202026-20BEFF)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![License](https://img.shields.io/badge/Code%20License-MIT-green)](LICENSE)

---

## Em 30 segundos

**Problema.** Dado um conjunto de espectros LC-MS/MS de uma molécula desconhecida, devolver até 25 estruturas candidatas (SMILES), com a correta o mais perto possível da primeira posição. A métrica é o MRR@25.

**O que este repositório entrega.** Um pipeline reprodutível em Python: auditoria de 2,5 milhões de espectros, recuperação de candidatos por massa e similaridade espectral, re-ranking, validação de submissão e um notebook para execução offline no Kaggle.

**O resultado mais importante é uma limitação, e ela está documentada.** No benchmark de 100 mil espectros, a recuperação encontra a estrutura correta em 94% das moléculas, exatamente as que já têm espectro de referência no índice. Para estruturas ausentes do índice, o pipeline não tem como acertar. Isso define o que o projeto prova e o que ele ainda não prova (seção 8).

| Indicador | Valor |
|---|---|
| Espectros de treino auditados | 2.539.608 |
| Testes automatizados | 557 aprovados, 86,48% de cobertura (com branches) |
| Benchmark 100K (split por espectro) | Recall@25 = 0,9308 · MRR@25 = 0,8619 |
| Divergências de tautômeros mapeadas | 71.341 registros (2,81% do treino) |
| Score no leaderboard | Ainda não registrado neste repositório |

---

## 1. Problema de negócio e científico

Na espectrometria LC-MS/MS, as moléculas de uma amostra são ionizadas e fragmentadas. O equipamento registra a massa do precursor, os fragmentos (m/z e intensidade), o aduto, o modo de ionização, o instrumento e a energia de colisão.

Essas evidências raramente apontam para uma única estrutura. Moléculas diferentes têm massas próximas e padrões de fragmentação parcialmente parecidos, e a mesma molécula muda de espectro conforme o instrumento e a energia.

**Dado um conjunto de espectros de uma molécula desconhecida, recuperar até 25 estruturas candidatas em SMILES e ordená-las de modo que a correta apareça o mais cedo possível.**

A unidade de previsão é `molecule_id`, não `spectrum_id`: uma molécula pode ter de 1 a 16 espectros, e todos devem ser consolidados.

### Métrica

$$
MRR@25 = \frac{1}{N}\sum_{i=1}^{N}
\begin{cases}
1/\text{rank}_i & \text{se } \text{rank}_i \le 25 \\
0 & \text{caso contrário}
\end{cases}
$$

Acertar na posição 1 vale 1,0; na posição 2, 0,5; na 10, 0,1. Fora do top 25, vale zero.

## 2. Contexto

A competição Enveda CASMI 2026 distingue três regimes de dificuldade (ver `docs/competition_brief.md`):

1. A estrutura tem espectros de referência públicos.
2. A estrutura é conhecida em bancos químicos, mas não tem espectro de referência.
3. A estrutura é nova e exige inferência *de novo*.

**Um pipeline de recuperação por referência cobre, por construção, apenas o regime 1.** Todo o restante deste README é escrito com essa distinção em mente.

### Dados auditados localmente

| Item | Valor |
|---|---:|
| Espectros de treino | 2.539.608 (2,825 GB, 21 grupos Parquet) |
| Estruturas únicas (`inchikey14`) | 275.810 |
| Textos SMILES distintos | 277.566 |
| Fórmulas moleculares distintas | 51.291 |
| Modo positivo / negativo | 1.899.640 (74,8%) / 639.968 (25,2%) |
| Espectros em timsTOF (instrumento do teste) | 1.154.969 (45,5%) |
| Rótulos de instrumento / adutos distintos | 81 / 121 |
| Energia de colisão ausente | 337.443 (13,3%) |
| Teste local auditado | 1.213 registros, 400 identificadores |
| Catálogo molecular construído | 274.195 estruturas |

Esses números descrevem os arquivos locais. O rerun oficial pode ter composição diferente, e a amostra pública de teste é composta por exemplos do treino, portanto **não é uma validação independente**.

## 3. Baseline

O baseline é a **agregação de evidência espectral por molécula**, com filtro de massa precursora. É a variante `01_baseline_agg` nas ablações e a referência contra a qual o ranker é medido.

| Referência | MRR@25 | Cenário |
|---|---:|---|
| Retrieval 100K (valor reportado na análise do benchmark) | 0,8644 | split por espectro, 22.086 moléculas |
| `01_baseline_agg`, ablação v4 | 0,9706 | 100 moléculas, 1 espectro de referência |

Qualquer componente novo precisa superar esse baseline em validação comparável. Se não superar, não entra na submissão.

## 4. Premissas e riscos

**Premissas de trabalho**

- `molecule_id` é a unidade de previsão; `ms2_mzs[i]` corresponde a `ms2_normalized_intensities[i]`.
- Valores ausentes (por exemplo, energia de colisão) não são preenchidos com dados inventados.
- Em validação de generalização, espectros da mesma estrutura não podem ficar em treino e validação ao mesmo tempo.

**Identidade química e tautomeria.** Duas representações podem descrever a mesma molécula. A auditoria química de todos os 2.539.608 registros mostrou:

- 100% dos SMILES válidos; 0 divergências de fórmula; 0 divergências de InChIKey padrão.
- **71.341 registros (2,81%)** com InChIKey14 diferente após canonicalização tautomérica do RDKit.
- Esses registros envolvem 4.374 chaves originais que colapsam em 4.277 chaves tautoméricas. Há 87 grupos convergentes (186 membros); o maior reúne 550 registros (fórmula C6H8O6). Em 2 casos, uma mesma chave original se divide em duas chaves tautoméricas.

**A regra de equivalência do avaliador oficial prevalece sobre a convenção interna.** A canonicalização do RDKit aqui é diagnóstica: a paridade com a métrica oficial não está provada, e a versão do RDKit usada nas auditorias locais pode diferir da versão do avaliador.

| Risco | Consequência | Tratamento |
|---|---|---|
| Vazamento molecular | Métricas infladas | Holdout por identidade química e testes de não sobreposição |
| Confundir busca em biblioteca com generalização | Expectativa irreal de score | Benchmarks rotulados por cenário (seção 8) |
| Tautomeria | Duplicatas ocupando vagas do top 25 | Deduplicação por chave tautomérica na submissão |
| Erro de aduto | Massa neutra incorreta | Módulo `adducts.py` com 98,11% de cobertura |
| Memória em escala | Execução interrompida | Leitura Parquet em lotes, `float32` e *memmap* |

## 5. Estratégia da solução

1. **Auditoria e qualidade** (`training_audit.py`, `chemistry_audit.py`, `tautomer_analysis.py`): schema, nulos, cardinalidade, consistência de fórmula e identidade química. A auditoria química levou cerca de 15,9 horas (44 linhas/s), motivo pelo qual ela grava relatórios de forma incremental e atômica.
2. **Catálogo molecular** (`molecules_ref.py`): estruturas do treino com massa exata e chaves originais e tautoméricas.
3. **Limpeza espectral** (`spectra.py`): filtro de intensidade relativa, limite de picos, filtro de massa do precursor e cosseno com tolerância em m/z.
4. **Recuperação de candidatos** (`retrieval_index.py`, `candidate_generation.py`): índice vetorial com filtro de massa em janelas de ppm crescentes e similaridade de cosseno.
5. **Agregação por molécula** (`molecule_aggregation.py`): consolida os candidatos de todos os espectros da mesma molécula, com suporte e melhor erro em ppm.
6. **Re-ranking** (`ranker.py`, `models/ranker.py`): fusão por *Reciprocal Rank Fusion*, classificador de gradient boosting (`configs/ranker.yaml`) e uma trava que protege o primeiro colocado quando ele é forte.
7. **Submissão** (`baseline_pipeline.py`, `pipeline/ranker_workflow.py`, `scripts/validate_submission.py`): até 25 SMILES válidos e distintos por molécula, sem valores nulos.

A recuperação e o ranking são medidos separadamente, porque um re-ranker não recupera o que a geração de candidatos deixou de fora.

## 6. Arquitetura

```text
enveda-casmi-2026-molecule-identification/
├── configs/        baseline · retrieval · ranker · submission · validation (YAML)
├── docs/           competition_brief · data_dictionary · decisions · validation_strategy · experiment_log
├── notebooks/      01_data_audit · 02_spectral_eda · 03_validation_design
│                   04_model_experiments · 05_kaggle_notebook_offline
├── scripts/        auditoria (audit_training, audit_test, inspect_data, profile_test_conditions)
│                   índice e recall (build_retrieval_index, evaluate_candidate_recall)
│                   benchmarks 5K / 100K (retrieval e ranker) · build_benchmark_samples
│                   ranker (build_ranker_dataset, train_ranker) · run_ablation
│                   validate_submission
├── src/casmi/      adducts · baseline_pipeline · benchmark_utils · candidate_features
│                   candidate_generation · chemistry · chemistry_audit · config · io · metrics
│                   molecule_aggregation · molecules_ref · ranker · retrieval_index · spectra
│                   tautomer_analysis · training_audit · validation
│                   models/ranker.py · pipeline/{candidates, ranker_workflow}.py
├── tests/          23 arquivos, 557 testes
├── artifacts/      resumos de auditoria (JSON)
├── outputs/        métricas das ablações v1 a v4
├── LICENSE · NOTICE.md · pyproject.toml · requirements.txt
└── data/           NÃO versionado (raw, interim, processed, samples)
```

## 7. Decisões técnicas e trade-offs

| Decisão | Alternativa considerada | Motivo e custo |
|---|---|---|
| Parquet lido em lotes (PyArrow) | Carregar tudo no Pandas | 2,8 GB com arrays aninhados não cabem com folga em memória. O custo é um código de leitura mais elaborado. |
| `float32` e *memmap* no índice | `float64` em memória | Reduz memória. Exige validar faixa e valores não finitos (coberto por testes). |
| Filtro de massa nunca sai da janela em ppm | Relaxar a janela até achar candidatos | Evita candidatos fisicamente incompatíveis. O custo é devolver lista vazia quando nada casa. |
| Deduplicar candidatos por chave tautomérica | Usar `inchikey14` padrão | Dois tautômeros do mesmo composto não ocupam duas vagas do top 25. A paridade com o avaliador segue por validar. |
| Gradient boosting no ranker | Modelos neurais ou de embeddings | Tabular, rápido e testável. DreaMS e similares ficam condicionados à licença e ao uso offline. |
| Sem infraestrutura de MLOps | Docker, CI/CD, registro de modelos | O projeto é de pesquisa em competição. Reprodutibilidade vem de sementes fixas, configs em YAML e testes. |

### O que o benchmark mudou no plano

- **Holdout por molécula zerou a recuperação.** Na primeira ablação (`ablation_v1`, 50 moléculas), todas as variantes deram MRR@25 = 0,0. Isso é consistente com um índice de referência que não contém as estruturas de validação: sem espectro de referência, não há candidato. O protocolo passou a ser rotulado por cenário, e o split por espectro virou o benchmark do cenário "biblioteca".
- **Um benchmark saturado não discrimina.** Na `ablation_v3_harder`, todas as variantes chegaram a MRR@25 = 1,0. Esse resultado não serve para escolher entre métodos.
- **O ranker não é um ganho robusto.** Ele melhorou em amostras pequenas e piorou levemente em 100K (seção 8). A decisão é não declarar ganho até haver validação maior.
- **A suspeita sobre o tamanho da amostra.** Com 100 moléculas, a diferença entre variantes é de 2 a 4 moléculas. Isso é indício, não evidência.

## 8. Resultados e performance

### 8.1 Benchmark de 100 mil espectros (split por espectro)

Amostra: 100.000 espectros e 22.086 moléculas. Treino com 80.000 espectros, validação com 20.000. Das 12.637 moléculas da validação, **11.888 também aparecem no treino**.

| Métrica | Retrieval* | Ranker | Diferença |
|---|---:|---:|---:|
| Recall@25 | 0,9394 | 0,9308 | −0,0085 |
| Recall@100 | 0,9404 | 0,9404 | 0 |
| Recall@500 | 0,9404 | 0,9404 | 0 |
| MRR@25 | 0,8644 | 0,8619 | −0,0025 |
| NDCG@25 | 0,8822 | 0,8766 | −0,0056 |

\* Valores do retrieval conforme a análise do benchmark de recuperação 100K; os do ranker saem de `scripts/benchmark_ranker_100k.py`.

**Leitura dos números**

- O teto de recuperação é 94,04% (11.884 acertos em 500 candidatos, entre 12.637 moléculas). Ele coincide quase exatamente com a fração de moléculas que existe no índice (11.888 de 12.637, ou 94,07%).
- As 749 moléculas restantes (5,93%) não estão no índice. **Por construção, o pipeline não consegue acertá-las.**
- Recall@100 e Recall@500 são idênticos nas duas abordagens: o ranker apenas reordena o mesmo conjunto de candidatos.
- Nos cinco primeiros exemplos impressos pelo benchmark do ranker, a estrutura correta está em primeiro lugar. A saída não mostra a posição que ela tinha antes do ranker, então isso não explica a ausência de ganho.

### 8.2 Ablação em escala pequena (100 moléculas, 1 espectro de referência)

| Variante | MRR@25 | NDCG@25 | Melhoraram / pioraram |
|---|---:|---:|---:|
| `01_baseline_agg` | 0,9706 | 0,9776 | — |
| `02_rrf_only` | 0,9720 | 0,9789 | 2 / 0 |
| `03_rrf_plus_gate` | 0,9720 | 0,9789 | 2 / 0 |
| `04_ml_only` | 0,9950 | 0,9963 | 4 / 0 |
| `05_ml_plus_rrf_plus_gate` | 0,9781 | 0,9833 | 2 / 1 |

Recall@25, @100 e @500 são 1,0 em todas as variantes, então a amostra está saturada na recuperação. O melhor resultado (`ml_only`) mexe na posição de 4 moléculas em 100.

### 8.3 Qualidade de código

- **557 testes aprovados** em 3 a 7 segundos (pytest 9.2.0, Python 3.12.3, Ubuntu 24.04 no WSL2).
- **Cobertura de 86,48%** com branches (3.169 instruções, 1.306 ramos).
- Maiores coberturas: `tautomer_analysis` 98,64%, `adducts` 98,11%, `benchmark_utils` 97,22%, `spectra` 96,08%.
- Menores coberturas: `baseline_pipeline` 76,23%, `metrics` 78,31%, `chemistry` 79,66%, `ranker` 79,86%.

`baseline_pipeline` é o módulo usado pelo notebook de submissão e tem a menor cobertura do projeto. Isso é uma prioridade de teste, não um detalhe.

## 9. Impacto e Business Performance

Não há custo financeiro medido para este problema, então não converto o erro em reais. Em vez disso, traduzo os números em consequência para quem usa o resultado, um analista que revisa candidatos de cima para baixo:

- Em **93,1%** das moléculas do benchmark 100K, a estrutura correta está entre as 25 primeiras. O analista a encontra revisando no máximo 25 candidatos, em vez de milhares com massa compatível.
- Em **5,9%** das moléculas, a estrutura não está no índice e o pipeline não acerta. **Esse é o risco residual do método**, e ele cresce nos regimes 2 e 3 da competição.
- A auditoria química tem valor próprio: ela mostrou que 2,81% do treino depende de uma regra de equivalência tautomérica. Sem isso, essas divergências apareceriam depois como queda de métrica sem causa aparente.

**O que este projeto demonstra:** que sei separar recuperação de ranking, medir cada um, e reportar um resultado forte sem esconder o cenário em que ele vale.
**O que ele ainda não demonstra:** desempenho em moléculas sem espectro de referência, que é onde está o maior desafio da competição.

## 10. Próximos passos

- [ ] Executar `notebooks/05_kaggle_notebook_offline.ipynb` do início ao fim no ambiente oficial e registrar tempo, memória e score.
- [ ] Rodar no benchmark 100K a ordenação direta por `candidate_score` (sem ranker) e comparar com `rank_score`, para confirmar se o ranker só reproduz o retrieval.
- [ ] Imprimir os scores do top 10 e medir a taxa de empates. Nos exemplos do benchmark, as posições 2 a 10 aparecem em ordem alfabética de `inchikey14`, o que sugere empates resolvidos pela chave.
- [ ] Elevar a cobertura de `baseline_pipeline`, `metrics` e `ranker`.
- [ ] Validar a canonicalização tautomérica local contra a métrica oficial.
- [ ] Criar um benchmark de "estrutura ausente do índice" (cenário de análogos) para medir o que hoje é zero por construção.
- [ ] Preencher `docs/experiment_log.md` com as ablações v1 a v4 e os benchmarks.

## 11. Como executar

Ambiente de desenvolvimento: Windows 11 com WSL2 (Ubuntu 24.04), Python 3.12.3 e PyCharm. O `pyproject.toml` exige Python 3.12 ou superior.

```bash
git clone https://github.com/Santosdevbjj/enveda-casmi-2026-molecule-identification.git
cd enveda-casmi-2026-molecule-identification

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

Verificar o ambiente e rodar os testes:

```bash
python -c "import numpy, pandas, pyarrow, sklearn, rdkit; print('Ambiente OK')"
pytest -q
pytest --cov=src/casmi --cov-branch --cov-report=term-missing
```

Com os dados da competição em `data/raw/` (veja a seção 12), reproduzir as etapas:

```bash
python scripts/inspect_data.py
python scripts/audit_training.py
python scripts/build_benchmark_samples.py      # amostras de 5.000 moléculas e 100.000 espectros (seed 42)
python scripts/benchmark_retrieval_100k.py
python scripts/benchmark_ranker_100k.py
python scripts/run_ablation.py --help
python scripts/validate_submission.py --submission submission.csv --sample data/raw/sample_submission.csv
```

## 12. Dados e execução no Kaggle

Baixe os dados direto do Kaggle, depois de aceitar as regras da competição, e coloque em `data/raw/`: `train.parquet`, `test.parquet` e `sample_submission.csv`. Nenhum arquivo bruto da competição é versionado.

O notebook `notebooks/05_kaggle_notebook_offline.ipynb` foi escrito para rodar com a internet desligada. Ele localiza o pacote `casmi` e os arquivos de entrada em `/kaggle/input`, falha de forma explícita se houver arquivos ambíguos, constrói o `SpectrumReferenceIndex` a partir do treino e do catálogo `molecules_ref.parquet`, e grava `submission.csv`. O catálogo `molecules_ref.parquet` é gerado a partir do treino e precisa ser anexado como dataset de entrada.

**Uma submissão só é considerada validada depois que o notebook conclui no ambiente oficial e gera um arquivo aceito pelas regras.** Até o registro desse resultado, este repositório não declara score no leaderboard.

Critérios de validação do arquivo: todas as moléculas esperadas, sem IDs duplicados ou ausentes, até 25 SMILES válidos e distintos por molécula, sem nulos, colunas `molecule_id,smiles`.

## 13. Licença e uso responsável

O código é distribuído sob a licença MIT ([LICENSE](LICENSE)). Essa licença não se estende aos dados da competição, a modelos pré-treinados nem a conjuntos externos. Os dados da competição são identificados como CC BY-NC 4.0 pelo organizador; seu uso e qualquer redistribuição seguem os termos aplicáveis e as regras da plataforma.

Os diretórios `artifacts/` e `outputs/` guardam resumos de auditoria e métricas geradas localmente. Dados brutos da competição não são versionados.

Este projeto tem finalidade educacional e de pesquisa computacional e não é uma ferramenta validada para diagnóstico clínico. Veja também [NOTICE.md](NOTICE.md).

## 14. Referências

- [Enveda CASMI 2026 — Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- [RDKit](https://www.rdkit.org/) · [PyArrow](https://arrow.apache.org/docs/python/) · [Scikit-learn](https://scikit-learn.org/)
- [DreaMS](https://dreams.sourceforge.net/) · [MIST-CF](https://github.com/Modeling-Chemistry-and-Materials-Science/MIST-CF) · [SIRIUS](https://bio.informatik.uni-jena.de/software/sirius/)

---

> **Uma solução de Ciência de Dados não se resume ao algoritmo utilizado. Ela precisa demonstrar como o problema foi compreendido, quais evidências orientaram as decisões, quais limitações foram identificadas e como os resultados podem ser reproduzidos.**



---

**Autor:** Sérgio Santos — Cientista de Dados | Ambientes Críticos e Governança de Dados

[![Portfólio Sérgio Santos](https://img.shields.io/badge/Portfólio-Sérgio_Santos-111827?style=for-the-badge&logo=githubpages&logoColor=00eaff)](https://portfoliosantossergio.vercel.app)
[![LinkedIn Sérgio Santos](https://img.shields.io/badge/LinkedIn-Sérgio_Santos-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/santossergioluiz)
# Manual Passo a Passo — Trabalho Final de Ciência de Dados I (Base 21)

**Base de Dados:** *Single Elder Home Monitoring: Gas and Position* (UCI Machine Learning Repository — ID `799`)  
**Link oficial:** https://archive.ics.uci.edu/dataset/799/single+elder+home+monitoring+gas+and+position

Este pacote contém tudo o que qualquer integrante do grupo precisa para **reproduzir do zero** a análise exploratória, o pré-processamento, os experimentos de classificação, os gráficos e conferir os resultados apresentados no relatório final.

---

## 1. Conteúdo deste pacote

```text
Pacote_Grupo_Trabalho_CD_Base21/
├── README.md                              <- Este manual (formato Markdown)
├── Manual_Passo_a_Passo.docx              <- Este mesmo manual (formato Word)
├── requirements.txt                       <- Bibliotecas Python necessárias
├── baixar_dados.py                        <- Baixa os 3 CSVs oficiais do UCI para ./dados/
├── eda.py                                 <- Análise Exploratória (Seção 2 + Figuras 1 a 5)
├── modelagem.py                           <- Pré-processamento + 4 algoritmos × 2 configs (Seções 3–4 + Figuras 6 a 8)
└── Relatório_Trabalho_Final_Completo.docx <- Relatório completo e padronizado (Seções 1 a 7)
```

---

## 2. Pré-requisitos e instalação (fazer 1 única vez)

1. Tenha o **Python 3.10+** instalado ([python.org/downloads](https://www.python.org/downloads/)).
2. Descompacte esta pasta no seu computador (por exemplo, na Área de Trabalho ou em Documentos).
3. Abra o terminal (PowerShell no Windows ou Terminal no Linux/macOS) **dentro da pasta descompactada** e instale as bibliotecas:

```bash
pip install -r requirements.txt
```

*(Opcional — conferir se instalou corretamente:)*

```bash
python -c "import pandas, numpy, sklearn, matplotlib, docx; print('Ambiente OK!')"
```

---

## 3. Passo 1 — Baixar a base oficial do UCI

Execute:

```bash
python baixar_dados.py
```

O script cria automaticamente a pasta `dados/` com os **3 arquivos originais do UCI**:
* `dados/database_gas.csv` (~36,3 MB — 416.153 linhas × 10 colunas)
* `dados/database_pos.csv` (~1,3 MB — 28.478 linhas × 6 colunas)
* `dados/data_ref_until_2020-02-13.csv` (~6,5 MB — 75.511 linhas × 10 colunas)

*(Alternativa manual: baixe o `.zip` diretamente no link do UCI acima e extraia os 3 CSVs dentro da subpasta `dados/`.)*

---

## 4. Passo 2 — Rodar a Análise Exploratória (`eda.py`)

Execute:

```bash
python eda.py
```

### O que conferir na saída do terminal (Seção 2 do relatório)
* `database_gas.csv`: **416.153 linhas × 10 colunas**, **0 nulos**, **0 duplicatas**, período `2019-11-06 10:37:13 UTC` até `2020-02-13 10:58:14 UTC`, mediana do intervalo **20,00 s**, maior lacuna **~1,93 dia** (entre 02/02 e 04/02).
* `database_pos.csv`: **28.478 linhas × 6 colunas**, **29 linhas sem nenhum cômodo preenchido**, **28.449 linhas válidas**, **0 correspondências exatas** de timestamp com `database_gas.csv`.
* `data_ref_until_2020-02-13.csv`: **75.511 / 75.511 linhas** contidas exatamente no final de `database_gas.csv` (100% de sobreposição).
* Pareamento exploratório (`±60 s`): **26.804 registros**; referência causal (`direction="backward"`, até `-60 s`): **26.797 registros** (**13.378 com estado 1.0**).
* Distribuição das classes válidas (razão **3,52:1**): `Living room` (31,16%), `Hallway` (27,94%), `Bathroom` (20,93%), `Bedroom` (11,11%), `Kitchen` (8,86%).

### Gráficos gerados em `eda_outputs/` (Figuras 1 a 5 do relatório)
1. `01_eventos_e_ausentes_por_comodo.png` → **Figura 1**
2. `02_distribuicao_comodos_e_gases.png` → **Figura 2**
3. `03_boxplots_sensores.png` → **Figura 3**
4. `04_correlacao_sensores.png` → **Figura 4**
5. `05_serie_diaria_25jan_13fev.png` → **Figura 5**

---

## 5. Passo 3 — Rodar o Pré-processamento e os 4 Classificadores (`modelagem.py`)

Execute:

```bash
python modelagem.py
```

O script executa em cerca de **25 a 40 segundos** e utiliza `random_state=42`, garantindo resultados reprodutíveis.

### O que o script faz internamente (Seção 3 do relatório)
1. Descarta `data_ref_until_2020-02-13.csv` (já incluso em `database_gas.csv`) e remove as 29 linhas sem cômodo de `database_pos.csv`.
2. Filtra apenas os eventos de detecção de movimento (**`estado == 1.0`**), removendo os retornos automáticos `0.0` após timeout do sensor PIR (61 s a 324 s).
3. Calcula sobre `database_gas.csv` os **deltas causais** ($\Delta_{5\text{min}}$ e $\Delta_{15\text{min}}$) usando somente leituras passadas e presentes.
4. Alinha eventos e sensores de forma **estritamente causal** (`merge_asof(..., direction='backward', tolerance=60s)`), gerando **13.378 instâncias** em **92 dias locais distintos** (razão de desbalanceamento **3,53:1**).
5. Extrai os atributos cíclicos de rotina horária (`hora_sin`, `hora_cos` no fuso local `+01:00` e `fim_de_semana`), totalizando **30 atributos preditores**.
6. Avalia **4 algoritmos × 2 configurações** (2 vistos em sala: **KNN** e **Árvore de Decisão**; 2 não vistos em sala: **Random Forest** e **Gradient Boosting**) nos mesmos **5 folds** do **`StratifiedGroupKFold` agrupado por dia local** (zero vazamento temporal!). O KNN utiliza `RobustScaler` ajustado exclusivamente no treino de cada fold dentro de um `Pipeline`.

### Valores esperados para comparação (Tabela 4 do relatório)

| Algoritmo | Configuração | Macro-F1 (média ± dp) | Balanced Acc | Acurácia Global |
| :--- | :--- | :---: | :---: | :---: |
| **KNN** | Config 1 (`k=7`, `uniform`, `euclidean`) | 0,2619 ± 0,0059 | 0,2642 | 0,2846 |
| **KNN** | Config 2 (`k=31`, `distance`, `manhattan`) | 0,2727 ± 0,0073 | 0,2838 | 0,3311 |
| **Árvore de Decisão** | Config 1 (`gini`, `depth=7`, `leaf=20`) | 0,2846 ± 0,0094 | 0,3549 | 0,2789 |
| **Árvore de Decisão** | Config 2 (`entropy`, `depth=15`, `leaf=5`) | 0,2587 ± 0,0055 | 0,3096 | 0,2538 |
| **Random Forest** | Config 1 (`150 árv.`, `depth=10`, `leaf=10`) | 0,3067 ± 0,0063 | 0,3629 | 0,2949 |
| **Random Forest** | **Config 2 (`300 árv.`, `depth=20`, `leaf=3`)** | **0,3382 ± 0,0075** | 0,3476 | **0,3509** |
| **Gradient Boosting** | Config 1 (`150 iter.`, `lr=0,10`, `depth=4`) | 0,2886 ± 0,0080 | 0,3627 | 0,2737 |
| **Gradient Boosting** | **Config 2 (`300 iter.`, `lr=0,05`, `depth=6`)** | 0,2949 ± 0,0033 | **0,3642** | 0,2806 |

### Diagnósticos complementares esperados (Tabela 6 do relatório)
* KNN Config 2 **sem `RobustScaler`**: Macro-F1 = **0,2200 ± 0,0050** *(prova a importância do escalonamento robusto)*.
* Random Forest Config 1 **só com 9 sensores brutos**: Macro-F1 = **0,2123 ± 0,0121** | BalAcc = **0,2830** *(prova o impacto dos atributos causais)*.
* Random Forest Config 1 **sem `class_weight`**: Macro-F1 = **0,2700** | BalAcc = **0,3034** | Acurácia = **0,3653** *(prova por que a acurácia isolada engana em bases desbalanceadas)*.

### Arquivos gerados em `modelagem_outputs/` (Figuras 6 a 8 do relatório)
* `resultados_comparativos.csv` → tabela completa em CSV
* `01_comparacao_modelos.png` → **Figura 6**
* `02_matrizes_confusao.png` → **Figura 7**
* `03_importancia_atributos.png` → **Figura 8**

---

## 6. Como testar variações próprias e comparar resultados

Se algum integrante quiser fazer testes adicionais:
1. Salve uma cópia de `modelagem_outputs/resultados_comparativos.csv` com outro nome (ex.: `resultados_base.csv`).
2. Edite `modelagem.py`:
   * **Hiperparâmetros:** altere valores em `build_experiments()` (ex.: `n_neighbors`, `max_depth`, `n_estimators`, `learning_rate`, `class_weight`).
   * **Janelas temporais:** em `load_and_prepare_dataset()`, adicione outra janela (ex.: `rolling('30min')`) e inclua na lista `feature_cols`.
3. Rode `python modelagem.py` novamente e compare as colunas `Macro-F1 (média)`, `Balanced Acc (média)` e `Acurácia (média)` com o arquivo original.

---

## 7. Checklist final antes da entrega no Microsoft Teams

Pelo enunciado da disciplina (`Trabalho-CD.pdf`):
* **O que enviar no Teams:** **apenas 1 arquivo em PDF** gerado a partir de `Relatório_Trabalho_Final_Completo.docx`. *(Os scripts Python e os CSVs não são enviados — regra `5.b` —, mas devem ficar com o grupo para a apresentação oral.)*
* **Antes de exportar o PDF:**
  1. Abrir `Relatório_Trabalho_Final_Completo.docx` no Word / Word Online.
  2. Preencher os **nomes completos e números de matrícula** dos estudantes 2 e 3 no cabeçalho.
  3. Conferir a **Seção 7.1 (Declaração de IA)** — adicionar outra ferramenta caso algum integrante tenha utilizado além de Gemini/Antigravity e remover o parêntese de lembrete.
  4. Conferir visualmente as quebras de página (garantir que nenhuma tabela ou figura ficou cortada de forma estranha).
  5. Exportar em **Arquivo → Salvar como / Exportar → PDF** e enviar pelo Microsoft Teams dentro do prazo.
* **Para a apresentação oral (peso 0 a 1 na nota):** todos os integrantes devem dominar (a) por que `data_ref` foi descartado, (b) por que filtramos `estado == 1.0` e usamos `direction='backward'`, (c) por que usamos `StratifiedGroupKFold` por dia, (d) o funcionamento e pseudocódigo de **Random Forest** e **Gradient Boosting**, e (e) a leitura das matrizes de confusão (por que `Bedroom` tem melhor F1 e `Hallway` tem o pior).

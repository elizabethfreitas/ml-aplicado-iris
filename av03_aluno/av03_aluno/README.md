# Avaliação AV03 (Aluno) — Guia de Apresentação e Resultados Esperados

[Voltar ao Início](../README.md) | [Apresentação Prévia (Resumo Rápido)](./apresentacao_previa_README.md) | [Questões 01 a 20](../questoes/README.md) | [Galeria de Gráficos](../graficos/README.md)

---

## 1. Visão Geral da Entrega
A **AV03** consolida a **Fase 6 (Comunicação e Entrega)** do projeto *Machine Learning Aplicado* (Aulas 18 a 20). Cada equipe deve apresentar os resultados obtidos no estudo de caso da base `iris.csv` (ou base equivalente aprovada), demonstrando rigor metodológico, transparência estatística e clareza na comunicação para públicos técnicos e não técnicos.

### Checklist dos 6 Artefatos do Repositório (`entrega_projeto_iris/`)
- `README.md` — Documentação principal do projeto com métricas calculadas.
- `iris.csv` — Base de dados utilizada (150 amostras × 5 colunas).
- `metricas.json` — Registro estruturado das métricas finais obtidas no teste.
- `modelo_classificacao.joblib` — Pipeline treinado da **Regressão Logística Multinomial**.
- `modelo_regressao.joblib` — Pipeline treinado da **Regressão Linear Múltipla**.
- `requirements.txt` — Versões exatas das bibliotecas (`numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`).

---

## 2. Todos os Resultados Esperados (Gabarito de Referência · `SEED = 42`)

### 2.1. Canvas Previsto (Aula 2) × Realizado no Teste (Aula 13 — 30 flores inéditas)

| Problema / Critério | Baseline | Meta Definida | Resultado no Teste | IC 95% (Bootstrap) | Status |
|---|---:|---:|---:|---|:---:|
| **Classificação:** Acurácia Global | 0,333 | >= 0,930 | **0,933** (28/30) | 0,83 a 1,00 | ✅ Atingida (margem de 1 flor) |
| **Classificação:** Menor Recall por Espécie | 0,000 | >= 0,900 | **0,900** (9/10) | — | ✅ Atingido (margem de 1 flor) |
| **Regressão (`comp_petala`):** R² | -0,002 | >= 0,900 | **0,970** | 0,94 a 0,99 | ✅ Atingida com folga |
| **Regressão (`comp_petala`):** MAE / RMSE | 1,559 cm | < Baseline | **0,230 cm** | — | ✅ Superado |

### 2.2. Comparação de Modelos Candidatos (Desenvolvimento: 120 flores · CV 5×3)

| Modelo Candidato | Acurácia Média (CV) | Desvio-Padrão | Complexidade | Decisão |
|---|---:|---:|:---:|---|
| **Regressão Logística Multinomial** | **0,958** | ± 0,031 | **1 (Mais simples)** | **Escolhido (dentro de 1 desvio do melhor)** |
| Random Forest (200 árvores) | 0,961 | ± 0,033 | 3 | Equivalente, porém mais complexo |
| SVM (GridSearchCV) | 0,972 | ± 0,026 | 4 | Maior média, mas diferença não significativa |
| Árvore de Decisão (`max_depth=4`) | 0,942 | ± 0,023 | 2 | Menor acurácia média |
| k-NN (`k=15`) | 0,925 | ± 0,019 | 2 | Caiu na validação cruzada |

### 2.3. Regra Operacional de Confiança e Triagem (Aula 19)
Para mitigar os erros concentrados na fronteira entre *versicolor* e *virginica* (5 erros em 120 flores na validação cruzada), adota-se a regra: **"Confiança < 0,80 vai para revisão do botânico"**.

| Faixa de Confiança | Total de Flores | Acertos | Erros | Taxa de Acerto | Ação Operacional |
|---|---:|---:|---:|---:|---|
| `< 0,60` | 3 | 1 | 2 | 33,3% | Encaminhar ao botânico |
| `0,60 a 0,80` | 25 | 22 | 3 | 88,0% | Encaminhar ao botânico |
| `0,80 a 0,95` | 44 | 44 | 0 | 100,0% | Aceitar previsão automática |
| `>= 0,95` | 48 | 48 | 0 | 100,0% | Aceitar previsão automática |

- **Resultado da Triagem:** Encaminha **28 de 120 flores (23,3%)** ao especialista e **captura 100% (5/5) dos erros** do modelo.

### 2.4. Resultados Não Supervisionados e Redução de Dimensionalidade (Aulas 14 a 17)
- **K-Means (`k = 3`, padronizado):** Inércia = `140,966`; Silhueta = `0,459`; Pureza = `83,3%` (125/150); ARI = `0,620` (Grupo 1 isola 100% das 50 *setosas*).
- **Agrupamento Hierárquico (Ward, `k = 3`):** ARI = `0,615`; Silhueta = `0,446`.
- **DBSCAN (`eps = 0,7`, `min_samples = 5`):** 2 clusters naturais + 8 ruídos (`5,3%`); ARI = `0,532`; Silhueta = `0,610`.
- **PCA:** PC1 (`72,77%`) + PC2 (`23,03%`) = **95,80% da variância explicada** (3 PCs = `99,48%`).

---

## 3. Resumo Executivo Modelo (Máximo de 5 Linhas · Linguagem Não Técnica)

> *"Medimos 150 flores de íris de três espécies e treinamos modelos para identificar automaticamente cada espécie pelas medidas. Em 30 flores inéditas, o modelo final acertou cerca de 93% (intervalo provável entre 83% e 100%). A espécie setosa é identificada sem erros, enquanto versicolor e virginica apresentam sobreposição. Como a base é pequena, flores com baixa confiança (< 80%) devem ser conferidas por um botânico."*

---

## 4. Rubrica de Avaliação da Apresentação Oral (10,0 pontos)
Cada critério recebe nota de **0 a 4**, calculada por `Soma de (Nota / 4) × Peso`:

| Critério | Peso | O que a banca avalia |
|---|---:|---|
| **1. Domínio técnico** | 2,5 | Ausência de vazamento, uso correto de pipeline, CV e teste único |
| **2. Clareza e linguagem** | 2,0 | Explicação acessível, conclusão primeiro, ausência de jargão desnecessário |
| **3. Uso do tempo** | 1,5 | Cumprimento rigoroso dos 10 minutos previstos no roteiro |
| **4. Qualidade dos visuais** | 1,5 | Gráficos limpos, legendados e com mensagem clara ([ver galeria](../graficos/README.md)) |
| **5. Respostas às perguntas** | 1,5 | Segurança técnica e honestidade ao explicar limitações nos 5 min finais |
| **6. Trabalho em equipe** | 1,0 | Divisão equilibrada de falas e domínio coletivo do projeto |

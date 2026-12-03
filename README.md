# Machine Learning Aplicado — Projeto Completo com a Base Iris (Aulas 1 a 20)

Projeto desenvolvido no componente **Machine Learning Aplicado (60h)** do curso **Técnico em Inteligência Artificial (CETAM)**, utilizando a base clássica **Iris** (Ronald Fisher, 1936; Repositório UCI).

---

## 1. Objetivo do Projeto

Percorrer todas as etapas de um projeto de Ciência de Dados e Machine Learning — definição do problema e Canvas, análise exploratória (EDA), limpeza e pré-processamento sem vazamento de dados (*data leakage*), modelagem supervisionada e não supervisionada, avaliação rigorosa, interpretabilidade e comunicação de resultados — respondendo a três perguntas centrais:

1. **Classificação (3 classes — supervisionado):** Qual é a espécie da flor (*Iris setosa*, *Iris versicolor* ou *Iris virginica*), dadas as suas quatro medidas em centímetros?
2. **Regressão (supervisionado):** Qual é o comprimento da pétala (`comp_petala`), dadas as outras medidas e a espécie?
3. **Agrupamento e Redução de Dimensionalidade (não supervisionado):** As flores formam grupos naturais quando a espécie é ocultada?

---

## 2. Base de Dados e Dicionário de Variáveis

- **Origem:** UCI Machine Learning Repository (`iris.csv`), contendo **150 amostras** balanceadas (50 por espécie).
- **Procedência e integridade:** Mantida fiel à versão enviada do repositório UCI (preservando inclusive as duas pequenas divergências históricas nas linhas 36 e 39 em relação à cópia do `scikit-learn`, conforme documentado na Aula 3).

| Coluna | Descrição | Tipo | Unidade |
| :--- | :--- | :--- | :--- |
| `comp_sepala` | Comprimento da sépala | Numérica contínua | cm |
| `larg_sepala` | Largura da sépala | Numérica contínua | cm |
| `comp_petala` | Comprimento da pétala | Numérica contínua | cm |
| `larg_petala` | Largura da pétala | Numérica contínua | cm |
| `especie` | Espécie botânica (`setosa`, `versicolor`, `virginica`) | Categórica nominal | — |

---

## 3. Arquitetura e Organização do Repositório

```text
projeto-iris-ml/
├── Questões/
│   ├── topico_01/
│   ├── topico_02/
│   ├── topico_03/
│   ├── topico_04/
│   ├── topico_05/
│   ├── topico_06/
│   ├── topico_07/
│   ├── topico_08/
│   ├── topico_09/
│   ├── topico_10/
│   ├── topico_11/
│   ├── topico_12/
│   ├── topico_13/
│   ├── topico_14/
│   ├── topico_15/
│   ├── topico_16/
│   ├── topico_17/
│   ├── topico_18/
│   ├── topico_19/
│   ├── topico_20/
│   └── indice_questoes.txt             # Índice consolidado das questões extraídas
├── Tabelas(1-10)/
│   ├── topico_01/
│   ├── topico_02/
│   ├── topico_03/
│   ├── topico_04/
│   ├── topico_05/
│   ├── topico_06/
│   ├── topico_07/
│   ├── topico_08/
│   ├── topico_09/
│   └── topico_10/
├── Tabelas(11-20)/
│   ├── topico_11/
│   ├── topico_12/
│   ├── topico_13/
│   ├── topico_14/
│   ├── topico_15/
│   ├── topico_16/
│   ├── topico_17/
│   ├── topico_18/
│   ├── topico_19/
│   └── topico_20/
├── av03_aluno/
│   └── av03_aluno/
│       ├── README.md
│       └── apresentacao_previa_README.md
├── data/
│   └── iris.csv                        # Conjunto de dados utilizado (150 registos)
├── models/
│   ├── modelo_classificacao.joblib      # Pipeline final de classificação (Regressão Logística)
│   └── modelo_regressao.joblib         # Pipeline final de regressão (Regressão Linear Múltipla)
├── notebooks/
│   └── ML_Aplicado_Iris_resolvido.ipynb # Notebook principal (Aulas 1 a 20)
├── reports/
│   └── metricas.json                   # Métricas consolidadas avaliadas no conjunto de teste
├── src/
│   ├── __init__.py
│   └── predict.py                      # Script para carregar os modelos salvos e realizar previsões
├── .gitignore                          # Ficheiros temporários e ambientes ignorados pelo Git
├── ML_Aplicado_Iris_resolvido.ipynb    # Notebook na raiz do repositório
├── README.md                           # Documentação completa do projeto
└── requirements.txt                    # Dependências Python com versões mínimas
```

---

## 4. Tecnologias Utilizadas

- **Linguagem:** Python 3.10+
- **Ambiente de Desenvolvimento:** Google Colab / Jupyter Notebook
- **Manipulação e Análise de Dados:** `pandas`, `numpy`, `scipy`
- **Machine Learning e Pré-processamento:** `scikit-learn` (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `LogisticRegression`, `LinearRegression`, `Ridge`, `Lasso`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `RandomForestRegressor`, `SVC`, `GaussianNB`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `PCA`, `TSNE`)
- **Visualização de Dados:** `matplotlib`, `seaborn`
- **Serialização e Versionamento:** `joblib`, `json`, Git e GitHub

---

## 5. Metodologia e Principais Resultados

- **Reprodutibilidade:** Semente fixa `SEED = 42` em todas as divisões estratificadas, validações cruzadas e inicializações estocásticas.
- **Prevenção de Vazamento de Dados:** Divisão estratificada em desenvolvimento (120 flores: 90 treino + 30 validação) e teste final (30 flores, aberto uma única vez), com transformadores encapsulados em `Pipeline`.
- **Resultados no Conjunto de Teste (30 flores):**
  - **Classificação (Regressão Logística Multinomial + `StandardScaler`):** Acurácia de **93,3%** (28/30 acertos), superando o baseline de 33,3% e atingindo a meta definida no Canvas ($\ge 93\%$).
  - **Regressão (Regressão Linear Múltipla):** **$R^2$ superior a 0,97** e MAE inferior a 0,20 cm na previsão de `comp_petala`, superando a meta de $R^2 \ge 0,90$.
  - **Não Supervisionado:** K-Means ($k=3$) obteve pureza de **83,3%** (125/150) e ARI de **0,620**; PCA com 2 componentes reteve **95,80%** da variância total (99,48% com 3 componentes).

---

## 6. Instruções de Execução

### Opção A — Executar no Google Colab
1. Acesse [https://colab.research.google.com](https://colab.research.google.com).
2. Clique em **Arquivo > Fazer upload de notebook** e envie `notebooks/ML_Aplicado_Iris_resolvido.ipynb`.
3. Execute todas as células sequencialmente em **Ambiente de execução > Executar tudo** (`Ctrl+F9`).

### Opção B — Executar Localmente (Terminal / VS Code)
```bash
# 1. Clonar o repositório público
git clone <https://github.com/elizabethfreitas/ml-aplicado-iris>
cd projeto-iris-ml

# 2. Criar e ativar o ambiente virtual
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Instalar as dependências
pip install -r requirements.txt

# 4. Testar os modelos salvos via script
python src/predict.py

# 5. Abrir o notebook (caso tenha adicionado o .ipynb na pasta notebooks/)
jupyter notebook
```

---

## 7. Limitações e Boas Práticas

- **Escopo didático:** Embora as medições da base *Iris* sejam reais (Fisher, 1936), o cenário de aplicativo botânico de campo é didático.
- **Sobreposição entre classes:** *Iris versicolor* e *Iris virginica* apresentam sobreposição natural nas medidas, concentrando os erros nessa fronteira. Recomenda-se encaminhar predições com baixa confiança ($< 0,80$) para revisão de especialista.

---
## 8. Navegação por Questões / Tópicos

## 8. Navegação por Questões / Tópicos

- [Índice Geral das Questões (TXT)](./Quest%C3%B5es/indice_questoes.txt)

## 8. Navegação por Questões / Tópicos

- [Índice Geral das Questões (TXT)](./Quest%C3%B5es/indice_questoes.txt)

### Questões 1 a 3
- **Tópico 01:** [Questão (TXT)](./Quest%C3%B5es/topico_01) | [Tabelas](./Tabelas%281-10%29/topico_01) | [Gráficos](./Gr%C3%A1ficos/topico_01)
- **Tópico 02:** [Questão (TXT)](./Quest%C3%B5es/topico_02) | [Tabelas](./Tabelas%281-10%29/topico_02) | [Gráficos](./Gr%C3%A1ficos/topico_02)
- **Tópico 03:** [Questão (TXT)](./Quest%C3%B5es/topico_03) | [Tabelas](./Tabelas%281-10%29/topico_03) | [Gráficos](./Gr%C3%A1ficos/topico_03)

### Questões 4 e 5
- **Tópico 04:** [Questão (TXT)](./Quest%C3%B5es/topico_04) | [Tabelas](./Tabelas%281-10%29/topico_04) | [Gráficos](./Gr%C3%A1ficos/topico_04)
- **Tópico 05:** [Questão (TXT)](./Quest%C3%B5es/topico_05) | [Tabelas](./Tabelas%281-10%29/topico_05) | [Gráficos](./Gr%C3%A1ficos/topico_05)

### Questões 6 a 10
- **Tópico 06:** [Questão (TXT)](./Quest%C3%B5es/topico_06) | [Tabelas](./Tabelas%281-10%29/topico_06) | [Gráficos](./Gr%C3%A1ficos/topico_06)
- **Tópico 07:** [Questão (TXT)](./Quest%C3%B5es/topico_07) | [Tabelas](./Tabelas%281-10%29/topico_07) | [Gráficos](./Gr%C3%A1ficos/topico_07)
- **Tópico 08:** [Questão (TXT)](./Quest%C3%B5es/topico_08) | [Tabelas](./Tabelas%281-10%29/topico_08) | [Gráficos](./Gr%C3%A1ficos/topico_08)
- **Tópico 09:** [Questão (TXT)](./Quest%C3%B5es/topico_09) | [Tabelas](./Tabelas%281-10%29/topico_09) | [Gráficos](./Gr%C3%A1ficos/topico_09)
- **Tópico 10:** [Questão (TXT)](./Quest%C3%B5es/topico_10) | [Tabelas](./Tabelas%281-10%29/topico_10) | [Gráficos](./Gr%C3%A1ficos/topico_10)

### Questões 11 a 13
- **Tópico 11:** [Questão (TXT)](./Quest%C3%B5es/topico_11) | [Tabelas](./Tabelas%2811-20%29/topico_11) | [Gráficos](./Gr%C3%A1ficos/topico_11)
- **Tópico 12:** [Questão (TXT)](./Quest%C3%B5es/topico_12) | [Tabelas](./Tabelas%2811-20%29/topico_12) | [Gráficos](./Gr%C3%A1ficos/topico_12)
- **Tópico 13:** [Questão (TXT)](./Quest%C3%B5es/topico_13) | [Tabelas](./Tabelas%2811-20%29/topico_13) | [Gráficos](./Gr%C3%A1ficos/topico_13)

### Questões 14 a 17
- **Tópico 14:** [Questão (TXT)](./Quest%C3%B5es/topico_14) | [Tabelas](./Tabelas%2811-20%29/topico_14) | [Gráficos](./Gr%C3%A1ficos/topico_14)
- **Tópico 15:** [Questão (TXT)](./Quest%C3%B5es/topico_15) | [Tabelas](./Tabelas%2811-20%29/topico_15) | [Gráficos](./Gr%C3%A1ficos/topico_15)
- **Tópico 16:** [Questão (TXT)](./Quest%C3%B5es/topico_16) | [Tabelas](./Tabelas%2811-20%29/topico_16) | [Gráficos](./Gr%C3%A1ficos/topico_16)
- **Tópico 17:** [Questão (TXT)](./Quest%C3%B5es/topico_17) | [Tabelas](./Tabelas%2811-20%29/topico_17) | [Gráficos](./Gr%C3%A1ficos/topico_17)

### Questões 18 a 20
- **Tópico 18:** [Questão (TXT)](./Quest%C3%B5es/topico_18) | [Tabelas](./Tabelas%2811-20%29/topico_18) | [Gráficos](./Gr%C3%A1ficos/topico_18)
- **Tópico 19:** [Questão (TXT)](./Quest%C3%B5es/topico_19) | [Tabelas](./Tabelas%2811-20%29/topico_19) | [Gráficos](./Gr%C3%A1ficos/topico_19)
- **Tópico 20:** [Questão (TXT)](./Quest%C3%B5es/topico_20) | [Tabelas](./Tabelas%2811-20%29/topico_20) | [Gráficos](./Gr%C3%A1ficos/topico_20)
- **Integrante 1:** ELIZABETH VASCONCELOS DE FREITAS
- **Integrante 2:** MATHEUS ANVERES MOREIRA
- **Integrante 2:** IRISVANE SILVA DE SOUZA
- **Componente:** Machine Learning Aplicado (60h) — Técnico em Inteligência Artificial (CETAM)

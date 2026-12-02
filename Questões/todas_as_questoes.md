## Questão 01
- **Origem:** Célula 12 (`markdown`)

```text
#Questão 01 - Letra A
Letra i) Classificação - (Supervisionado) Categoria e especie (setosa, vercicolor e virginica)

Letra ii) Regressão - (Supervisionado)tamanho de cada especie

Letra iii) Agrupamento - (Não Supervisionado)sem previsão correta

Letra iv)Redução de dimensionalidade - (não Supervisionado) - sem caracteristica com detalhamento
```

## Questão 01
- **Origem:** Célula 13 (`markdown`)

```text
# Questão 01 - Letra B
Referente a tabela 1.5

Não se pode concluir que a regra manual é melhor porque a comparação é injusta: a regra manual foi escrita olhando os gráficos da base inteira, inclusive a metade B, que é usada para conferir. Ela já "viu a prova", então o 0,960 é otimista (um vazamento sutil). A árvore aprendeu só com a metade A, então o 0,907 é honesto. Além disso, a diferença (0,053) equivale a apenas 4 flores em 75, pouco para afirmar que uma é melhor.
```

## Questão 01
- **Origem:** Célula 14 (`markdown`)

```text
# Questão 01 Letra C
Menor de comprimeneto_petala e maior comprimento_petala
*  Setosa 1.8 <= 2.70
*  Versicolor 2.70 <= 4.95
*  Virginica 5.3 > 4.95
```

## Questão 01
- **Origem:** Célula 15 (`markdown`)

```text
# Questão 01 - Letra D
Porque o desempenho nos dados usados para criar a regra é otimista: A regra pode ter decorado em algunas casos, só com dados novos ela se generaliza.
---
## Aula 2 · Etapas de um projeto de ML: problema, variáveis e critérios de sucesso

**Fase 1: Definição do problema**

Antes de qualquer modelo, o projeto precisa de um **Canvas**: qual **decisão** será apoiada, qual é a **variável-alvo**, quais variáveis podem ser **entrada (features)** e **como o sucesso será medido**.

Uma variável só pode ser feature se estiver **disponível no momento em que a previsão será usada**. Usar informação do futuro (ou do próprio alvo) é **vazamento de dados (*data leakage*)**: o modelo parece ótimo no teste e falha na vida real.

O **critério de sucesso** deve ser **mensurável** e definido **antes** de ver os resultados.
**Célula 2.1**: definição dos alvos e Canvas de Projeto de ML
# @title
# [2.1] Definição dos alvos e Canvas do Projeto de ML

# ALVO da CLASSIFICAÇÃO: a coluna 'especie' (3 categorias).
# ALVO da REGRESSÃO: 'comp_petala' (comprimento da pétala, em cm). Neste caso a espécie entra como ENTRADA
# (quem mede a flor já sabe a espécie), e a medida de pétala que queremos estimar sai das outras medidas.
contagem = df_bruto['especie'].value_counts().reindex(ESPECIES)
tab_alvo = pd.DataFrame({'Flores': contagem, 'Proporção (%)': (contagem / contagem.sum() * 100).round(1)})
tab_alvo.index.name = 'Espécie'
mostrar(tab_alvo, 'Tabela 2.1: distribuição do alvo de classificação (base balanceada: 50 flores por espécie)', casas=1)

canvas = {
```

## Questão 02
- **Origem:** Célula 25 (`markdown`)

```text
# Questão 2: a)
O modelo com codigo_etiqueta não serve porque apresenta vazamento de dados (data leakage). Essa variável é criada após a identificação da espécie pelo botânico, contendo informações diretamente relacionadas à variável-alvo.
```

## Questão 02
- **Origem:** Célula 26 (`markdown`)

```text
#Questão 2: b)

(A) larg_petala	:Não

justificativa: É uma medida física da flor que pode ser obtida antes da identificação da espécie.

(B) especie_confirmada_pelo_botanico:	Sim

justificativa: Contém a própria resposta que o modelo de classificação deve prever, sendo obtida após a identificação da espécie.


(C) comp_sepala: Não
justificativa: É uma medida física disponível no momento da previsão e pode ser utilizada como variável de entrada.
```

## Questão 02
- **Origem:** Célula 27 (`markdown`)

```text
#Questão 2: c)

são permitidos no máximo 2 erros no total.

são permitidos no máximo 1 erro por espécie, mantendo o limite de 2 erros no conjunto completo.
```

## Questão 02
- **Origem:** Célula 28 (`markdown`)

```text
#Questão 2: d)
O modelo de classificação deverá apresentar acurácia igual ou superior a 93% e recall igual ou superior a 90% em cada uma das três espécies, superando o baseline de classificação de 33,3% de acurácia. O modelo de regressão deverá apresentar R² igual ou superior a 0,90. Todas as metas deverão ser verificadas no conjunto de teste, separado dos dados de treinamento.
---
## Aula 3 · Dicionário de dados e exploração inicial (EDA) com pandas

**Fase 2: Dados**

A **Análise Exploratória de Dados (EDA)** é "conhecer a base antes de modelar": quantas linhas e colunas, de que tipo, quais os valores típicos, como as variáveis se relacionam com o alvo. Ferramentas: `info()`, `describe()`, `groupby`, histogramas, *boxplots*, gráficos de dispersão e **correlação**.

O **dicionário de dados** descreve cada coluna: nome, significado, tipo, unidade e faixa de valores. Ele é a primeira página da documentação do projeto.
**Célula 3.1**: dicionário de dados: um "retrato" de cada coluna
# @title
# [3.1] Dicionário de dados: um "retrato" de cada coluna

descricao = {'comp_sepala': 'Comprimento da sépala (folha externa da flor)', 'larg_sepala': 'Largura da sépala',
             'comp_petala': 'Comprimento da pétala', 'larg_petala': 'Largura da pétala',
             'especie': 'Espécie da flor (alvo da classificação)'}
unidade = {'comp_sepala': 'cm', 'larg_sepala': 'cm', 'comp_petala': 'cm', 'larg_petala': 'cm', 'especie': 'categoria'}

dicionario = pd.DataFrame({'Coluna': df_bruto.columns,
                           'Descrição': [descricao[c] for c in df_bruto.columns],
                           'Tipo': [str(t) for t in df_bruto.dtypes],
                           'Unidade': [unidade[c] for c in df_bruto.columns],
                           'Ausentes': df_bruto.isna().sum().values,
                           'Valores distintos': df_bruto.nunique().values,
```

## Questão 03
- **Origem:** Célula 40 (`markdown`)

```text
#Questão 3: a)

O comprimento da pétala,a media da versicolor é 2,80 cm (compromento) e 1,09 cm na largura, comparando essas diferenças com seus respectivos desvios, o comprimento apresenta maior separação em proporção a variabilidade dos dados.
#Questão b)
comp_petala e larg_petala têm correlação altíssima (0,96). Dentro de uma única espécie ela cai bastante,
parte da correlação vem da DIFERENÇA ENTRE ESPÉCIES, e não da relação interna de cada uma. Correlação NÃO é causa.
```

## Questão 03
- **Origem:** Célula 42 (`markdown`)

```text
#Questão 3: c)

As 2 linhas diferentes (36 e 39) são dois registros digitados com erro na cópia do UCI, que o scikit-learn corrige (isso consta na documentação do UCI). O projeto usou o arquivo enviado, sem alterá-lo. A boa prática exige registrar a fonte, a versão dos dados e as diferenças/correções encontradas.
```

## Questão 03
- **Origem:** Célula 43 (`markdown`)

```text
#Questão 3: d)

Versicolor e virginica se sobrepõem (principalmente nas sépalas e um pouco nas pétalas); a setosa fica isolada. Logo, os erros do modelo vão se concentrar na confusão versicolor ↔ virginica, e a setosa deve ser acertada quase sempre.
---
## Aula 4 · Preparação de dados I: qualidade, faltantes, duplicadas e *outliers*

**Fase 3: Pré-processamento (parte 1)**

Dados reais quase nunca chegam prontos. Os problemas mais comuns são:

- **Valores faltantes** (`NaN`): a medida não foi registrada. Opções: remover a linha, **imputar** (preencher com média, mediana, grupo, vizinhos) ou deixar que o modelo trate.
- **Valores impossíveis**: erros de digitação (um comprimento de 51 cm numa flor de 5 cm; valor negativo). Viram `NaN` e são tratados como faltantes.
- **Duplicadas**: a mesma observação repetida. Nem sempre é erro! Duas flores diferentes podem ter exatamente as mesmas medidas.
- ***Outliers***: valores muito distantes dos demais. Podem ser erro **ou** variação natural. **Investigue antes de remover.**

> **Importante:** a base `iris.csv` é bem comportada: **não tem faltantes nem valores impossíveis**. Para você praticar, vamos criar uma **cópia com defeitos ARTIFICIAIS** (`sujo`), sabendo exatamente o valor verdadeiro de cada célula estragada. Assim dá para **medir** qual técnica de imputação erra menos. Essa cópia é só para as Aulas 4 e 5; o restante do curso usa a base **original**.
**Célula 4.1**: diagnóstico: quantos problemas existem?
# @title
# [4.1] Cria a cópia com DEFEITOS ARTIFICIAIS e faz o diagnóstico de qualidade

rng = np.random.default_rng(SEED)
sorteio = rng.permutation(len(df_bruto))              # ordem aleatória das 150 linhas
linhas_na = sorteio[:12]                              # 12 linhas terão UMA medida apagada (NaN)
linha_neg, linha_dec = sorteio[12], sorteio[13]       # 1 sinal trocado e 1 vírgula fora do lugar

```

## Questão 04
- **Origem:** Célula 53 (`markdown`)

```text
# Questão 04

**a)** IQR = Q3 − Q1 = 3,30 − 2,80 = **0,50**.
Limite inferior = 2,80 − 1,5 × 0,50 = **2,05**; limite superior = 3,30 + 1,5 × 0,50 = **4,05**.
- 4,4 cm > 4,05 → **sim, candidato a outlier**.
- 2,0 cm < 2,05 → **sim, candidato a outlier**.

**b)** **Outliers mantidos**: são valores fisicamente plausíveis (uma setosa com sépala larga, uma versicolor estreita), não erros de digitação – removê-los apagaria variação real. "Candidato a outlier" ≠ erro. **Duplicadas mantidas**: em observações físicas, duas flores diferentes podem ter exatamente as mesmas medidas (decisão de domínio); em um cadastro de pessoas seria erro.

**c)** Do menor para o maior erro: **k-NN (0,211) < regressão iterativa (0,261) < média dentro da espécie (0,322) < média da coluna (0,946) < mediana da coluna (1,010)**.
Padrão: quanto **mais informação** a estratégia usa (outras medidas da mesma flor, flores parecidas, a espécie), menor o erro; média/mediana da coluna ignoram que as espécies têm tamanhos muito diferentes. As médias e os vizinhos devem vir **só do treino** para não haver **vazamento**: se usarem validação/teste, o modelo "espia" dados de avaliação e a nota fica otimista.

**d)** Porque, além das **12** células apagadas, o **sinal trocado** (valor negativo) e a **vírgula deslocada** (ex.: 51 em vez de 5,1) geraram valores **impossíveis**, que foram convertidos em NaN: 12 + 2 = **14**.
---
## Aula 5 · Preparação de dados II: escala, codificação, divisão e *pipeline*

**Fase 3: Pré-processamento (parte 2)**

- **Escalonamento:** muitos algoritmos (k-NN, SVM, regressões regularizadas, K-Means, PCA) usam **distâncias** ou **penalidades** e são sensíveis à escala. Opções: **padronização** (média 0, desvio 1), ***Min-Max*** (0 a 1) e **robusto** (mediana e IQR).
- **Codificação de categorias:** modelos usam números. ***One-hot***: uma coluna 0/1 por categoria (categorias **sem ordem**). **Ordinal**: 0, 1, 2... (categorias **com ordem**).
- **Divisão treino / validação / teste:** o **treino** ensina; a **validação** escolhe modelos e hiperparâmetros; o **teste** é aberto **uma única vez** no fim.
- ***Pipeline*:** encadeia pré-processamento e modelo, e garante que tudo seja **aprendido só com o treino**.
**Célula 5.1**: entradas, alvos e a divisão **estratificada** em treino (60%), validação (20%) e teste (20%)

*Estratificar* significa manter a **mesma proporção de espécies** em cada parte. Com 150 flores: 90 no treino, 30 na validação, 30 no teste (10 de cada espécie).
```

## Questão 05
- **Origem:** Célula 65 (`markdown`)

```text
# Questão 05

**a)** Estratificada = cada conjunto mantém a **mesma proporção de espécies** da base (aqui 1/3 de cada: 30/30/30, 10/10/10, 10/10/10). Importa porque a base é pequena: uma divisão ao acaso poderia deixar, por exemplo, 6 virginicas no teste, distorcendo acurácia e recall por espécie.

**b)** z-score: z = (6,7 − 5,837) / 0,861 = 0,863 / 0,861 ≈ **1,00** (a flor está 1 desvio acima da média).
Min-Max: (4,0 − 1,10) / (6,90 − 1,10) = 2,90 / 5,80 = **0,50** (exatamente no meio da faixa).

**c)** Porque validação e teste representam **dados futuros**; usar suas estatísticas é **vazamento**. O `Pipeline` garante isso: o `fit` é chamado **só com o treino** (aprende média, desvio, mín., máx.) e, na validação/teste, aplica apenas o `transform` com esses valores. Na validação cruzada, o pipeline é reajustado em cada dobra.

**d)** One-hot com `drop="first"` gera **3 − 1 = 2 colunas** (a categoria removida vira a referência). Codificar como 0, 1, 2 cria uma **ordem e distâncias falsas** (virginica = "2 × versicolor", versicolor "entre" setosa e virginica), que modelos lineares e de distância interpretariam como números.
---
## Aula 6 · Modelos supervisionados I: Regressão Linear

**Fase 4: Modelagem (regressão)**

A **regressão linear** ajusta uma **reta** (ou plano) que melhor descreve a relação entre as entradas e um alvo numérico:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots$$

- $b_0$ é o **intercepto**; $b_1, b_2, \dots$ são os **coeficientes** (quanto o alvo muda quando a entrada sobe 1 unidade, com as outras fixas).
- Os coeficientes são escolhidos para **minimizar a soma dos quadrados dos erros** (mínimos quadrados).
- O **resíduo** é a diferença entre o valor real e o previsto. Resíduos sem padrão, centrados em zero, indicam um bom ajuste.

Nosso alvo é o **comprimento da pétala** (`comp_petala`, em cm).
**Célula 6.1**: regressão linear simples e múltipla
```

## Questão 06
- **Origem:** Célula 73 (`markdown`)

```text
# Questão 06

**a)** ŷ = 1,0657 + 2,2450 × larg_petala
- larg = 1,0: 1,0657 + 2,2450 = **3,31 cm**
- larg = 2,0: 1,0657 + 4,4900 = **5,56 cm**
b1 = 2,245: **para cada 1 cm a mais na largura da pétala, o comprimento previsto aumenta, em média, 2,245 cm**.

**b)** (0,431 − 0,174) / 0,431 = 0,257 / 0,431 ≈ **59,6 %** de queda no MAE. **Sim**: todos superam o baseline (R² −0,002; MAE 1,559) e todos atingem a meta R² ≥ 0,90 (0,907; 0,974; 0,982) – o modelo 1 passa por pouco.

**c)** Média dos resíduos perto de zero → o modelo **não tem viés sistemático** (não erra sempre para cima nem para baixo). Um **padrão curvo** no gráfico de resíduos indicaria que a relação **não é linear** e o modelo está deixando de capturar parte dela (precisaria de termos não lineares/transformações).

**d)** Mantendo as outras medidas iguais, uma flor **virginica** tem pétala, em média, **1,886 cm mais comprida** que uma flor da categoria de referência (**setosa**, a coluna removida pelo `drop="first"`).
---
## Aula 7 · Modelos supervisionados II: Regressão Logística

**Fase 4: Modelagem (classificação)**

A **regressão logística** é um modelo de **classificação**. Ela calcula uma pontuação linear $z = b_0 + b_1 x_1 + \dots$ e a transforma em **probabilidade** pela função **sigmoide**:

$$p = \frac{1}{1 + e^{-z}}$$

- Com **duas classes**, $p$ é a probabilidade da classe 1 e o **limiar** (padrão 0,5) transforma $p$ em decisão.
- $e^{b}$ é a ***odds ratio***: quantas vezes as **chances** da classe 1 são multiplicadas quando a entrada sobe 1 unidade.
- Com **três ou mais classes**, usa-se a versão **multinomial** (*softmax*), que dá uma probabilidade a cada classe, somando 1.
**Célula 7.1**: a sigmoide e a regressão logística **binária** ("a flor é virginica?")
```

## Questão 07
- **Origem:** Célula 81 (`markdown`)

```text
# Questão 07

**a)**
- z = 0: p = 1 / (1 + 1) = **0,500**
- z = 2: p = 1 / (1 + e⁻²) = 1 / (1 + 1/7,389) = 7,389 / 8,389 ≈ **0,881**
- z = −2: p = 1 / (1 + e²) = 1 / 8,389 ≈ **0,119**

**b)** Cada **aumento de 1 desvio-padrão** em `larg_petala` (as variáveis estão padronizadas) **multiplica por ~17,1 as chances (odds)** de a flor ser virginica, mantendo `comp_petala` fixo.

**c)** Virginicas encontradas (VP) = recall × 10 (ou precisão × previstas):
- 0,20: 1,00 × 10 = **10** (0,67 × 15 ≈ 10; 5 falsos alarmes)
- 0,50: 0,90 × 10 = **9** (1 falso alarme)
- 0,80: 0,60 × 10 = **6** (0 falsos alarmes)
Compromisso: **limiar baixo** → acha todas (recall alto) mas com mais alarmes falsos (precisão baixa); **limiar alto** → só aponta quando tem muita certeza (precisão 1,00) mas deixa virginicas passarem (recall 0,60).

**d)** O **limiar 0,20** (recall 1,00 – nenhuma virginica escapa; o custo são 5 alarmes falsos). Quem decide é o **dono do problema / especialista do domínio (o negócio)**, com base nos custos de cada erro – não é uma escolha puramente técnica do modelo.
---
## Aula 8 · Modelos supervisionados III: k-NN e Árvores de Decisão

**Fase 4: Modelagem (classificação)**

**k-NN (k vizinhos mais próximos):** para classificar uma flor nova, procura as **k flores mais parecidas** (menor distância) no treino e **vota**. Pontos importantes: **precisa de escala** (a distância depende das unidades), **k pequeno** gera fronteiras irregulares (*overfitting*) e **k grande** gera fronteiras suaves demais (*underfitting*).

**Árvore de decisão:** faz uma sequência de **perguntas "sim/não"** sobre as medidas, escolhendo a divisão que mais **reduz a impureza** (índice de **Gini**: 0 = nó puro). Gera **regras legíveis**. **Profundidade grande** decora o treino (*overfitting*).
**Célula 8.1**: k-NN: testando vários valores de *k*
```

## Questão 08
- **Origem:** Célula 89 (`markdown`)

```text
# Questão 08

**a)** Com k = 1, o vizinho mais próximo de cada flor de treino é **ela mesma** → acerto de 100 % no treino (decorou); na validação, cai para 0,900 → **overfitting**. O k-NN usa **distâncias**, então medidas com escala maior dominam o cálculo; por isso precisa padronizar. A árvore faz cortes **numa variável de cada vez** ("comp_petala ≤ 2,45"), e mudar a escala não muda a ordem dos valores – logo não precisa.

**b)** Raiz: Gini = 1 − (1/3² × 3) = 1 − 3 × (1/9) = **0,667**.
Filho esquerdo (30 setosas): Gini = 1 − 1² = **0**.
Filho direito (30 versicolor + 30 virginica): Gini = 1 − (0,5² + 0,5²) = **0,5**.
Ponderado = (30/90) × 0 + (60/90) × 0,5 = **0,333** (a impureza caiu pela metade).

**c)**
- (X) comp_petala 4,0 > 2,45; larg_petala 1,3 ≤ 1,65; comp_petala 4,0 ≤ 5,00 → **versicolor**
- (Y) 5,2 > 2,45; larg 1,5 ≤ 1,65; comp_petala 5,2 > 5,00; comp_sepala 6,5 > 6,15 → **virginica**
- (Z) 5,0 > 2,45; larg 1,9 > 1,65 → **virginica**

**d)** A árvore usa praticamente **só as pétalas** (0,516 + 0,468 = 98,4 %); `comp_sepala` entra num único corte fino (0,017) e `larg_sepala` não é usada (0). As medidas da pétala são as que separam as espécies – coerente com a EDA.
---
## Aula 9 · Modelos supervisionados IV: Random Forest

**Fase 4: Modelagem (conjuntos de árvores)**

Uma **Random Forest** (floresta aleatória) treina **muitas árvores** e combina as respostas por **votação** (classificação) ou **média** (regressão). A ideia, chamada ***bagging***, tem dois ingredientes de aleatoriedade:

1. Cada árvore treina com uma **amostra com reposição** (*bootstrap*) das flores.
2. Em cada divisão, a árvore só considera um **subconjunto sorteado de variáveis** (`max_features`).

```

## Questão 09
- **Origem:** Célula 97 (`markdown`)

```text
# Questão 09

**a)** Cada árvore é treinada com (1) uma **amostra bootstrap** das flores (sorteio com reposição) e (2) em cada divisão só um **subconjunto aleatório de medidas** é considerado. A floresta (200 árvores) decide por **votação**. Árvores sozinhas variam muito (média 0,911, de 0,767 a 0,967); ao combinar votos, os erros individuais se compensam e a floresta chega a 0,933 na validação, com menos variância.


**b)** OOB (*out-of-bag*) = acurácia de cada flor avaliada **só pelas árvores que não a viram** no bootstrap. É útil porque dá uma **estimativa de validação "de graça"**, sem separar dados extras. Cada bootstrap deixa de fora cerca de **1/e ≈ 36,8 %** das amostras (~1/3).



**c)** A **regressão linear**: desempenho praticamente igual (0,982 × 0,983), é mais **simples, rápida e interpretável** (coeficientes). Limitação da floresta de regressão citada: **ela não extrapola** – nunca prevê valores fora da faixa vista no treino.


**d)** Que a importância de `larg_petala` **muda muito de árvore para árvore**: como `larg_petala` e `comp_petala` são muito correlacionadas, elas se **substituem** – em árvores onde uma não foi sorteada, a outra assume. A importância individual é instável; o que é estável é que as **pétalas juntas** dominam.
**Célula 10.1**: SVM linear × RBF em dados que **não** são separáveis por uma reta

Usamos dados em forma de "duas luas" (`make_moons`, **sintéticos**) para enxergar o efeito do *kernel*.
# @title
# [10.1] SVM linear x RBF em duas luas (dados SINTÉTICOS)

Xm, ym = make_moons(n_samples=300, noise=0.15, random_state=SEED)
Xm_tr, Xm_va, ym_tr, ym_va = train_test_split(Xm, ym, test_size=0.3, stratify=ym, random_state=SEED)

fig, eixos = plt.subplots(1, 2, figsize=(11.5, 4.2))
linhas = []
for ax, kernel in zip(eixos, ['linear', 'rbf']):
```

## Questão 10
- **Origem:** Célula 104 (`markdown`)

```text
# Questão 10



**a)** C controla a **penalidade por erros no treino** (o compromisso entre margem larga e acertar o treino). **C pequeno** (0,1): margem larga, tolera erros, **muitos vetores de suporte (66)**, modelo simples demais (0,833/0,800 – underfitting). **C grande** (10, 100): margem estreita, **poucos vetores (20, 12)**, se ajusta mais ao treino (0,989); validação 0,967, mas com risco de overfitting se C crescer demais.

**b)** As luas têm uma **fronteira curva**; o kernel RBF cria fronteiras não lineares, o linear só traça uma reta. Mas são dados **artificiais**, criados para serem curvos – o resultado não se transfere; nas íris as classes são quase linearmente separáveis, e é preciso testar **nas próprias íris**.

**c)** A validação tem só **30 flores**: cada flor vale 0,033; diferenças de 0,900 a 0,967 são **1 ou 2 flores**, dentro do acaso da divisão. Usar **validação cruzada (de preferência repetida)** e comparar médias e desvios.

**d)** Fluxo: (1) carregar a base nova e ver o problema (178 vinhos, 13 medidas, 3 classes); (2) separar **treino/validação/teste estratificado** e guardar o teste "no cofre"; (3) calcular o **baseline** (0,389); (4) montar **pipelines** (pré-processamento + modelo) treinados só no treino; (5) comparar modelos na **validação**; (6) escolher (entre os empatados, o mais simples: regressão logística); (7) reajustar e avaliar **uma única vez no teste** → 0,972. É confiável porque o teste **nunca foi usado** para escolher nada, não houve vazamento (pipeline) e o ganho sobre o baseline é enorme.
---
## Aula 11 · Avaliação e validação I: métricas de classificação

**Fase 5: Avaliação**

A **matriz de confusão** cruza a classe **real** (linhas) com a **prevista** (colunas). Para **uma** classe de interesse (a "positiva"):

- **VP** (verdadeiro positivo): era da classe e o modelo acertou. **FN** (falso negativo): era da classe e o modelo **perdeu**.
- **FP** (falso positivo): não era da classe e o modelo apontou. **VN** (verdadeiro negativo): não era e o modelo não apontou.

| Métrica | Fórmula | Pergunta que responde |
|---|---|---|
| Acurácia | (VP + VN) / total | Quanto o modelo acerta no total? |
| Precisão | VP / (VP + FP) | Das flores que o modelo apontou como da classe, quantas eram mesmo? |
```

## Questão 11
- **Origem:** Célula 114 (`markdown`)

```text
# Questão 11


**a)** Versicolor: **VP = 9**; **FN = 1** (versicolor prevista como virginica); **FP = 1** (virginica prevista como versicolor); **VN = 30 − 9 − 1 − 1 = 19**.
Precisão = 9/(9+1) = **0,90**; Recall = 9/(9+1) = **0,90**; F1 = 2 × 0,9 × 0,9 / (0,9 + 0,9) = **0,90**.

**b)** Acurácia = (10 + 9 + 9) / 30 = 28/30 = **0,933**. **Média macro**: média simples das métricas de cada classe (todas pesam igual). **Média ponderada**: cada classe pesa pelo nº de exemplos (suporte). Aqui, como as classes têm 10 flores cada, as duas dão o mesmo valor; com classes desbalanceadas, a macro dá mais voz às classes pequenas.

**c)** A AUC mede a capacidade do modelo de **ordenar** os casos: a probabilidade de um exemplo positivo receber nota maior que um negativo (1 = ordena perfeitamente; 0,5 = acaso). Não depende de limiar porque a curva ROC é construída **percorrendo todos os limiares**.

**d)** Custo = 5 × FN + 1 × FP.
- Limiar 0,50: 5 × 2 + 1 × 1 = **11**
- Limiar 0,70: 5 × 6 + 1 × 0 = **30**
Limiar teórico = FP / (FP + FN) = 1 / (1 + 5) ≈ **0,167** (como perder uma virginica é caro, o limiar ideal é baixo).
---
## Aula 12 · Avaliação e validação II: métricas de regressão e validação cruzada

**Fase 5: Avaliação**

**Métricas de regressão** (em cm, a mesma unidade do alvo):

- **MAE** (erro absoluto médio): $\frac{1}{n}\sum |y - \hat{y}|$. Fácil de explicar: "erra, em média, X cm".
- **RMSE** (raiz do erro quadrático médio): $\sqrt{\frac{1}{n}\sum (y - \hat{y})^2}$. Pune mais os erros grandes.
- **R²**: fração da variação do alvo explicada pelo modelo (0 = prever a média; 1 = perfeito).

```

## Questão 12
- **Origem:** Célula 122 (`markdown`)

```text
# Questão 12


**a)** Erros: −0,161; 0,001; 0,028; −0,274; 0,012.
MAE = (0,161 + 0,001 + 0,028 + 0,274 + 0,012) / 5 = 0,476 / 5 = **0,095 cm**.
Quadrados: 0,02592 + 0,000001 + 0,00078 + 0,07508 + 0,00014 = 0,10193; /5 = 0,02039; RMSE = √0,02039 ≈ **0,143 cm**.
O RMSE é maior porque **eleva os erros ao quadrado**, pesando mais os erros grandes (o −0,274 domina).

**b)** R² = 0,982 → o modelo explica **98,2 % da variação** do comprimento da pétala em relação a só prever a média. Cálculo: **R² = 1 − SQres / SQtot**, onde SQres = Σ(real − previsto)² e SQtot = Σ(real − média)².

**c)** 0,833 = 25/30 e 1,000 = 30/30 → diferença de **5 flores** em 30, só por mudar o sorteio da divisão. Lição: **uma única divisão é instável**; use validação cruzada e relate média e desvio.

**d)** Mostra que a validação única **enganou**: ali o k-NN parecia melhor (0,967), mas na validação cruzada a logística é melhor em média (0,958 × 0,925). E os desvios (0,019–0,029) mostram a incerteza. Cada dobra tem **120 / 5 = 24 flores**.
---
## Aula 13 · *Overfitting*, *underfitting*, regularização e Laboratório de Avaliação e Comparação de Modelos

**Fase 5: Avaliação (fechamento) · AV2 prática**

- ***Underfitting*** (subajuste): o modelo é simples demais e erra **até no treino**.
- ***Overfitting*** (sobreajuste): o modelo **decora** o treino (nota altíssima) e **perde** em dados novos. Sinal clássico: grande **distância entre a nota de treino e a de validação**.
- **Regularização:** adiciona uma **penalidade** que desencoraja coeficientes grandes. **Ridge (L2)** encolhe todos os coeficientes; **Lasso (L1)** pode **zerar** alguns (seleção de variáveis). O hiperparâmetro **alpha** controla a força (na logística e na SVM, é o inverso: **C** pequeno = penalidade forte).
- **Busca em grade (*GridSearchCV*):** testa combinações de hiperparâmetros com validação cruzada.
- **Teste final:** aberto **uma única vez**, com o modelo já escolhido.
**Célula 13.1**: diagnóstico pela diferença **treino × validação** (árvore em problema difícil)

```

## Questão 13
- **Origem:** Célula 136 (`markdown`)

```text
# Questão 13

**a)** Profundidade 1: 0,633 − 0,617 = **0,016** → **underfitting** (erra até no treino, simples demais). Profundidade 6: 0,890 − 0,725 = **0,165** → **overfitting** (vai bem no treino e cai muito na validação).

**b)** As 20 colunas de ruído não têm relação com o alvo. O **Lasso zera** coeficientes inúteis (ficou com 9 ≠ 0) → validação 0,962. A linear usa os 23 coeficientes e se ajusta ao ruído (0,941); o Ridge com alpha = 10 **encolhe** tudo, mas não zera nada (23 ≠ 0) e encolheu demais (0,888). No projeto real **não existe esse ruído artificial**: as 3 medidas são informativas, então a vantagem do Lasso não se repete necessariamente – a demonstração foi montada para mostrar o efeito.

**c)** Regra "dentro de 1 desvio do melhor": 0,972 − 0,026 = **0,946**. A logística (0,958) ≥ 0,946 → está **empatada estatisticamente** com o SVM. Entre os empatados, escolhe-se o **mais simples** (complexidade 1): mais fácil de explicar, mais rápido e com menor risco de overfitting.

**d)** Margem: 0,933 − 0,930 = **0,003** (≈ 0,3 ponto percentual – 28 acertos de 30; com 1 erro a mais, 0,900, a meta falharia). O teste só pode ser aberto uma vez porque, se for usado para ajustar/escolher, ele **vira validação** e a estimativa fica otimista – perde-se a medida honesta do desempenho em dados novos.
---
## Aula 14 · Aprendizado não supervisionado I: agrupamento com K-Means

**Fase 4 (continuação): modelagem não supervisionada**

No **aprendizado não supervisionado** não há alvo: o algoritmo procura **estrutura** nos dados. O **agrupamento** (*clustering*) forma grupos de observações parecidas.

**K-Means** (com *k* definido por você):

1. Sorteia *k* **centroides** (centros) iniciais.
2. **Atribui** cada flor ao centroide **mais próximo**.
3. **Recalcula** cada centroide como a **média** das flores do seu grupo.
4. Repete 2 e 3 até os grupos pararem de mudar.

Ele minimiza a **inércia** (soma das distâncias quadradas até o centroide). Por usar distâncias, **precisa de escala**. O resultado depende da inicialização, por isso se usa `k-means++` e várias tentativas (`n_init`).

```

## Questão 14
- **Origem:** Célula 144 (`markdown`)

```text
# Questão 14

**a)** (1) Sorteia **k centroides** iniciais; (2) **atribui** cada flor ao centroide mais próximo; (3) **recalcula** cada centroide como a média das flores do grupo; (4) **repete** 2 e 3 até os grupos pararem de mudar (convergência).

**b)** Inércia = **soma das distâncias ao quadrado** de cada flor até o centroide do seu grupo (quanto menor, mais compactos os grupos). Padronizou-se porque o K-Means usa **distâncias**: sem padronizar, medidas com escala/variância maiores dominariam o agrupamento.

**c)** Com "random", os centroides iniciais podem cair em lugares ruins (ex.: dois no mesmo grupo) e o algoritmo para num **mínimo local** ruim (192,037). O k-means++ espalha os centroides iniciais e evita isso. Regra prática: usar **`k-means++` com várias tentativas (`n_init`, ex.: 10)** e ficar com a de menor inércia.

**d)** ARI (índice de Rand ajustado) mede a **concordância entre os grupos e as espécies**, descontando o acaso: **1 = concordância perfeita**, **≈ 0 = igual ao acaso**. A espécie só é usada no final porque o agrupamento é **não supervisionado** – usá-la no treino seria trapaça (vazamento); ela serve apenas para **conferir**, e em projetos reais nem existe.
---
## Aula 15 · K-Means II: escolha de *k*, interpretação e rótulos dos clusters

**Como escolher *k*?** Não existe resposta única. Usamos **indicadores** e o **bom senso**:

| Indicador | O que mede | Melhor |
|---|---|---|
| **Inércia** (método do cotovelo) | quão compactos são os grupos | menor, mas **sempre cai** com *k* maior: procure o "cotovelo" |
| **Silhueta** (−1 a 1) | quão bem cada flor se encaixa no seu grupo vs. o vizinho | **maior** |
| **Calinski-Harabasz** | separação entre grupos ÷ dispersão dentro dos grupos | **maior** |
| **Davies-Bouldin** | semelhança média entre cada grupo e o mais parecido com ele | **menor** |

Depois de escolher *k*, **descreva cada grupo** pelas médias das medidas. **Cuidado:** o rótulo (nome) de um grupo é **interpretação humana**, não uma verdade do algoritmo.
**Célula 15.1**: escolha de *k*: inércia, silhueta, Calinski-Harabasz e Davies-Bouldin
# @title
# [15.1] Escolha de k: quatro indicadores para k de 2 a 8
```

## Questão 15
- **Origem:** Célula 152 (`markdown`)

```text
# Questão 15

**a)** A silhueta aponta **k = 2** (0,580, a maior; o Davies-Bouldin também, 0,598, o menor). O notebook escolheu **k = 3** pelo **conhecimento do domínio** (há 3 espécies e o botânico quer 3 perfis). Lição: os indicadores orientam, mas a escolha final combina números e **bom senso do especialista**; os dados mostram naturalmente 2 blocos porque versicolor e virginica se sobrepõem.

**b)** Pureza = (50 + 39 + 36) / 150 = 125 / 150 = **0,833** (83,3 %).

**c)** k 2→3: 223,732 − 140,966 = **82,766** (−37 %). k 3→4: 140,966 − 114,618 = **26,348** (−18,7 %). A inércia **sempre diminui** quando k aumenta (com k = 150 seria 0), então sozinha favorece sempre mais grupos; usa-se o "cotovelo" junto com outros indicadores.

**d)** Sem padronizar, as **pétalas** (variação grande em cm) dominam a distância – e elas são justamente as que separam as espécies. Ao padronizar, todas pesam igual, inclusive `larg_sepala`, que quase não separa as espécies; isso "dilui" a informação útil e o ARI caiu. Cuidado geral: **padronizar não é automático/sempre melhor** – é uma decisão que deve ser testada e justificada pelo problema.
---
## Aula 16 · Agrupamento hierárquico, DBSCAN e comparação com K-Means

**Agrupamento hierárquico (aglomerativo):** começa com cada flor sozinha e **funde os pares mais próximos**, passo a passo, formando uma árvore, o **dendrograma**. Um **corte horizontal** define os grupos. A **ligação** (*linkage*) define a distância entre grupos: ***single*** (vizinhos mais próximos; forma "correntes"), ***complete*** (mais distantes), ***average*** (média) e ***ward*** (minimiza o aumento da variância; costuma dar grupos compactos).

**DBSCAN:** agrupa por **densidade**. Dois parâmetros: **`eps`** (raio da vizinhança) e **`min_samples`** (mínimo de vizinhos para um ponto ser "central"). Pontos que não pertencem a nenhuma região densa recebem o rótulo **−1 (ruído)**. **Não precisa definir *k*** e acha formas irregulares, mas é sensível ao `eps` e sofre com densidades muito diferentes.
**Célula 16.1**: hierárquico: dendrograma e comparação dos critérios de ligação
# @title
# [16.1] Hierárquico: dendrograma (ward) e comparação de critérios de ligação (3 grupos)

Lw = linkage(Z, method='ward')                                           # matriz de fusões (dados padronizados)
fig, ax = plt.subplots(figsize=(11, 4.3))
dendrogram(Lw, truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=8, color_threshold=Lw[-3, 2] + 0.01, above_threshold_color=CINZA, ax=ax)
ax.axhline(Lw[-3, 2] + 0.01, color=VERMELHO, ls='--', label='corte em 3 grupos'); ax.legend()
ax.set_xlabel('flores (cada folha agrupa várias flores; o número é o tamanho do grupo)'); ax.set_ylabel('distância de fusão (ward)')
ax.set_title('Figura 16.1: dendrograma (ward, 30 últimas fusões). Cortar mais embaixo = mais grupos')
```

## Questão 16
- **Origem:** Célula 162 (`markdown`)

```text
# Questão 16

**a)** A ligação "single" fez 100 / 49 / 1: separou o bloco da setosa (bem afastado) do resto e um ponto isolado – grupos bem separados dão silhueta alta, mas **na prática é inútil** (um grupo gigante e um grupo de 1 flor; versicolor e virginica misturadas). O dendrograma mostra o **efeito de encadeamento**: os pontos vão sendo agregados um a um a um grande grupo, sem ramos equilibrados (ao contrário do ward).

**b)** `eps` = **raio** da vizinhança de cada ponto; `min_samples` = **nº mínimo de pontos** dentro desse raio para o ponto ser "núcleo" de um grupo. eps = 0,3 foi rejeitado porque deixou **120 ruídos (80 %)**. eps = 0,7: 8 / 150 = **5,3 % de ruído** (≤ 10 %) e **2 grupos** (≥ 2) → atende à regra.

**c)** O K-Means assume grupos **compactos e "redondos"** em volta de um centroide e divide o espaço com fronteiras retas, cortando as luas e os círculos ao meio (ARI ≈ 0). O DBSCAN agrupa por **densidade**, seguindo cadeias de pontos próximos de **qualquer formato** → recupera exatamente os grupos (ARI 1,000).

**d)** Para "três espécies": **K-Means (k = 3)** – maior ARI com as espécies (0,620; ward fica perto, 0,615), grupos equilibrados e centroides fáceis de explicar. Para a "estrutura natural": **DBSCAN (eps = 0,7)** – encontra 2 grupos (setosa × versicolor+virginica) com a maior silhueta (0,610) e aponta 8 flores atípicas como ruído.
---
## Aula 17 · Redução de dimensionalidade: PCA e t-SNE

**Por que reduzir dimensões?** Para **visualizar** dados com muitas colunas, **resumir** variáveis correlacionadas e, às vezes, **acelerar** modelos.

**PCA (Análise de Componentes Principais):** técnica **linear**. Cria **novos eixos** (componentes principais), combinações das medidas originais, ordenados pela **variância** que explicam: o 1º componente captura o máximo de variação, o 2º captura o máximo do que sobrou, e assim por diante. Os componentes são **perpendiculares** entre si. **Exige padronização.** As **cargas** (*loadings*) mostram o peso de cada medida em cada componente.

**t-SNE:** técnica **não linear** só para **visualização**. Preserva **vizinhanças locais** (quem é vizinho de quem). Cuidados: o resultado muda com a **semente** e com a **perplexity**, e **as distâncias entre grupos e o tamanho dos grupos no gráfico NÃO devem ser interpretados literalmente**.
**Célula 17.1**: PCA nas quatro medidas padronizadas
# @title
# [17.1] PCA em todas as medidas padronizadas (Z): variância explicada e cargas

pca = PCA(random_state=SEED).fit(Z)
nomes_pc = [f'PC{i + 1}' for i in range(4)]
var = pca.explained_variance_ratio_
mostrar(pd.DataFrame({'Componente': nomes_pc, 'Variância explicada (%)': var * 100, 'Acumulada (%)': np.cumsum(var) * 100,
```

## Questão 17
- **Origem:** Célula 172 (`markdown`)

```text
# Questão 17

**a)** **3 componentes** (99,48 % acumulado; com 2 seriam 95,80 %). Ao resumir em 2, perde-se **4,2 %** da variância (detalhes finos, como parte da diferença entre versicolor e virginica) e os eixos deixam de ser medidas diretas (são combinações).

**b)** **PC1** (72,8 %): cargas positivas e grandes em comp_petala (0,581), larg_petala (0,566) e comp_sepala (0,522) e negativa em larg_sepala (−0,263) → representa o **"tamanho geral da flor/das pétalas"**; é o eixo que separa as espécies. **PC2** (23,0 %): dominado por **larg_sepala (0,926)** e um pouco comp_sepala → representa a **"largura/tamanho da sépala"**, quase independente das pétalas.

**c)** Cuidados: (1) rodar com **várias perplexities e sementes** (o resultado muda); (2) **não medir distâncias/tamanhos entre grupos** no gráfico; (3) **não usar o t-SNE como entrada de modelos** (é só para visualização). **Não é suficiente**: a diferença 0,990 × 0,987 × 0,981 é muito pequena e pode mudar com a semente; deve-se verificar se a imagem é estável em várias configurações.

**d)** Em 2 dimensões o ponto mais distante está ~290 vezes mais longe que o mais próximo; em 1.000 dimensões, só ~16 % mais longe – **todas as distâncias ficam quase iguais**. "Vizinho mais próximo" perde o sentido, e métodos baseados em distância (**k-NN, K-Means, DBSCAN, SVM RBF**) pioram; por isso, com muitas variáveis, faz-se seleção de variáveis ou PCA antes.
---
## Aula 18 · Boas práticas, reprodutibilidade, Git/GitHub e interpretabilidade

**Fase 6: Comunicação e entrega (parte 1)**

Um projeto de ML só é confiável se **outra pessoa conseguir repeti-lo**. Boas práticas:

- **Semente fixa** (`random_state`) em tudo que sorteia.
- **Registrar as versões** das bibliotecas (`requirements.txt`).
- **Salvar** o modelo e a configuração (`joblib`, JSON).
- **Documentar** (`README.md`): o que é, como rodar, o que cada arquivo faz, limitações.
- **Versionar** com **Git/GitHub**: histórico de mudanças com mensagens claras.
- **Citar a fonte e a versão dos dados** (Aula 3) e **não vazar** dados de teste.

**Interpretabilidade:** explicar **por que** o modelo decide. Ferramentas: **coeficientes** (modelos lineares), **importância por impureza** (árvores), **importância por permutação** (qualquer modelo: embaralha uma coluna e vê o quanto o desempenho piora) e **gráficos de dependência parcial (PDP)**.
**Célula 18.1**: a semente e a reprodutibilidade
```

## Questão 18
- **Origem:** Célula 186 (`markdown`)

```text
# Questão 18

**a)** Sem semente: **2 valores distintos** (0,933 e 0,900). Com semente 42: **1 valor** (0,933 em todas). Fixar a semente é indispensável porque o algoritmo tem partes aleatórias (bootstrap, sorteio de medidas); sem ela, ninguém (nem você) consegue **repetir e conferir** o mesmo número.

**b)** Pasta `entrega_projeto_iris/`:
1. `README.md` – documentação do projeto;
2. `iris.csv` – os dados usados;
3. `metricas.json` – números do teste;
4. `modelo_classificacao.joblib` – modelo de classificação salvo (pipeline);
5. `modelo_regressao.joblib` – modelo de regressão salvo;
6. `requirements.txt` – versões das bibliotecas.
`.gitignore`: ex. `__pycache__/`, `.ipynb_checkpoints/` ou `*.joblib` grandes. Nunca subir: **dados pessoais** (e senhas/chaves de acesso).

**c)** **Concordam no principal**: as duas medidas da pétala são as mais importantes nos três métodos (larg_petala 1º, comp_petala 2º). **Discordam nas sépalas**: logística e floresta põem comp_sepala acima de larg_sepala; a permutação inverte (0,071 × 0,061). Podem discordar porque medem coisas diferentes (coeficiente de um modelo linear; impureza dentro da floresta, que divide crédito entre medidas correlacionadas; queda real de acurácia na validação). Importância diz **como o modelo usa a medida**, não que ela **causa** a espécie na natureza.

**d)** Acurácia = (40 + 38 + 37) / 120 = 115 / 120 = **0,958**. Recall: setosa 40/40 = **1,000**; versicolor 38/40 = **0,950**; virginica 37/40 = **0,925**. Os 5 erros estão todos na confusão **versicolor ↔ virginica** (sobreposição vista na EDA). O projeto deve **analisar e documentar** esses casos, declará-los como limitação e encaminhar os casos de baixa confiança a um especialista (ver Questão 19).
---
## Aula 19 · Comunicação de resultados: relatório, resumo e ensaio

**Fase 6: Comunicação e entrega (parte 2) · Avaliação AV3 (em equipe)**

Comunicar bem é parte do trabalho técnico. Princípios:

- **Comece pela conclusão**, depois mostre as evidências.
- **Um gráfico, uma mensagem**: título que diz o que ver.
```

## Questão 19
- **Origem:** Célula 196 (`markdown`)

```text
# Questão 19

**a)** Flores: 3 + 25 + 44 + 48 = **120**. Acertos: 1 + 22 + 44 + 48 = **115**. Erros: **5**. Acurácia = 115/120 = **0,958**. Erros: **2 na faixa < 0,60** e **3 na faixa 0,60–0,80**; nenhum erro com confiança ≥ 0,80.

**b)** Encaminhadas: 3 + 25 = **28 flores (23,3 %)**. A regra captura **os 5 erros (100 %)**. Custo: o botânico precisa revisar 28 flores, das quais 23 o modelo já tinha acertado (trabalho manual, tempo); em troca, as 92 flores restantes (76,7 %) ficam com 100 % de acerto.

**c)** Exemplo (≤ 5 linhas):
"Medimos 150 flores de íris e treinamos um modelo que identifica a espécie a partir de 4 medidas da flor.
Em 30 flores que o modelo nunca tinha visto, ele acertou 93,3 % (28 de 30).
Como o teste é pequeno, o acerto real deve ficar entre 83 % e 100 %.
Os poucos erros acontecem entre duas espécies muito parecidas (versicolor e virginica).
Recomendamos usar o modelo como apoio e enviar ao botânico os casos em que ele está pouco confiante."

**d)** Nota = (soma das notas / soma máxima) × 10 = (4 + 3 + 3 + 4) / (4 × 4) × 10 = 14/16 × 10 = **8,75**.
---
## Aula 20 · Apresentações finais, devolutiva e encerramento

**Fase 6: Apresentação final · Avaliação AV3 (continuação)**

Cada equipe apresenta por **10 minutos**, seguidos de **5 minutos de perguntas**. Quem assiste anota **uma pergunta** e **um ponto forte** e avalia pela **rubrica**. No fim: **devolutiva coletiva**, **autoavaliação individual**, **avaliação entre pares**, **avaliação do componente** e a **roda final**: *o que levo de Machine Learning para a minha vida profissional?*
**Célula 20.1**: roteiro de 10 minutos e preparação para as perguntas
# @title
# [20.1] Roteiro da apresentação (10 min) e perguntas prováveis

roteiro = pd.DataFrame({
```

## Questão 20
- **Origem:** Célula 211 (`markdown`)

```text
# Questão 20

**a)** Nota = Σ (nota/4) × peso:
- Domínio técnico: 3/4 × 2,5 = 1,875
- Clareza: 4/4 × 2,0 = 2,000
- Tempo: 4/4 × 1,5 = 1,500
- Visuais: 3/4 × 1,5 = 1,125
- Perguntas: 2/4 × 1,5 = 0,750
- Equipe: 4/4 × 1,0 = 1,000
**Total = 8,25**

**b)** 1,0 + 1,5 + 2,0 + 2,0 + 1,5 + 1,5 + 0,5 = **10,0 min**. Se estourar 1 min, encurtaria o bloco **"Grupos naturais (não supervisionado)"** (1,5 → 0,5 min): é complementar ao objetivo principal (classificar a espécie), enquanto problema, método, resultados no teste e limitações são essenciais para a decisão.

**c)** **Sim**, todas foram atingidas, mas no limite. A mais frágil é o **menor recall por espécie = 0,900, exatamente igual à meta (margem zero)** – um único erro a mais numa espécie a derrubaria (a acurácia 0,933 também tem margem de só 0,003). A equipe deve declarar: "as metas foram atingidas **no limite**; o teste tem só 30 flores, o intervalo de confiança vai de 83 % a 100 %, e o resultado precisa ser confirmado com mais dados."

**d)** "Na validação cruzada repetida (5 × 3, 120 flores), o SVM teve 0,972 ± 0,026 e a regressão logística 0,958 ± 0,031. A diferença (0,014) é **menor que um desvio-padrão**: o limite é 0,972 − 0,026 = 0,946, e a logística está acima dele, ou seja, estão **empatados estatisticamente**. Entre os empatados escolhemos o **mais simples** (complexidade 1 contra 5 do SVM): é mais fácil de explicar, mais rápido, dá probabilidades e coeficientes interpretáveis, e tem menos risco de overfitting. No teste, ele confirmou a meta (0,933)."
```


# Questão 04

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
# @title
# [5.1] Define as entradas, os alvos e divide a base em treino, validação e teste (estratificado)

df = df_bruto.copy()                                              # base ORIGINAL (sem defeitos artificiais) para o restante do curso

# CLASSIFICAÇÃO: entradas = 4 medidas; alvo = espécie
X_c, y_c = df[FEATS], df['especie']
# REGRESSÃO: entradas = 3 medidas + espécie (categórica); alvo = comprimento da pétala
FEATS_R_NUM = ['comp_sepala', 'larg_sepala', 'larg_petala']
FEATS_R_CAT = ['especie']
X_r, y_r = df[FEATS_R_NUM + FEATS_R_CAT], df['comp_petala']

# Passo 1: separa 20% para o TESTE (30 flores) e o guarda "no cofre"
idx_dev, idx_te = train_test_split(df.index, test_size=0.20, stratify=df['especie'], random_state=SEED)
# Passo 2: do restante (120 flores), separa 25% para a VALIDAÇÃO (30 flores) -> sobram 90 para o TREINO
idx_tr, idx_va = train_test_split(idx_dev, test_size=0.25, stratify=df.loc[idx_dev, 'especie'], random_state=SEED)

Xc_tr, Xc_va, Xc_te = X_c.loc[idx_tr], X_c.loc[idx_va], X_c.loc[idx_te]
yc_tr, yc_va, yc_te = y_c.loc[idx_tr], y_c.loc[idx_va], y_c.loc[idx_te]
Xr_tr, Xr_va, Xr_te = X_r.loc[idx_tr], X_r.loc[idx_va], X_r.loc[idx_te]
yr_tr, yr_va, yr_te = y_r.loc[idx_tr], y_r.loc[idx_va], y_r.loc[idx_te]

divisao = pd.DataFrame({'Conjunto': ['Treino', 'Validação', 'Teste (no cofre)'],
                        'Flores': [len(idx_tr), len(idx_va), len(idx_te)],
                        'setosa': [(yc_tr == 'setosa').sum(), (yc_va == 'setosa').sum(), (yc_te == 'setosa').sum()],
                        'versicolor': [(yc_tr == 'versicolor').sum(), (yc_va == 'versicolor').sum(), (yc_te == 'versicolor').sum()],
                        'virginica': [(yc_tr == 'virginica').sum(), (yc_va == 'virginica').sum(), (yc_te == 'virginica').sum()]})
mostrar(divisao, 'Tabela 5.1: tamanho de cada conjunto e flores por espécie')
print('O conjunto de TESTE só será aberto na Aula 13. Até lá, toda escolha usa o treino e a validação.')
**Célula 5.2**: o efeito dos escalonadores

Observe como as quatro medidas têm **escalas diferentes** (o desvio de `comp_petala` é mais que o dobro do de `larg_sepala`). Cada escalonador aprende seus parâmetros **só com o treino**.
# @title
# [5.2] Efeito dos escalonadores (ajustados SÓ no treino)

escala = []
for nome, esc in [('Original', None), ('Padronização (média 0, desvio 1)', StandardScaler()),
                  ('Min-Max (0 a 1)', MinMaxScaler()), ('Robusto (mediana 0, IQR 1)', RobustScaler())]:
    base = Xc_tr.copy() if esc is None else pd.DataFrame(esc.fit_transform(Xc_tr), columns=FEATS)   # fit SÓ no treino
    for col in FEATS:
        escala.append({'Escalonador': nome, 'Medida': col, 'Média': base[col].mean(), 'Desvio': base[col].std(),
                       'Mínimo': base[col].min(), 'Máximo': base[col].max()})
tab_esc = pd.DataFrame(escala)
mostrar(tab_esc[tab_esc['Medida'].isin(['comp_petala', 'larg_sepala'])].reset_index(drop=True),
        'Tabela 5.2: duas medidas de escalas diferentes antes e depois de cada escalonador (treino)', casas=2)

# Verificação visual: a escala muda, a FORMA da distribuição não muda
fig, eixos = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (titulo, esc) in zip(eixos, [('Original (cm)', None), ('Padronizada', StandardScaler()), ('Min-Max', MinMaxScaler())]):
    dados = Xc_tr.values if esc is None else esc.fit_transform(Xc_tr)
    for j, col in enumerate(FEATS):
        ax.hist(dados[:, j], bins=14, alpha=0.5, label=col, color=CORES[j])
    ax.set_title(titulo)
eixos[0].legend(fontsize=8)
fig.suptitle('Figura 5.1: as quatro medidas antes e depois do escalonamento (a forma é a mesma, a escala muda)', fontweight='bold')
plt.tight_layout(); plt.show()
**Célula 5.3**: codificação de categorias

A espécie não tem ordem natural: usamos ***one-hot***. Para mostrar o **código ordinal**, criamos (só aqui, e **artificialmente**) uma coluna `porte_petala` com ordem (curta < média < longa).
# @title
# [5.3] One-hot (sem ordem) e ordinal (com ordem) em 6 flores de exemplo

amostra = df.sample(6, random_state=SEED)[['comp_petala', 'especie']].copy()
# Coluna ARTIFICIAL com ordem: porte da pétala por faixas de comprimento (< 2 cm, 2 a 5 cm, > 5 cm)
amostra['porte_petala'] = pd.cut(amostra['comp_petala'], [0, 2, 5, 99], labels=['curta', 'média', 'longa']).astype(str)

# One-hot: uma coluna 0/1 por espécie (drop='first' tira uma coluna redundante e evita a "armadilha da variável fictícia")
ohe = OneHotEncoder(drop='first', sparse_output=False).fit(df[['especie']])
um_a_um = pd.DataFrame(ohe.transform(amostra[['especie']]), columns=[f'especie_{c}' for c in ohe.categories_[0][1:]], index=amostra.index)

# Ordinal: a ORDEM é informada por nós
ordi = OrdinalEncoder(categories=[['curta', 'média', 'longa']]).fit(amostra[['porte_petala']])
amostra['porte_codigo'] = ordi.transform(amostra[['porte_petala']]).ravel()

tab_cod = pd.concat([amostra[['comp_petala', 'especie']], um_a_um, amostra[['porte_petala', 'porte_codigo']]], axis=1).reset_index(drop=True)
mostrar(tab_cod, 'Tabela 5.3: one-hot da espécie (colunas 0/1) e código ordinal do porte (0 curta, 1 média, 2 longa)', casas=1)
print('Com 3 espécies e drop="first", bastam 2 colunas: setosa fica com 0 nas duas (é a "categoria de referência").')
print('Nunca use códigos 0, 1, 2 para espécies SEM ordem: o modelo entenderia que virginica (2) é "maior" que setosa (0).')
**Célula 5.4**: o `ColumnTransformer` e o *pipeline* sem vazamento
# @title
# [5.4] ColumnTransformer: monta o pré-processamento e aprende SÓ com o treino

# Pré-processamento da REGRESSÃO: numéricas -> imputa mediana + padroniza; categórica -> imputa mais frequente + one-hot.
# (A base original não tem faltantes: o imputador fica "de prontidão" e é útil se os dados tiverem NaN.)
pre_reg = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('esc', StandardScaler())]), FEATS_R_NUM),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(drop='first', sparse_output=False))]), FEATS_R_CAT)])
pre_reg.fit(Xr_tr)                                                # aprende SÓ com o treino
nomes_saida = list(pre_reg.get_feature_names_out())               # nomes das colunas depois da transformação

Xt = pd.DataFrame(pre_reg.transform(Xr_va), columns=nomes_saida)  # aplica na VALIDAÇÃO com o que aprendeu no treino
mostrar(Xt.head(6), 'Tabela 5.4: seis flores da validação depois do pré-processamento da regressão', casas=2)

params = pd.DataFrame({'Medida': FEATS_R_NUM, 'Mediana (imputação)': pre_reg.named_transformers_['num']['imp'].statistics_,
                       'Média (escala)': pre_reg.named_transformers_['num']['esc'].mean_,
                       'Desvio (escala)': pre_reg.named_transformers_['num']['esc'].scale_})
mostrar(params, 'Tabela 5.5: valores aprendidos SÓ no treino e reaplicados à validação, ao teste e a dados novos', casas=3)

# Pré-processamento da CLASSIFICAÇÃO: só números (padronização)
pre_clf = ColumnTransformer([('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('esc', StandardScaler())]), FEATS)])

# PROVA de que o pipeline funciona com dados reais ruins: usa a cópia com defeitos artificiais (Aula 4).
sujo_ok = limpo.copy()                                            # 'limpo' tem NaN nas células estragadas
modelo_prova = Pipeline([('pre', pre_clf), ('modelo', LogisticRegression(max_iter=500, random_state=SEED))])
ac_limpa = accuracy_score(yc_va, modelo_prova.fit(Xc_tr, yc_tr).predict(Xc_va))
ac_suja = accuracy_score(sujo_ok.loc[idx_va, 'especie'],
                         modelo_prova.fit(sujo_ok.loc[idx_tr, FEATS], sujo_ok.loc[idx_tr, 'especie']).predict(sujo_ok.loc[idx_va, FEATS]))
mostrar(pd.DataFrame({'Dados de treino e validação': ['Base original', 'Cópia com 14 células estragadas (imputadas pela mediana no pipeline)'],
                      'Acurácia na validação (regressão logística)': [ac_limpa, ac_suja]}),
        'Tabela 5.6: o pipeline absorve os defeitos artificiais (a queda, se houver, mede o custo da má qualidade)')
**Célula 5.5**: *baselines*: o que se consegue "sem aprender nada"

Todo projeto começa por um **baseline**. Se um modelo sofisticado não supera o baseline, ele **não agrega valor**. Também criamos aqui o **registro de experimentos**, que será preenchido ao longo do curso.
# @title
# [5.5] Baselines e registro de experimentos

EXPERIMENTOS = []                     # lista que guardará todos os experimentos do curso (usada na Aula 20)

def registrar(aula, problema, modelo, metrica, valor, conjunto='Validação'):
    """Guarda um resultado na lista de experimentos."""
    EXPERIMENTOS.append({'Aula': aula, 'Problema': problema, 'Modelo': modelo, 'Métrica': metrica, 'Conjunto': conjunto, 'Valor': round(float(valor), 3)})

# --- CLASSIFICAÇÃO ---
base_mf = DummyClassifier(strategy='most_frequent').fit(Xc_tr, yc_tr)       # sempre a espécie mais frequente
base_est = DummyClassifier(strategy='stratified', random_state=SEED).fit(Xc_tr, yc_tr)  # sorteia respeitando as proporções
linhas = []
for nome, b in [('Sempre a mesma espécie', base_mf), ('Sorteio proporcional', base_est)]:
    p = b.predict(Xc_va)
    linhas.append({'Baseline': nome, 'Acurácia': accuracy_score(yc_va, p), 'Recall macro': recall_score(yc_va, p, average='macro', zero_division=0),
                   'F1 macro': f1_score(yc_va, p, average='macro', zero_division=0)})
    registrar(5, 'Classificação', 'Baseline: ' + nome, 'Acurácia', accuracy_score(yc_va, p))
mostrar(pd.DataFrame(linhas), 'Tabela 5.7: baselines da classificação na validação (30 flores)')

# --- REGRESSÃO ---
base_r = Pipeline([('pre', pre_reg), ('modelo', DummyRegressor(strategy='mean'))]).fit(Xr_tr, yr_tr)
pr = base_r.predict(Xr_va)
mostrar(pd.DataFrame([{'Baseline': 'Sempre a média do treino', **metricas_reg(yr_va, pr)}]), 'Tabela 5.8: baseline da regressão na validação')
registrar(5, 'Regressão', 'Baseline: média do treino', 'R²', r2_score(yr_va, pr))
print(f'Meta do projeto: acurácia >= {br(META_ACC, 2)}, recall >= {br(META_RECALL_MIN, 2)} em cada espécie, R² >= {br(META_R2, 2)}. O baseline fica longe, como esperado.')
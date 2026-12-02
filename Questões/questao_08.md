# Questão 08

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

Resultado: as árvores erram em lugares diferentes e os erros se **compensam**: a floresta tem menos variância (menos *overfitting*) do que uma árvore sozinha. As flores que ficaram **fora** da amostra de cada árvore formam o **OOB** (*out-of-bag*), uma avaliação "de graça" sem separar um conjunto.
**Célula 9.1**: Random Forest: varredura de `n_estimators` e `min_samples_leaf`
# @title
# [9.1] Random Forest: varredura do número de árvores e do tamanho mínimo das folhas

linhas = []
for n in [1, 5, 10, 25, 50, 100, 200, 300]:
    rf_n = RandomForestClassifier(n_estimators=n, oob_score=True, random_state=SEED, n_jobs=-1).fit(Xc_tr, yc_tr)
    oob = rf_n.oob_score_ if n >= 10 else np.nan                       # com poucas árvores, algumas flores nunca ficam "fora"
    linhas.append({'Nº de árvores': n, 'Acurácia treino': rf_n.score(Xc_tr, yc_tr), 'Acurácia OOB': oob, 'Acurácia validação': rf_n.score(Xc_va, yc_va)})
mostrar(pd.DataFrame(linhas), 'Tabela 9.1: efeito do número de árvores (a floresta estabiliza com poucas centenas)')

linhas = []
for leaf in [1, 2, 3, 5, 8, 12]:
    rf_l = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, oob_score=True, random_state=SEED, n_jobs=-1).fit(Xc_tr, yc_tr)
    linhas.append({'min_samples_leaf': leaf, 'Acurácia treino': rf_l.score(Xc_tr, yc_tr), 'Acurácia OOB': rf_l.oob_score_, 'Acurácia validação': rf_l.score(Xc_va, yc_va)})
varre_leaf = pd.DataFrame(linhas)
mostrar(varre_leaf, 'Tabela 9.2: efeito do tamanho mínimo das folhas (200 árvores)')

melhor = varre_leaf['Acurácia validação'].max()
BEST_LEAF = int(varre_leaf.loc[varre_leaf['Acurácia validação'] == melhor, 'min_samples_leaf'].max())   # empate: folhas maiores (modelo mais simples)
print(f'Escolhido min_samples_leaf = {BEST_LEAF} (maior valor entre os empatados na validação), com 200 árvores.')
**Célula 9.2**: a floresta escolhida: métricas, OOB, árvore sozinha × floresta e importância das medidas
# @title
# [9.2] Random Forest escolhida: métricas, OOB, comparação com árvores individuais e importância

rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=BEST_LEAF, oob_score=True, random_state=SEED, n_jobs=-1).fit(Xc_tr, yc_tr)
pred_rf = rf.predict(Xc_va)
mostrar(pd.DataFrame([{'Modelo': 'Random Forest (200 árvores)', 'Acurácia OOB (só treino)': rf.oob_score_, **metricas_clf(yc_va, pred_rf)}]),
        'Tabela 9.3: Random Forest na validação, com a estimativa OOB (feita sem usar a validação)')
registrar(9, 'Classificação', 'Random Forest', 'Acurácia', accuracy_score(yc_va, pred_rf))
registrar(9, 'Classificação', 'Random Forest', 'F1 macro', f1_score(yc_va, pred_rf, average='macro'))

# Árvore sozinha x floresta: 100 árvores treinadas em amostras bootstrap diferentes
rng_b = np.random.default_rng(SEED)
acc_arvores = []
for _ in range(100):
    amostra = rng_b.integers(0, len(Xc_tr), len(Xc_tr))               # sorteio COM reposição
    a = DecisionTreeClassifier(random_state=int(rng_b.integers(0, 10**6))).fit(Xc_tr.iloc[amostra], yc_tr.iloc[amostra])
    acc_arvores.append(a.score(Xc_va, yc_va))
mostrar(pd.DataFrame({'Modelo': ['Árvore sozinha (100 amostras bootstrap): média', 'Árvore sozinha: pior', 'Árvore sozinha: melhor', 'Floresta de 200 árvores'],
                      'Acurácia na validação': [np.mean(acc_arvores), np.min(acc_arvores), np.max(acc_arvores), rf.score(Xc_va, yc_va)]}),
        'Tabela 9.4: uma árvore varia muito conforme a amostra; a floresta é estável', casas=3)

# Importância das medidas (média das árvores) com a variação entre árvores
imp_media = rf.feature_importances_
imp_dp = np.std([t.feature_importances_ for t in rf.estimators_], axis=0)
imp_rf = pd.DataFrame({'Medida': FEATS, 'Importância média': imp_media, 'Desvio entre árvores': imp_dp}).sort_values('Importância média', ascending=False).reset_index(drop=True)
mostrar(imp_rf, 'Tabela 9.5: importância das medidas na Random Forest (soma das médias = 1)')
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(imp_rf['Medida'][::-1], imp_rf['Importância média'][::-1], xerr=imp_rf['Desvio entre árvores'][::-1], color=AZUL, alpha=0.85)
ax.set_xlabel('importância (por impureza)'); ax.set_title('Figura 9.1: as medidas da pétala dominam')
plt.tight_layout(); plt.show()
**Célula 9.3**: Random Forest de **regressão** × regressão linear
# @title
# [9.3] Random Forest de regressão: prevê o comprimento da pétala

rf_reg = Pipeline([('pre', pre_reg), ('rf', RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1))]).fit(Xr_tr, yr_tr)
p_rf_reg = rf_reg.predict(Xr_va)
mostrar(pd.DataFrame([{'Modelo': 'Baseline: média do treino', **metricas_reg(yr_va, pr)},
                      {'Modelo': 'Regressão linear (modelo 3, Aula 6)', **metricas_reg(yr_va, p3)},
                      {'Modelo': 'Random Forest de regressão', **metricas_reg(yr_va, p_rf_reg)}]),
        'Tabela 9.6: regressão linear x Random Forest na validação')
registrar(9, 'Regressão', 'Random Forest de regressão', 'R²', r2_score(yr_va, p_rf_reg))
print('Com poucas medidas e relações aproximadamente lineares, a regressão linear costuma competir bem com a floresta (e é mais simples de explicar).')
print('A floresta não extrapola: nunca prevê um valor fora da faixa vista no treino.')
# Questão 12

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

Com as quatro medidas, as íris são fáceis demais para mostrar *overfitting*. Para enxergá-lo, usamos **só as duas medidas de sépala**, que misturam as espécies. Os resultados vêm da **validação cruzada** (média das 5 dobras, com faixa de ±1 desvio-padrão).
# @title
# [13.1] Overfitting x underfitting: curva de validação da árvore (só sépalas) e curvas de aprendizado

SEP = ['comp_sepala', 'larg_sepala']                                  # só as sépalas: problema mais difícil
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
profs = list(range(1, 13))
tr_sc, va_sc = validation_curve(DecisionTreeClassifier(random_state=SEED), Xc_dev[SEP], yc_dev, param_name='max_depth',
                                param_range=profs, cv=cv5, scoring='accuracy')
diag = pd.DataFrame({'Profundidade': profs, 'Acurácia treino': tr_sc.mean(1), 'Acurácia validação (CV)': va_sc.mean(1)})
diag['Distância (treino - validação)'] = diag['Acurácia treino'] - diag['Acurácia validação (CV)']
diag['Diagnóstico'] = np.where(diag['Acurácia treino'] < 0.70, 'underfitting (erra até no treino)',
                               np.where(diag['Distância (treino - validação)'] > 0.12, 'OVERFITTING (decora o treino)', 'equilibrado'))
mostrar(diag, 'Tabela 13.1: árvore só com as sépalas: treino x validação cruzada, profundidade a profundidade')

fig, eixos = plt.subplots(1, 2, figsize=(13, 4.3))
eixos[0].plot(profs, tr_sc.mean(1), 'o-', color=AZUL, label='treino'); eixos[0].fill_between(profs, tr_sc.mean(1) - tr_sc.std(1), tr_sc.mean(1) + tr_sc.std(1), color=AZUL, alpha=0.15)
eixos[0].plot(profs, va_sc.mean(1), 's-', color=LARANJA, label='validação (CV)'); eixos[0].fill_between(profs, va_sc.mean(1) - va_sc.std(1), va_sc.mean(1) + va_sc.std(1), color=LARANJA, alpha=0.15)
eixos[0].set_xlabel('profundidade da árvore'); eixos[0].set_ylabel('acurácia'); eixos[0].legend(); eixos[0].set_title('Curva de validação: a distância entre as curvas cresce')

# Curva de aprendizado: o que acontece quando damos mais flores ao modelo?
for nome, prof, cor in [('profundidade livre (overfitting)', None, VERMELHO), ('profundidade 3 (equilibrada)', 3, VERDE)]:
    tam, tr, va = learning_curve(DecisionTreeClassifier(max_depth=prof, random_state=SEED), Xc_dev[SEP], yc_dev, cv=cv5,
                                 train_sizes=np.linspace(0.2, 1.0, 6), scoring='accuracy')
    eixos[1].plot(tam, tr.mean(1), 'o--', color=cor, alpha=0.7, label=f'treino, {nome}'); eixos[1].plot(tam, va.mean(1), 's-', color=cor, label=f'validação, {nome}')
eixos[1].set_xlabel('flores usadas no treino'); eixos[1].set_ylabel('acurácia'); eixos[1].legend(fontsize=8); eixos[1].set_title('Curvas de aprendizado')
fig.suptitle('Figura 13.1: overfitting: o treino sobe, a validação não acompanha (apenas as 2 medidas de sépala)', fontweight='bold')
plt.tight_layout(); plt.show()
**Célula 13.2**: Ridge e Lasso: demonstração com **colunas de ruído artificiais**

Para ver a regularização funcionar, **acrescentamos 20 colunas de números aleatórios** (ruído **artificial**, sem relação com nada) às três medidas reais e treinamos com **apenas 40 flores**. Um modelo sem regularização tenta "explicar" o ruído e se dá mal em dados novos.
# @title
# [13.2] Ridge e Lasso: demonstração com RUÍDO ARTIFICIAL (20 colunas inventadas) e poucas flores

rng_r = np.random.default_rng(SEED)
ruido = pd.DataFrame(rng_r.normal(size=(len(df), 20)), columns=[f'ruido_{i + 1:02d}' for i in range(20)], index=df.index)   # colunas SEM significado
Xd = pd.concat([df[FEATS_R_NUM], ruido], axis=1)                       # 3 medidas reais + 20 de ruído
sub = Xr_tr.sample(40, random_state=SEED).index                         # só 40 flores para treinar (poucos dados, muitas colunas)

modelos_reg = {'Regressão linear': LinearRegression(), 'Ridge (alpha = 10)': Ridge(alpha=10), 'Lasso (alpha = 0,05)': Lasso(alpha=0.05, max_iter=50000)}
linhas, coef_tab = [], pd.DataFrame({'Coluna': list(Xd.columns)})
for nome, m in modelos_reg.items():
    pipe = Pipeline([('esc', StandardScaler()), ('m', m)]).fit(Xd.loc[sub], yr_tr.loc[sub])
    coef = pipe['m'].coef_
    coef_tab[nome] = coef
    linhas.append({'Modelo': nome, 'R² treino (40 flores)': pipe.score(Xd.loc[sub], yr_tr.loc[sub]), 'R² validação (30 flores)': pipe.score(Xd.loc[idx_va], yr_va),
                   'Coeficientes diferentes de zero': int((np.abs(coef) > 1e-9).sum()), 'Soma dos |coeficientes de ruído|': float(np.abs(coef[3:]).sum())})
mostrar(pd.DataFrame(linhas), 'Tabela 13.2: regularização com 20 colunas de ruído (o Lasso zera as colunas inúteis)', casas=3)
mostrar(coef_tab.iloc[[0, 1, 2, 3, 4, 5, 6, 7]], 'Tabela 13.3: coeficientes das 3 medidas reais e de 5 colunas de ruído', casas=3)
print('Atenção: o Ridge com alpha = 10 encolheu até os coeficientes ÚTEIS e piorou a validação. O alpha precisa ser ESCOLHIDO por validação, não fixado.')

# Aplicação ao PROJETO (3 medidas + espécie, sem ruído): efeito do alpha do Ridge pela validação cruzada em 120 flores
linhas = []
for a in [0.001, 0.01, 0.1, 1, 10, 100]:
    r = cross_validate(Pipeline([('pre', pre_reg), ('m', Ridge(alpha=a))]), Xr_dev, yr_dev, cv=KFold(5, shuffle=True, random_state=SEED), scoring='r2')
    linhas.append({'alpha do Ridge': a, 'R² (média, CV)': r['test_score'].mean(), 'R² (desvio)': r['test_score'].std(ddof=1)})
mostrar(pd.DataFrame(linhas), 'Tabela 13.4: Ridge no projeto real: alpha pequeno ~ regressão linear; alpha enorme "achata" o modelo', casas=4)
print('No projeto real há poucas colunas e todas úteis: a regularização quase não ajuda. Ela brilha com MUITAS colunas e POUCOS dados.')
**Célula 13.3**: regularização da logística (C) e busca em grade com validação cruzada
# @title
# [13.3] Regularização da logística (C) e GridSearchCV (SVM)

linhas = []
for c in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
    mod = Pipeline([('pre', pre_clf), ('m', LogisticRegression(C=c, max_iter=2000, random_state=SEED))])
    r = cross_validate(mod, Xc_dev, yc_dev, cv=cv5, scoring='accuracy', return_train_score=True)
    mod.fit(Xc_dev, yc_dev)
    linhas.append({'C (menor = mais regularizado)': c, 'Acurácia treino': r['train_score'].mean(), 'Acurácia validação (CV)': r['test_score'].mean(),
                   'Tamanho dos coeficientes (soma dos |b|)': float(np.abs(mod['m'].coef_).sum())})
mostrar(pd.DataFrame(linhas), 'Tabela 13.5: logística: quanto mais regularizada, menores os coeficientes (e, no extremo, pior o ajuste)', casas=3)

# GridSearchCV: testa TODAS as combinações da grade, cada uma com validação cruzada de 5 dobras
grade = [{'m__kernel': ['linear'], 'm__C': [0.1, 1, 10, 100]},
         {'m__kernel': ['rbf'], 'm__C': [0.1, 1, 10, 100], 'm__gamma': ['scale', 0.1, 1]}]
busca = GridSearchCV(Pipeline([('pre', pre_clf), ('m', SVC(random_state=SEED))]), grade, cv=cv5, scoring='accuracy', n_jobs=-1).fit(Xc_dev, yc_dev)
res_g = pd.DataFrame(busca.cv_results_)[['param_m__kernel', 'param_m__C', 'param_m__gamma', 'mean_test_score', 'std_test_score', 'rank_test_score']]
res_g.columns = ['Kernel', 'C', 'gamma', 'Acurácia (média CV)', 'Desvio', 'Posição']
res_g['gamma'] = res_g['gamma'].apply(lambda g: '—' if (isinstance(g, float) and np.isnan(g)) else (g if g == 'scale' else br(float(g), 1)))
res_g['C'] = res_g['C'].astype(float)
mostrar(res_g.sort_values('Posição').head(8).reset_index(drop=True), 'Tabela 13.6: as 8 melhores combinações da busca em grade da SVM (validação cruzada, 120 flores)')
print(f'Combinações testadas: {len(res_g)} x 5 dobras = {len(res_g) * 5} treinos. Melhor: {busca.best_params_} com {br(busca.best_score_, 3)}.')
print('Cuidado: a "melhor" nota da busca é OTIMISTA (foi escolhida entre muitas). Só o teste final dá a nota honesta.')
**Célula 13.4**: Laboratório: comparação de modelos e escolha do modelo final

Para uma comparação **estável**, usamos a validação cruzada estratificada **repetida** (5 dobras × 3 repetições = 15 notas por modelo). Regra de escolha (definida **antes** de olhar os números):

> Escolher o modelo de **maior média**; se outros ficarem **a até 1 desvio-padrão** dele, ficar com o **mais simples** (ordem de simplicidade: regressão logística, Naive Bayes, árvore, k-NN, SVM, Random Forest).
# @title
# [13.4] Laboratório: candidatos, validação cruzada repetida e escolha do modelo final de classificação

from sklearn.model_selection import RepeatedStratifiedKFold
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
CANDIDATOS = dict(MODELOS_CLF)
CANDIDATOS['SVM (busca em grade)'] = busca.best_estimator_
SIMPLES = {'Regressão logística': 1, 'Naive Bayes gaussiano (extra)': 2, f'Árvore (prof. {BEST_DEPTH})': 3, f'k-NN (k={BEST_K})': 4,
           'SVM (busca em grade)': 5, f'SVM ({BEST_KERNEL}, C={br(BEST_C, 0)})': 5, 'Random Forest': 6}

linhas = []
for nome, m in CANDIDATOS.items():
    r = cross_validate(clone(m), Xc_dev, yc_dev, cv=rcv, scoring=['accuracy', 'f1_macro'])
    linhas.append({'Modelo': nome, 'Acurácia (média)': r['test_accuracy'].mean(), 'Desvio': r['test_accuracy'].std(ddof=1),
                   'F1 macro (média)': r['test_f1_macro'].mean(), 'Complexidade (1 = mais simples)': SIMPLES[nome]})
lab = pd.DataFrame(linhas).sort_values('Acurácia (média)', ascending=False).reset_index(drop=True)
topo = lab.iloc[0]
dentro = lab[lab['Acurácia (média)'] >= topo['Acurácia (média)'] - topo['Desvio']]            # a até 1 desvio do melhor
final = dentro.sort_values(['Complexidade (1 = mais simples)', 'Acurácia (média)'], ascending=[True, False]).iloc[0]
lab['Dentro de 1 desvio do melhor?'] = np.where(lab['Modelo'].isin(dentro['Modelo']), 'sim', 'não')
NOME_FINAL = final['Modelo']
mostrar(lab, 'Tabela 13.7: laboratório de comparação (validação cruzada 5 x 3, 120 flores)')
print(f'Melhor média: {topo["Modelo"]} ({br(topo["Acurácia (média)"], 3)}). Pela regra da simplicidade, o modelo FINAL é: {NOME_FINAL}.')
for _, l in lab.iterrows():
    registrar(13, 'Classificação', l['Modelo'], 'Acurácia (CV 5x3)', l['Acurácia (média)'], 'Desenvolvimento (CV)')
**Célula 13.5**: regressão: Linear × Ridge × Lasso × Random Forest
# @title
# [13.5] Regressão: Linear x Ridge x Lasso x Random Forest (validação cruzada repetida, 120 flores)

from sklearn.model_selection import RepeatedKFold
rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
REG_CAND = {'Regressão linear': LinearRegression(), 'Ridge (alpha = 1)': Ridge(alpha=1), 'Lasso (alpha = 0,01)': Lasso(alpha=0.01, max_iter=50000),
            'Random Forest de regressão': RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1)}
linhas = []
for nome, m in REG_CAND.items():
    r = cross_validate(Pipeline([('pre', pre_reg), ('m', m)]), Xr_dev, yr_dev, cv=rkf, scoring=['r2', 'neg_mean_absolute_error'])
    linhas.append({'Modelo': nome, 'R² (média)': r['test_r2'].mean(), 'R² (desvio)': r['test_r2'].std(ddof=1),
                   'MAE (média, cm)': -r['test_neg_mean_absolute_error'].mean()})
    registrar(13, 'Regressão', nome, 'R² (CV 5x3)', r['test_r2'].mean(), 'Desenvolvimento (CV)')
tab_reg = pd.DataFrame(linhas)
mostrar(tab_reg, 'Tabela 13.8: modelos de regressão (validação cruzada 5 x 3)')
NOME_REG_FINAL = 'Regressão linear'
print(f'Regra: os quatro modelos ficam dentro de 1 desvio-padrão; escolhemos o MAIS SIMPLES e explicável: {NOME_REG_FINAL}.')
**Célula 13.6**: avaliação final no conjunto de **TESTE** (aberto pela primeira vez)

Agora (e **só agora**) o teste é aberto. O modelo final é **reajustado com treino + validação (120 flores)** e avaliado nas 30 flores do teste. Como são poucas flores, calculamos também um **intervalo de confiança de 95% por *bootstrap***: sorteamos, com reposição, 2.000 conjuntos de 30 flores do teste e vemos como a nota varia.
# @title
# [13.6] Avaliação final no conjunto de TESTE (aberto pela primeira vez)

modelo_clf = clone(CANDIDATOS[NOME_FINAL]).fit(Xc_dev, yc_dev)                    # reajusta com treino + validação
pred_te = modelo_clf.predict(Xc_te)
modelo_reg = Pipeline([('pre', pre_reg), ('m', LinearRegression())]).fit(Xr_dev, yr_dev)
pred_reg_te = modelo_reg.predict(Xr_te)

# Baselines no teste (para comparação honesta)
base_acc_te = accuracy_score(yc_te, DummyClassifier(strategy='most_frequent').fit(Xc_dev, yc_dev).predict(Xc_te))

def boot_ic(y_real, y_prev, metrica, n=2000, seed=SEED):
    """Intervalo de confiança de 95% por bootstrap: reamostra as flores do teste com reposição."""
    rng_b = np.random.default_rng(seed); y_real, y_prev = np.asarray(y_real), np.asarray(y_prev)
    v = [metrica(y_real[i], y_prev[i]) for i in (rng_b.integers(0, len(y_real), len(y_real)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])

cm_te = confusion_matrix(yc_te, pred_te, labels=ESPECIES)
rec_te = recall_score(yc_te, pred_te, labels=ESPECIES, average=None)
acc_te = accuracy_score(yc_te, pred_te)
ic_acc = boot_ic(yc_te, pred_te, accuracy_score)
r2_te, mae_te = r2_score(yr_te, pred_reg_te), mean_absolute_error(yr_te, pred_reg_te)
ic_r2 = boot_ic(yr_te, pred_reg_te, r2_score)

mostrar(pd.DataFrame(cm_te, index=[f'Real: {e}' for e in ESPECIES], columns=[f'Previsto: {e}' for e in ESPECIES]).rename_axis('Classe real'),
        f'Tabela 13.9: matriz de confusão no TESTE ({NOME_FINAL})')
mostrar(pd.DataFrame({'Espécie': ESPECIES, 'Recall': rec_te,
                      'Precisão': precision_score(yc_te, pred_te, labels=ESPECIES, average=None, zero_division=0)}), 'Tabela 13.10: recall e precisão por espécie no TESTE')

final_tab = pd.DataFrame([
    {'Problema': 'Classificação', 'Métrica': 'Acurácia', 'Baseline': base_acc_te, 'Resultado no teste': acc_te, 'IC 95% (bootstrap)': f'{br(ic_acc[0], 2)} a {br(ic_acc[1], 2)}',
     'Meta': f'>= {br(META_ACC, 2)}', 'Meta atingida?': 'sim' if acc_te >= META_ACC else 'NÃO'},
    {'Problema': 'Classificação', 'Métrica': 'Menor recall por espécie', 'Baseline': 0.0, 'Resultado no teste': rec_te.min(), 'IC 95% (bootstrap)': '—',
     'Meta': f'>= {br(META_RECALL_MIN, 2)}', 'Meta atingida?': 'sim' if rec_te.min() >= META_RECALL_MIN else 'NÃO'},
    {'Problema': 'Regressão', 'Métrica': 'R²', 'Baseline': 0.0, 'Resultado no teste': r2_te, 'IC 95% (bootstrap)': f'{br(ic_r2[0], 2)} a {br(ic_r2[1], 2)}',
     'Meta': f'>= {br(META_R2, 2)}', 'Meta atingida?': 'sim' if r2_te >= META_R2 else 'NÃO'}])
mostrar(final_tab, 'Tabela 13.11: resultado final no TESTE x metas do Canvas (Tabela 2.4)')
registrar(13, 'Classificação', NOME_FINAL, 'Acurácia', acc_te, 'Teste'); registrar(13, 'Classificação', NOME_FINAL, 'Menor recall', rec_te.min(), 'Teste')
registrar(13, 'Regressão', NOME_REG_FINAL, 'R²', r2_te, 'Teste')
mostrar(pd.DataFrame([{'Regressão final': NOME_REG_FINAL, 'MAE (cm)': mae_te, 'RMSE (cm)': np.sqrt(mean_squared_error(yr_te, pred_reg_te)), 'R²': r2_te}]),
        'Tabela 13.12: regressão no TESTE', casas=3)

fig, eixos = plt.subplots(1, 2, figsize=(11.5, 4.2))
ConfusionMatrixDisplay.from_predictions(yc_te, pred_te, labels=ESPECIES, cmap='Blues', ax=eixos[0], colorbar=False); eixos[0].set_title('Classificação no teste'); eixos[0].grid(False)
eixos[1].scatter(yr_te, pred_reg_te, c=yc_te.map(dict(zip(ESPECIES, CORES[:3]))), s=40)
lim = [yr_te.min() - 0.2, yr_te.max() + 0.2]; eixos[1].plot(lim, lim, '--', color=CINZA)
eixos[1].set_xlabel('comp_petala real (cm)'); eixos[1].set_ylabel('previsto (cm)'); eixos[1].set_title('Regressão no teste')
fig.suptitle('Figura 13.2: desempenho final (30 flores do teste)', fontweight='bold'); plt.tight_layout(); plt.show()
print('O teste foi aberto UMA vez. Não volte atrás para "melhorar" o modelo olhando o teste: isso o transformaria em validação.')
print(f'Atenção: com 30 flores, o IC de 95% da acurácia é largo ({br(ic_acc[0], 2)} a {br(ic_acc[1], 2)}). Relate o intervalo, não só o ponto.')
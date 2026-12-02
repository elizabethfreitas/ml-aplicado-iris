# Questão 09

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
    svm_m = Pipeline([('esc', StandardScaler()), ('svm', SVC(kernel=kernel, C=1, gamma='scale', random_state=SEED))]).fit(Xm_tr, ym_tr)
    linhas.append({'Kernel': kernel, 'Acurácia treino': svm_m.score(Xm_tr, ym_tr), 'Acurácia validação': svm_m.score(Xm_va, ym_va),
                   'Vetores de suporte': int(svm_m['svm'].n_support_.sum())})
    g1, g2 = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 250))
    zz = svm_m.predict(np.c_[g1.ravel(), g2.ravel()]).reshape(g1.shape)
    ax.contourf(g1, g2, zz, alpha=0.25, cmap='coolwarm')
    ax.scatter(Xm_tr[:, 0], Xm_tr[:, 1], c=ym_tr, cmap='coolwarm', s=24, edgecolor='white', linewidth=0.5)
    ax.set_title(f'Kernel {kernel}: acurácia de validação {br(linhas[-1]["Acurácia validação"], 3)}')
fig.suptitle('Figura 10.1: a reta não separa as luas; o kernel RBF curva a fronteira', fontweight='bold')
plt.tight_layout(); plt.show()
mostrar(pd.DataFrame(linhas), 'Tabela 10.1: SVM linear x RBF nas duas luas')
**Célula 10.2**: SVM nas íris: varredura de *kernel* e de **C**

A **acurácia de validação** escolhe a configuração. Em caso de empate, preferimos a mais **simples**: kernel linear antes dos curvos e **C menor**.
# @title
# [10.2] SVM nas íris: kernel x C (treino x validação)

linhas = []
for kernel in ['linear', 'poly', 'rbf']:
    for C_ in [0.1, 1, 10, 100]:
        s = Pipeline([('pre', pre_clf), ('svm', SVC(kernel=kernel, C=C_, gamma='scale', random_state=SEED))]).fit(Xc_tr, yc_tr)
        linhas.append({'Kernel': kernel, 'C': C_, 'Acurácia treino': s.score(Xc_tr, yc_tr), 'Acurácia validação': s.score(Xc_va, yc_va),
                       'Vetores de suporte': int(s['svm'].n_support_.sum())})
varre_svm = pd.DataFrame(linhas)
mostrar(varre_svm, 'Tabela 10.2: SVM com três kernels e quatro valores de C')

melhor = varre_svm['Acurácia validação'].max()
cands = varre_svm[varre_svm['Acurácia validação'] == melhor].copy()
cands['ordem'] = cands['Kernel'].map({'linear': 0, 'rbf': 1, 'poly': 2})
esc_svm = cands.sort_values(['ordem', 'C']).iloc[0]                       # mais simples entre os empatados
BEST_KERNEL, BEST_C = esc_svm['Kernel'], float(esc_svm['C'])
print(f'Melhor acurácia de validação: {br(melhor, 3)}. Escolhido: kernel {BEST_KERNEL}, C = {br(BEST_C, 1)} (o mais simples entre os empatados).')

svm_final = Pipeline([('pre', pre_clf), ('svm', SVC(kernel=BEST_KERNEL, C=BEST_C, gamma='scale', probability=True, random_state=SEED))]).fit(Xc_tr, yc_tr)
pred_svm = svm_final.predict(Xc_va)
registrar(10, 'Classificação', f'SVM ({BEST_KERNEL}, C={br(BEST_C, 1)})', 'Acurácia', accuracy_score(yc_va, pred_svm))
registrar(10, 'Classificação', f'SVM ({BEST_KERNEL}, C={br(BEST_C, 1)})', 'F1 macro', f1_score(yc_va, pred_svm, average='macro'))
print('Atenção: a validação tem só 30 flores; UMA flor a mais ou a menos muda a acurácia em 3,3 pontos. Por isso as diferenças entre kernels aqui NÃO são conclusivas.')
print('Nas íris as classes já são quase separáveis por retas. Na Aula 12 usaremos a validação cruzada, que é mais estável do que uma única validação.')
**Célula 10.3**: prova prática simulada: o mesmo fluxo numa base **nova**

Na **prova prática**, você receberá uma base que nunca viu. O fluxo é sempre o mesmo: **baseline, modelos com *pipeline*, escolha na validação e teste uma vez**. Para treinar, usamos a base **Wine** (178 vinhos italianos, 13 medidas químicas, 3 cultivares), que já acompanha o scikit-learn (dados **reais**, só usados aqui para praticar).
# @title
# [10.3] Prova prática simulada: aplicar o fluxo completo a uma base NOVA (Wine, do scikit-learn)

from sklearn.datasets import load_wine
vinho = load_wine(as_frame=True)
Xw, yw = vinho.data, vinho.target.map(dict(enumerate(vinho.target_names)))
print(f'Base nova: {Xw.shape[0]} vinhos, {Xw.shape[1]} medidas, classes: {[str(c) for c in sorted(yw.unique())]}')

# 1) Divisão estratificada 60/20/20 (mesmo método da Aula 5)
iw_dev, iw_te = train_test_split(Xw.index, test_size=0.2, stratify=yw, random_state=SEED)
iw_tr, iw_va = train_test_split(iw_dev, test_size=0.25, stratify=yw.loc[iw_dev], random_state=SEED)

# 2) Baseline + 5 modelos com pipeline (escala dentro do pipeline)
cand = {'Baseline (mais frequente)': DummyClassifier(strategy='most_frequent'),
        'Regressão logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        'k-NN (k=7)': make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
        'Árvore (prof. 3)': DecisionTreeClassifier(max_depth=3, random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(C=1, random_state=SEED))}
linhas = []
for nome, m in cand.items():
    m.fit(Xw.loc[iw_tr], yw.loc[iw_tr]); p = m.predict(Xw.loc[iw_va])
    linhas.append({'Modelo': nome, 'Acurácia validação': accuracy_score(yw.loc[iw_va], p), 'F1 macro': f1_score(yw.loc[iw_va], p, average='macro')})
tab_w = pd.DataFrame(linhas)
mostrar(tab_w, 'Tabela 10.3: prova prática simulada: modelos na VALIDAÇÃO (base Wine)')

# 3) Escolhe o melhor na validação (empate: o primeiro da lista, mais simples) e ABRE O TESTE UMA VEZ
escolhido = tab_w.iloc[1:].sort_values('Acurácia validação', ascending=False, kind='stable').iloc[0]['Modelo']
mfinal = cand[escolhido].fit(Xw.loc[iw_dev], yw.loc[iw_dev])                     # reajusta com treino + validação
pt = mfinal.predict(Xw.loc[iw_te])
mostrar(pd.DataFrame([{'Modelo escolhido': escolhido, 'Acurácia no TESTE': accuracy_score(yw.loc[iw_te], pt), 'F1 macro no TESTE': f1_score(yw.loc[iw_te], pt, average='macro')}]),
        'Tabela 10.4: resultado final no teste (aberto UMA vez), base Wine')
print('Esse é o roteiro da prova prática: se você seguiu o fluxo, o resultado é confiável, mesmo em uma base que nunca tinha visto.')
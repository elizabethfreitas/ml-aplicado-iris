# Questão 10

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
| Recall | VP / (VP + FN) | Das flores da classe, quantas o modelo encontrou? |
| F1 | 2·P·R / (P + R) | Equilíbrio entre precisão e recall |

Com **três classes**, calculam-se as métricas **por classe** e depois a média **macro** (cada classe pesa igual).
**Célula 11.1**: matriz de confusão da Regressão Logística (validação)
# @title
# [11.1] Matriz de confusão (3 espécies) da regressão logística na validação, e métricas calculadas à mão

cm = confusion_matrix(yc_va, pred_l, labels=ESPECIES)
tab_cm = pd.DataFrame(cm, index=[f'Real: {e}' for e in ESPECIES], columns=[f'Previsto: {e}' for e in ESPECIES])
tab_cm.index.name = 'Classe real'
mostrar(tab_cm, 'Tabela 11.1: matriz de confusão (linhas = real, colunas = previsto; acertos na diagonal)')

fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(yc_va, pred_l, labels=ESPECIES, cmap='Blues', ax=eixos[0], colorbar=False)
eixos[0].set_title('Contagens'); eixos[0].grid(False)
ConfusionMatrixDisplay.from_predictions(yc_va, pred_l, labels=ESPECIES, normalize='true', values_format='.0%', cmap='Blues', ax=eixos[1], colorbar=False)
eixos[1].set_title('% de cada espécie real (a diagonal é o recall)'); eixos[1].grid(False)
fig.suptitle('Figura 11.1: matriz de confusão da regressão logística (validação)', fontweight='bold'); plt.tight_layout(); plt.show()

# Métricas por classe, UMA classe contra o resto (calculadas à mão e conferidas com o scikit-learn)
linhas = []
rel = classification_report(yc_va, pred_l, labels=ESPECIES, output_dict=True, zero_division=0)
for i, esp in enumerate(ESPECIES):
    VP = cm[i, i]; FN = cm[i].sum() - VP; FP = cm[:, i].sum() - VP; VN = cm.sum() - VP - FN - FP
    prec = VP / (VP + FP) if VP + FP else 0; rec = VP / (VP + FN)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    linhas.append({'Espécie': esp, 'VP': VP, 'FN': FN, 'FP': FP, 'VN': VN, 'Precisão': prec, 'Recall': rec, 'F1': f1,
                   'Confere com o scikit-learn?': 'sim' if abs(rec - rel[esp]['recall']) < 1e-9 and abs(prec - rel[esp]['precision']) < 1e-9 else 'NÃO'})
mostrar(pd.DataFrame(linhas), 'Tabela 11.2: VP, FN, FP, VN e métricas de cada espécie ("uma contra o resto")', casas=3)
mostrar(pd.DataFrame([{'Média': 'macro (cada espécie pesa igual)', 'Precisão': rel['macro avg']['precision'], 'Recall': rel['macro avg']['recall'], 'F1': rel['macro avg']['f1-score']},
                      {'Média': 'ponderada (pelo nº de flores)', 'Precisão': rel['weighted avg']['precision'], 'Recall': rel['weighted avg']['recall'], 'F1': rel['weighted avg']['f1-score']}]),
        'Tabela 11.3: médias das métricas (aqui as duas são iguais porque há 10 flores de cada espécie)')
**Célula 11.2**: comparando todos os modelos candidatos na validação

Entra também o **Naive Bayes gaussiano** (extra): um classificador probabilístico simples, bom como referência.
# @title
# [11.2] Compara os modelos candidatos na validação (todos treinados no TREINO)

MODELOS_CLF = {
    'Regressão logística': Pipeline([('pre', pre_clf), ('m', LogisticRegression(max_iter=1000, random_state=SEED))]),
    f'k-NN (k={BEST_K})': Pipeline([('pre', pre_clf), ('m', KNeighborsClassifier(n_neighbors=BEST_K))]),
    f'Árvore (prof. {BEST_DEPTH})': DecisionTreeClassifier(max_depth=BEST_DEPTH, random_state=SEED),
    'Random Forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=BEST_LEAF, random_state=SEED, n_jobs=-1),
    f'SVM ({BEST_KERNEL}, C={br(BEST_C, 0)})': Pipeline([('pre', pre_clf), ('m', SVC(kernel=BEST_KERNEL, C=BEST_C, probability=True, random_state=SEED))]),
    'Naive Bayes gaussiano (extra)': GaussianNB()}
treinados = {nome: clone(m).fit(Xc_tr, yc_tr) for nome, m in MODELOS_CLF.items()}

linhas = []
for nome, m in treinados.items():
    p = m.predict(Xc_va)
    rec_cls = recall_score(yc_va, p, labels=ESPECIES, average=None, zero_division=0)
    linhas.append({'Modelo': nome, **metricas_clf(yc_va, p), 'Menor recall por espécie': rec_cls.min(),
                   'Atinge as metas?': 'sim' if accuracy_score(yc_va, p) >= META_ACC and rec_cls.min() >= META_RECALL_MIN else 'não'})
tab_modelos = pd.DataFrame(linhas)
mostrar(tab_modelos, 'Tabela 11.4: modelos de classificação na validação (30 flores)')
print(f'Metas do projeto: acurácia >= {br(META_ACC, 2)} e recall >= {br(META_RECALL_MIN, 2)} em cada espécie.')
print('Com 30 flores, as diferenças de 1 flor (3,3 pontos) NÃO distinguem os modelos. A Aula 12 fará uma comparação mais estável.')
**Célula 11.3**: curvas **ROC** e **Precisão × Recall** (virginica contra o resto)

A curva **ROC** varia o limiar e mostra a taxa de verdadeiros positivos (recall) contra a de falsos positivos. A **AUC** (área sob a curva) vai de 0,5 (acaso) a 1 (perfeito). Para três classes, usa-se **uma contra o resto** (OvR).
# @title
# [11.3] Curvas ROC e Precisão x Recall (virginica x resto) e AUC de cada espécie

yv_bin = (yc_va == 'virginica').astype(int).values
fig, eixos = plt.subplots(1, 2, figsize=(12.5, 4.6))
linhas = []
for (nome, m), cor in zip(treinados.items(), CORES):
    prob = m.predict_proba(Xc_va)
    col_v = list(m.classes_).index('virginica')
    fpr, tpr, _ = roc_curve(yv_bin, prob[:, col_v]); prc, rec, _ = precision_recall_curve(yv_bin, prob[:, col_v])
    eixos[0].plot(fpr, tpr, color=cor, lw=2, label=nome); eixos[1].plot(rec, prc, color=cor, lw=2, label=nome)
    linhas.append({'Modelo': nome, 'AUC (virginica x resto)': roc_auc_score(yv_bin, prob[:, col_v]),
                   'AP (precisão média)': average_precision_score(yv_bin, prob[:, col_v]),
                   'AUC macro (3 espécies, OvR)': roc_auc_score(yc_va, prob, multi_class='ovr', labels=list(m.classes_))})
eixos[0].plot([0, 1], [0, 1], '--', color=CINZA, label='acaso (AUC = 0,5)')
eixos[0].set_xlabel('taxa de falsos positivos'); eixos[0].set_ylabel('recall (taxa de verdadeiros positivos)'); eixos[0].set_title('Curva ROC'); eixos[0].legend(fontsize=8)
eixos[1].set_xlabel('recall'); eixos[1].set_ylabel('precisão'); eixos[1].set_title('Curva Precisão x Recall')
fig.suptitle('Figura 11.2: virginica contra o resto, validação (quanto mais perto do canto superior esquerdo/direito, melhor)', fontweight='bold')
plt.tight_layout(); plt.show()
mostrar(pd.DataFrame(linhas), 'Tabela 11.5: AUC e precisão média de cada modelo')
for l in linhas:
    registrar(11, 'Classificação', l['Modelo'], 'AUC macro (OvR)', l['AUC macro (3 espécies, OvR)'])
**Célula 11.4**: escolhendo o **limiar** pelo custo (valores **hipotéticos**)

Suponha que **deixar passar uma virginica** (falso negativo) custe **5 unidades** (a flor seria registrada com a espécie errada num inventário) e que **um falso alarme** custe **1 unidade** (uma conferência a mais pelo botânico). Esses valores são **inventados** para treinar o raciocínio. O limiar é escolhido com **probabilidades obtidas por validação cruzada no TREINO**, sem tocar na validação.
# @title
# [11.4] Limiar x custo (custos HIPOTÉTICOS) para "virginica x resto", usando regressão logística

CUSTO_FN, CUSTO_FP = 5, 1                                            # hipotéticos: perder uma virginica custa 5; um falso alarme, 1
yb_tr3 = (yc_tr == 'virginica').astype(int)
modelo_lim = Pipeline([('pre', pre_clf), ('m', LogisticRegression(max_iter=1000, random_state=SEED))])
# Probabilidades "honestas" no treino: cada flor é prevista por um modelo que NÃO a viu (validação cruzada)
cv_lim = StratifiedKFold(5, shuffle=True, random_state=SEED)
prob_cv = cross_val_predict(modelo_lim, Xc_tr, yb_tr3, cv=cv_lim, method='predict_proba')[:, 1]

limiares = np.round(np.arange(0.05, 0.96, 0.05), 2)
custos = []
for lim in limiares:
    pred = (prob_cv >= lim).astype(int)
    fn = int(((pred == 0) & (yb_tr3 == 1)).sum()); fp = int(((pred == 1) & (yb_tr3 == 0)).sum())
    custos.append({'Limiar': lim, 'FN': fn, 'FP': fp, 'Custo total': CUSTO_FN * fn + CUSTO_FP * fp})
tab_custo = pd.DataFrame(custos)
LIM_TEORICO = CUSTO_FP / (CUSTO_FP + CUSTO_FN)                         # limiar ideal se as probabilidades forem bem calibradas
empatados = tab_custo.loc[tab_custo['Custo total'] == tab_custo['Custo total'].min(), 'Limiar']
LIMIAR = float(empatados.iloc[(empatados - LIM_TEORICO).abs().argsort().iloc[0]])    # empate no custo: o limiar mais próximo do teórico
mostrar(tab_custo[tab_custo['Limiar'].isin([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80])].reset_index(drop=True),
        'Tabela 11.6: custo total no treino (validação cruzada) para alguns limiares (custos hipotéticos: FN = 5, FP = 1)', casas=2)
print(f'Limiar teórico (se as probabilidades fossem perfeitas): FP/(FP+FN) = 1/6 = {br(LIM_TEORICO, 3)}.')
print(f'Limiares empatados no menor custo (validação cruzada do treino): {[br(x, 2) for x in empatados]}. Desempate: o mais próximo do teórico -> {br(LIMIAR, 2)}.')

# Agora aplica na VALIDAÇÃO (que não participou da escolha)
modelo_lim.fit(Xc_tr, yb_tr3)
pv = modelo_lim.predict_proba(Xc_va)[:, 1]
linhas = []
for nome, lim in [('Limiar padrão (0,50)', 0.5), (f'Limiar por custo ({br(LIMIAR, 2)})', LIMIAR)]:
    pred = (pv >= lim).astype(int)
    fn = int(((pred == 0) & (yv_bin == 1)).sum()); fp = int(((pred == 1) & (yv_bin == 0)).sum())
    linhas.append({'Regra': nome, 'FN': fn, 'FP': fp, 'Recall': recall_score(yv_bin, pred), 'Precisão': precision_score(yv_bin, pred, zero_division=0),
                   'Custo total': CUSTO_FN * fn + CUSTO_FP * fp})
mostrar(pd.DataFrame(linhas), 'Tabela 11.7: efeito do limiar escolhido por custo na validação (custos hipotéticos)', casas=3)
print('Em 30 flores (10 virginicas), uma única flor muda muito o custo: não tire conclusões fortes de uma validação tão pequena.')
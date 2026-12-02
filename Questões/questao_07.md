# Questão 07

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

Escolhemos *k* pela **validação**. Com apenas 30 flores de validação, vários valores empatam: em caso de empate, ficamos com o **maior k** (fronteira mais suave, modelo mais simples).
# @title
# [8.1] k-NN: testa vários valores de k (treino x validação)

ks = list(range(1, 26, 2))                                          # k ímpar evita empate no voto
linhas = []
for k in ks:
    mk = Pipeline([('pre', pre_clf), ('knn', KNeighborsClassifier(n_neighbors=k))]).fit(Xc_tr, yc_tr)
    linhas.append({'k': k, 'Acurácia treino': mk.score(Xc_tr, yc_tr), 'Acurácia validação': mk.score(Xc_va, yc_va)})
varre_k = pd.DataFrame(linhas)
mostrar(varre_k, 'Tabela 8.1: k-NN com vários k (treino x validação)')

melhor = varre_k['Acurácia validação'].max()
BEST_K = int(varre_k.loc[varre_k['Acurácia validação'] == melhor, 'k'].max())    # empate: maior k
print(f'Melhor acurácia de validação: {br(melhor, 3)}. Escolhido k = {BEST_K} (o maior k entre os empatados).')

fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(varre_k['k'], varre_k['Acurácia treino'], 'o-', color=AZUL, label='treino')
ax.plot(varre_k['k'], varre_k['Acurácia validação'], 's-', color=LARANJA, label='validação')
ax.axvline(BEST_K, color=VERDE, ls='--', label=f'k escolhido = {BEST_K}')
ax.set_xlabel('k (número de vizinhos)'); ax.set_ylabel('acurácia'); ax.legend(); ax.set_title('Figura 8.1: k pequeno acerta o treino (decora); k moderado generaliza melhor')
plt.tight_layout(); plt.show()

# Quem são os vizinhos? Para UMA flor da validação, mostra os k vizinhos mais próximos no treino
knn_final = Pipeline([('pre', pre_clf), ('knn', KNeighborsClassifier(n_neighbors=BEST_K))]).fit(Xc_tr, yc_tr)
flor = Xc_va.iloc[[0]]
dist, pos = knn_final['knn'].kneighbors(knn_final['pre'].transform(flor), n_neighbors=5)
viz = pd.DataFrame({'Vizinho': range(1, 6), 'Distância (escala padronizada)': dist[0], 'Espécie do vizinho': yc_tr.iloc[pos[0]].values,
                    'comp_petala': Xc_tr.iloc[pos[0]]['comp_petala'].values, 'larg_petala': Xc_tr.iloc[pos[0]]['larg_petala'].values})
mostrar(viz, f'Tabela 8.2: os 5 vizinhos mais próximos de uma flor da validação (espécie real: {yc_va.iloc[0]}; previsão do modelo: {knn_final.predict(flor)[0]})', casas=3)
registrar(8, 'Classificação', f'k-NN (k={BEST_K})', 'Acurácia', knn_final.score(Xc_va, yc_va))
registrar(8, 'Classificação', f'k-NN (k={BEST_K})', 'F1 macro', f1_score(yc_va, knn_final.predict(Xc_va), average='macro'))
**Célula 8.2**: árvore de decisão: varredura da profundidade máxima
# @title
# [8.2] Árvore de decisão: varredura da profundidade máxima (max_depth)

linhas = []
for d in range(1, 9):
    ar = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(Xc_tr, yc_tr)
    linhas.append({'Profundidade': d, 'Nº de folhas': ar.get_n_leaves(), 'Acurácia treino': ar.score(Xc_tr, yc_tr), 'Acurácia validação': ar.score(Xc_va, yc_va)})
varre_d = pd.DataFrame(linhas)
mostrar(varre_d, 'Tabela 8.3: árvore com profundidades de 1 a 8')

melhor = varre_d['Acurácia validação'].max()
BEST_DEPTH = int(varre_d.loc[varre_d['Acurácia validação'] == melhor, 'Profundidade'].min())    # empate: menor profundidade
print(f'Melhor acurácia de validação: {br(melhor, 3)}. Escolhida profundidade {BEST_DEPTH} (a MENOR entre as empatadas: árvore mais simples).')

fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(varre_d['Profundidade'], varre_d['Acurácia treino'], 'o-', color=AZUL, label='treino')
ax.plot(varre_d['Profundidade'], varre_d['Acurácia validação'], 's-', color=LARANJA, label='validação')
ax.axvline(BEST_DEPTH, color=VERDE, ls='--', label=f'profundidade escolhida = {BEST_DEPTH}')
ax.set_xlabel('profundidade máxima'); ax.set_ylabel('acurácia'); ax.legend(); ax.set_title('Figura 8.2: o treino sobe até 1,0; a validação para de melhorar cedo')
plt.tight_layout(); plt.show()
**Célula 8.3**: a árvore escolhida: regras legíveis, Gini e importância das variáveis
# @title
# [8.3] Árvore escolhida: regras, figura, Gini do nó raiz e importância das variáveis

arv = DecisionTreeClassifier(max_depth=BEST_DEPTH, random_state=SEED).fit(Xc_tr, yc_tr)
print('Regras da árvore (leia de cima para baixo):')
print(export_text(arv, feature_names=FEATS))

fig, ax = plt.subplots(figsize=(11, 5.2))
plot_tree(arv, feature_names=FEATS, class_names=ESPECIES, filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title('Figura 8.3: a árvore de decisão (cada caixa mostra a regra, o Gini, o nº de flores e a classe majoritária)')
plt.tight_layout(); plt.show()

# Gini "à mão" no nó raiz: 1 - soma(p^2), onde p é a proporção de cada espécie
p_raiz = yc_tr.value_counts(normalize=True)
gini_raiz = 1 - (p_raiz ** 2).sum()
arvt = arv.tree_
filho_e, filho_d = arvt.children_left[0], arvt.children_right[0]
n_tot = arvt.n_node_samples[0]
gini_pond = (arvt.n_node_samples[filho_e] * arvt.impurity[filho_e] + arvt.n_node_samples[filho_d] * arvt.impurity[filho_d]) / n_tot
mostrar(pd.DataFrame({'Nó': ['Raiz (todas as 90 flores do treino)', 'Filho esquerdo (regra verdadeira)', 'Filho direito (regra falsa)', 'Gini ponderado dos filhos'],
                      'Flores': [int(n_tot), int(arvt.n_node_samples[filho_e]), int(arvt.n_node_samples[filho_d]), int(n_tot)],
                      'Gini': [gini_raiz, arvt.impurity[filho_e], arvt.impurity[filho_d], gini_pond]}),
        f'Tabela 8.4: a primeira divisão ({FEATS[arvt.feature[0]]} <= {arvt.threshold[0]:.2f}) reduz o Gini de {br(gini_raiz, 3)} para {br(gini_pond, 3)}', casas=3)
print('Gini da raiz com 3 classes iguais: 1 - 3 x (1/3)² = 0,667 (impureza máxima). A divisão ideal isola a setosa (Gini 0).')

imp = pd.DataFrame({'Medida': FEATS, 'Importância (impureza)': arv.feature_importances_}).sort_values('Importância (impureza)', ascending=False).reset_index(drop=True)
mostrar(imp, 'Tabela 8.5: importância das medidas na árvore (soma = 1)')
registrar(8, 'Classificação', f'Árvore (profundidade {BEST_DEPTH})', 'Acurácia', arv.score(Xc_va, yc_va))
registrar(8, 'Classificação', f'Árvore (profundidade {BEST_DEPTH})', 'F1 macro', f1_score(yc_va, arv.predict(Xc_va), average='macro'))
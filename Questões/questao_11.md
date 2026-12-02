# Questão 11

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

**Validação cruzada (*k-fold*):** divide os dados em *k* partes; em cada rodada, uma parte valida e as outras treinam. A **média** das *k* rodadas é uma estimativa **mais estável** do desempenho do que uma única divisão. A versão **estratificada** mantém a proporção das espécies em cada parte.
**Célula 12.1**: MAE, RMSE e R² pelas fórmulas
# @title
# [12.1] MAE, RMSE e R² "à mão" (modelo 3, validação) e conferência com o scikit-learn

erro = yr_va.values - p3
mae = np.mean(np.abs(erro)); rmse = np.sqrt(np.mean(erro ** 2))
r2 = 1 - np.sum(erro ** 2) / np.sum((yr_va.values - yr_va.mean()) ** 2)
mostrar(pd.DataFrame({'Métrica': ['MAE', 'RMSE', 'R²'], 'Fórmula direta': [mae, rmse, r2],
                      'scikit-learn': [mean_absolute_error(yr_va, p3), np.sqrt(mean_squared_error(yr_va, p3)), r2_score(yr_va, p3)]}),
        'Tabela 12.1: as métricas pelas fórmulas e pelo scikit-learn (devem coincidir)', casas=4)

cinco = pd.DataFrame({'comp_petala real': yr_va.values[:5], 'Previsto': p3[:5]})
cinco['Erro (real - previsto)'] = cinco['comp_petala real'] - cinco['Previsto']
cinco['|Erro|'] = cinco['Erro (real - previsto)'].abs(); cinco['Erro²'] = cinco['Erro (real - previsto)'] ** 2
mostrar(cinco, 'Tabela 12.2: as 5 primeiras flores da validação, passo a passo (MAE = média da coluna |Erro|)', casas=3)
print(f'Leitura: o modelo erra, em média, {br(mae, 2)} cm (MAE); o RMSE ({br(rmse, 2)}) é maior que o MAE porque os erros grandes pesam mais.')
print(f'R² = {br(r2, 3)}: o modelo explica {br(r2 * 100, 1)}% da variação do comprimento da pétala (o baseline explica 0%).')
**Célula 12.2**: uma única divisão é **instável**

Dividimos as 120 flores do conjunto de desenvolvimento (treino + validação) **100 vezes** de formas diferentes e medimos a acurácia do k-NN a cada vez.
# @title
# [12.2] Conjunto de desenvolvimento (treino + validação) e instabilidade de uma única divisão

Xc_dev, yc_dev = X_c.loc[idx_dev], y_c.loc[idx_dev]                  # 120 flores (o teste continua no cofre)
Xr_dev, yr_dev = X_r.loc[idx_dev], y_r.loc[idx_dev]

accs = []
for semente in range(100):
    a, b, ya, yb = train_test_split(Xc_dev, yc_dev, test_size=0.25, stratify=yc_dev, random_state=semente)
    accs.append(accuracy_score(yb, clone(MODELOS_CLF[f'k-NN (k={BEST_K})']).fit(a, ya).predict(b)))
accs = np.array(accs)
mostrar(pd.DataFrame({'Estatística da acurácia (k-NN, 100 divisões)': ['Média', 'Desvio-padrão', 'Mínimo', 'Máximo', 'Amplitude (máx - mín)'],
                      'Valor': [accs.mean(), accs.std(ddof=1), accs.min(), accs.max(), accs.max() - accs.min()]}),
        'Tabela 12.3: o mesmo modelo, 100 divisões diferentes, resultados diferentes', casas=3)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.hist(accs, bins=10, color=AZUL, alpha=0.85); ax.axvline(accs.mean(), color=LARANJA, lw=2, label=f'média = {br(accs.mean(), 3)}')
ax.set_xlabel('acurácia na validação'); ax.set_ylabel('nº de divisões'); ax.legend()
ax.set_title('Figura 12.1: a "nota" depende da sorte da divisão (validações de 30 flores)')
plt.tight_layout(); plt.show()
print('Moral: com bases pequenas, NÃO confie em uma única divisão. Use a validação cruzada.')
**Célula 12.3**: validação cruzada de 5 dobras: classificação e regressão

Na classificação, a **validação cruzada estratificada** avalia todos os modelos nas mesmas 5 divisões do conjunto de desenvolvimento. Na regressão, usamos *k-fold* simples.
# @title
# [12.3] Validação cruzada (5 dobras) para classificação e regressão (no conjunto de desenvolvimento: 120 flores)

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
linhas, caixas = [], {}
for nome, m in MODELOS_CLF.items():
    r = cross_validate(clone(m), Xc_dev, yc_dev, cv=cv5, scoring=['accuracy', 'f1_macro'], return_train_score=True)
    caixas[nome] = r['test_accuracy']
    linhas.append({'Modelo': nome, 'Acurácia (média)': r['test_accuracy'].mean(), 'Acurácia (desvio)': r['test_accuracy'].std(ddof=1),
                   'F1 macro (média)': r['test_f1_macro'].mean(), 'Acurácia no treino (média)': r['train_accuracy'].mean()})
    registrar(12, 'Classificação', nome, 'Acurácia (CV 5 dobras)', r['test_accuracy'].mean(), 'Desenvolvimento (CV)')
tab_cv = pd.DataFrame(linhas).sort_values('Acurácia (média)', ascending=False).reset_index(drop=True)
mostrar(tab_cv, 'Tabela 12.4: validação cruzada de 5 dobras (120 flores): média e desvio entre as dobras')

fig, ax = plt.subplots(figsize=(9, 4))
ordem = list(tab_cv['Modelo'])
ax.boxplot([caixas[n] for n in ordem], vert=False, patch_artist=True, boxprops=dict(facecolor='#C9D8F0'))
ax.set_yticklabels(ordem); ax.set_xlabel('acurácia em cada dobra'); ax.invert_yaxis()
ax.set_title('Figura 12.2: variação da acurácia entre as 5 dobras')
plt.tight_layout(); plt.show()

# --- regressão: linear (com espécie) x Ridge x Random Forest ---
cvr = KFold(n_splits=5, shuffle=True, random_state=SEED)
REG_MODELOS = {'Baseline: média': Pipeline([('pre', pre_reg), ('m', DummyRegressor())]),
               'Regressão linear': Pipeline([('pre', pre_reg), ('m', LinearRegression())]),
               'Random Forest de regressão': Pipeline([('pre', pre_reg), ('m', RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1))])}
linhas = []
for nome, m in REG_MODELOS.items():
    r = cross_validate(clone(m), Xr_dev, yr_dev, cv=cvr, scoring=['r2', 'neg_mean_absolute_error'])
    linhas.append({'Modelo': nome, 'R² (média)': r['test_r2'].mean(), 'R² (desvio)': r['test_r2'].std(ddof=1), 'MAE (média, cm)': -r['test_neg_mean_absolute_error'].mean()})
    registrar(12, 'Regressão', nome, 'R² (CV 5 dobras)', r['test_r2'].mean(), 'Desenvolvimento (CV)')
mostrar(pd.DataFrame(linhas), 'Tabela 12.5: regressão com validação cruzada de 5 dobras (120 flores)')
print('A validação cruzada é a base para ESCOLHER o modelo final (Aula 13). O desvio entre dobras mostra o quanto confiar na média.')
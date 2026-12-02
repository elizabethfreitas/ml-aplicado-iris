# Questão 06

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
# @title
# [7.1] Sigmoide e regressão logística binária: "é virginica?" usando só o tamanho da pétala (2 entradas)

# Alvo binário: 1 se a flor é virginica, 0 caso contrário (as outras duas espécies viram "não")
yb_tr, yb_va = (yc_tr == 'virginica').astype(int), (yc_va == 'virginica').astype(int)
ENTR2 = ['comp_petala', 'larg_petala']
logit_b = Pipeline([('esc', StandardScaler()), ('log', LogisticRegression(max_iter=500, random_state=SEED))]).fit(Xc_tr[ENTR2], yb_tr)

coef = logit_b['log'].coef_[0]
mostrar(pd.DataFrame({'Variável (padronizada)': ENTR2 + ['(intercepto)'], 'Coeficiente b': list(coef) + [logit_b['log'].intercept_[0]],
                      'Odds ratio e^b': list(np.exp(coef)) + [np.exp(logit_b['log'].intercept_[0])]}),
        'Tabela 7.1: coeficientes e odds ratio da logística binária (+1 desvio-padrão em cada medida)', casas=3)

z = np.linspace(-8, 8, 200)
fig, eixos = plt.subplots(1, 2, figsize=(13, 4.4))
eixos[0].plot(z, 1 / (1 + np.exp(-z)), color=AZUL, lw=2.4); eixos[0].axhline(0.5, color=CINZA, ls='--'); eixos[0].axvline(0, color=CINZA, ls='--')
eixos[0].set_xlabel('z (pontuação linear)'); eixos[0].set_ylabel('probabilidade p'); eixos[0].set_title('A sigmoide: qualquer z vira uma probabilidade entre 0 e 1')

# Mapa de probabilidade: onde o modelo acha que a flor é virginica
g1, g2 = np.meshgrid(np.linspace(0.8, 7.2, 220), np.linspace(0, 2.8, 220))
mapa = logit_b.predict_proba(pd.DataFrame({'comp_petala': g1.ravel(), 'larg_petala': g2.ravel()}))[:, 1].reshape(g1.shape)
cs = eixos[1].contourf(g1, g2, mapa, levels=np.linspace(0, 1, 11), cmap='RdBu_r', alpha=0.55)
eixos[1].contour(g1, g2, mapa, levels=[0.5], colors='black', linewidths=1.6)
eixos[1].scatter(Xc_tr['comp_petala'], Xc_tr['larg_petala'], c=np.where(yb_tr == 1, VERMELHO, AZUL), s=26, edgecolor='white', linewidth=0.5)
eixos[1].set_xlabel('comp_petala (cm)'); eixos[1].set_ylabel('larg_petala (cm)'); eixos[1].set_title('Probabilidade de ser virginica (linha preta: p = 0,5)')
plt.colorbar(cs, ax=eixos[1], label='p(virginica)')
fig.suptitle('Figura 7.1: a sigmoide e a fronteira de decisão da logística (vermelho = virginica; azul = outras)', fontweight='bold')
plt.tight_layout(); plt.show()
print('A fronteira da logística é uma RETA (linear): separa bem virginica do resto, mas erra onde as espécies se misturam.')
**Célula 7.2**: o efeito do **limiar** sobre precisão e recall
# @title
# [7.2] Probabilidades e efeito do limiar de decisão (virginica x resto, na validação)

prob_va = logit_b.predict_proba(Xc_va[ENTR2])[:, 1]                # probabilidade de ser virginica
linhas = []
for lim in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    pred = (prob_va >= lim).astype(int)
    linhas.append({'Limiar': lim, 'Previstas como virginica': int(pred.sum()), 'Precisão': precision_score(yb_va, pred, zero_division=0),
                   'Recall': recall_score(yb_va, pred), 'F1': f1_score(yb_va, pred, zero_division=0)})
mostrar(pd.DataFrame(linhas), 'Tabela 7.2: limiar x desempenho para "virginica" (10 virginicas entre as 30 flores da validação)', casas=2)
print('Limiar BAIXO: encontra mais virginicas (recall alto), mas aceita falsos alarmes (precisão menor).')
print('Limiar ALTO: só aponta quando tem muita certeza (precisão alta), mas deixa passar casos (recall menor).')
print('O limiar é uma decisão de NEGÓCIO: depende de qual erro custa mais. Na Aula 11 escolheremos um limiar por custo.')
**Célula 7.3**: regressão logística **multinomial** (3 espécies) × baseline
# @title
# [7.3] Regressão logística multinomial (softmax): as 3 espécies com as 4 medidas

logit3 = Pipeline([('pre', pre_clf), ('log', LogisticRegression(max_iter=1000, random_state=SEED))]).fit(Xc_tr, yc_tr)
pred_l = logit3.predict(Xc_va)
prob3 = logit3.predict_proba(Xc_va)                                 # uma probabilidade por espécie (soma = 1)

mostrar(pd.DataFrame([{'Modelo': 'Baseline: sempre a mesma espécie', **metricas_clf(yc_va, base_mf.predict(Xc_va))},
                      {'Modelo': 'Regressão logística multinomial', **metricas_clf(yc_va, pred_l)}]),
        'Tabela 7.3: baseline x regressão logística (3 espécies, validação; recall, precisão e F1 em média macro)')
registrar(7, 'Classificação', 'Regressão logística', 'Acurácia', accuracy_score(yc_va, pred_l))
registrar(7, 'Classificação', 'Regressão logística', 'F1 macro', f1_score(yc_va, pred_l, average='macro'))

exemplo = pd.DataFrame(prob3, columns=['p(setosa)', 'p(versicolor)', 'p(virginica)'], index=yc_va.index)
exemplo.insert(0, 'Espécie real', yc_va); exemplo.insert(1, 'Prevista', pred_l)
exemplo['Confiança (maior p)'] = prob3.max(axis=1)
exemplo['Acertou?'] = np.where(exemplo['Espécie real'] == exemplo['Prevista'], 'sim', 'NÃO')
mostrar(exemplo.sort_values('Confiança (maior p)').head(8).reset_index(drop=True),
        'Tabela 7.4: as 8 flores da validação em que o modelo teve MENOS confiança (probabilidades somam 1 em cada linha)', casas=3)
print('As flores duvidosas estão entre versicolor e virginica. Em campo, são as que o técnico enviaria ao botânico.')
# Questão 05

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

Comparamos três modelos, todos treinados no **treino** e avaliados na **validação**: (1) só `larg_petala`; (2) as três medidas numéricas; (3) as três medidas **mais a espécie** (com o pré-processamento da Aula 5).
# @title
# [6.1] Regressão linear simples e múltipla

# Modelo 1: regressão SIMPLES (uma entrada: larg_petala)
m1 = LinearRegression().fit(Xr_tr[['larg_petala']], yr_tr)
# Modelo 2: regressão MÚLTIPLA com as 3 medidas numéricas (padronizadas)
m2 = Pipeline([('esc', StandardScaler()), ('lin', LinearRegression())]).fit(Xr_tr[FEATS_R_NUM], yr_tr)
# Modelo 3: múltipla com as 3 medidas + espécie (pré-processamento completo da Aula 5)
m3 = Pipeline([('pre', pre_reg), ('lin', LinearRegression())]).fit(Xr_tr, yr_tr)

previsoes = {'1. Simples (larg_petala)': m1.predict(Xr_va[['larg_petala']]),
             '2. Múltipla (3 medidas)': m2.predict(Xr_va[FEATS_R_NUM]),
             '3. Múltipla (3 medidas + espécie)': m3.predict(Xr_va)}
linhas = []
for nome, p in previsoes.items():
    linhas.append({'Modelo': nome, **metricas_reg(yr_va, p)})
mostrar(pd.DataFrame(linhas), 'Tabela 6.1: três regressões lineares na validação (30 flores)')

# Coeficientes do modelo 1 e conferência com o cálculo "à mão" (np.polyfit faz o mesmo ajuste de mínimos quadrados)
b1, b0 = np.polyfit(Xr_tr['larg_petala'], yr_tr, 1)
mostrar(pd.DataFrame({'Origem': ['scikit-learn (LinearRegression)', 'NumPy (polyfit)'],
                      'Intercepto b0': [m1.intercept_, b0], 'Coeficiente b1 (cm por cm)': [m1.coef_[0], b1]}),
        'Tabela 6.2: o scikit-learn e o cálculo direto dão a MESMA reta (comp_petala = b0 + b1 · larg_petala)', casas=4)

# Coeficientes do modelo 3 (variáveis padronizadas: cada coeficiente = efeito de +1 desvio-padrão, em cm)
coefs = pd.DataFrame({'Variável': m3['pre'].get_feature_names_out(), 'Coeficiente (cm)': m3['lin'].coef_})
coefs.loc[len(coefs)] = ['(intercepto)', m3['lin'].intercept_]
mostrar(coefs, 'Tabela 6.3: coeficientes do modelo 3 (entradas padronizadas: efeito de +1 desvio-padrão)', casas=3)
print('Leitura: na reta simples, cada +1 cm de largura da pétala vem com cerca de', br(b1, 2), 'cm a mais no comprimento.')
print('No modelo 3, as colunas de espécie corrigem a diferença média entre as espécies (a setosa é a referência).')
**Célula 6.2**: previsto × real e análise dos **resíduos**
# @title
# [6.2] Previsto x real (na validação) e análise de resíduos do modelo 3

p3 = previsoes['3. Múltipla (3 medidas + espécie)']
res = yr_va - p3                                                   # resíduo = real - previsto

fig, eixos = plt.subplots(1, 3, figsize=(15, 4.2))
cores_esp = yc_va.map(dict(zip(ESPECIES, CORES[:3])))              # cor de cada ponto pela espécie
eixos[0].scatter(yr_va, p3, c=cores_esp, s=40, alpha=0.85)
lim = [yr_va.min() - 0.2, yr_va.max() + 0.2]
eixos[0].plot(lim, lim, '--', color=CINZA, label='previsão perfeita'); eixos[0].legend()
eixos[0].set_xlabel('comp_petala real (cm)'); eixos[0].set_ylabel('comp_petala previsto (cm)'); eixos[0].set_title('Previsto x real')
eixos[1].scatter(p3, res, c=cores_esp, s=40, alpha=0.85); eixos[1].axhline(0, color=CINZA, ls='--')
eixos[1].set_xlabel('previsto (cm)'); eixos[1].set_ylabel('resíduo (cm)'); eixos[1].set_title('Resíduos x previsto (sem padrão = bom)')
eixos[2].hist(res, bins=10, color=AZUL, alpha=0.8); eixos[2].set_xlabel('resíduo (cm)'); eixos[2].set_title('Distribuição dos resíduos')
fig.suptitle('Figura 6.1: diagnóstico do modelo 3 (cores: azul = setosa, laranja = versicolor, verde = virginica)', fontweight='bold')
plt.tight_layout(); plt.show()

mostrar(pd.DataFrame({'Medida dos resíduos': ['Média (deveria ficar perto de 0)', 'Desvio-padrão', 'Maior erro por excesso (previu a mais)',
                                              'Maior erro por falta (previu a menos)'],
                      'Valor (cm)': [res.mean(), res.std(), res.min(), res.max()]}),
        'Tabela 6.4: resumo dos resíduos do modelo 3 na validação', casas=3)
**Célula 6.3**: tabela de experimentos: baseline × regressão linear
# @title
# [6.3] Tabela de experimentos: baseline x regressão linear (validação)

mr = metricas_reg(yr_va, pr)                                       # baseline (calculado na Aula 5)
exp = pd.DataFrame([{'Modelo': 'Baseline: média do treino', **mr}] +
                   [{'Modelo': k, **metricas_reg(yr_va, v)} for k, v in previsoes.items()])
exp['Supera o baseline em R²?'] = np.where(exp['R2'] > mr['R2'] + 0.01, 'Sim', '—')
mostrar(exp, 'Tabela 6.5: experimentos de regressão (quanto menor o erro e maior o R², melhor)')
nomes_curtos = ['Linear simples', 'Linear múltipla (3 medidas)', 'Linear múltipla (+ espécie)']
for nome_curto, v in zip(nomes_curtos, previsoes.values()):
    registrar(6, 'Regressão', nome_curto, 'R²', r2_score(yr_va, v))
REG_BASE_R2 = mr['R2']
print(f'Meta do projeto: R² >= {br(META_R2, 2)}. O modelo 3 atingiu {br(r2_score(yr_va, p3), 3)} na VALIDAÇÃO (o teste só será aberto na Aula 13).')
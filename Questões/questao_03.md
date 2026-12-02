# Questão 03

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

sujo = df_bruto.copy()                                # cópia: a base original NÃO é alterada
verdade = {}                                          # guarda o valor verdadeiro de cada célula estragada: (linha, coluna) -> valor
for r in linhas_na:
    col = FEATS[rng.integers(0, 4)]                   # sorteia qual medida apagar
    verdade[(int(r), col)] = df_bruto.loc[r, col]
    sujo.loc[r, col] = np.nan                         # mede ausente
verdade[(int(linha_neg), 'larg_sepala')] = df_bruto.loc[linha_neg, 'larg_sepala']
sujo.loc[linha_neg, 'larg_sepala'] = -df_bruto.loc[linha_neg, 'larg_sepala']     # erro: sinal negativo
verdade[(int(linha_dec), 'comp_petala')] = df_bruto.loc[linha_dec, 'comp_petala']
sujo.loc[linha_dec, 'comp_petala'] = df_bruto.loc[linha_dec, 'comp_petala'] * 10 # erro: vírgula fora do lugar (5,1 vira 51)

# Faixa plausível: uma medida de íris em cm deve ser maior que 0 e menor que 15
fora_faixa = ((sujo[FEATS] <= 0) | (sujo[FEATS] > 15)).sum()

diag = pd.DataFrame({'Ausentes (NaN)': sujo[FEATS].isna().sum(), 'Fora da faixa (<= 0 ou > 15 cm)': fora_faixa})
diag.index.name = 'Coluna'
mostrar(diag, 'Tabela 4.1: diagnóstico da cópia com defeitos artificiais (valores fora da faixa ainda NÃO foram tratados)')
print(f'Linhas totalmente duplicadas na base ORIGINAL: {df_bruto.duplicated().sum()} (isso é real, não foi criado por nós).')
print(f'Células estragadas de propósito: {len(verdade)} (12 apagadas + 1 sinal trocado + 1 vírgula deslocada).')
**Célula 4.2**: limpeza: duplicadas e valores impossíveis

Duas decisões, **registradas num diário de transformações** (boa prática: toda mudança nos dados é anotada, com o motivo):

1. Valores fora da faixa viram `NaN` (não dá para "adivinhar" o valor correto sem informação).
2. Para as linhas duplicadas, **primeiro olhamos quais são**, e só depois decidimos.
# @title
# [4.2] Limpeza: valores impossíveis viram NaN; análise das duplicadas

# 1) Valores fora da faixa viram NaN (ficam "ausentes" para o tratamento seguinte)
limpo = sujo.copy()
for col in FEATS:
    limpo.loc[(limpo[col] <= 0) | (limpo[col] > 15), col] = np.nan
print(f'Ausentes depois de converter os impossíveis: {int(limpo[FEATS].isna().sum().sum())} células (eram 12 + 2).')

# 2) Duplicadas: mostra cada grupo de linhas repetidas, com o nº da linha no CSV (cabeçalho = linha 1)
dup = df_bruto[df_bruto.duplicated(keep=False)].copy()
dup.insert(0, 'Linha no CSV', dup.index + 2)
dup = dup.sort_values(FEATS + ['Linha no CSV']).reset_index(drop=True)
mostrar(dup, 'Tabela 4.2: linhas repetidas na base original (mesmas quatro medidas e mesma espécie)', casas=1)

diario = pd.DataFrame({
    'Transformação': ['Valores <= 0 ou > 15 cm viram NaN', 'Duplicadas: MANTIDAS', 'Outliers: MANTIDOS (Célula 4.3)'],
    'Por quê?': ['Medida impossível para uma íris: provável erro de digitação.',
                 'As medidas têm só 1 casa decimal; duas flores diferentes podem coincidir. Remover 3 de 150 flores tiraria dados legítimos.',
                 'São variações naturais da espécie, não erros de medição.'],
    'Linhas afetadas': [int(limpo[FEATS].isna().any(axis=1).sum()), int(df_bruto.duplicated().sum()), 0]})
mostrar(diario, 'Tabela 4.3: diário de transformações (registre sempre o que foi feito e por quê)')
print('Decisão de domínio: em dados de OBSERVAÇÕES FÍSICAS, linhas iguais podem ser casos distintos. Em cadastros de pessoas, seria erro de duplicidade.')
**Célula 4.3**: *outliers* pelo critério do IQR (na base **original**, real)

**IQR** = Q3 − Q1 (amplitude do "meio" dos dados). Valores abaixo de **Q1 − 1,5·IQR** ou acima de **Q3 + 1,5·IQR** são **candidatos** a *outlier* (os "bigodes" do boxplot).
# @title
# [4.3] Detecção de outliers pelo IQR (base ORIGINAL)

linhas_out = []
tabela_iqr = []
for col in FEATS:
    q1, q3 = df_bruto[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    fora = df_bruto[(df_bruto[col] < lim_inf) | (df_bruto[col] > lim_sup)]
    z = ((df_bruto[col] - df_bruto[col].mean()) / df_bruto[col].std()).abs()       # outro critério: |z| > 3
    tabela_iqr.append({'Medida': col, 'Q1': q1, 'Q3': q3, 'IQR': iqr, 'Limite inferior': lim_inf, 'Limite superior': lim_sup,
                       'Fora do IQR': len(fora), '|z| > 3': int((z > 3).sum())})
    for i, linha in fora.iterrows():
        linhas_out.append({'Linha no CSV': i + 2, 'Medida': col, 'Valor (cm)': linha[col], 'Espécie': linha['especie']})
mostrar(pd.DataFrame(tabela_iqr), 'Tabela 4.4: limites do IQR e número de candidatos a outlier em cada medida', casas=2)
mostrar(pd.DataFrame(linhas_out), 'Tabela 4.5: quais flores e medidas ficaram fora dos limites', casas=1)

fig, eixos = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, col in zip(eixos, FEATS):
    ax.boxplot(df_bruto[col], vert=True, patch_artist=True, boxprops=dict(facecolor='#C9D8F0'),
               flierprops=dict(marker='o', markerfacecolor=VERMELHO, markersize=6))
    ax.set_title(col); ax.set_xticks([]); ax.set_ylabel('cm')
fig.suptitle('Figura 4.1: boxplots da base original (pontos vermelhos = fora do IQR)', fontweight='bold')
plt.tight_layout(); plt.show()
print('Todos os candidatos estão em larg_sepala. Olhando a Tabela 4.5, são três flores de setosa (larguras grandes) e uma versicolor (largura pequena):')
print('valores raros, mas ESPERADOS em suas espécies. Por isso a decisão é MANTER. O critério do IQR só aponta suspeitos; quem decide é a análise.')
**Célula 4.4**: qual imputação erra menos?

Como sabemos o valor verdadeiro das 14 células estragadas (dicionário `verdade`), podemos **comparar estratégias de imputação** pelo erro (RMSE). Em projetos reais isso não é possível, mas a lição vale: **teste a estratégia**, não escolha por hábito.
# @title
# [4.4] Comparação de estratégias de imputação (as 14 células estragadas; só para demonstração)

from sklearn.experimental import enable_iterative_imputer          # recurso ainda "experimental" no scikit-learn
from sklearn.impute import KNNImputer, IterativeImputer

alvo_celulas = list(verdade.keys())                                # (linha, coluna) das células estragadas
valor_verdadeiro = np.array([verdade[k] for k in alvo_celulas])

def erro_rmse(base_imputada):
    """RMSE entre o valor imputado e o valor verdadeiro, só nas células estragadas."""
    imp = np.array([base_imputada.loc[r, c] for (r, c) in alvo_celulas])
    return float(np.sqrt(np.mean((imp - valor_verdadeiro) ** 2)))

resultados = {}
resultados['Média da coluna'] = pd.DataFrame(SimpleImputer(strategy='mean').fit_transform(limpo[FEATS]), columns=FEATS)
resultados['Mediana da coluna'] = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(limpo[FEATS]), columns=FEATS)
media_grupo = limpo[FEATS].copy()                                  # média da coluna DENTRO da espécie
for col in FEATS:
    media_grupo[col] = limpo[col].fillna(limpo.groupby('especie')[col].transform('mean'))
resultados['Média dentro da espécie'] = media_grupo
resultados['k-NN (5 vizinhos)'] = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(limpo[FEATS]), columns=FEATS)
resultados['Regressão iterativa'] = pd.DataFrame(IterativeImputer(random_state=SEED, max_iter=20).fit_transform(limpo[FEATS]), columns=FEATS)

tab_imp = pd.DataFrame({'Estratégia': list(resultados.keys()), 'RMSE nas 14 células (cm)': [erro_rmse(b) for b in resultados.values()]})
tab_imp = tab_imp.sort_values('RMSE nas 14 células (cm)').reset_index(drop=True)
mostrar(tab_imp, 'Tabela 4.6: erro de cada estratégia de imputação (menor é melhor)')
print('Quanto mais a estratégia usa informação das OUTRAS medidas e da espécie, menor tende a ser o erro.')
print('Regra: calcule médias, medianas e vizinhos SÓ com o TREINO (Aula 5), para não vazar informação do teste.')
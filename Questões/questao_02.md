# Questão 02

#Questão 2: d)
O modelo de classificação deverá apresentar acurácia igual ou superior a 93% e recall igual ou superior a 90% em cada uma das três espécies, superando o baseline de classificação de 33,3% de acurácia. O modelo de regressão deverá apresentar R² igual ou superior a 0,90. Todas as metas deverão ser verificadas no conjunto de teste, separado dos dados de treinamento.
---
## Aula 3 · Dicionário de dados e exploração inicial (EDA) com pandas

**Fase 2: Dados**

A **Análise Exploratória de Dados (EDA)** é "conhecer a base antes de modelar": quantas linhas e colunas, de que tipo, quais os valores típicos, como as variáveis se relacionam com o alvo. Ferramentas: `info()`, `describe()`, `groupby`, histogramas, *boxplots*, gráficos de dispersão e **correlação**.

O **dicionário de dados** descreve cada coluna: nome, significado, tipo, unidade e faixa de valores. Ele é a primeira página da documentação do projeto.
**Célula 3.1**: dicionário de dados: um "retrato" de cada coluna
# @title
# [3.1] Dicionário de dados: um "retrato" de cada coluna

descricao = {'comp_sepala': 'Comprimento da sépala (folha externa da flor)', 'larg_sepala': 'Largura da sépala',
             'comp_petala': 'Comprimento da pétala', 'larg_petala': 'Largura da pétala',
             'especie': 'Espécie da flor (alvo da classificação)'}
unidade = {'comp_sepala': 'cm', 'larg_sepala': 'cm', 'comp_petala': 'cm', 'larg_petala': 'cm', 'especie': 'categoria'}

dicionario = pd.DataFrame({'Coluna': df_bruto.columns,
                           'Descrição': [descricao[c] for c in df_bruto.columns],
                           'Tipo': [str(t) for t in df_bruto.dtypes],
                           'Unidade': [unidade[c] for c in df_bruto.columns],
                           'Ausentes': df_bruto.isna().sum().values,
                           'Valores distintos': df_bruto.nunique().values,
                           'Mínimo': [df_bruto[c].min() if c in FEATS else np.nan for c in df_bruto.columns],
                           'Máximo': [df_bruto[c].max() if c in FEATS else np.nan for c in df_bruto.columns]})
mostrar(dicionario, 'Tabela 3.1: dicionário de dados da base iris.csv', casas=1)
print('Fonte: FISHER, R. A. The use of multiple measurements in taxonomic problems. Annals of Eugenics, 1936. Cópia do repositório UCI.')
**Célula 3.2**: estatísticas por espécie
# @title
# [3.2] Estatísticas das medidas, para a base toda e para cada espécie

desc = df_bruto[FEATS].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
desc.columns = ['n', 'Média', 'Desvio', 'Mín', 'Q1', 'Mediana', 'Q3', 'Máx']
mostrar(desc, 'Tabela 3.2: estatísticas descritivas das quatro medidas (base toda, em cm)', casas=2)

# Média de cada medida por espécie: já mostra que as espécies diferem, principalmente na pétala
por_especie = df_bruto.groupby('especie')[FEATS].mean().reindex(ESPECIES)
mostrar(por_especie, 'Tabela 3.3: média de cada medida em cada espécie (cm)', casas=2)

dp_especie = df_bruto.groupby('especie')[FEATS].std().reindex(ESPECIES)
mostrar(dp_especie, 'Tabela 3.4: desvio-padrão de cada medida em cada espécie (cm)', casas=2)
**Célula 3.3**: histogramas e *boxplots* por espécie
# @title
# [3.3] Histogramas (formato das distribuições) e boxplots (comparação entre espécies)

fig, eixos = plt.subplots(2, 4, figsize=(15, 6.2))
for j, col in enumerate(FEATS):
    # linha de cima: histograma de cada medida, uma cor por espécie
    for k, esp in enumerate(ESPECIES):
        eixos[0, j].hist(df_bruto.loc[df_bruto['especie'] == esp, col], bins=12, alpha=0.65, color=CORES[k], label=esp)
    eixos[0, j].set_title(col); eixos[0, j].set_xlabel('cm')
    # linha de baixo: boxplot da mesma medida por espécie
    dados = [df_bruto.loc[df_bruto['especie'] == esp, col] for esp in ESPECIES]
    bp = eixos[1, j].boxplot(dados, patch_artist=True)      # (sem o argumento labels, que mudou de nome entre versões)
    eixos[1, j].set_xticklabels(['setosa', 'versic.', 'virgin.'])
    for caixa, cor in zip(bp['boxes'], CORES): caixa.set_facecolor(cor); caixa.set_alpha(0.65)
    eixos[1, j].set_ylabel('cm')
eixos[0, 0].legend(fontsize=8); eixos[0, 0].set_ylabel('flores')
fig.suptitle('Figura 3.1: distribuição das quatro medidas (cima: histogramas; baixo: boxplots por espécie)', fontweight='bold')
plt.tight_layout(); plt.show()
print('Observe: nas medidas da PÉTALA (colunas 3 e 4) a setosa fica totalmente separada; versicolor e virginica se sobrepõem um pouco.')
**Célula 3.4**: gráfico de dispersão entre todas as medidas e correlação
# @title
# [3.4] Matriz de gráficos de dispersão (cada medida contra cada outra) e matriz de correlação

# Cada ponto é uma flor; a cor mostra a espécie. A diagonal traz o histograma de cada medida.
g = sns.pairplot(df_bruto, vars=FEATS, hue='especie', hue_order=ESPECIES, palette=CORES[:3], corner=False,
                 plot_kws={'s': 22, 'alpha': 0.75}, diag_kind='hist', height=1.9)
g.fig.suptitle('Figura 3.2: dispersão entre pares de medidas, colorida pela espécie', y=1.02, fontweight='bold')
plt.show()

# Correlação de Pearson (de -1 a +1): mede quanto duas medidas variam juntas em linha reta
corr = df_bruto[FEATS].corr()
corr_setosa = df_bruto[df_bruto['especie'] == 'setosa'][FEATS].corr()
fig, eixos = plt.subplots(1, 2, figsize=(11.5, 4.3))
for ax, matriz, titulo in zip(eixos, [corr, corr_setosa], ['Base toda (150 flores)', 'Só setosa (50 flores)']):
    sns.heatmap(matriz, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, square=True, cbar=False, ax=ax,
                xticklabels=[c.replace('_', '\n') for c in FEATS], yticklabels=[c.replace('_', '\n') for c in FEATS])
    ax.set_title(titulo); ax.grid(False)
fig.suptitle('Figura 3.3: correlação entre as medidas', fontweight='bold'); plt.tight_layout(); plt.show()

mostrar(corr, 'Tabela 3.5: matriz de correlação (base toda)', casas=2)
print('Atenção: com a base toda, comp_petala e larg_petala têm correlação altíssima (0,96). Dentro de uma única espécie ela cai bastante:')
print('parte da correlação vem da DIFERENÇA ENTRE ESPÉCIES, e não da relação interna de cada uma. Correlação NÃO é causa.')
**Célula 3.5**: de onde vieram os dados? Conferindo a **procedência** do arquivo

Uma boa prática de EDA é verificar se o arquivo é **idêntico à versão de referência**. O scikit-learn traz uma cópia da íris (`load_iris`). Vamos comparar linha por linha com a sua cópia do repositório UCI.
# @title
# [3.5] Procedência dos dados: compara o seu iris.csv com a cópia que acompanha o scikit-learn

from sklearn.datasets import load_iris
ref = load_iris(as_frame=True).frame.iloc[:, :4]            # cópia de referência do scikit-learn (4 medidas)
ref.columns = FEATS
dif = (df_bruto[FEATS].reset_index(drop=True) - ref).abs().gt(1e-9)   # True onde os valores diferem
linhas_dif = np.where(dif.any(axis=1))[0]

comparacao = []
for i in linhas_dif:
    for col in FEATS:
        if dif.loc[i, col]:
            comparacao.append({'Linha do CSV': i + 2, 'Coluna': col, 'No seu iris.csv': df_bruto.loc[i, col], 'No scikit-learn': ref.loc[i, col]})
print(f'Linhas diferentes entre as duas cópias: {len(linhas_dif)} (de {len(df_bruto)}).')
mostrar(pd.DataFrame(comparacao), 'Tabela 3.6: diferenças entre o iris.csv do repositório UCI e a versão do scikit-learn', casas=1)
print('A versão do scikit-learn corrige dois registros digitados com erro na cópia do UCI (o aviso consta na documentação do próprio UCI).')
print('Lição de EDA: toda base tem história. Registre a fonte, a versão e as correções feitas. Aqui usaremos o arquivo que você enviou, sem alterá-lo.')
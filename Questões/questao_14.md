# Questão 14

# Questão 14

**a)** (1) Sorteia **k centroides** iniciais; (2) **atribui** cada flor ao centroide mais próximo; (3) **recalcula** cada centroide como a média das flores do grupo; (4) **repete** 2 e 3 até os grupos pararem de mudar (convergência).

**b)** Inércia = **soma das distâncias ao quadrado** de cada flor até o centroide do seu grupo (quanto menor, mais compactos os grupos). Padronizou-se porque o K-Means usa **distâncias**: sem padronizar, medidas com escala/variância maiores dominariam o agrupamento.

**c)** Com "random", os centroides iniciais podem cair em lugares ruins (ex.: dois no mesmo grupo) e o algoritmo para num **mínimo local** ruim (192,037). O k-means++ espalha os centroides iniciais e evita isso. Regra prática: usar **`k-means++` com várias tentativas (`n_init`, ex.: 10)** e ficar com a de menor inércia.

**d)** ARI (índice de Rand ajustado) mede a **concordância entre os grupos e as espécies**, descontando o acaso: **1 = concordância perfeita**, **≈ 0 = igual ao acaso**. A espécie só é usada no final porque o agrupamento é **não supervisionado** – usá-la no treino seria trapaça (vazamento); ela serve apenas para **conferir**, e em projetos reais nem existe.
---
## Aula 15 · K-Means II: escolha de *k*, interpretação e rótulos dos clusters

**Como escolher *k*?** Não existe resposta única. Usamos **indicadores** e o **bom senso**:

| Indicador | O que mede | Melhor |
|---|---|---|
| **Inércia** (método do cotovelo) | quão compactos são os grupos | menor, mas **sempre cai** com *k* maior: procure o "cotovelo" |
| **Silhueta** (−1 a 1) | quão bem cada flor se encaixa no seu grupo vs. o vizinho | **maior** |
| **Calinski-Harabasz** | separação entre grupos ÷ dispersão dentro dos grupos | **maior** |
| **Davies-Bouldin** | semelhança média entre cada grupo e o mais parecido com ele | **menor** |

Depois de escolher *k*, **descreva cada grupo** pelas médias das medidas. **Cuidado:** o rótulo (nome) de um grupo é **interpretação humana**, não uma verdade do algoritmo.
**Célula 15.1**: escolha de *k*: inércia, silhueta, Calinski-Harabasz e Davies-Bouldin
# @title
# [15.1] Escolha de k: quatro indicadores para k de 2 a 8

linhas = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=SEED).fit(Z)
    linhas.append({'k': k, 'Inércia': km.inertia_, 'Silhueta (maior = melhor)': silhouette_score(Z, km.labels_),
                   'Calinski-Harabasz (maior)': calinski_harabasz_score(Z, km.labels_), 'Davies-Bouldin (menor)': davies_bouldin_score(Z, km.labels_),
                   'ARI com as espécies': adjusted_rand_score(cod_esp, km.labels_)})
tab_k = pd.DataFrame(linhas)
mostrar(tab_k, 'Tabela 15.1: indicadores de qualidade do K-Means para cada k (a última coluna usa a espécie e serve só para conferência)', casas=3)

fig, eixos = plt.subplots(1, 4, figsize=(15, 3.5))
for ax, col, tit in zip(eixos, ['Inércia', 'Silhueta (maior = melhor)', 'Calinski-Harabasz (maior)', 'Davies-Bouldin (menor)'],
                        ['Inércia (cotovelo)', 'Silhueta', 'Calinski-Harabasz', 'Davies-Bouldin']):
    ax.plot(tab_k['k'], tab_k[col], 'o-', color=AZUL); ax.axvline(3, color=LARANJA, ls='--', label='k = 3'); ax.set_title(tit); ax.set_xlabel('k')
eixos[0].legend()
fig.suptitle('Figura 15.1: indicadores x k', fontweight='bold'); plt.tight_layout(); plt.show()

k_sil = int(tab_k.loc[tab_k['Silhueta (maior = melhor)'].idxmax(), 'k'])
print(f'A silhueta é MAIOR em k = {k_sil}: os dados têm um grupo muito bem separado (a setosa) e outro maior (versicolor + virginica, que se sobrepõem).')
print('Escolhemos k = 3 por uma razão de DOMÍNIO (queremos distinguir as 3 espécies), sabendo que o par versicolor/virginica não se separa de forma nítida.')
print('Moral: os indicadores orientam, mas a decisão final combina números e conhecimento do problema.')
**Célula 15.2**: o perfil de cada grupo (*k* = 3) e a conferência com as espécies
# @title
# [15.2] Perfil dos grupos (k = 3) e comparação com as espécies

K = 3
km3 = KMeans(n_clusters=K, init='k-means++', n_init=10, random_state=SEED).fit(Z)
df['grupo'] = km3.labels_                                               # grupo (0, 1, 2): o número NÃO tem significado fixo
# Para ler melhor, renumera os grupos pelo comprimento médio da pétala (do menor para o maior)
ordem = df.groupby('grupo')['comp_petala'].mean().sort_values().index
df['grupo'] = df['grupo'].map({g: i + 1 for i, g in enumerate(ordem)})

perfil = df.groupby('grupo')[FEATS].mean()
perfil.insert(0, 'Flores', df.groupby('grupo').size())
mostrar(perfil, 'Tabela 15.2: perfil de cada grupo (média das medidas em cm; grupos numerados pelo comprimento da pétala)', casas=2)

cruz = pd.crosstab(df['grupo'], pd.Categorical(df['especie'], categories=ESPECIES), rownames=['Grupo'], colnames=['Espécie real'])
mostrar(cruz, 'Tabela 15.3: grupos descobertos x espécies reais (cada linha soma o tamanho do grupo)')
acerto_maioria = cruz.max(axis=1).sum() / cruz.values.sum()
ari3 = adjusted_rand_score(cod_esp, df['grupo'])
print(f'Pureza (se cada grupo fosse "chamado" pela espécie majoritária): {br(acerto_maioria * 100, 1)}%. ARI = {br(ari3, 3)}.')

fig, eixos = plt.subplots(1, 2, figsize=(11.5, 4.3))
for g in range(1, K + 1):
    m = df['grupo'] == g
    eixos[0].scatter(df.loc[m, 'comp_petala'], df.loc[m, 'larg_petala'], color=CORES[g - 1], s=30, alpha=0.8, label=f'grupo {g}')
for j, esp in enumerate(ESPECIES):
    m = df['especie'] == esp
    eixos[1].scatter(df.loc[m, 'comp_petala'], df.loc[m, 'larg_petala'], color=CORES[j], s=30, alpha=0.8, label=esp)
for ax, t in zip(eixos, ['Grupos descobertos (sem ver a espécie)', 'Espécies reais']):
    ax.set_xlabel('comp_petala (cm)'); ax.set_ylabel('larg_petala (cm)'); ax.set_title(t); ax.legend()
fig.suptitle('Figura 15.2: os grupos do K-Means (k = 3) ao lado das espécies reais', fontweight='bold'); plt.tight_layout(); plt.show()
print('O grupo 1 reúne exatamente as 50 setosas. A fronteira entre versicolor e virginica é onde o K-Means "erra" algumas flores: elas se sobrepõem na natureza.')
print('Nunca dê a um grupo o "nome" de uma espécie sem conferir. Em dados sem rótulo, descreva o PERFIL (Tabela 15.2) e peça validação ao especialista.')
**Célula 15.3**: silhueta de cada flor, e o efeito de **não padronizar**
# @title
# [15.3] Silhueta de cada flor (k = 3) e comparação padronizado x não padronizado

sil = silhouette_samples(Z, df['grupo'])
fig, ax = plt.subplots(figsize=(7.5, 4.4))
y0 = 0
for g in range(1, K + 1):
    v = np.sort(sil[(df['grupo'] == g).values]); ax.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=CORES[g - 1], alpha=0.8)
    ax.text(-0.08, y0 + len(v) / 2, f'grupo {g}', va='center'); y0 += len(v) + 5
ax.axvline(sil.mean(), color='black', ls='--', label=f'média = {br(sil.mean(), 2)}'); ax.set_xlabel('silhueta'); ax.set_yticks([]); ax.legend()
ax.set_title('Figura 15.3: silhueta de cada flor (barras curtas ou negativas = flor mal encaixada no grupo)')
plt.tight_layout(); plt.show()

# Padronizar sempre ajuda? Compara com K-Means nos dados em cm (sem padronizar)
km_cru = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=SEED).fit(df[FEATS])
mostrar(pd.DataFrame({'Dados usados': ['Padronizados (z-score)', 'Originais (em cm)'],
                      'ARI com as espécies': [ari3, adjusted_rand_score(cod_esp, km_cru.labels_)],
                      'Silhueta (no próprio espaço)': [silhouette_score(Z, df['grupo']), silhouette_score(df[FEATS], km_cru.labels_)]}),
        'Tabela 15.4: padronizar nem sempre melhora o resultado: aqui, com as medidas em cm, o ARI foi MAIOR', casas=3)
print('Regra geral: padronize. Mas CONFIRA: quando as medidas já têm a mesma unidade e escala parecida (todas em cm), padronizar pode até piorar.')
print('Ao padronizar, a largura da sépala (que pouco separa as espécies) passa a pesar tanto quanto as medidas da pétala (que separam muito).')
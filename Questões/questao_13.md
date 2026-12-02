# Questão 13

# Questão 13

**a)** Profundidade 1: 0,633 − 0,617 = **0,016** → **underfitting** (erra até no treino, simples demais). Profundidade 6: 0,890 − 0,725 = **0,165** → **overfitting** (vai bem no treino e cai muito na validação).

**b)** As 20 colunas de ruído não têm relação com o alvo. O **Lasso zera** coeficientes inúteis (ficou com 9 ≠ 0) → validação 0,962. A linear usa os 23 coeficientes e se ajusta ao ruído (0,941); o Ridge com alpha = 10 **encolhe** tudo, mas não zera nada (23 ≠ 0) e encolheu demais (0,888). No projeto real **não existe esse ruído artificial**: as 3 medidas são informativas, então a vantagem do Lasso não se repete necessariamente – a demonstração foi montada para mostrar o efeito.

**c)** Regra "dentro de 1 desvio do melhor": 0,972 − 0,026 = **0,946**. A logística (0,958) ≥ 0,946 → está **empatada estatisticamente** com o SVM. Entre os empatados, escolhe-se o **mais simples** (complexidade 1): mais fácil de explicar, mais rápido e com menor risco de overfitting.

**d)** Margem: 0,933 − 0,930 = **0,003** (≈ 0,3 ponto percentual – 28 acertos de 30; com 1 erro a mais, 0,900, a meta falharia). O teste só pode ser aberto uma vez porque, se for usado para ajustar/escolher, ele **vira validação** e a estimativa fica otimista – perde-se a medida honesta do desempenho em dados novos.
---
## Aula 14 · Aprendizado não supervisionado I: agrupamento com K-Means

**Fase 4 (continuação): modelagem não supervisionada**

No **aprendizado não supervisionado** não há alvo: o algoritmo procura **estrutura** nos dados. O **agrupamento** (*clustering*) forma grupos de observações parecidas.

**K-Means** (com *k* definido por você):

1. Sorteia *k* **centroides** (centros) iniciais.
2. **Atribui** cada flor ao centroide **mais próximo**.
3. **Recalcula** cada centroide como a **média** das flores do seu grupo.
4. Repete 2 e 3 até os grupos pararem de mudar.

Ele minimiza a **inércia** (soma das distâncias quadradas até o centroide). Por usar distâncias, **precisa de escala**. O resultado depende da inicialização, por isso se usa `k-means++` e várias tentativas (`n_init`).

> **Ponto-chave deste notebook:** vamos **esconder a espécie** dos algoritmos. Só depois, **conferimos** se os grupos descobertos coincidem com as espécies. Isso só é possível porque a íris tem a "resposta" guardada. Em projetos reais de agrupamento, **não há** essa resposta e a interpretação depende do conhecimento do especialista.
**Célula 14.1**: as quatro medidas padronizadas, **sem a espécie**
# @title
# [14.1] Dados para o agrupamento: 4 medidas padronizadas, sem a espécie (usamos as 150 flores: não há alvo a proteger)

esc_nao = StandardScaler().fit(df[FEATS])
Z = esc_nao.transform(df[FEATS])                                       # matriz 150 x 4 em escala padronizada
especie_real = df['especie'].values                                    # guardada SÓ para conferir os resultados no final
cod_esp = pd.Categorical(df['especie'], categories=ESPECIES).codes     # 0, 1, 2 (para calcular o ARI)

mostrar(pd.DataFrame(Z, columns=FEATS).describe().T[['mean', 'std', 'min', 'max']].rename(columns={'mean': 'Média', 'std': 'Desvio', 'min': 'Mín', 'max': 'Máx'}),
        'Tabela 14.1: as quatro medidas padronizadas (média 0, desvio 1)', casas=3)
print('O algoritmo NÃO verá a coluna "especie". Ela só será usada para conferir o resultado, com o índice ARI (1 = grupos iguais às espécies; 0 = acaso).')
**Célula 14.2**: o K-Means "por dentro": uma implementação própria, passo a passo

Para entender o algoritmo, ele é escrito aqui do zero (só com NumPy) em **duas medidas** (comp. e larg. da pétala), que permitem **desenhar** cada etapa.
# @title
# [14.2] K-Means implementado do zero (didático), em duas variáveis: comp_petala x larg_petala

def kmeans_proprio(X, k, semente, max_iter=15):
    """Devolve o histórico (centroides, rótulos) de cada iteração do K-Means."""
    rng_k = np.random.default_rng(semente)
    cent = X[rng_k.choice(len(X), k, replace=False)]                   # 1) centroides iniciais: k flores sorteadas
    historico = []
    for _ in range(max_iter):
        dist = np.linalg.norm(X[:, None, :] - cent[None, :, :], axis=2)   # distância de cada flor a cada centroide
        rotulos = dist.argmin(axis=1)                                   # 2) cada flor vai para o centroide mais próximo
        historico.append((cent.copy(), rotulos.copy()))
        novo = np.array([X[rotulos == j].mean(axis=0) if (rotulos == j).any() else cent[j] for j in range(k)])   # 3) média de cada grupo
        if np.allclose(novo, cent): break                               # 4) parou de mudar?
        cent = novo
    return historico

X2 = Z[:, [2, 3]]                                                       # comp_petala e larg_petala padronizados
hist = kmeans_proprio(X2, 3, semente=3)
passos = sorted(set([0, 1, 2, len(hist) - 1]))
fig, eixos = plt.subplots(1, len(passos), figsize=(3.6 * len(passos), 3.6), sharex=True, sharey=True)
for ax, p in zip(np.atleast_1d(eixos), passos):
    cent, rot = hist[p]
    ax.scatter(X2[:, 0], X2[:, 1], c=[CORES[r] for r in rot], s=16, alpha=0.7)
    ax.scatter(cent[:, 0], cent[:, 1], marker='X', s=170, c='black', edgecolor='white', zorder=5)
    ax.set_title(f'Iteração {p + 1}'); ax.set_xlabel('comp_petala (padronizado)')
np.atleast_1d(eixos)[0].set_ylabel('larg_petala (padronizado)')
fig.suptitle('Figura 14.1: o K-Means em ação (X = centroides; cores = grupos atuais)', fontweight='bold'); plt.tight_layout(); plt.show()

cent_f, rot_f = hist[-1]
ine_propria = float(((X2 - cent_f[rot_f]) ** 2).sum())
km_sk = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=SEED).fit(X2)
mostrar(pd.DataFrame({'Implementação': ['Própria (NumPy, semente 3)', 'scikit-learn (k-means++, n_init=10)'],
                      'Inércia final': [ine_propria, km_sk.inertia_], 'ARI com as espécies': [adjusted_rand_score(cod_esp, rot_f), adjusted_rand_score(cod_esp, km_sk.labels_)]}),
        f'Tabela 14.2: a implementação própria convergiu em {len(hist)} iterações e chega perto do scikit-learn', casas=3)
**Célula 14.3**: o efeito da inicialização e da semente (as quatro medidas)
# @title
# [14.3] K-Means com as 4 medidas: efeito da inicialização (aleatória x k-means++) e da semente

linhas = []
for semente in range(8):
    for init in ['random', 'k-means++']:
        km = KMeans(n_clusters=3, init=init, n_init=1, random_state=semente).fit(Z)      # n_init = 1: UMA tentativa só (para ver a variação)
        linhas.append({'Semente': semente, 'Inicialização': init, 'Inércia': km.inertia_, 'ARI com as espécies': adjusted_rand_score(cod_esp, km.labels_)})
tab_init = pd.DataFrame(linhas)
resumo = tab_init.groupby('Inicialização').agg(**{'Inércia mínima': ('Inércia', 'min'), 'Inércia máxima': ('Inércia', 'max'),
                                                   'ARI mínimo': ('ARI com as espécies', 'min'), 'ARI máximo': ('ARI com as espécies', 'max')})
mostrar(tab_init[tab_init['Semente'] < 4].reset_index(drop=True), 'Tabela 14.3: quatro sementes, uma tentativa cada: a inércia pode variar')
mostrar(resumo, 'Tabela 14.4: variação entre 8 sementes (uma tentativa por semente)', casas=3)
km_bom = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=SEED).fit(Z)
print(f'Com n_init = 10 (10 tentativas, fica a de menor inércia): inércia {br(km_bom.inertia_, 3)}. É o padrão que usaremos.')
print('Regra prática: sempre use k-means++ e n_init >= 10; fixe a semente para o resultado ser repetível.')
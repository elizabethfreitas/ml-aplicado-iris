# Questão 16

# Questão 16

**a)** A ligação "single" fez 100 / 49 / 1: separou o bloco da setosa (bem afastado) do resto e um ponto isolado – grupos bem separados dão silhueta alta, mas **na prática é inútil** (um grupo gigante e um grupo de 1 flor; versicolor e virginica misturadas). O dendrograma mostra o **efeito de encadeamento**: os pontos vão sendo agregados um a um a um grande grupo, sem ramos equilibrados (ao contrário do ward).

**b)** `eps` = **raio** da vizinhança de cada ponto; `min_samples` = **nº mínimo de pontos** dentro desse raio para o ponto ser "núcleo" de um grupo. eps = 0,3 foi rejeitado porque deixou **120 ruídos (80 %)**. eps = 0,7: 8 / 150 = **5,3 % de ruído** (≤ 10 %) e **2 grupos** (≥ 2) → atende à regra.

**c)** O K-Means assume grupos **compactos e "redondos"** em volta de um centroide e divide o espaço com fronteiras retas, cortando as luas e os círculos ao meio (ARI ≈ 0). O DBSCAN agrupa por **densidade**, seguindo cadeias de pontos próximos de **qualquer formato** → recupera exatamente os grupos (ARI 1,000).

**d)** Para "três espécies": **K-Means (k = 3)** – maior ARI com as espécies (0,620; ward fica perto, 0,615), grupos equilibrados e centroides fáceis de explicar. Para a "estrutura natural": **DBSCAN (eps = 0,7)** – encontra 2 grupos (setosa × versicolor+virginica) com a maior silhueta (0,610) e aponta 8 flores atípicas como ruído.
---
## Aula 17 · Redução de dimensionalidade: PCA e t-SNE

**Por que reduzir dimensões?** Para **visualizar** dados com muitas colunas, **resumir** variáveis correlacionadas e, às vezes, **acelerar** modelos.

**PCA (Análise de Componentes Principais):** técnica **linear**. Cria **novos eixos** (componentes principais), combinações das medidas originais, ordenados pela **variância** que explicam: o 1º componente captura o máximo de variação, o 2º captura o máximo do que sobrou, e assim por diante. Os componentes são **perpendiculares** entre si. **Exige padronização.** As **cargas** (*loadings*) mostram o peso de cada medida em cada componente.

**t-SNE:** técnica **não linear** só para **visualização**. Preserva **vizinhanças locais** (quem é vizinho de quem). Cuidados: o resultado muda com a **semente** e com a **perplexity**, e **as distâncias entre grupos e o tamanho dos grupos no gráfico NÃO devem ser interpretados literalmente**.
**Célula 17.1**: PCA nas quatro medidas padronizadas
# @title
# [17.1] PCA em todas as medidas padronizadas (Z): variância explicada e cargas

pca = PCA(random_state=SEED).fit(Z)
nomes_pc = [f'PC{i + 1}' for i in range(4)]
var = pca.explained_variance_ratio_
mostrar(pd.DataFrame({'Componente': nomes_pc, 'Variância explicada (%)': var * 100, 'Acumulada (%)': np.cumsum(var) * 100,
                      'Autovalor': pca.explained_variance_}),
        'Tabela 17.1: quanto da variação de cada componente (PC1 e PC2 juntos concentram quase tudo)', casas=2)

fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.bar(nomes_pc, var * 100, color=AZUL, alpha=0.85, label='por componente'); ax.plot(nomes_pc, np.cumsum(var) * 100, 'o-', color=LARANJA, label='acumulada')
ax.set_ylabel('variância explicada (%)'); ax.legend(); ax.set_title('Figura 17.1: gráfico de declive (scree plot)')
plt.tight_layout(); plt.show()

cargas = pd.DataFrame(pca.components_.T, index=FEATS, columns=nomes_pc)
cargas.index.name = 'Medida'
mostrar(cargas, 'Tabela 17.2: cargas (peso de cada medida em cada componente; valores altos em módulo = medida importante para o componente)', casas=3)
print('Leitura: PC1 combina comp_petala, larg_petala e comp_sepala com o MESMO sinal: é um eixo de "tamanho geral da flor".')
print('PC2 é dominado pela larg_sepala: separa flores de sépala larga e estreita, independentemente do tamanho.')
**Célula 17.2**: a projeção em 2 componentes e o que se perde ao resumir
# @title
# [17.2] Projeção em 2 componentes, colorida pela espécie e pelos grupos do K-Means (Aula 15)

P = pca.transform(Z)                                                    # 150 flores em 4 componentes
fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6))
for j, esp in enumerate(ESPECIES):
    m = df['especie'].values == esp
    eixos[0].scatter(P[m, 0], P[m, 1], color=CORES[j], s=34, alpha=0.8, label=esp)
for g in range(1, 4):
    m = df['grupo'].values == g
    eixos[1].scatter(P[m, 0], P[m, 1], color=CORES[g - 1], s=34, alpha=0.8, label=f'grupo {g}')
for ax, t in zip(eixos, ['Colorido pela espécie', 'Colorido pelo grupo do K-Means']):
    ax.set_xlabel(f'PC1 ({br(var[0] * 100, 1)}%)'); ax.set_ylabel(f'PC2 ({br(var[1] * 100, 1)}%)'); ax.set_title(t); ax.legend()
fig.suptitle('Figura 17.2: as 150 flores no plano dos dois primeiros componentes (4 medidas resumidas em 2)', fontweight='bold'); plt.tight_layout(); plt.show()

# Usar os componentes como entrada de um classificador: quanto se perde com menos componentes? (validação cruzada, 120 flores)
linhas = []
for n in [1, 2, 3, 4]:
    pipe = Pipeline([('esc', StandardScaler()), ('pca', PCA(n_components=n, random_state=SEED)), ('log', LogisticRegression(max_iter=1000, random_state=SEED))])
    r = cross_val_score(pipe, Xc_dev, yc_dev, cv=cv5, scoring='accuracy')
    linhas.append({'Componentes usados': n, 'Variância mantida (%)': np.cumsum(var)[n - 1] * 100, 'Acurácia da logística (CV)': r.mean(), 'Desvio': r.std(ddof=1)})
mostrar(pd.DataFrame(linhas), 'Tabela 17.3: 2 componentes já bastam para classificar quase tão bem quanto as 4 medidas (PCA dentro do pipeline: sem vazamento)', casas=3)
**Célula 17.3**: t-SNE com três valores de *perplexity*
# @title
# [17.3] t-SNE nas 150 flores, com três valores de perplexity (a "vizinhança" que o método considera)

fig, eixos = plt.subplots(1, 3, figsize=(15, 4.4))
linhas = []
for ax, perp in zip(eixos, [5, 20, 40]):
    ts = TSNE(n_components=2, perplexity=perp, init='pca', random_state=SEED).fit_transform(Z)
    for j, esp in enumerate(ESPECIES):
        m = df['especie'].values == esp
        ax.scatter(ts[m, 0], ts[m, 1], color=CORES[j], s=30, alpha=0.8, label=esp)
    ax.set_title(f'perplexity = {perp}'); ax.set_xticks([]); ax.set_yticks([])
    linhas.append({'Perplexity': perp, 'Fidelidade da vizinhança (trustworthiness)': trustworthiness(Z, ts, n_neighbors=10)})
eixos[0].legend()
fig.suptitle('Figura 17.3: t-SNE: a forma dos grupos muda com a perplexity (eixos sem significado)', fontweight='bold'); plt.tight_layout(); plt.show()
mostrar(pd.DataFrame(linhas), 'Tabela 17.4: fidelidade da vizinhança (1 = os vizinhos do gráfico são os vizinhos reais)', casas=3)
print('Cuidados: (1) rode com mais de uma perplexity e mais de uma semente; (2) não meça distâncias entre grupos; (3) não use o t-SNE como entrada de modelos.')
**Célula 17.4**: por que reduzir dimensões? A "maldição da dimensionalidade"

Em muitas dimensões, as distâncias entre pontos aleatórios **se parecem todas**: o vizinho mais próximo quase não é mais próximo que o mais distante. Isso prejudica o k-NN, o K-Means e o DBSCAN.
# @title
# [17.4] Maldição da dimensionalidade: pontos ALEATÓRIOS (sintéticos) em d dimensões

rng_d = np.random.default_rng(SEED)
from scipy.spatial.distance import pdist
linhas = []
for d in [2, 4, 10, 50, 200, 1000]:
    pts = rng_d.random((200, d))                                       # 200 pontos aleatórios no cubo unitário
    dd = pdist(pts)
    linhas.append({'Dimensões': d, 'Menor distância': dd.min(), 'Maior distância': dd.max(), 'Razão (maior - menor) / menor': (dd.max() - dd.min()) / dd.min()})
tab_d = pd.DataFrame(linhas)
mostrar(tab_d, 'Tabela 17.5: quanto mais dimensões, mais as distâncias se parecem (a razão despenca)', casas=3)
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.semilogy(tab_d['Dimensões'], tab_d['Razão (maior - menor) / menor'], 'o-', color=VERMELHO); ax.set_xscale('log')
ax.set_xlabel('número de dimensões'); ax.set_ylabel('(maior - menor) / menor'); ax.set_title('Figura 17.4: a distância perde o sentido em alta dimensão')
plt.tight_layout(); plt.show()
print('As íris têm só 4 dimensões, então o problema não aparece aqui. Mas com centenas de colunas ele é real: por isso se usa seleção de variáveis e PCA.')
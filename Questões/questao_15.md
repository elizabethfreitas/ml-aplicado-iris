# Questão 15

# Questão 15

**a)** A silhueta aponta **k = 2** (0,580, a maior; o Davies-Bouldin também, 0,598, o menor). O notebook escolheu **k = 3** pelo **conhecimento do domínio** (há 3 espécies e o botânico quer 3 perfis). Lição: os indicadores orientam, mas a escolha final combina números e **bom senso do especialista**; os dados mostram naturalmente 2 blocos porque versicolor e virginica se sobrepõem.

**b)** Pureza = (50 + 39 + 36) / 150 = 125 / 150 = **0,833** (83,3 %).

**c)** k 2→3: 223,732 − 140,966 = **82,766** (−37 %). k 3→4: 140,966 − 114,618 = **26,348** (−18,7 %). A inércia **sempre diminui** quando k aumenta (com k = 150 seria 0), então sozinha favorece sempre mais grupos; usa-se o "cotovelo" junto com outros indicadores.

**d)** Sem padronizar, as **pétalas** (variação grande em cm) dominam a distância – e elas são justamente as que separam as espécies. Ao padronizar, todas pesam igual, inclusive `larg_sepala`, que quase não separa as espécies; isso "dilui" a informação útil e o ARI caiu. Cuidado geral: **padronizar não é automático/sempre melhor** – é uma decisão que deve ser testada e justificada pelo problema.
---
## Aula 16 · Agrupamento hierárquico, DBSCAN e comparação com K-Means

**Agrupamento hierárquico (aglomerativo):** começa com cada flor sozinha e **funde os pares mais próximos**, passo a passo, formando uma árvore, o **dendrograma**. Um **corte horizontal** define os grupos. A **ligação** (*linkage*) define a distância entre grupos: ***single*** (vizinhos mais próximos; forma "correntes"), ***complete*** (mais distantes), ***average*** (média) e ***ward*** (minimiza o aumento da variância; costuma dar grupos compactos).

**DBSCAN:** agrupa por **densidade**. Dois parâmetros: **`eps`** (raio da vizinhança) e **`min_samples`** (mínimo de vizinhos para um ponto ser "central"). Pontos que não pertencem a nenhuma região densa recebem o rótulo **−1 (ruído)**. **Não precisa definir *k*** e acha formas irregulares, mas é sensível ao `eps` e sofre com densidades muito diferentes.
**Célula 16.1**: hierárquico: dendrograma e comparação dos critérios de ligação
# @title
# [16.1] Hierárquico: dendrograma (ward) e comparação de critérios de ligação (3 grupos)

Lw = linkage(Z, method='ward')                                           # matriz de fusões (dados padronizados)
fig, ax = plt.subplots(figsize=(11, 4.3))
dendrogram(Lw, truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=8, color_threshold=Lw[-3, 2] + 0.01, above_threshold_color=CINZA, ax=ax)
ax.axhline(Lw[-3, 2] + 0.01, color=VERMELHO, ls='--', label='corte em 3 grupos'); ax.legend()
ax.set_xlabel('flores (cada folha agrupa várias flores; o número é o tamanho do grupo)'); ax.set_ylabel('distância de fusão (ward)')
ax.set_title('Figura 16.1: dendrograma (ward, 30 últimas fusões). Cortar mais embaixo = mais grupos')
plt.tight_layout(); plt.show()

linhas = []
for lig in ['ward', 'complete', 'average', 'single']:
    ag = AgglomerativeClustering(n_clusters=3, linkage=lig).fit(Z)
    tam = np.bincount(ag.labels_, minlength=3)
    linhas.append({'Ligação': lig, 'Tamanhos dos grupos': ' / '.join(str(t) for t in sorted(tam, reverse=True)),
                   'ARI com as espécies': adjusted_rand_score(cod_esp, ag.labels_), 'Silhueta': silhouette_score(Z, ag.labels_)})
tab_lig = pd.DataFrame(linhas)
mostrar(tab_lig, 'Tabela 16.1: critérios de ligação (3 grupos): single e average isolam poucas flores extremas em grupos minúsculos', casas=3)
print('A ligação "single" liga flores em "corrente" e isola poucos pontos extremos (aqui, um grupo com UMA flor). Ward e complete dão grupos mais equilibrados.')
print('A silhueta de single e average é alta justamente por causa desses grupos minúsculos: um número isolado pode enganar.')
**Célula 16.2**: DBSCAN: gráfico das distâncias ao *k*-ésimo vizinho e varredura de `eps`

Para escolher `eps`, olha-se o **gráfico das distâncias ao 5º vizinho** (ordenadas): o "joelho" da curva indica a distância em que os pontos deixam de ter vizinhos próximos.
# @title
# [16.2] DBSCAN: distâncias ao k-ésimo vizinho e varredura de eps (min_samples = 5)

MIN_S = 5
dist5 = np.sort(NearestNeighbors(n_neighbors=MIN_S).fit(Z).kneighbors(Z)[0][:, -1])       # distância de cada flor ao seu 5º vizinho
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(dist5, color=AZUL, lw=2); ax.set_xlabel('flores ordenadas pela distância'); ax.set_ylabel('distância ao 5º vizinho (escala padronizada)')
ax.set_title('Figura 16.2: o "joelho" sugere eps entre 0,4 e 0,8'); plt.tight_layout(); plt.show()

linhas = []
for eps in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2]:
    lab_d = DBSCAN(eps=eps, min_samples=MIN_S).fit_predict(Z)
    n_cl = len(set(lab_d)) - (1 if -1 in lab_d else 0); ruido = int((lab_d == -1).sum())
    sil_d = silhouette_score(Z[lab_d != -1], lab_d[lab_d != -1]) if n_cl >= 2 and (lab_d != -1).sum() > n_cl else np.nan
    linhas.append({'eps': eps, 'Grupos': n_cl, 'Pontos de ruído': ruido, '% de ruído': ruido / len(Z) * 100, 'Silhueta (sem o ruído)': sil_d,
                   'ARI com as espécies': adjusted_rand_score(cod_esp, lab_d)})
varre_eps = pd.DataFrame(linhas)
mostrar(varre_eps, 'Tabela 16.2: DBSCAN com vários eps (min_samples = 5)', casas=3)
# Regra de escolha (definida ANTES de olhar a espécie): pelo menos 2 grupos e no máximo 10% de ruído; entre os candidatos, maior silhueta
cand = varre_eps[(varre_eps['Grupos'] >= 2) & (varre_eps['% de ruído'] <= 10)]
EPS = float(cand.loc[cand['Silhueta (sem o ruído)'].idxmax(), 'eps']) if len(cand) else 0.8
print(f'Regra: >= 2 grupos e <= 10% de ruído; maior silhueta. eps escolhido = {br(EPS, 1)}.')
print('O DBSCAN achou 2 grupos: a setosa e o "bloco" versicolor + virginica. Essa é a estrutura de DENSIDADE real dos dados (a mesma que a silhueta apontou).')
**Célula 16.3**: K-Means × Hierárquico × DBSCAN em três conjuntos de **brinquedo** (sintéticos)

Os métodos "enxergam" a forma dos grupos de maneiras diferentes. Em dados sintéticos de formas conhecidas isso fica evidente.
# @title
# [16.3] K-Means x Hierárquico (single) x DBSCAN em três conjuntos SINTÉTICOS

brinq = {'Duas luas': make_moons(300, noise=0.06, random_state=SEED), 'Dois círculos': make_circles(300, factor=0.4, noise=0.05, random_state=SEED),
         'Três blocos': make_blobs(300, centers=3, cluster_std=0.8, random_state=SEED)}
eps_b = {'Duas luas': 0.2, 'Dois círculos': 0.2, 'Três blocos': 0.9}
metodos = ['K-Means', 'Hierárquico (single)', 'DBSCAN']
fig, eixos = plt.subplots(3, 3, figsize=(10.5, 9.5))
linhas = []
for i, (nome, (Xb, yb)) in enumerate(brinq.items()):
    kk = len(set(yb))
    saidas = {'K-Means': KMeans(kk, n_init=10, random_state=SEED).fit_predict(Xb),
              'Hierárquico (single)': AgglomerativeClustering(kk, linkage='single').fit_predict(Xb),
              'DBSCAN': DBSCAN(eps=eps_b[nome], min_samples=5).fit_predict(Xb)}
    for j, m in enumerate(metodos):
        rot = saidas[m]; eixos[i, j].scatter(Xb[:, 0], Xb[:, 1], c=[CINZA if r == -1 else CORES[r % 8] for r in rot], s=12)
        eixos[i, j].set_title(f'{nome}: {m}', fontsize=9); eixos[i, j].set_xticks([]); eixos[i, j].set_yticks([])
        linhas.append({'Conjunto': nome, 'Método': m, 'ARI (com a forma verdadeira)': adjusted_rand_score(yb, rot)})
fig.suptitle('Figura 16.3: cada método vê uma forma (cinza = ruído do DBSCAN)', fontweight='bold'); plt.tight_layout(); plt.show()
tab_brinq = pd.DataFrame(linhas).pivot(index='Conjunto', columns='Método', values='ARI (com a forma verdadeira)')[metodos]
mostrar(tab_brinq, 'Tabela 16.3: ARI de cada método em cada conjunto (1 = acerto perfeito)', casas=3)
print('K-Means só acerta grupos "redondos". Luas e círculos pedem single linkage ou DBSCAN. Não existe método melhor para tudo.')
**Célula 16.4**: qual método, nas íris?
# @title
# [16.4] Os três métodos nas íris (comparados com as espécies e entre si)

rot_km = df['grupo'].values - 1
rot_ag = AgglomerativeClustering(3, linkage='ward').fit_predict(Z)
rot_db = DBSCAN(eps=EPS, min_samples=MIN_S).fit_predict(Z)
def resumo(nome, rot, n_cl):
    sem = rot != -1
    return {'Método': nome, 'Grupos': n_cl, 'Ruído': int((~sem).sum()), 'ARI com as espécies': adjusted_rand_score(cod_esp, rot),
            'Silhueta (sem ruído)': silhouette_score(Z[sem], rot[sem]) if len(set(rot[sem])) >= 2 else np.nan}
mostrar(pd.DataFrame([resumo('K-Means (k = 3)', rot_km, 3), resumo('Hierárquico ward (3 grupos)', rot_ag, 3),
                      resumo(f'DBSCAN (eps = {br(EPS, 1)})', rot_db, len(set(rot_db)) - (1 if -1 in rot_db else 0))]),
        'Tabela 16.4: comparação dos três métodos nas íris', casas=3)
fig, eixos = plt.subplots(1, 3, figsize=(14, 4))
for ax, (t, rot) in zip(eixos, [('K-Means', rot_km), ('Hierárquico (ward)', rot_ag), (f'DBSCAN (eps = {br(EPS, 1)})', rot_db)]):
    ax.scatter(df['comp_petala'], df['larg_petala'], c=[CINZA if r == -1 else CORES[r % 8] for r in rot], s=24, alpha=0.8)
    ax.set_title(t); ax.set_xlabel('comp_petala (cm)'); ax.set_ylabel('larg_petala (cm)')
fig.suptitle('Figura 16.4: os três métodos no plano das pétalas', fontweight='bold'); plt.tight_layout(); plt.show()
print('Nas íris, K-Means e hierárquico (ward) dão grupos de tamanho parecido; o DBSCAN revela a estrutura mais "natural" (2 blocos).')
print('Escolha o método pelo FORMATO esperado dos grupos, pelo tamanho da base e pela necessidade de explicar o resultado.')
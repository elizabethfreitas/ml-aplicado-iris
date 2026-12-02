# Questão 17

# Questão 17

**a)** **3 componentes** (99,48 % acumulado; com 2 seriam 95,80 %). Ao resumir em 2, perde-se **4,2 %** da variância (detalhes finos, como parte da diferença entre versicolor e virginica) e os eixos deixam de ser medidas diretas (são combinações).

**b)** **PC1** (72,8 %): cargas positivas e grandes em comp_petala (0,581), larg_petala (0,566) e comp_sepala (0,522) e negativa em larg_sepala (−0,263) → representa o **"tamanho geral da flor/das pétalas"**; é o eixo que separa as espécies. **PC2** (23,0 %): dominado por **larg_sepala (0,926)** e um pouco comp_sepala → representa a **"largura/tamanho da sépala"**, quase independente das pétalas.

**c)** Cuidados: (1) rodar com **várias perplexities e sementes** (o resultado muda); (2) **não medir distâncias/tamanhos entre grupos** no gráfico; (3) **não usar o t-SNE como entrada de modelos** (é só para visualização). **Não é suficiente**: a diferença 0,990 × 0,987 × 0,981 é muito pequena e pode mudar com a semente; deve-se verificar se a imagem é estável em várias configurações.

**d)** Em 2 dimensões o ponto mais distante está ~290 vezes mais longe que o mais próximo; em 1.000 dimensões, só ~16 % mais longe – **todas as distâncias ficam quase iguais**. "Vizinho mais próximo" perde o sentido, e métodos baseados em distância (**k-NN, K-Means, DBSCAN, SVM RBF**) pioram; por isso, com muitas variáveis, faz-se seleção de variáveis ou PCA antes.
---
## Aula 18 · Boas práticas, reprodutibilidade, Git/GitHub e interpretabilidade

**Fase 6: Comunicação e entrega (parte 1)**

Um projeto de ML só é confiável se **outra pessoa conseguir repeti-lo**. Boas práticas:

- **Semente fixa** (`random_state`) em tudo que sorteia.
- **Registrar as versões** das bibliotecas (`requirements.txt`).
- **Salvar** o modelo e a configuração (`joblib`, JSON).
- **Documentar** (`README.md`): o que é, como rodar, o que cada arquivo faz, limitações.
- **Versionar** com **Git/GitHub**: histórico de mudanças com mensagens claras.
- **Citar a fonte e a versão dos dados** (Aula 3) e **não vazar** dados de teste.

**Interpretabilidade:** explicar **por que** o modelo decide. Ferramentas: **coeficientes** (modelos lineares), **importância por impureza** (árvores), **importância por permutação** (qualquer modelo: embaralha uma coluna e vê o quanto o desempenho piora) e **gráficos de dependência parcial (PDP)**.
**Célula 18.1**: a semente e a reprodutibilidade
# @title
# [18.1] Com e sem semente: o mesmo código, resultados repetidos ou diferentes?

def rodar_rf(semente, n=5):
    """Treina n florestas pequenas e devolve a acurácia de validação de cada uma."""
    return [accuracy_score(yc_va, RandomForestClassifier(n_estimators=10, max_features=1, random_state=semente, n_jobs=-1).fit(Xc_tr, yc_tr).predict(Xc_va))
            for _ in range(n)]

sem_semente = rodar_rf(None)                       # random_state=None: cada execução sorteia diferente
com_semente = rodar_rf(SEED)                       # random_state=42: sempre o mesmo sorteio
mostrar(pd.DataFrame({'Execução': range(1, 6), 'Acurácia SEM semente': sem_semente, 'Acurácia COM semente (42)': com_semente}),
        'Tabela 18.1: cinco execuções do mesmo código (floresta pequena, para o efeito aparecer): só a versão com semente é repetível')
print(f'Valores distintos sem semente: {len(set(np.round(sem_semente, 4)))} de 5 | com semente: {len(set(np.round(com_semente, 4)))} de 5.')
**Célula 18.2**: artefatos do projeto (os arquivos que vão para o repositório)

O código abaixo cria a pasta `entrega_projeto_iris/` com: **modelos salvos**, **métricas**, **`requirements.txt`**, **`README.md`** e uma **cópia dos dados**. Depois **recarrega** o modelo do disco e confere que as previsões são **idênticas** (prova de que o arquivo salvo funciona).
# @title
# [18.2] Artefatos do projeto (arquivos que vão para o repositório)
import json, shutil, joblib

PASTA = 'entrega_projeto_iris'
os.makedirs(PASTA, exist_ok=True)

# 1) Modelos salvos (o pipeline inteiro: pré-processamento + modelo)
joblib.dump(modelo_clf, f'{PASTA}/modelo_classificacao.joblib')
joblib.dump(modelo_reg, f'{PASTA}/modelo_regressao.joblib')

# 2) Métricas do teste (números do Canvas)
metricas = {'modelo_classificacao': NOME_FINAL, 'acuracia_teste': round(float(acc_te), 4), 'menor_recall_por_especie': round(float(rec_te.min()), 4),
            'ic95_acuracia_bootstrap': [round(float(ic_acc[0]), 3), round(float(ic_acc[1]), 3)],
            'modelo_regressao': NOME_REG_FINAL, 'r2_teste': round(float(r2_te), 4), 'mae_teste_cm': round(float(mae_te), 4),
            'semente': SEED, 'flores_treino_validacao': int(len(idx_dev)), 'flores_teste': int(len(idx_te))}
with open(f'{PASTA}/metricas.json', 'w', encoding='utf8') as f:
    json.dump(metricas, f, ensure_ascii=False, indent=2)

# 3) requirements.txt com as versões EXATAS usadas aqui (reprodutibilidade)
with open(f'{PASTA}/requirements.txt', 'w') as f:
    for pacote in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib', 'seaborn', 'joblib']:
        f.write(f'{pacote}=={imd.version(pacote)}\n')

# 4) README.md com os números calculados (nada digitado à mão)
readme = f"""# Identificação de espécies de íris (projeto didático)

## O que o projeto faz
Identifica a espécie de uma íris (setosa, versicolor ou virginica) a partir de 4 medidas em cm e estima o comprimento da pétala.
Cenário didático; dados reais da base clássica de Fisher (1936), cópia do repositório UCI (150 flores).

## Resultado no teste (30 flores, aberto uma única vez)
- Classificação ({NOME_FINAL}): acurácia {acc_te:.3f} (IC 95% por bootstrap: {ic_acc[0]:.2f} a {ic_acc[1]:.2f}); menor recall por espécie: {rec_te.min():.2f}.
- Regressão ({NOME_REG_FINAL}): R2 = {r2_te:.3f}; erro médio absoluto = {mae_te:.2f} cm.

## Como reproduzir
1. `pip install -r requirements.txt`
2. Abra o notebook e execute todas as células em ordem (semente fixa = {SEED}).
3. Para usar o modelo: `joblib.load('modelo_classificacao.joblib').predict(tabela)` com as colunas comp_sepala, larg_sepala, comp_petala, larg_petala.

## Limitações
Base pequena (150 flores): o teste tem 30 e o intervalo de confiança é largo. Não generalizar para outras espécies, plantas ou regiões.
Versicolor e virginica se sobrepõem: casos com baixa confiança devem ser conferidos por um especialista.
"""
with open(f'{PASTA}/README.md', 'w', encoding='utf8') as f:
    f.write(readme)
shutil.copy(ARQ_CSV, f'{PASTA}/iris.csv')                              # cópia dos dados (a fonte e a licença estão no README e na Tabela 3.1)

# 5) Prova: recarrega o modelo do disco e compara as previsões
recarregado = joblib.load(f'{PASTA}/modelo_classificacao.joblib')
iguais = bool((recarregado.predict(Xc_te) == modelo_clf.predict(Xc_te)).all())

arquivos = [f'{PASTA}/{a}' for a in sorted(os.listdir(PASTA))]
para_que = {'README.md': 'documentação do projeto', 'iris.csv': 'dados usados', 'metricas.json': 'números do teste',
            'modelo_classificacao.joblib': 'modelo de classificação salvo', 'modelo_regressao.joblib': 'modelo de regressão salvo',
            'requirements.txt': 'versões das bibliotecas'}
mostrar(pd.DataFrame({'Arquivo': [os.path.basename(a) for a in arquivos], 'Tamanho (KB)': [os.path.getsize(a) / 1024 for a in arquivos],
                      'Para que serve': [para_que.get(os.path.basename(a), '') for a in arquivos]}),
        'Tabela 18.2: arquivos da pasta entrega_projeto_iris/ (o que vai para o repositório)', casas=1)
print(f'Modelo recarregado do disco dá as MESMAS previsões? {iguais}')
shutil.make_archive(PASTA, 'zip', PASTA)                                # cria entrega_projeto_iris.zip para baixar
try:                                                                    # no Google Colab, oferece o download do zip
    from google.colab import files
    files.download(PASTA + '.zip')
except Exception:
    print(f'Arquivo {PASTA}.zip criado (fora do Colab, procure-o na pasta do notebook).')
**Célula 18.3**: comandos Git/GitHub do fluxo básico

O Git **não roda dentro deste notebook**; a tabela é um roteiro para o terminal (ou para o VS Code).
# @title
# [18.3] Roteiro de Git/GitHub (tabela de referência)

git = pd.DataFrame({
    'Passo': ['Criar o repositório local', 'Ver o que mudou', 'Preparar arquivos para o commit', 'Registrar a versão', 'Ligar ao GitHub',
              'Enviar para o GitHub', 'Criar um ramo de trabalho', 'Baixar mudanças da equipe'],
    'Comando': ['git init', 'git status', 'git add README.md requirements.txt notebook.ipynb',
                'git commit -m "Adiciona modelo de espécies e README"', 'git remote add origin <URL do repositório>',
                'git push -u origin main', 'git checkout -b minha-melhoria', 'git pull'],
    'Para que serve': ['começa a versionar a pasta', 'lista arquivos modificados', 'escolhe o que entra na próxima versão',
                       'salva um ponto no histórico (mensagem clara!)', 'conecta a pasta ao repositório online',
                       'publica os commits', 'trabalha sem mexer na versão principal', 'atualiza sua cópia']})
mostrar(git, 'Tabela 18.3: fluxo básico de Git (cada linha é um passo, na ordem)')
print('Arquivo .gitignore sugerido: __pycache__/, .ipynb_checkpoints/, *.joblib (modelos grandes), dados pessoais.')
print('Nunca suba para o GitHub: senhas, chaves de API, dados pessoais reais (LGPD). A íris não tem dados pessoais, mas o hábito vale para todo projeto.')
**Célula 18.4**: três jeitos de medir a importância das medidas
# @title
# [18.4] Três jeitos de medir a importância das medidas (modelos treinados no treino; permutação na VALIDAÇÃO)

logi = treinados['Regressão logística']                                  # pipeline (escala + logística), treinado no treino
coef_abs = np.abs(logi['m'].coef_).mean(axis=0)                          # |coeficiente| médio entre as 3 espécies (variáveis padronizadas)
imp_arv = rf.feature_importances_                                        # importância por impureza (Random Forest da Aula 9)
perm = permutation_importance(logi, Xc_va, yc_va, n_repeats=30, random_state=SEED, scoring='accuracy')   # embaralha cada coluna 30 vezes

tab_imp3 = pd.DataFrame({'Medida': FEATS, 'Logística: |coef.| médio (padronizado)': coef_abs, 'Floresta: importância por impureza': imp_arv,
                         'Permutação: queda da acurácia (validação)': perm.importances_mean, 'Permutação: desvio': perm.importances_std})
mostrar(tab_imp3.sort_values('Permutação: queda da acurácia (validação)', ascending=False).reset_index(drop=True),
        'Tabela 18.4: importância das medidas por três métodos (a ordem pode diferir: cada método responde a uma pergunta diferente)', casas=3)

fig, eixos = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, col, t in zip(eixos, ['Logística: |coef.| médio (padronizado)', 'Floresta: importância por impureza', 'Permutação: queda da acurácia (validação)'],
                      ['Coeficientes da logística', 'Importância na floresta', 'Importância por permutação']):
    ax.barh(FEATS[::-1], tab_imp3[col].values[::-1], color=AZUL, alpha=0.85); ax.set_title(t, fontsize=10)
fig.suptitle('Figura 18.1: três formas de perguntar "qual medida importa?"', fontweight='bold'); plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(8.5, 3.8))
PartialDependenceDisplay.from_estimator(rf, Xc_tr, ['comp_petala', 'larg_petala'], target='virginica', ax=ax, line_kw={'color': VERMELHO})
ax.figure.suptitle('Figura 18.2: dependência parcial: como a probabilidade média de virginica muda com cada medida da pétala', fontweight='bold', y=1.02)
plt.tight_layout(); plt.show()
print('Correlação e importância NÃO são causa: dizem o que o modelo USA, não o que "faz" a flor ser de uma espécie.')
print('Com variáveis muito correlacionadas (comp_petala e larg_petala), a importância se "reparte" entre elas e cada uma parece menor do que é.')
**Célula 18.5**: análise de erros: onde o modelo erra?

Na íris não há grupos de pessoas para uma análise de **equidade**, mas a mesma ideia vale: **olhar o desempenho por subgrupo** (aqui, por espécie) e **examinar os casos de erro**. Usamos as previsões da **validação cruzada** nas 120 flores de desenvolvimento (o teste não é tocado).
# @title
# [18.5] Análise de erros e desempenho por espécie (previsões por validação cruzada, 120 flores)

pred_cv = cross_val_predict(clone(CANDIDATOS[NOME_FINAL]), Xc_dev, yc_dev, cv=cv5)
tab_esp = []
for esp in ESPECIES:
    m = (yc_dev == esp).values
    tab_esp.append({'Espécie': esp, 'Flores': int(m.sum()), 'Acertos': int((pred_cv[m] == esp).sum()), 'Recall (CV)': float((pred_cv[m] == esp).mean()),
                    'Precisão (CV)': float((yc_dev[pred_cv == esp] == esp).mean()) if (pred_cv == esp).any() else np.nan})
mostrar(pd.DataFrame(tab_esp), 'Tabela 18.5: desempenho por espécie (validação cruzada nas 120 flores)', casas=3)

erros = Xc_dev[pred_cv != yc_dev.values].copy()
erros.insert(0, 'Linha no CSV', erros.index + 2); erros.insert(1, 'Espécie real', yc_dev[pred_cv != yc_dev.values]); erros.insert(2, 'Prevista', pred_cv[pred_cv != yc_dev.values])
mostrar(erros.reset_index(drop=True), f'Tabela 18.6: as {len(erros)} flores classificadas errado (validação cruzada) e as suas medidas (cm)', casas=1)

acertos = Xc_dev[(pred_cv == yc_dev.values) & yc_dev.isin(['versicolor', 'virginica']).values]
comparar = pd.DataFrame({'Medida': FEATS, 'Média nos erros': erros[FEATS].mean().values, 'Média nos acertos (versicolor e virginica)': acertos[FEATS].mean().values})
mostrar(comparar, 'Tabela 18.7: os erros têm medidas "no meio do caminho" entre as duas espécies?', casas=2)
print('Todos os erros estão no par versicolor/virginica, nunca na setosa. Isso orienta a ação: casos dessa região vão para conferência do botânico.')
**Célula 18.6**: checklist de reprodutibilidade
# @title
# [18.6] Checklist de reprodutibilidade (itens verificados pelo código quando possível)

lista = pd.DataFrame({
    'Item': ['Semente fixa em todo o notebook', 'Versões das bibliotecas registradas', 'Fonte e versão dos dados documentadas', 'Pré-processamento dentro de pipeline (sem vazamento)',
             'Teste aberto uma única vez', 'Modelo salvo e recarregado com resultado idêntico', 'README com resultados e limitações', 'Resultado relatado com intervalo de confiança',
             'Sem dados pessoais no repositório', 'Notebook executa do início ao fim'],
    'Como verificar': ['SEED = 42 e random_state nos modelos', 'requirements.txt (Tabela 18.2)', 'Tabelas 3.1 e 3.6', 'ColumnTransformer + Pipeline (Célula 5.4)',
                       'Célula 13.6', 'Célula 18.2', 'README.md', 'Tabela 13.11', 'Tabela 3.1: dados de plantas', 'Executar tudo no Colab'],
    'Situação': ['ok', 'ok' if os.path.exists(f'{PASTA}/requirements.txt') else 'FALTA', 'ok', 'ok', 'ok', 'ok' if iguais else 'FALTA',
                 'ok' if os.path.exists(f'{PASTA}/README.md') else 'FALTA', 'ok', 'ok', 'confira você']})
mostrar(lista, 'Tabela 18.8: checklist de reprodutibilidade')
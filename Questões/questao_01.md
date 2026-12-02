# Questão 01

# Questão 01 - Letra D
Porque o desempenho nos dados usados para criar a regra é otimista: A regra pode ter decorado em algunas casos, só com dados novos ela se generaliza.
---
## Aula 2 · Etapas de um projeto de ML: problema, variáveis e critérios de sucesso

**Fase 1: Definição do problema**

Antes de qualquer modelo, o projeto precisa de um **Canvas**: qual **decisão** será apoiada, qual é a **variável-alvo**, quais variáveis podem ser **entrada (features)** e **como o sucesso será medido**.

Uma variável só pode ser feature se estiver **disponível no momento em que a previsão será usada**. Usar informação do futuro (ou do próprio alvo) é **vazamento de dados (*data leakage*)**: o modelo parece ótimo no teste e falha na vida real.

O **critério de sucesso** deve ser **mensurável** e definido **antes** de ver os resultados.
**Célula 2.1**: definição dos alvos e Canvas de Projeto de ML
# @title
# [2.1] Definição dos alvos e Canvas do Projeto de ML

# ALVO da CLASSIFICAÇÃO: a coluna 'especie' (3 categorias).
# ALVO da REGRESSÃO: 'comp_petala' (comprimento da pétala, em cm). Neste caso a espécie entra como ENTRADA
# (quem mede a flor já sabe a espécie), e a medida de pétala que queremos estimar sai das outras medidas.
contagem = df_bruto['especie'].value_counts().reindex(ESPECIES)
tab_alvo = pd.DataFrame({'Flores': contagem, 'Proporção (%)': (contagem / contagem.sum() * 100).round(1)})
tab_alvo.index.name = 'Espécie'
mostrar(tab_alvo, 'Tabela 2.1: distribuição do alvo de classificação (base balanceada: 50 flores por espécie)', casas=1)

canvas = {
    'Problema': 'Identificar a espécie de uma íris a partir de quatro medidas feitas em campo, e estimar o comprimento da pétala quando ele não puder ser medido.',
    'Decisão apoiada': 'Um técnico de campo registra a espécie sugerida pelo modelo e confere os casos duvidosos (probabilidade baixa) com um botânico.',
    'Tipo de problema': 'Supervisionado: classificação (3 espécies) e regressão (comprimento da pétala). Não supervisionado: grupos naturais de flores.',
    'Variáveis-alvo': 'especie (classificação) e comp_petala (regressão). comp_petala NÃO entra como entrada do modelo de regressão.',
    'Features candidatas': 'comp_sepala, larg_sepala, comp_petala, larg_petala (cm). Para a regressão: comp_sepala, larg_sepala, larg_petala e especie.',
    'Dados disponíveis': f'{df_bruto.shape[0]} flores medidas (Fisher, 1936), 50 por espécie, sem identificação de pessoas.',
    'Critério de sucesso': 'Classificação: acurácia >= 0,93 e recall >= 0,90 em CADA espécie. Regressão: R² >= 0,90. Tudo no TESTE e melhor que o baseline.',
    'Baseline': 'Classificação: prever sempre a mesma espécie (33,3% de acerto). Regressão: prever sempre a média do treino.',
    'Riscos': 'Base pequena (150 flores: o resultado do teste varia muito); vazamento de dados; confusão entre versicolor e virginica; usar o modelo em outra espécie ou região sem reavaliar.'}
mostrar(pd.DataFrame(canvas.items(), columns=['Bloco do Canvas', 'Definição']), 'Tabela 2.2: Canvas do Projeto de ML (cenário didático)')
**Célula 2.2**: vazamento de dados na prática

Vamos **inventar** uma coluna que *parece* inofensiva, `codigo_etiqueta` (um código impresso na etiqueta do herbário **depois** que um botânico identifica a espécie), e ver o que ela faz com o modelo. Para o efeito ficar bem visível, usaremos só as **duas medidas de sépala**, que separam pior as espécies.
# @title
# [2.2] Demonstração de vazamento de dados (data leakage). A coluna 'codigo_etiqueta' é ARTIFICIAL (criada aqui).

demo = df_bruto[['comp_sepala', 'larg_sepala', 'especie']].copy()
rng_demo = np.random.default_rng(SEED)

# Código da etiqueta: 0, 1 ou 2 conforme a espécie (com 3% de ruído). Só existe DEPOIS de identificar a espécie!
codigo = demo['especie'].map({'setosa': 0, 'versicolor': 1, 'virginica': 2}).to_numpy().copy()
troca = rng_demo.random(len(demo)) < 0.03
codigo[troca] = rng_demo.integers(0, 3, troca.sum())
demo['codigo_etiqueta'] = codigo

cv_demo = StratifiedKFold(5, shuffle=True, random_state=SEED)
arvore = DecisionTreeClassifier(max_depth=4, random_state=SEED)
sem = cross_val_score(arvore, demo[['comp_sepala', 'larg_sepala']], demo['especie'], cv=cv_demo, scoring='accuracy').mean()
com = cross_val_score(arvore, demo[['comp_sepala', 'larg_sepala', 'codigo_etiqueta']], demo['especie'], cv=cv_demo, scoring='accuracy').mean()

mostrar(pd.DataFrame({'Features usadas': ['2 medidas de sépala (legítimas)', '2 medidas + codigo_etiqueta (vazamento)'],
                      'Acurácia (validação cruzada)': [sem, com],
                      'Esse modelo funcionaria no campo?': ['Sim, usa só o que se mede ANTES de identificar', 'NÃO: o código só existe DEPOIS da identificação']}),
        'Tabela 2.3: o vazamento "melhora" o resultado e destrói o modelo')
print('Regra de ouro: desconfie de resultados bons demais e pergunte "essa informação existe no momento da previsão?"')
**Célula 2.3**: critérios de sucesso **mensuráveis**, com o baseline calculado
# @title
# [2.3] Critérios de sucesso (definidos ANTES de modelar) e baseline

META_ACC, META_RECALL_MIN, META_R2 = 0.93, 0.90, 0.90    # metas do projeto (constantes usadas até a Aula 13)

acc_baseline = contagem.max() / contagem.sum()            # prever sempre a mesma espécie acerta 1/3

criterios = pd.DataFrame({
    'Problema': ['Classificação (espécie)', 'Classificação (espécie)', 'Regressão (comp_petala)'],
    'Métrica': ['Acurácia', 'Menor recall entre as 3 espécies', 'R²'],
    'Baseline': [f'{br(acc_baseline, 3)} (sempre a mesma espécie)', '0,000 (duas espécies nunca são reconhecidas)', '0,000 (prever a média)'],
    'Meta no teste': [f'>= {br(META_ACC, 2)}', f'>= {br(META_RECALL_MIN, 2)}', f'>= {br(META_R2, 2)}'],
    'Por que esta métrica?': ['Base balanceada: a acurácia é informativa', 'Garante que NENHUMA espécie fique para trás',
                              'Mede quanto da variação do comprimento da pétala o modelo explica']})
mostrar(criterios, 'Tabela 2.4: critérios de sucesso e baseline')
print('Atenção: com 150 flores, o teste terá só 30 flores (10 por espécie). Cada erro vale 3,3 pontos percentuais de acurácia!')
**Célula 2.4**: Canvas de **proposta de projeto** (modelo para a sua equipe preencher)

Os quadros anteriores definem o **problema de ML** e os critérios de sucesso. Este segundo quadro organiza a **proposta do projeto** como um todo (equipe, objetivos, entregas, cronograma, riscos e ética). A coluna do meio traz o **exemplo preenchido** para o cenário das íris; a coluna da direita é para a **sua equipe**.
# @title
# [2.4] Canvas de proposta de projeto (exemplo preenchido + coluna para a equipe)

proposta = pd.DataFrame({
    'Bloco': ['1. Título do projeto', '2. Equipe e papéis', '3. Justificativa', '4. Objetivo geral', '5. Objetivos específicos (mensuráveis)',
              '6. Perguntas de pesquisa', '7. Dados (fonte, licença, LGPD)', '8. Técnicas de ML planejadas', '9. Métricas e metas',
              '10. Entregas', '11. Cronograma (aulas)', '12. Riscos e mitigação', '13. Ética e responsabilidade'],
    'Exemplo (íris, cenário didático)': [
        'Identificação de espécies de íris por medidas de campo', 'integrantes + papéis (dados, modelagem, comunicação)',
        'Medir é barato; conhecer a espécie exige um especialista. Um modelo pode triar os casos fáceis.',
        'Construir modelos que identifiquem a espécie e estimem medidas faltantes.',
        'Acurácia >= 0,93 e recall >= 0,90 por espécie no teste; R² >= 0,90 na regressão; descrever os grupos naturais.',
        'Qual espécie é esta flor? Quanto mede a pétala? Existem grupos naturais sem olhar a espécie?',
        'Base pública clássica (Fisher, 1936; repositório UCI); sem dados pessoais; citar a fonte e a versão do arquivo.',
        'Regressão Linear/Ridge/Lasso, Logística, k-NN, Árvore, Random Forest, SVM, K-Means, Hierárquico, DBSCAN, PCA, t-SNE.',
        'Acurácia, precisão, recall, F1 (macro), AUC, R², MAE; silhueta e ARI para agrupamento; validação cruzada de 5 dobras.',
        'Notebook, modelo salvo, README, relatório (2 a 4 páginas), resumo de 5 linhas, apresentação de 10 min.',
        'Aulas 1 a 3: problema e dados | 4 e 5: preparação | 6 a 13: modelos e avaliação | 14 a 17: grupos | 18 a 20: comunicação.',
        'Base pequena (validação cruzada e intervalo de confiança); vazamento (usar só o que existe antes da previsão); generalização (outras espécies).',
        'Revisão por especialista nos casos duvidosos; transparência sobre os limites; não generalizar para outras plantas ou regiões.'],
    'Sua equipe (preencha)': ['______________'] * 13})
mostrar(proposta, 'Tabela 2.5: Canvas de proposta de projeto (exemplo preenchido e coluna para a sua equipe)')
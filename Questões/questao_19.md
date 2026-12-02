# Questão 19

# Questão 19

**a)** Flores: 3 + 25 + 44 + 48 = **120**. Acertos: 1 + 22 + 44 + 48 = **115**. Erros: **5**. Acurácia = 115/120 = **0,958**. Erros: **2 na faixa < 0,60** e **3 na faixa 0,60–0,80**; nenhum erro com confiança ≥ 0,80.

**b)** Encaminhadas: 3 + 25 = **28 flores (23,3 %)**. A regra captura **os 5 erros (100 %)**. Custo: o botânico precisa revisar 28 flores, das quais 23 o modelo já tinha acertado (trabalho manual, tempo); em troca, as 92 flores restantes (76,7 %) ficam com 100 % de acerto.

**c)** Exemplo (≤ 5 linhas):
"Medimos 150 flores de íris e treinamos um modelo que identifica a espécie a partir de 4 medidas da flor.
Em 30 flores que o modelo nunca tinha visto, ele acertou 93,3 % (28 de 30).
Como o teste é pequeno, o acerto real deve ficar entre 83 % e 100 %.
Os poucos erros acontecem entre duas espécies muito parecidas (versicolor e virginica).
Recomendamos usar o modelo como apoio e enviar ao botânico os casos em que ele está pouco confiante."

**d)** Nota = (soma das notas / soma máxima) × 10 = (4 + 3 + 3 + 4) / (4 × 4) × 10 = 14/16 × 10 = **8,75**.
---
## Aula 20 · Apresentações finais, devolutiva e encerramento

**Fase 6: Apresentação final · Avaliação AV3 (continuação)**

Cada equipe apresenta por **10 minutos**, seguidos de **5 minutos de perguntas**. Quem assiste anota **uma pergunta** e **um ponto forte** e avalia pela **rubrica**. No fim: **devolutiva coletiva**, **autoavaliação individual**, **avaliação entre pares**, **avaliação do componente** e a **roda final**: *o que levo de Machine Learning para a minha vida profissional?*
**Célula 20.1**: roteiro de 10 minutos e preparação para as perguntas
# @title
# [20.1] Roteiro da apresentação (10 min) e perguntas prováveis

roteiro = pd.DataFrame({
    'Bloco': ['Abertura e problema', 'Dados e preparação', 'Método e comparação de modelos', 'Resultados no teste', 'Grupos naturais (não supervisionado)',
              'Limitações, ética e recomendações', 'Encerramento'],
    'Minutos': [1.0, 1.5, 2.0, 2.0, 1.5, 1.5, 0.5],
    'Material de apoio': ['Canvas (Tabela 2.2)', 'Tabelas 3.1 e 5.1', 'Tabelas 12.4 e 13.7', 'Tabela 13.11 e Figura 19.1',
                          'Tabela 15.3 e Figura 17.2', 'Tabelas 18.5 e 18.6', 'Resumo de 5 linhas (Célula 19.2)']})
assert abs(roteiro['Minutos'].sum() - 10) < 1e-9, 'O roteiro deve somar 10 minutos'
mostrar(roteiro, f'Tabela 20.1: roteiro de 10 minutos (total = {roteiro["Minutos"].sum():.0f} min), cada linha com seu material de apoio', casas=1)

perguntas = pd.DataFrame({
    'Pergunta provável': ['Por que usar o recall por espécie além da acurácia?', 'Como vocês evitaram vazamento de dados?', 'Por que o teste só foi aberto uma vez?',
                          'Por que escolheram o modelo mais simples?', 'O que garante que o modelo funciona com flores novas?', 'O que os grupos do K-Means mostram?',
                          'Quais são as limitações de uma base de 150 flores?'],
    'Onde está a resposta': ['Aulas 2 e 11 (Tabelas 2.4 e 11.2)', 'Aulas 2 e 5 (Tabela 2.3 e Célula 5.4)', 'Aula 13 (Célula 13.6)',
                             'Aula 13 (Tabela 13.7)', 'Aulas 12 e 13 (Tabelas 12.4 e 13.11)', 'Aulas 15 e 17 (Tabelas 15.2 e 15.3)', 'Aulas 12, 13 e 18 (Tabelas 12.3 e 13.11)']})
mostrar(perguntas, 'Tabela 20.2: perguntas que a plateia pode fazer e onde encontrar a resposta neste notebook')
**Célula 20.2**: rubrica da apresentação final (proposta)
# @title
# [20.2] Rubrica da apresentação (peso de cada critério somando 10 pontos: PROPOSTA)

crit = pd.DataFrame({'Critério': ['Domínio do conteúdo técnico', 'Clareza e linguagem', 'Uso do tempo (10 min)', 'Visuais', 'Respostas às perguntas', 'Trabalho em equipe'],
                     'Peso (pontos)': [2.5, 2.0, 1.5, 1.5, 1.5, 1.0]})
assert abs(crit['Peso (pontos)'].sum() - 10) < 1e-9
mostrar(crit, f'Tabela 20.3: critérios e pesos (total = {crit["Peso (pontos)"].sum():.0f} pontos)', casas=1)

def nota_apresentacao(notas_0a4):
    """Nota final (0 a 10): cada critério recebe 0 a 4, ponderado pelo peso."""
    return round(sum(n / 4 * p for n, p in zip(notas_0a4, crit['Peso (pontos)'])), 2)

print('Exemplo (notas 4, 3, 3, 4, 3, 4):', br(nota_apresentacao([4, 3, 3, 4, 3, 4]), 2), 'em 10 pontos.')
ficha = pd.DataFrame({'Equipe avaliada': ['______'], 'Ponto forte': ['______________________'], 'Pergunta que fiz': ['______________________'],
                      'Notas por critério (0 a 4)': ['__, __, __, __, __, __']})
mostrar(ficha, 'Tabela 20.4: ficha de anotação de quem assiste (preencher à mão)')
**Célula 20.3**: painel final: as 10 entregas e o Canvas **previsto × realizado**
# @title
# [20.3] Painel de encerramento: entregas e Canvas (metas x resultados)

entregas = [
    ('1. Canvas do projeto', 'Tabelas 2.2 e 2.5', True), ('2. Dicionário de dados e EDA', 'Tabelas 3.1 a 3.6', True),
    ('3. Limpeza documentada', 'Tabelas 4.1 a 4.3', True), ('4. Pipeline de pré-processamento', 'Célula 5.4', True),
    ('5. Modelos supervisionados comparados', 'Tabelas 12.4 e 13.7', True), ('6. Avaliação final no teste', 'Tabela 13.11', True),
    ('7. Agrupamento e perfis', 'Tabelas 15.2 e 16.4', True), ('8. Visualização (PCA e t-SNE)', 'Figuras 17.2 e 17.3', True),
    ('9. Reprodutibilidade (requirements, README, modelo salvo)', 'Tabela 18.2', all(os.path.exists(a) for a in arquivos)),
    ('10. Relatório, resumo e apresentação', 'Tabelas 19.1 a 19.5 e 20.1', True)]
mostrar(pd.DataFrame({'Entrega': [e[0] for e in entregas], 'Onde está': [e[1] for e in entregas],
                      'Arquivos conferidos pelo código?': ['sim' if e[0].startswith('9.') else 'não (conferência humana)' for e in entregas],
                      'Situação': ['ok' if e[2] else 'PENDENTE' for e in entregas]}),
        'Tabela 20.5: as 10 entregas do projeto (a equipe confere cada uma antes de apresentar)')

canvas_final = pd.DataFrame({
    'Critério definido na Aula 2': ['Acurácia >= 0,93 (classificação)', 'Menor recall por espécie >= 0,90', 'R² >= 0,90 (comp_petala)'],
    'Meta': [META_ACC, META_RECALL_MIN, META_R2],
    'Resultado no teste': [acc_te, rec_te.min(), r2_te]})
canvas_final['Previsto x realizado'] = np.where(canvas_final['Resultado no teste'] >= canvas_final['Meta'] - 1e-9, 'meta atingida', 'meta NÃO atingida')
mostrar(canvas_final, 'Tabela 20.6: Canvas, o que foi previsto (Aula 2) e o que foi realizado (Aula 13)')
print(f'Lembrete: a meta de acurácia foi atingida por margem mínima (1 flor a menos e ela cairia para {br(acc_te - 1/30, 3)}): o IC de 95% é largo ({br(ic_acc[0], 2)} a {br(ic_acc[1], 2)}).')
**Célula 20.4**: resumo de **todos** os experimentos e mapa dos algoritmos
# @title
# [20.4] Todos os experimentos registrados e o "mapa" das técnicas do curso

tab_exp = pd.DataFrame(EXPERIMENTOS)
for prob in ['Classificação', 'Regressão']:
    t = tab_exp[tab_exp['Problema'] == prob].drop(columns='Problema').reset_index(drop=True)
    mostrar(t, f'Tabela 20.7 ({prob}): todos os modelos registrados ao longo do curso (validação, validação cruzada e teste final)')

mapa = pd.DataFrame({
    'Técnica': ['Regressão Linear / Ridge / Lasso', 'Regressão Logística', 'k-NN', 'Árvore de Decisão', 'Random Forest', 'SVM', 'Naive Bayes (extra)',
                'K-Means', 'Hierárquico', 'DBSCAN', 'PCA', 't-SNE'],
    'Tipo': ['Supervisionado (regressão)', 'Supervisionado (classificação)', 'Supervisionado (ambos)', 'Supervisionado (ambos)', 'Supervisionado (ambos)',
             'Supervisionado (ambos)', 'Supervisionado (classificação)', 'Não supervisionado (agrupamento)', 'Não supervisionado (agrupamento)',
             'Não supervisionado (agrupamento)', 'Não supervisionado (redução)', 'Não supervisionado (visualização)'],
    'Precisa de escala?': ['sim', 'sim', 'SIM (distância)', 'não', 'não', 'SIM', 'não', 'SIM (distância)', 'SIM (distância)', 'SIM (distância)', 'SIM', 'sim'],
    'Hiperparâmetros-chave': ['alpha (Ridge, Lasso)', 'C, penalidade', 'k, distância', 'max_depth, min_samples_leaf', 'n_estimators, min_samples_leaf, max_features',
                              'kernel, C, gamma', 'var_smoothing', 'k, n_init', 'linkage, n_clusters', 'eps, min_samples', 'n_components', 'perplexity'],
    'Ponto forte': ['simples e interpretável', 'probabilidades e odds ratio', 'sem treino, intuitivo', 'regras legíveis', 'robusta e estável', 'fronteiras complexas',
                    'rápido, bom baseline', 'rápido e simples', 'dendrograma, sem escolher k antes', 'formas livres e detecção de ruído', 'rápido e interpretável (cargas)',
                    'revela vizinhanças locais'],
    'Cuidado': ['relação precisa ser aproximadamente linear', 'limiar de decisão', 'lento com muitos dados; escala', 'overfitting', 'menos interpretável', 'escolher kernel e C',
                'supõe variáveis independentes', 'grupos esféricos; depende de k', 'custo alto em bases grandes', 'sensível ao eps', 'só captura estrutura linear',
                'não interpretar distâncias; muda com a semente'],
    'Aulas': ['6 e 13', '7', '8', '8', '9', '10', '11', '14 e 15', '16', '16', '17', '17']})
mostrar(mapa, 'Tabela 20.8: mapa das técnicas de Machine Learning do curso')
**Célula 20.5**: glossário
# @title
# [20.5] Glossário dos termos do curso

glossario = pd.DataFrame(sorted([
    ('Acurácia', 'proporção de acertos; pode enganar com classes desbalanceadas'),
    ('AUC', 'área sob a curva ROC; mede o quão bem o modelo ordena os casos, em todos os limiares'),
    ('ARI (índice de Rand ajustado)', 'compara um agrupamento com rótulos conhecidos (1 = igual; 0 = acaso)'),
    ('Baseline', 'modelo simples de referência (ex.: sempre prever a classe mais comum)'),
    ('Bootstrap', 'reamostragem com reposição, usada aqui para estimar o intervalo de confiança'),
    ('Canvas de projeto', 'quadro que resume problema, decisão apoiada, alvo, dados, métricas, riscos e entregas'),
    ('Centroide', 'centro (média) de um grupo no K-Means'),
    ('Data leakage (vazamento)', 'usar informação indisponível no momento da previsão'),
    ('Dendrograma', 'árvore que mostra a sequência de fusões do agrupamento hierárquico'),
    ('Feature', 'variável de entrada do modelo'),
    ('F1', 'média harmônica de precisão e recall'),
    ('Hiperparâmetro', 'configuração do algoritmo escolhida por quem modela (ex.: k, C, profundidade)'),
    ('Imputação', 'preenchimento de valores ausentes'),
    ('Inércia', 'soma das distâncias ao quadrado até o centroide (K-Means)'),
    ('Limiar', 'probabilidade a partir da qual o modelo prevê a classe positiva'),
    ('Matriz de confusão', 'tabela de acertos e erros (VP, FP, FN, VN)'),
    ('Overfitting', 'o modelo decora o treino e erra em dados novos'),
    ('Pipeline', 'sequência encadeada de etapas (pré-processamento + modelo)'),
    ('Precisão', 'dos casos que o modelo marcou como de uma classe, quantos eram de fato'),
    ('Recall', 'dos casos reais de uma classe, quantos o modelo encontrou'),
    ('Regularização', 'penalidade que simplifica o modelo (Ridge, Lasso)'),
    ('Silhueta', 'índice de -1 a 1 da coesão e separação dos grupos'),
    ('Underfitting', 'o modelo é simples demais e erra no treino e na validação'),
    ('Validação cruzada', 'avaliação repetida em k divisões diferentes dos dados'),
    ('Vetor de suporte', 'ponto próximo da fronteira que define a SVM')]), columns=['Termo', 'Significado'])
mostrar(glossario, 'Tabela 20.9: glossário (ordem alfabética)')
**Célula 20.6**: avaliações do encerramento (modelos para preencher)
# @title
# [20.6] Autoavaliação, avaliação entre pares e avaliação do componente (modelos para preencher)

competencias = ['Definir problema, alvo e critérios de sucesso', 'Explorar e limpar dados', 'Montar um pipeline sem vazamento',
                'Treinar e comparar modelos supervisionados', 'Avaliar com métricas e validação cruzada', 'Aplicar agrupamento e redução de dimensionalidade',
                'Documentar e tornar o trabalho reprodutível', 'Comunicar resultados a públicos diferentes']
auto = pd.DataFrame({'Competência': competencias, 'Minha nota (1 a 5)': ['__'] * len(competencias), 'Evidência (onde mostrei isso?)': ['______________'] * len(competencias)})
mostrar(auto, 'Tabela 20.10: autoavaliação individual (1 = preciso evoluir; 5 = faço com autonomia)')

pares = pd.DataFrame({'Colega': ['______'], 'Contribuiu com ideias (1 a 5)': ['__'], 'Cumpriu prazos (1 a 5)': ['__'], 'Colaborou com a equipe (1 a 5)': ['__'],
                      'Comentário construtivo': ['______________']})
mostrar(pares, 'Tabela 20.11: avaliação entre pares (uma linha por colega)')

componente = pd.DataFrame({'Aspecto': ['Clareza das aulas', 'Qualidade dos exemplos e atividades', 'Ritmo do conteúdo', 'Utilidade para minha vida profissional'],
                           'Nota (1 a 5)': ['__'] * 4, 'Sugestão': ['______________'] * 4})
mostrar(componente, 'Tabela 20.12: avaliação do componente pelos estudantes')
print('Roda final: o que levo de Machine Learning para a minha vida profissional? (responda na Questão 20)')
---
## Referências e para saber mais

**Dados**

- FISHER, R. A. The use of multiple measurements in taxonomic problems. **Annals of Eugenics**, v. 7, n. 2, p. 179-188, 1936. (origem da base Iris)
- DUA, D.; GRAFF, C. **UCI Machine Learning Repository: Iris**. Irvine: University of California. Disponível em: <https://archive.ics.uci.edu/dataset/53/iris>.
- UCI Machine Learning Repository: **Wine** (usada na prova prática simulada da Aula 10, distribuída com o scikit-learn).

**Livros e artigos**

- CHAPMAN, P. et al. **CRISP-DM 1.0: Step-by-step data mining guide**. SPSS Inc., 2000. (ciclo do projeto de dados)
- GÉRON, A. **Mãos à obra: aprendizado de máquina com Scikit-Learn, Keras e TensorFlow**. Alta Books. (Aulas 5 a 17)
- HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. **The Elements of Statistical Learning**. 2. ed. Springer, 2009. (teoria dos algoritmos)
- JAMES, G. et al. **An Introduction to Statistical Learning**. 2. ed. Springer, 2021. (versão introdutória, com acesso aberto)
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. **Journal of Machine Learning Research**, v. 12, p. 2825-2830, 2011.
- HARRIS, C. R. et al. Array programming with NumPy. **Nature**, v. 585, p. 357-362, 2020.
- McKINNEY, W. Data Structures for Statistical Computing in Python. **Proceedings of the 9th Python in Science Conference**, 2010. (pandas)
- HUNTER, J. D. Matplotlib: A 2D Graphics Environment. **Computing in Science & Engineering**, v. 9, n. 3, p. 90-95, 2007.
- VAN DER MAATEN, L.; HINTON, G. Visualizing Data using t-SNE. **Journal of Machine Learning Research**, v. 9, p. 2579-2605, 2008.
- ESTER, M. et al. A density-based algorithm for discovering clusters in large spatial databases with noise (DBSCAN). **KDD-96**, 1996.

**Documentação e legislação**

- scikit-learn: <https://scikit-learn.org/stable/user_guide.html>
- pandas: <https://pandas.pydata.org/docs/>
- BRASIL. **Lei nº 13.709, de 14 de agosto de 2018** (Lei Geral de Proteção de Dados Pessoais, LGPD). (a íris não tem dados pessoais, mas o cuidado vale para os seus próximos projetos)
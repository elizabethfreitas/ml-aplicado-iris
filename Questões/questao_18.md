# Questão 18

# Questão 18

**a)** Sem semente: **2 valores distintos** (0,933 e 0,900). Com semente 42: **1 valor** (0,933 em todas). Fixar a semente é indispensável porque o algoritmo tem partes aleatórias (bootstrap, sorteio de medidas); sem ela, ninguém (nem você) consegue **repetir e conferir** o mesmo número.

**b)** Pasta `entrega_projeto_iris/`:
1. `README.md` – documentação do projeto;
2. `iris.csv` – os dados usados;
3. `metricas.json` – números do teste;
4. `modelo_classificacao.joblib` – modelo de classificação salvo (pipeline);
5. `modelo_regressao.joblib` – modelo de regressão salvo;
6. `requirements.txt` – versões das bibliotecas.
`.gitignore`: ex. `__pycache__/`, `.ipynb_checkpoints/` ou `*.joblib` grandes. Nunca subir: **dados pessoais** (e senhas/chaves de acesso).

**c)** **Concordam no principal**: as duas medidas da pétala são as mais importantes nos três métodos (larg_petala 1º, comp_petala 2º). **Discordam nas sépalas**: logística e floresta põem comp_sepala acima de larg_sepala; a permutação inverte (0,071 × 0,061). Podem discordar porque medem coisas diferentes (coeficiente de um modelo linear; impureza dentro da floresta, que divide crédito entre medidas correlacionadas; queda real de acurácia na validação). Importância diz **como o modelo usa a medida**, não que ela **causa** a espécie na natureza.

**d)** Acurácia = (40 + 38 + 37) / 120 = 115 / 120 = **0,958**. Recall: setosa 40/40 = **1,000**; versicolor 38/40 = **0,950**; virginica 37/40 = **0,925**. Os 5 erros estão todos na confusão **versicolor ↔ virginica** (sobreposição vista na EDA). O projeto deve **analisar e documentar** esses casos, declará-los como limitação e encaminhar os casos de baixa confiança a um especialista (ver Questão 19).
---
## Aula 19 · Comunicação de resultados: relatório, resumo e ensaio

**Fase 6: Comunicação e entrega (parte 2) · Avaliação AV3 (em equipe)**

Comunicar bem é parte do trabalho técnico. Princípios:

- **Comece pela conclusão**, depois mostre as evidências.
- **Um gráfico, uma mensagem**: título que diz o que ver.
- **Números com contexto**: baseline, intervalo de confiança e limitações.
- **Público diferente, texto diferente**: o botânico, o gestor e o técnico de campo precisam de versões diferentes.
- **Honestidade**: relate o que não funcionou e os limites do estudo.
**Célula 19.1**: roteiro do relatório: cada bloco usa números **calculados** neste notebook
# @title
# [19.1] Roteiro do relatório: cada bloco usa números calculados neste notebook

n_erros = int((pred_cv != yc_dev.values).sum())
roteiro_rel = pd.DataFrame({
    'Seção': ['Problema', 'Dados', 'Comparação de modelos', 'Resultado final (classificação)', 'Resultado final (regressão)', 'Grupos naturais', 'Limitações'],
    'Número a citar': [f'metas: acurácia >= {br(META_ACC, 2)}, recall >= {br(META_RECALL_MIN, 2)} por espécie, R² >= {br(META_R2, 2)}',
                       '150 flores, 3 espécies de 50, 4 medidas em cm; 3 linhas repetidas mantidas',
                       f'melhor média em CV: {lab.iloc[0]["Modelo"]} ({br(lab.iloc[0]["Acurácia (média)"], 3)}); final por simplicidade: {NOME_FINAL}',
                       f'acurácia no teste {br(acc_te, 3)} (IC 95%: {br(ic_acc[0], 2)} a {br(ic_acc[1], 2)}); baseline {br(base_acc_te, 3)}',
                       f'R² no teste {br(r2_te, 3)}; erro médio {br(mae_te, 2)} cm',
                       f'K-Means (k = 3): ARI {br(ari3, 2)}; PC1 + PC2 explicam {br(var[:2].sum() * 100, 1)}% da variação',
                       f'teste com só 30 flores; {n_erros} erros na validação cruzada, todos entre versicolor e virginica'],
    'Origem no notebook': ['Tabelas 2.2 e 2.4', 'Tabelas 3.1 e 4.2', 'Tabela 13.7', 'Tabelas 13.9 e 13.11', 'Tabela 13.12', 'Tabelas 15.3 e 17.1', 'Tabelas 13.11 e 18.6']})
mostrar(roteiro_rel, 'Tabela 19.1: números que vão para o relatório e onde encontrá-los')
**Célula 19.2**: resumo em linguagem simples (máximo de 5 linhas)
# @title
# [19.2] Resumo em linguagem simples (máximo de 5 linhas), com números gerados pelo código

linhas_resumo = [
    'Medimos 150 flores de íris (três espécies) e treinamos modelos para descobrir a espécie a partir de quatro medidas.',
    f'Em 30 flores nunca vistas, o melhor modelo acertou a espécie de {br(acc_te * 100, 0)}% delas (intervalo provável: {br(ic_acc[0] * 100, 0)}% a {br(ic_acc[1] * 100, 0)}%).',
    'A espécie setosa é identificada com facilidade; o difícil é separar versicolor de virginica, que se parecem.',
    f'O comprimento da pétala pode ser estimado com erro médio de {br(mae_te, 1)} cm.',
    'Como a base é pequena, casos duvidosos devem ser conferidos por um especialista.']
assert len(linhas_resumo) <= 5, 'O resumo deve ter no máximo 5 linhas'
for l in linhas_resumo:
    print('•', l)
print(f'\nTamanho do resumo: {len(linhas_resumo)} linhas, {sum(len(l.split()) for l in linhas_resumo)} palavras. Sem jargão: ninguém precisa saber o que é "recall" para entender.')
**Célula 19.3**: um gráfico que comunica: a **confiança** do modelo × os acertos

Uma mensagem útil para quem usa o modelo: **"quando o modelo está confiante, ele acerta mais"**. Verificamos isso com as probabilidades obtidas por **validação cruzada** nas 120 flores de desenvolvimento.
# @title
# [19.3] Confiança (maior probabilidade) x acerto, com validação cruzada nas 120 flores

prob_cv3 = cross_val_predict(clone(CANDIDATOS[NOME_FINAL]), Xc_dev, yc_dev, cv=cv5, method='predict_proba')
classes_ord = sorted(yc_dev.unique())
conf = prob_cv3.max(axis=1)
previsto = np.array(classes_ord)[prob_cv3.argmax(axis=1)]
acertou = previsto == yc_dev.values

faixas = pd.cut(conf, [0, 0.6, 0.8, 0.95, 1.0001], labels=['< 0,60', '0,60 a 0,80', '0,80 a 0,95', '>= 0,95'], right=False)
tab_conf = pd.DataFrame({'Faixa de confiança': faixas, 'Acertou': acertou}).groupby('Faixa de confiança', observed=False).agg(Flores=('Acertou', 'size'), Acertos=('Acertou', 'sum'))
tab_conf['Taxa de acerto'] = np.where(tab_conf['Flores'] > 0, tab_conf['Acertos'] / tab_conf['Flores'].replace(0, np.nan), np.nan)
mostrar(tab_conf, 'Tabela 19.2: quanto maior a confiança do modelo, maior a taxa de acerto (120 flores, validação cruzada)', casas=3)

fig, eixos = plt.subplots(1, 2, figsize=(12, 4))
eixos[0].hist([conf[acertou], conf[~acertou]], bins=np.linspace(0.3, 1.0, 15), stacked=True, color=[AZUL, VERMELHO], label=['acertou', 'errou'])
eixos[0].set_xlabel('confiança do modelo (maior probabilidade)'); eixos[0].set_ylabel('nº de flores'); eixos[0].legend()
eixos[0].set_title('Os erros se concentram nas confianças baixas')
cm_x = tab_conf['Taxa de acerto']
eixos[1].bar(range(len(cm_x)), cm_x.fillna(0).values, color=VERDE, alpha=0.85); eixos[1].set_xticks(range(len(cm_x))); eixos[1].set_xticklabels(cm_x.index)
eixos[1].set_ylim(0, 1.05); eixos[1].set_ylabel('taxa de acerto'); eixos[1].set_xlabel('faixa de confiança'); eixos[1].set_title('Taxa de acerto por faixa de confiança')
fig.suptitle('Figura 19.1: quando o modelo está confiante, ele acerta mais (regra de encaminhamento: confiança baixa vai ao botânico)', fontweight='bold')
plt.tight_layout(); plt.show()

abaixo = conf < 0.8
print(f'Regra proposta: encaminhar ao botânico as flores com confiança < 0,80. Isso encaminharia {int(abaixo.sum())} das 120 flores ({br(abaixo.mean() * 100, 1)}%),')
print(f'e capturaria {int(((~acertou) & abaixo).sum())} dos {int((~acertou).sum())} erros. É uma proposta didática: o limite de 0,80 deve ser discutido com quem usa o modelo.')
**Célula 19.4**: estrutura do relatório, rubrica do ensaio e pontuação da AV3

> **Atenção:** a rubrica, os pesos e a distribuição de pontos abaixo são **propostas didáticas**; o professor pode ajustá-los.
# @title
# [19.4] Relatório (2 a 4 páginas), rubrica do ensaio e AV3

relatorio = pd.DataFrame({
    'Seção': ['Título e equipe', 'Resumo para público não técnico', 'Problema e objetivo', 'Dados e preparação', 'Métodos',
              'Resultados', 'Limitações e riscos', 'Recomendações', 'Referências'],
    'Conteúdo esperado': ['nome do projeto, integrantes, data', 'até 5 linhas, sem jargão', 'pergunta e critério de sucesso (Canvas)',
                          'origem, versão, limpeza, divisão treino/validação/teste', 'algoritmos comparados e como o modelo final foi escolhido',
                          'tabela de resultados no teste + 1 gráfico que comunica', 'base pequena, intervalo de confiança, generalização',
                          'próximos passos acionáveis', 'bibliotecas, livros, base de dados e documentação citados'],
    'Tamanho sugerido': ['cabeçalho', '5 linhas', '1/4 de página', '1/2 página', '1/2 página', '1 página', '1/2 página', '1/4 de página', '1/4 de página']})
mostrar(relatorio, 'Tabela 19.3: estrutura sugerida para o relatório (2 a 4 páginas)')

rubrica = pd.DataFrame({
    'Critério': ['Clareza', 'Uso do tempo', 'Visuais', 'Linguagem'],
    '4 (excelente)': ['mensagem central compreendida por qualquer pessoa', 'termina em 5 min, sem pressa nem sobra', 'figuras legíveis e com título', 'sem jargão, exemplos concretos'],
    '3 (bom)': ['ideia clara, com um ou outro trecho confuso', 'passa ou sobra até 1 min', 'figuras corretas, algumas pequenas demais', 'poucos termos técnicos sem explicação'],
    '2 (regular)': ['ideia aparece, mas desorganizada', 'passa ou sobra até 2 min', 'figuras sem título ou ilegíveis', 'jargão frequente'],
    '1 (precisa melhorar)': ['difícil entender o objetivo', 'estoura muito o tempo ou não conclui', 'sem apoio visual útil', 'linguagem confusa ou apenas técnica']})
mostrar(rubrica, 'Tabela 19.4: rubrica do ensaio (proposta): dê de 1 a 4 em cada critério')

def pontuar_rubrica(notas, maximo=4):
    """Converte as notas da rubrica (1 a 4 por critério) em nota de 0 a 10."""
    return round(sum(notas.values()) / (maximo * len(notas)) * 10, 1)

exemplo_notas = {'Clareza': 4, 'Uso do tempo': 3, 'Visuais': 3, 'Linguagem': 4}          # EXEMPLO (substitua pelas notas do ensaio)
print(f'Exemplo: notas {exemplo_notas} => nota de {br(pontuar_rubrica(exemplo_notas))} em 10.')

av3 = pd.DataFrame({'Componente da AV3': ['Relatório final (2 a 4 páginas)', 'Notebook reproduzível', 'Resumo para público não técnico', 'Apresentação / ensaio', 'Trabalho em equipe'],
                    'Pontos (proposta)': [3.0, 3.0, 1.0, 2.0, 1.0]})
mostrar(av3, f'Tabela 19.5: distribuição de pontos da AV3 (proposta; total = {av3["Pontos (proposta)"].sum():.0f} pontos)', casas=1)
assert abs(av3['Pontos (proposta)'].sum() - 10) < 1e-9
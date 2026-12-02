# Questão 20

# Questão 20

**a)** Nota = Σ (nota/4) × peso:
- Domínio técnico: 3/4 × 2,5 = 1,875
- Clareza: 4/4 × 2,0 = 2,000
- Tempo: 4/4 × 1,5 = 1,500
- Visuais: 3/4 × 1,5 = 1,125
- Perguntas: 2/4 × 1,5 = 0,750
- Equipe: 4/4 × 1,0 = 1,000
**Total = 8,25**

**b)** 1,0 + 1,5 + 2,0 + 2,0 + 1,5 + 1,5 + 0,5 = **10,0 min**. Se estourar 1 min, encurtaria o bloco **"Grupos naturais (não supervisionado)"** (1,5 → 0,5 min): é complementar ao objetivo principal (classificar a espécie), enquanto problema, método, resultados no teste e limitações são essenciais para a decisão.

**c)** **Sim**, todas foram atingidas, mas no limite. A mais frágil é o **menor recall por espécie = 0,900, exatamente igual à meta (margem zero)** – um único erro a mais numa espécie a derrubaria (a acurácia 0,933 também tem margem de só 0,003). A equipe deve declarar: "as metas foram atingidas **no limite**; o teste tem só 30 flores, o intervalo de confiança vai de 83 % a 100 %, e o resultado precisa ser confirmado com mais dados."

**d)** "Na validação cruzada repetida (5 × 3, 120 flores), o SVM teve 0,972 ± 0,026 e a regressão logística 0,958 ± 0,031. A diferença (0,014) é **menor que um desvio-padrão**: o limite é 0,972 − 0,026 = 0,946, e a logística está acima dele, ou seja, estão **empatados estatisticamente**. Entre os empatados escolhemos o **mais simples** (complexidade 1 contra 5 do SVM): é mais fácil de explicar, mais rápido, dá probabilidades e coeficientes interpretáveis, e tem menos risco de overfitting. No teste, ele confirmou a meta (0,933)."
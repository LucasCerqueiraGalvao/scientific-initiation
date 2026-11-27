# Prompt para o Claude Design — Apresentação XII Encontro do Estudante Pesquisador

> Anexe junto com este prompt: `logo_unisantos.png` (logo branca sobre fundo azul `#17375E`, 177×71 px).
> Opcional: `modelo_ppt_Encontro_EP_2026.pptx` como referência visual da identidade do evento.

---

## 1. Seu papel e o nível de liberdade

Você vai criar uma **apresentação científica em HTML**, com muitas animações, para eu apresentar o resultado final da minha Iniciação Científica no **XII Encontro do Estudante Pesquisador** da Universidade Católica de Santos.

Abaixo eu te entrego **todo o conteúdo**: a história, o texto, os números exatos e as minhas sugestões de quais gráficos e tabelas usar em cada momento. **O design é seu.** Use o seu sistema de design e toda a sua criatividade: layout, tipografia, composição, ritmo, tipos de transição, coreografia das animações, ilustrações, microinterações e até a escolha de outro tipo de gráfico, se você achar um que conte melhor a história. Minhas sugestões visuais são um ponto de partida, não uma camisa de força. Se achar que um slide fica melhor dividido em dois, ou dois slides fundidos em um, faça isso.

Existem apenas **quatro regras fixas** (seção 2) e **um compromisso inegociável**: os números e as afirmações científicas precisam ficar exatamente como estão aqui (seção 6).

O público é misto: professores de várias áreas, avaliadores e outros estudantes pesquisadores. Nem todos são da computação. A apresentação precisa ser **bonita e memorável para leigos** e **rigorosa para quem é da área**.

---

## 2. Regras fixas (só estas)

1. **Logo da UniSantos no canto superior esquerdo de todos os slides** (arquivo anexo). Não recolorir, não distorcer, não cortar. A logo tem fundo azul próprio (`#17375E`); você decide como integrá-la (faixa, bloco, cartão), desde que fique no canto superior esquerdo e legível.
2. **A frase "XII Encontro do Estudante Pesquisador" visível em todos os slides**, no topo (no modelo original ela fica centralizada ao lado da logo, em negrito, azul `#0F243E`). Pode ser estilizada por você, mas sempre presente.
3. **Paleta ancorada na identidade do modelo do evento:** azul-marinho institucional (`#17375E`, `#0F243E`, `#002060`) com fundo claro. Você pode e deve criar cores de apoio (acentos, cores semânticas para "aprovado/reprovado", escalas para gráficos), desde que o azul institucional continue sendo a cor dominante da identidade.
4. **Respeitar as seções exigidas pelo evento, nesta ordem:** Capa → Introdução → Objetivos → Metodologia → Resultados e Discussão → Conclusões → Referências → Agradecimentos. Cada seção pode ter quantos slides precisar. O nome da seção atual deve aparecer de alguma forma em cada slide (rótulo, indicador de progresso, o que você preferir).

Todo o resto (fontes, layout, estilo de gráficos, ícones, ilustrações, animações) é decisão sua.

---

## 3. Requisitos técnicos do HTML

- **Arquivo único e autocontido** (CSS, JS, fontes e a logo embutidos, ex.: logo em base64). O auditório pode não ter internet: nada pode depender de CDN em tempo de apresentação.
- **16:9**, projetado para 1920×1080, escalando proporcionalmente para qualquer tela sem barra de rolagem.
- **Navegação por teclado e por passador de slides:** `→`, `↓`, `PageDown`, `Espaço` avançam; `←`, `↑`, `PageUp` voltam. Os passadores comuns enviam `PageUp/PageDown`, então isso é obrigatório. `Home/End` vão para o início/fim; `F` alterna tela cheia.
- **Animações em etapas (builds/fragmentos):** dentro de um slide, cada clique revela o próximo elemento (barra, ponto, linha da tabela, frase). Eu quero controlar o ritmo da fala pelo clique. Voltar (`←`) deve desfazer a última etapa.
- **Notas do apresentador:** a tecla `N` abre um painel/janela com as notas de fala de cada slide (o texto está na seção 5, em "Fala"). Se der, uma visão de apresentador com slide atual, próximo slide e cronômetro.
- Contador discreto `nº / total` e indicador de seção.
- `prefers-reduced-motion`: versão com animações reduzidas.
- Legibilidade em projetor: nada de texto fino ou pequeno; contraste alto; textos de gráfico grandes. Corpo mínimo ~28 px em 1080p.
- Gráficos desenhados em SVG/Canvas próprios (ou biblioteca embutida inline), animados na entrada, com valores rotulados diretamente (o público não vai conseguir ler eixo pequeno de longe).
- **Duração-alvo: ~12 minutos de fala.** Os slides marcados como *condensável* podem ser fundidos se eu precisar cortar para 10 minutos.

---

## 4. A história em uma frase (o fio condutor)

> **"Menor não significa mais rápido."** Reduzir a precisão dos números ou zerar pesos de um Transformer não garante inferência mais rápida. O ganho real só aparece quando a representação física certa aciona a rotina certa na GPU, compensa os custos extras na carga real e ainda preserva a qualidade. E, no maior modelo testado, velocidade e qualidade nunca vieram juntas.

O arco narrativo é uma investigação em degraus, cada degrau descartando uma explicação fácil:

1. Pergunta intuitiva: "se eu diminuo o modelo, ele fica mais rápido?"
2. Separação em três fenômenos diferentes: **mudar números ≠ comprimir ≠ acelerar**.
3. Validação → números → GPU → modelos reais de 125 milhões a 6,7 bilhões de parâmetros.
4. Reviravolta: quando finalmente aparece velocidade (OPT-6.7B), a qualidade desaba.
5. Tentativa de compromisso (híbridos): funciona no modelo menor, não se transfere ao maior.
6. Conclusão: o benefício depende de representação, rotina executada, carga de trabalho, qualidade e escala.

Um bom recurso visual recorrente: uma "escada" ou "funil" de três degraus **A · B · C** (alteração numérica → compressão física → aceleração física) que reaparece ao longo da apresentação, marcando em qual degrau cada técnica parou.

---

## 5. Roteiro slide a slide

Para cada slide: **Seção**, **Mensagem** (a ideia que o público tem que levar), **Conteúdo** (texto que deve aparecer; pode ser reescrito em forma mais visual, desde que mantenha o sentido e os números), **Visual sugerido**, **Animação sugerida**, **Fala** (notas do apresentador).

---

### Slide 1 — Capa
**Seção:** Capa

**Conteúdo:**
- Título: **Estudo de eficiência computacional de operações de Transformers sob diferentes configurações numéricas e estruturais**
- Discente: **Lucas Cerqueira Galvão**
- Curso: **Ciência da Computação**
- Orientador: **Prof. Me. Walter Silva Oliveira**
- Grupo de Pesquisa: **LPCIAD — Laboratório de Projetos de Circuitos Integrados Analógicos e Digitais**
- Universidade Católica de Santos · 2026

**Visual sugerido:** um fundo vivo e discreto que remeta a Transformers e eficiência, por exemplo uma matriz de atenção (grade de quadradinhos com intensidades) em que alguns pesos "apagam" (poda) e outros "se pixelizam" (quantização de 16 para 8 bits).

**Animação sugerida:** título montando por palavras; a grade de fundo respira lentamente.

**Fala (~20 s):** "Boa tarde. Meu trabalho investigou uma pergunta simples que todo mundo que trabalha com modelos de linguagem faz: se eu deixo o modelo menor, ele fica mais rápido?"

---

### Slide 2 — A pergunta (gancho)
**Seção:** Introdução

**Mensagem:** a intuição "menor = mais rápido" parece óbvia, e é exatamente ela que o trabalho testa.

**Conteúdo:**
- Pergunta grande no centro: **"Menos bits e menos pesos = inferência mais rápida?"**
- Três afirmações intuitivas que aparecem uma a uma:
  - 16 bits → 8 bits: *metade da memória…*
  - 50% dos pesos zerados: *metade das contas…*
  - …então deveria ficar **mais rápido**. Certo?

**Visual sugerido:** um número de 16 bits "encolhendo" para 8 bits; uma matriz perdendo metade das células; um velocímetro ou seta de tempo com um grande "?".

**Animação sugerida:** cada intuição entra por clique; no último clique o "Certo?" ganha destaque e fica pairando. Esse "?" pode voltar no fim da apresentação, já respondido.

**Fala (~35 s):** "Essa é a intuição. Se eu uso metade dos bits, uso metade da memória. Se eu zero metade dos pesos, deveria fazer metade das contas. Então o modelo deveria ficar mais rápido. O que eu vou mostrar é que, na prática, isso não é automático, e entender por quê foi o centro da pesquisa."

---

### Slide 3 — Transformers e o custo da inferência
**Seção:** Introdução

**Mensagem:** Transformers fazem muitas multiplicações de matrizes; o custo cresce com o tamanho da sequência, das dimensões internas e do lote.

**Conteúdo:**
- A arquitetura **Transformer** processa sequências por **atenção** (Vaswani et al., 2017).
- Projeções lineares transformam a entrada em **consultas (Q), chaves (K) e valores (V)**; a atenção combina os valores conforme a relação entre consultas e chaves; a projeção de saída **(O)** reúne as cabeças.
- Na **inferência** (o modelo treinado gerando respostas), esse custo depende do **comprimento da sequência**, das **dimensões internas** e da **quantidade de entradas processadas juntas**.

**Visual sugerido:** diagrama limpo do bloco de atenção: entrada → Q, K, V → softmax(QKᵀ/√d)·V → O → saída, com as projeções lineares destacadas como "onde mora o custo". Sem poluição: o objetivo é que um leigo entenda "aqui tem muita multiplicação de matriz".

**Animação sugerida:** o fluxo de dados percorre o diagrama (partículas ou traço animado) passando pelas matrizes, que pulsam ao serem "multiplicadas".

**Fala (~40 s):** "Um Transformer, em essência, é uma sequência de multiplicações de matrizes muito grandes. Na atenção, a entrada vira consultas, chaves e valores, que são combinados e projetados de volta. Quando o modelo está respondendo, isto é, em inferência, esse custo cresce com o tamanho do texto, das dimensões e do lote. Por isso há tanto interesse em técnicas que reduzam esse custo."

---

### Slide 4 — As duas técnicas: poda e quantização
**Seção:** Introdução

**Mensagem:** existem duas famílias de compressão, e cada uma tem variantes que se comportam de forma muito diferente.

**Conteúdo (duas colunas ou dois cartões):**

**Poda de pesos (pruning)** (Han et al., 2015)
- Zera os pesos de menor valor absoluto (critério por magnitude).
- **Poda percentual:** 10%, 25%, 50% ou 75% dos pesos zerados, mas a matriz continua **densa** (os zeros continuam armazenados e calculados).
- **Poda semiestruturada 2:4:** em cada grupo de 4 pesos, mantém os 2 maiores; a matriz vira uma **representação esparsa** que a GPU sabe explorar (cuSPARSELt).

**Quantização** (Jacob et al., 2018)
- Reduz a precisão numérica dos pesos para **inteiros de 8 bits (INT8)**.
- **Simulada (fake):** quantiza e reconverte para ponto flutuante antes de calcular, o que mede só o erro.
- **Apenas dos pesos (weight-only):** pesos armazenados em INT8, ativações em ponto flutuante.
- **Dinâmica:** pesos **e** ativações em INT8 durante a execução (multiplicação com inteiros de 8 bits).

**Visual sugerido:** à esquerda, uma matriz 8×8 de pesos: na poda percentual as células somem mas o "espaço" continua lá; no 2:4, o padrão de 2 em cada 4 vira uma matriz compactada. À direita, um número FP16 com 16 bits virando 8 bits, com três rótulos (simulada / weight-only / dinâmica) indicando *onde* a conversão acontece.

**Animação sugerida:** as células da matriz apagando em sequência por magnitude; no 2:4, a matriz se "dobra" para a metade da largura. Os bits do número caindo um a um.

**Fala (~50 s):** "Testei duas famílias. A poda zera pesos pequenos. Se eu só zero, a matriz continua do mesmo tamanho e a GPU calcula esses zeros normalmente. Já a poda 2:4 segue um padrão que a GPU consegue explorar fisicamente. A quantização troca números de 16 ou 32 bits por inteiros de 8 bits. Usei três versões: simulada, que só mede o erro; apenas dos pesos, que economiza memória; e dinâmica, que de fato calcula com inteiros."

---

### Slide 5 — O problema: três fenômenos diferentes
**Seção:** Introdução

**Mensagem (o conceito mais importante da apresentação):** mudar os números, comprimir a representação e acelerar a execução são **três coisas diferentes**, e a literatura e a intuição costumam tratá-las como uma só.

**Conteúdo:**
- **A · Alteração numérica:** muda pesos ou saídas, mas não reduz armazenamento nem usa rotina especial. → *quantização simulada, poda percentual*
- **B · Compressão física:** reduz de fato memória e armazenamento, sem promessa de velocidade. → *quantização apenas dos pesos*
- **C · Aceleração física (candidata):** usa uma rotina de GPU que *pode* acelerar, mas só conta se a rotina for confirmada e o ganho for estatisticamente sustentado. → *quantização dinâmica INT8, poda 2:4*
- Problema de pesquisa: **determinar quando essas técnicas oferecem eficiência real com qualidade preservada.**

**Visual sugerido:** a escada/funil A → B → C (o elemento recorrente da apresentação), com cada técnica posicionada no degrau que ela *promete* alcançar. Mais adiante, nos resultados, essa mesma escada mostra onde cada técnica *realmente* parou.

**Animação sugerida:** os degraus surgem um a um; as técnicas "sobem" até seus degraus.

**Fala (~45 s):** "Essa é a distinção central do trabalho. Mexer nos números é uma coisa. Comprimir de verdade, ocupando menos memória, é outra. E acelerar a execução é uma terceira. Uma técnica pode fazer a primeira sem a segunda, ou a segunda sem a terceira. O problema que eu investiguei é: em que condições se chega ao terceiro degrau sem destruir a qualidade?"

---

### Slide 6 — Objetivos
**Seção:** Objetivos

**Conteúdo:**

**Objetivo geral:** Analisar os efeitos da poda de pesos e da quantização sobre a qualidade das saídas, o tempo de execução e o uso de memória de operações centrais de Transformers em inferência, distinguindo alteração numérica, compressão da representação e aceleração da execução.

**Objetivos específicos:**
1. Implementar e validar projeções lineares densas, atenção por produto escalar escalonado e atenção com múltiplas cabeças.
2. Comparar as técnicas com condições de referência equivalentes, utilizando as mesmas entradas, pesos e configurações experimentais.
3. Verificar a representação dos dados e as rotinas executadas na GPU.
4. Medir erro numérico, tempo de execução, uso de memória e armazenamento nos experimentos sintéticos e com suporte de hardware.
5. Avaliar a qualidade das previsões e o desempenho de modelos OPT pré-treinados, sem treinamento adicional.
6. Investigar os efeitos do tamanho do modelo, da carga de trabalho, das distribuições de entrada e da aplicação seletiva das técnicas por camada e componente.
7. Identificar as condições e limitações em que a compressão oferece benefícios computacionais com qualidade preservada.

**Visual sugerido:** objetivo geral em destaque; os 7 específicos como trilha/linha do tempo, ícones ou cartões curtos (pode encurtar o texto no slide, mantendo o texto integral nas notas). Uma ideia: cada objetivo específico ganha um ícone que reaparece depois no slide de resultados correspondente.

**Animação sugerida:** objetivos específicos entrando em cascata.

**Fala (~35 s):** ler o objetivo geral e resumir os específicos: "validar, comparar de forma justa, olhar o que a GPU realmente executa, medir tudo, levar para modelos reais e entender onde a compressão compensa."

---

### Slide 7 — Metodologia: o pipeline experimental
**Seção:** Metodologia

**Mensagem:** a pesquisa subiu em quatro camadas de realismo, da matemática ao modelo de bilhões de parâmetros.

**Conteúdo (4 etapas):**
1. **Validação conceitual:** implementação manual comparada com NumPy, PyTorch e TensorFlow/Keras (Harris et al., 2020; Paszke et al., 2019; Abadi et al., 2016). **18 casos**, tolerâncias absoluta 10⁻⁶ e relativa 10⁻⁵.
2. **Experimentos sintéticos:** projeções lineares densas e autoatenção; referência FP32; **5 sementes × 13 combinações de perfil/distribuição × 3 repetições**; poda 10/25/50/75% e INT8 simulada. **2.340 registros, 117.000 medições.**
3. **Execução física na GPU:** referências FP16/BF16; INT8 apenas dos pesos, INT8 dinâmica (TorchAO) e poda 2:4 (cuSPARSELt). **1.650 registros + 1.200 (busca por cargas maiores) + 300 (distribuições extremas).**
4. **Modelos de linguagem reais:** **OPT-125M, 350M, 1.3B, 2.7B e 6.7B** (Zhang et al., 2022), pesos da Hugging Face, **sem treinamento adicional**; técnicas aplicadas à **atenção** ou aos **blocos completos** (atenção + MLP).

Números de impacto para destacar: **5 modelos · 125 milhões → 6,7 bilhões de parâmetros · ~274 mil medições de latência nas operações · 2.934 registros de desempenho nos modelos**.

**Visual sugerido:** linha horizontal com 4 estações, cada uma com ícone e contador. Os modelos OPT podem aparecer como 5 círculos com área proporcional ao número de parâmetros (0,125 / 0,35 / 1,3 / 2,7 / 6,7 bilhões).

**Animação sugerida:** contadores numéricos rolando até o valor final; os círculos dos modelos crescendo em sequência.

**Fala (~50 s):** "Primeiro garanti que a implementação estava correta. Depois medi o efeito numérico com entradas sintéticas. Em seguida fui para a GPU, para ver se as técnicas realmente aceleravam. E por fim levei tudo para cinco modelos de linguagem reais, de 125 milhões a 6,7 bilhões de parâmetros, sem nenhum re-treinamento."

---

### Slide 8 — Metodologia: ambiente, medidas e critérios *(condensável com o 7)*
**Seção:** Metodologia

**Conteúdo:**
- **Ambiente:** GPU **NVIDIA GeForce RTX 4070 Ti SUPER (16 GB)**, Linux em contêiner (Docker + WSL2), PyTorch + CUDA. Um **profiler** verificou quais rotinas a GPU realmente executou.
- **Medição:** 20 aquecimentos + 50 medições por registro; preparação e compilação fora do tempo medido; comparações **pareadas** (mesma entrada, mesmos pesos, mesma repetição).
- **Fator de aceleração** = tempo da referência ÷ tempo da variante. **Abaixo de 1 = mais lento.**
- **Aceleração confirmada** só se: mediana **≥ 1,05×** **e** intervalo de confiança de 95% **inteiro acima de 1** (bootstrap, 10.000 reamostragens) **e** rotina física confirmada.
- **Qualidade:** WikiText-2 (Merity et al., 2016), 64 janelas de 512 tokens; **perplexidade** (quanto o modelo "se surpreende" com o texto; maior = pior). Limites: **≤ 2% de aumento para quantização, ≤ 5% para poda.** Complementos: erro quadrático médio, divergência KL, concordância de previsões e de tokens gerados (20 entradas, 64 tokens).
- **Nos modelos:** tempo de **prefill** (processamento inicial do texto), tempo até os valores do primeiro token, pico de memória e armazenamento.

**Visual sugerido:** uma régua do fator de aceleração (0 → 1 → 2) com a zona "mais lento" à esquerda, uma zona cinza de "não confirmado" ao redor de 1 e a zona "aceleração confirmada" ≥ 1,05 com IC acima de 1. Essa mesma régua vira o eixo dos gráficos de resultados. Ao lado, um "termômetro" de perplexidade com as linhas de 2% e 5%.

**Animação sugerida:** a régua se desenha; um intervalo de confiança de exemplo desliza e só "acende verde" quando sai inteiro da zona cinza.

**Fala (~45 s):** "Fui rigoroso no critério: não basta a média ser maior que 1. O intervalo de confiança inteiro precisa estar acima de 1, e o profiler precisa mostrar que a rotina especial realmente rodou. E qualidade tem limite: no máximo 2% de piora na perplexidade para quantização e 5% para poda."

---

### Slide 9 — Resultado 1: a base está correta
**Seção:** Resultados e Discussão

**Mensagem:** antes de medir velocidade, provei que a implementação é numericamente equivalente às bibliotecas de referência.

**Conteúdo:**
- **18 de 18 validações aprovadas** (9 de atenção por produto escalar escalonado + 9 de atenção com múltiplas cabeças e projeções Q, K, V, O).
- Maior erro absoluto: **4,77 × 10⁻⁷**, abaixo da tolerância de **10⁻⁶** (arredondamento de ponto flutuante).

**Visual sugerido:** 18 marcadores de "aprovado" acendendo; uma escala logarítmica mostrando o erro máximo (4,77×10⁻⁷) à esquerda da linha de tolerância (10⁻⁶).

**Animação sugerida:** checks acendendo em sequência rápida; o ponto do erro "cai" na escala.

**Fala (~20 s):** "Primeiro resultado: as 18 comparações passaram. O maior erro foi da ordem de 10⁻⁷, ou seja, arredondamento. A base é confiável."

---

### Slide 10 — Resultado 2: o erro numérico (experimentos sintéticos)
**Seção:** Resultados e Discussão

**Mensagem:** a quantização simulada erra muito menos que a poda, e o erro da poda explode com a proporção de pesos zerados. Mas nada disso é aceleração: é tudo cálculo denso.

**Conteúdo:**
- **2.340 registros · 117.000 medições.**
- A quantização simulada INT8 teve **menor erro quadrático médio que a poda em todos os pares comparados.**
- O erro da poda cresce com a proporção zerada, sobretudo em 50% e 75%.
- Essas variantes continuam densas: **nenhuma compressão física, nenhuma aritmética inteira.** → degrau **A**.

**Gráfico sugerido (principal):** linhas ou barras com **eixo Y logarítmico** do erro quadrático médio (MSE) por cenário, uma série por operação:

| Cenário | MSE projeção densa | MSE autoatenção (multi-head) | Similaridade cosseno (projeção) | Similaridade cosseno (autoatenção) |
|---|---:|---:|---:|---:|
| INT8 simulada | 5,85 × 10⁻⁵ | 1,35 × 10⁻⁵ | 0,99997 | 0,99989 |
| Poda 10% | 5,68 × 10⁻⁴ | 1,28 × 10⁻⁴ | 0,99974 | 0,99891 |
| Poda 25% | 8,98 × 10⁻³ | 2,00 × 10⁻³ | 0,99581 | 0,98276 |
| Poda 50% | 7,67 × 10⁻² | 1,43 × 10⁻² | 0,96367 | 0,86127 |
| Poda 75% | 2,97 × 10⁻¹ | 3,39 × 10⁻² | 0,85068 | 0,55133 |

(Médias da bateria sintética v3.) Destaque visual: a autoatenção com 75% de poda mantém só **0,55** de similaridade cosseno com a referência.

**Visual alternativo:** a "escada" A/B/C com INT8 simulada e poda percentual paradas no degrau A.

**Animação sugerida:** a curva da poda subindo degrau a degrau (10 → 25 → 50 → 75%), enquanto o ponto da INT8 simulada fica lá embaixo.

**Fala (~40 s):** "No nível numérico, a quantização simulada praticamente não altera a saída, enquanto a poda vai degradando conforme eu zero mais pesos. Com 75% de poda na atenção, a saída já é pouco parecida com a original. Mas atenção: aqui tudo continua sendo calculado em matrizes densas. Mudou o número, não mudou o custo."

---

### Slide 11 — Resultado 3: a GPU executou a rotina certa… e ficou mais lenta
**Seção:** Resultados e Discussão

**Mensagem:** o profiler confirmou multiplicações INT8 e rotinas esparsas 2:4 de verdade. Mesmo assim, **nenhuma operação isolada ficou mais rápida**, nem com cargas maiores.

**Conteúdo:**
- O profiler confirmou **multiplicações com inteiros de 8 bits** (quantização dinâmica) e **rotinas esparsas cuSPARSELt** (2:4).
- **Nenhum perfil confirmou aceleração**, inclusive na busca por cargas maiores (1.200 registros, 60.000 medições).
- Distribuições uniforme e com valores extremos mudaram o comportamento, **sem inverter a conclusão**.

**Gráfico sugerido (principal):** barras horizontais (ou dot plot) do **fator de aceleração mediano com intervalo de confiança de 95%**, com uma linha vertical forte em **1,0×** ("tão rápido quanto a referência"). Busca por cargas maiores:

| Operação | Técnica | Fator mediano | IC 95% | Rotina física | Armazenamento vs. referência |
|---|---|---:|---|---|---:|
| Projeção densa | INT8 dinâmica | 0,767× | [0,758; 0,788] | confirmada | ~50% |
| Projeção densa | INT8 apenas pesos | 0,098× | [0,081; 0,109] | pesos empacotados | ~50% |
| Projeção densa | Poda 2:4 | 0,834× | [0,817; 0,843] | confirmada | ~56% |
| Autoatenção | INT8 dinâmica | 0,641× | [0,627; 0,665] | confirmada | ~50% |
| Autoatenção | INT8 apenas pesos | 0,078× | [0,070; 0,086] | pesos empacotados | ~50% |
| Autoatenção | Poda 2:4 | 0,713× | [0,627; 0,781] | confirmada | ~56% |

Todas as barras terminam **à esquerda de 1,0×**. Mensagem-título do slide: algo como **"Rotina certa ≠ execução mais rápida"**.

**Animação sugerida:** as barras crescem a partir do zero e todas "batem" antes da linha de 1,0×. Ao lado, um selo "kernel confirmado ✓" acende para dinâmica e 2:4, criando o contraste "confirmado, mas mais lento".

**Fala (~50 s):** "Aqui está a primeira surpresa. O profiler mostra que a GPU de fato usou as rotinas especiais: multiplicação com inteiros e esparsidade 2:4. A memória caiu quase pela metade. E mesmo assim tudo ficou mais lento: 0,77, 0,64, 0,71 vezes. Quantização só dos pesos chegou a ficar 10 vezes mais lenta. Aumentei a carga para procurar um ponto de virada e ele não apareceu. O custo de converter e preparar os dados come o ganho."

---

### Slide 12 — Resultado 4: quanto cada modelo tolera de poda
**Seção:** Resultados e Discussão

**Mensagem:** a tolerância à poda depende do modelo; só o maior (6.7B) aguentou 25% na atenção dentro do limite. E, mesmo quando a qualidade passa, a poda percentual **não acelera** (continua densa).

**Gráfico sugerido:** barras agrupadas ou heatmap do **aumento de perplexidade (%)** por modelo × proporção de poda na atenção, com a linha do limite de **5%** e escala logarítmica (os valores vão de 0,14% a 2.055%):

| Modelo | Poda 10% | Poda 25% | Poda 50% | Poda 75% |
|---|---:|---:|---:|---:|
| OPT-125M | **1,44%** ✓ | 5,58% ✗ | 55,28% ✗ | 1.368,36% ✗ |
| OPT-350M | **1,87%** ✓ | 5,84% ✗ | 51,95% ✗ | 1.595,70% ✗ |
| OPT-1.3B | **0,14%** ✓ | 5,19% ✗ | 33,89% ✗ | 934,66% ✗ |
| OPT-2.7B | **1,13%** ✓ | 5,27% ✗ | 128,47% ✗ | 2.055,55% ✗ |
| OPT-6.7B | **0,49%** ✓ | **3,04%** ✓ | 50,59% ✗ | 1.328,60% ✗ |

Nota de rodapé no slide: no OPT-6.7B, poda de 10% na atenção ficou praticamente neutra em tempo (≈1,00×) e 25% ficou mais lenta (0,924×). Zeros lógicos não viram velocidade.

**Animação sugerida:** o heatmap se preenche coluna a coluna (10 → 75%), "esquentando"; a célula verde do OPT-6.7B com 25% ganha um destaque.

**Fala (~35 s):** "Nos modelos reais, todos aguentam 10% de poda na atenção. Com 25%, só o maior, de 6,7 bilhões, ficou dentro do limite. A partir de 50%, todos degradam muito. E, mesmo aprovada, essa poda não acelera nada, porque a matriz continua densa."

---

### Slide 13 — Resultado 5: o paradoxo da quantização apenas dos pesos
**Seção:** Resultados e Discussão

**Mensagem:** a quantização apenas dos pesos é a **melhor em compressão e qualidade** e a **pior em tempo**. Degrau B alcançado, degrau C nem perto.

**Conteúdo (OPT-6.7B):**
- Atenção: **83,9%** da memória/armazenamento da referência BF16 (−16,1%); fator de aceleração **0,026×**.
- Blocos completos: **51,6%** da memória/armazenamento (−48,4%; de ~12,7 GB para ~6,6 GB de pesos); fator de aceleração **0,009×** (≈ 110 vezes mais lento).
- Qualidade preservada: aumento de perplexidade **−0,0035%** (atenção) e **−0,015%** (blocos).
- Isso vale **para a implementação avaliada**, não para todo kernel weight-only existente.

**Visual sugerido:** dois "medidores" lado a lado para o mesmo modelo: **Memória** (barra que encolhe para 51,6%) e **Tempo** (barra que se estica ~110×, saindo da tela ou exigindo um "zoom out" da escala). Contraste visual forte, quase cômico.

**Dado complementar (blocos, todos os modelos, fator de aceleração weight-only):** 125M 0,019× · 350M 0,012× · 1.3B 0,010× · 2.7B 0,010× · 6.7B 0,009×. Armazenamento correspondente: 66,2% · 54,5% · 54,1% · 52,6% · 51,6%.

**Animação sugerida:** a barra de memória encolhe com satisfação; a barra de tempo começa a crescer e não para, a câmera "afasta" para caber.

**Fala (~40 s):** "Esse é o resultado mais didático. Quantizar só os pesos do maior modelo cortou quase metade da memória e não mudou a qualidade. Perfeito, certo? Só que ficou mais de cem vezes mais lento nessa implementação. Comprimir não é acelerar."

---

### Slide 14 — Resultado 6: a escala muda o jogo… e cobra a conta
**Seção:** Resultados e Discussão

**Mensagem (clímax):** com quantização dinâmica nos blocos, quanto maior o modelo, maior o ganho de velocidade. Mas no OPT-6.7B, onde finalmente aparece **1,756×**, a perplexidade sobe **165%**.

**Gráfico sugerido (o mais importante da apresentação):** dois painéis alinhados pelo eixo X (os 5 modelos, 125M → 6.7B), ou um gráfico de eixo duplo:
- Painel superior: **fator de aceleração (prefill) com IC 95%**, linha de referência em 1,0×.
- Painel inferior: **aumento de perplexidade (%)**, linha do limite de 2%, escala log.

INT8 dinâmica aplicada aos **blocos**:

| Modelo | Fator de aceleração | IC 95% | Aumento de perplexidade | Qualidade |
|---|---:|---|---:|---|
| OPT-125M | 0,770× | [0,610; 0,942] | 1,18% | ✓ |
| OPT-350M | 0,816× | [0,713; 1,008] | 0,67% | ✓ |
| OPT-1.3B | 1,271× | [0,958; 1,400] | 2,34% | ✗ |
| OPT-2.7B | 1,305× | [0,907; 1,588] | 4,41% | ✗ |
| OPT-6.7B | **1,756×** | **[1,171; 2,137]** | **165,05%** | ✗ |

As duas curvas sobem juntas: velocidade e degradação. Ideia de título: **"Quando a velocidade chega, a qualidade vai embora."**

**Animação sugerida:** os pontos aparecem modelo a modelo, da esquerda para a direita; no OPT-6.7B a barra de velocidade finalmente atravessa a zona cinza e acende… e no clique seguinte o painel de qualidade dispara para 165%, com um efeito de "alarme".

**Fala (~50 s):** "Agora a reviravolta. Com quantização dinâmica nos blocos, o ganho cresce com o tamanho do modelo. No de 6,7 bilhões, finalmente: 1,76 vezes mais rápido, com intervalo de confiança inteiro acima de 1. Só que a perplexidade foi de 15,3 para 40,7, um aumento de 165%. Rápido, mas inutilizável."

---

### Slide 15 — Resultado 7: nenhuma configuração teve as duas coisas
**Seção:** Resultados e Discussão

**Mensagem:** colocando todas as configurações físicas num mesmo mapa velocidade × qualidade, **o quadrante desejado ("mais rápido E com qualidade") ficou vazio** no maior modelo.

**Tabela 1 (precisa aparecer como tabela, é a tabela principal do resumo expandido):**
*Qualidade e desempenho das técnicas aplicadas aos blocos dos modelos maiores*

| Modelo | Técnica | Aumento de perplexidade | Fator de aceleração [IC 95%] |
|---|---|---:|---|
| OPT-2.7B | Quantização dinâmica INT8 | 4,41% | 1,305× [0,907; 1,588] |
| OPT-2.7B | Poda 2:4 | 2.750,88% | 1,061× [0,975; 1,078] |
| OPT-6.7B | Quantização dinâmica INT8 | 165,05% | 1,756× [1,171; 2,137] |
| OPT-6.7B | Poda 2:4 | 994,99% | 1,073× [1,017; 1,228] |

Nota: aumento de perplexidade = (perplexidade da variante ÷ perplexidade da referência − 1) × 100. Referência BF16 para quantização dinâmica e FP16 para poda 2:4. Fator de aceleração no prefill. Intervalos que incluem 1 não confirmam aceleração.

Complementos para o texto do slide ou fala:
- Só a atenção do OPT-6.7B: INT8 dinâmica **1,169× [1,009; 1,249]**, mas **+8,55%** de perplexidade (limite 2%). Poda 2:4: **1,030× [0,974; 1,111]**, **+38,82%**.
- Tempo até os valores do primeiro token (OPT-6.7B, blocos): dinâmica **1,744× [1,186; 2,140]**; 2:4 **1,072× [1,016; 1,246]**; mesmas reprovações de qualidade.
- Perplexidade aceitável ≠ texto idêntico: na atenção do OPT-6.7B, weight-only preservou **79,9%** dos tokens gerados da referência; a dinâmica, **28,3%**.

**Gráfico sugerido (além da tabela, ou alternando com ela por clique):** **dispersão "mapa de compromisso"**: eixo X = fator de aceleração mediano (escala log, linha em 1,0×), eixo Y = aumento de perplexidade (escala log simétrica, linhas em 2% e 5%). Cor = técnica, tamanho = modelo. O canto inferior direito ("mais rápido e com qualidade") destacado como **zona-alvo**. Dataset completo (prefill):

| Modelo | Escopo | Técnica | Fator mediano | IC 95% | Δ perplexidade | Memória vs. ref. |
|---|---|---|---:|---|---:|---:|
| 125M | atenção | INT8 dinâmica | 0,806 | [0,677; 0,932] | +0,89% | 0,869 |
| 125M | atenção | INT8 pesos | 0,055 | [0,051; 0,065] | −0,09% | 0,873 |
| 125M | atenção | 2:4 | 0,658 | [0,621; 0,680] | +145,99% | 0,882 |
| 125M | blocos | INT8 dinâmica | 0,770 | [0,610; 0,942] | +1,18% | 0,647 |
| 125M | blocos | INT8 pesos | 0,019 | [0,018; 0,024] | −0,20% | 0,647 |
| 125M | blocos | 2:4 | 0,604 | [0,553; 0,690] | +903,59% | 0,697 |
| 350M | atenção | INT8 dinâmica | 0,798 | [0,776; 0,903] | −0,04% | 0,849 |
| 350M | atenção | INT8 pesos | 0,035 | [0,033; 0,044] | +0,12% | 0,849 |
| 350M | atenção | 2:4 | 0,665 | [0,587; 0,752] | +92,10% | 0,999 |
| 350M | blocos | INT8 dinâmica | 0,816 | [0,713; 1,008] | +0,67% | 0,546 |
| 350M | blocos | INT8 pesos | 0,012 | [0,011; 0,016] | +0,16% | 0,546 |
| 350M | blocos | 2:4 | 0,711 | [0,560; 0,758] | +1.030,95% | 0,679 |
| 1.3B | atenção | INT8 dinâmica | 0,982 | [0,878; 1,049] | +4,11% | 0,847 |
| 1.3B | atenção | INT8 pesos | 0,028 | [0,027; 0,029] | +0,10% | 0,847 |
| 1.3B | atenção | 2:4 | 0,834 | [0,780; 0,875] | +47,01% | 0,866 |
| 1.3B | blocos | INT8 dinâmica | 1,271 | [0,958; 1,400] | +2,34% | 0,542 |
| 1.3B | blocos | INT8 pesos | 0,010 | [0,009; 0,010] | −0,09% | 0,542 |
| 1.3B | blocos | 2:4 | 0,893 | [0,807; 0,924] | +1.173,53% | 0,602 |
| 2.7B | atenção | INT8 dinâmica | 1,024 | [0,844; 1,134] | +4,27% | 0,842 |
| 2.7B | atenção | INT8 pesos | 0,030 | [0,028; 0,039] | +0,32% | 0,842 |
| 2.7B | atenção | 2:4 | 0,873 | [0,798; 0,907] | +51,97% | 0,862 |
| 2.7B | blocos | INT8 dinâmica | 1,305 | [0,907; 1,588] | +4,41% | 0,526 |
| 2.7B | blocos | INT8 pesos | 0,010 | [0,009; 0,014] | +0,04% | 0,526 |
| 2.7B | blocos | 2:4 | 1,061 | [0,975; 1,078] | +2.750,88% | 0,585 |
| 6.7B | atenção | INT8 dinâmica | 1,169 | [1,009; 1,249] | +8,55% | 0,839 |
| 6.7B | atenção | INT8 pesos | 0,026 | [0,025; 0,034] | −0,00% | 0,839 |
| 6.7B | atenção | 2:4 | 1,030 | [0,974; 1,111] | +38,82% | 0,859 |
| 6.7B | blocos | INT8 dinâmica | 1,756 | [1,171; 2,137] | +165,05% | 0,516 |
| 6.7B | blocos | INT8 pesos | 0,009 | [0,009; 0,012] | −0,02% | 0,516 |
| 6.7B | blocos | 2:4 | 1,073 | [1,017; 1,228] | +994,99% | 0,577 |

Leitura do mapa: os pontos com qualidade boa (INT8 pesos, dinâmica nos modelos pequenos) estão todos à esquerda de 1,0×; os pontos que passam de 1,0× com IC confirmado (só OPT-6.7B) estão todos acima dos limites de qualidade. **A zona-alvo fica vazia.**

**Animação sugerida:** a zona-alvo aparece primeiro, "esperando"; os pontos caem um a um (ou por técnica) e nenhum pousa nela. Depois, a tabela 1 aparece por cima ou ao lado, linha a linha.

**Fala (~50 s):** "Juntando tudo num mapa: no eixo horizontal a velocidade, no vertical a piora de qualidade. O que a gente quer é o canto de baixo à direita: mais rápido e com qualidade. Ele ficou vazio. O que tem qualidade é lento; o que é rápido perdeu qualidade. A tabela mostra os quatro casos dos maiores modelos: nenhum satisfaz as duas condições."

---

### Slide 16 — Resultado 8: sensibilidade por região e configurações híbridas
**Seção:** Resultados e Discussão

**Mensagem:** nem toda parte do modelo reage igual. Proteger a atenção das camadas finais e quantizar o MLP preservou a qualidade no OPT-1.3B, mas sem aceleração confirmada, e **a receita não se transferiu para o OPT-6.7B**.

**Parte 1, sensibilidade (OPT-1.3B, quantização dinâmica por região, limite de 2%):**

| Recorte | Δ perplexidade | Qualidade |
|---|---:|---|
| Atenção, todas as camadas | +4,11% | ✗ |
| Atenção, camadas 0–7 | −0,07% | ✓ |
| Atenção, camadas 8–15 | −0,20% | ✓ |
| **Atenção, camadas 16–23 (finais)** | **+4,32%** | ✗ |
| MLP, todas as camadas | −1,10% | ✓ |
| MLP, camadas 0–7 | −1,12% | ✓ |
| MLP, camadas 8–15 | −0,80% | ✓ |
| MLP, camadas 16–23 | +0,19% | ✓ |

No OPT-350M, **todos os 8 recortes** ficaram dentro do limite (de −0,35% a +0,88%).

**Parte 2, híbridos no OPT-1.3B (MLP quantizado, parte da atenção preservada em BF16):**

| Política híbrida | Δ perplexidade | Fator de aceleração [IC 95%] | Memória vs. ref. |
|---|---:|---|---:|
| MLP toda + atenção em BF16 | −1,10% | 1,110× [0,880; 1,309] | 0,694 |
| MLP toda + atenção 0–7 quantizada | −0,82% | 1,131× [0,872; 1,299] | 0,643 |
| MLP toda + atenção 0–15 quantizada | −0,37% | 1,108× [0,841; 1,310] | 0,592 |
| MLP 0–15 + atenção em BF16 | −1,51% | 1,100× [0,861; 1,178] | 0,796 |
| Só atenção 0–15 | −0,10% | 0,964× [0,865; 0,990] | 0,898 |
| Controle: atenção final + MLP inicial | +2,19% ✗ | — | — |

Qualidade preservada, medianas acima de 1, **mas todos os intervalos incluem 1**: aceleração **não confirmada**.

**Parte 3, transferência ao OPT-6.7B:** as 4 políticas híbridas elevaram a perplexidade entre **+157,27% e +207,25%** (MLP toda + atenção BF16: +207,25%; + atenção 0–7: +160,24%; + atenção 0–15: +157,27%; MLP 0–15 + atenção BF16: +197,07%) e foram **descartadas antes da medição de desempenho**.

**Visual sugerido:** um "mapa de calor do modelo": o OPT-1.3B desenhado como 24 camadas empilhadas, cada uma com faixa de atenção e faixa de MLP, coloridas por sensibilidade (atenção final em vermelho). Depois, a mesma "receita" aplicada a um modelo maior (6.7B, desenhado mais alto) que fica todo vermelho. Forest plot pequeno para os ICs dos híbridos cruzando 1,0×.

**Animação sugerida:** as regiões do modelo acendem em sequência; a receita "viaja" do 1.3B para o 6.7B e falha (efeito de quebra/rachadura ou flash vermelho).

**Fala (~55 s):** "Fui então procurar um meio-termo. Medi a sensibilidade por região e descobri que a atenção das camadas finais é a parte frágil. Então montei híbridos: quantizo o MLP e protejo a atenção. No modelo de 1,3 bilhão funcionou para a qualidade, mas a aceleração não foi confirmada estatisticamente. E quando levei a mesma receita ao de 6,7 bilhões, a perplexidade subiu entre 157% e 207%. O que é seguro num modelo menor não é seguro num maior."

---

### Slide 17 — Discussão: comparação com a literatura e limitações *(condensável)*
**Seção:** Resultados e Discussão

**Conteúdo:**
- **Por que diferente da literatura?** Han et al. (2015) combinaram poda com **re-treinamento**; Jacob et al. (2018) associaram quantização ao **treinamento**, em outras arquiteturas e plataformas. Aqui, todas as transformações foram aplicadas **sem treinamento adicional**.
- **Limitações:**
  - uma única GPU (RTX 4070 Ti SUPER);
  - uma família de modelos (OPT);
  - amostra restrita de textos (WikiText-2, 64 janelas; 20 entradas de geração);
  - a geração incremental com cache de chaves/valores teve medição limitada (incompatibilidade entre compilação, CUDA Graphs e cache), então os ganhos de prefill **não podem ser estendidos** ao processo completo de geração;
  - a medida "até o primeiro token" exclui tokenização, filas e transmissão.

**Visual sugerido:** duas colunas: "Literatura: com treinamento" × "Este trabalho: sem treinamento"; limitações como cartões discretos com ícones.

**Fala (~35 s):** "Isso não contradiz a literatura: os trabalhos clássicos re-treinam o modelo depois de comprimir; eu apliquei tudo sem treinamento, que é o cenário mais barato e comum. E é importante ser honesto sobre os limites: uma GPU, uma família de modelos e uma amostra de textos restrita."

---

### Slide 18 — Conclusões
**Seção:** Conclusões

**Mensagem:** responder a pergunta do slide 2.

**Conteúdo:**
- **Reduzir precisão ou zerar pesos não garante inferência mais rápida.**
- A quantização simulada preservou melhor as saídas; a quantização apenas dos pesos **economizou memória, mas aumentou o tempo**.
- As operações isoladas **não confirmaram aceleração** sustentada, mesmo com cargas maiores e rotinas físicas confirmadas.
- Nos modelos, a quantização dinâmica e a poda 2:4 **aceleraram cenários do OPT-6.7B com degradação de qualidade inaceitável**.
- A aplicação seletiva **preservou qualidade no OPT-1.3B**, sem aceleração confirmada, e **falhou no OPT-6.7B**.
- **O benefício depende de representação dos dados, rotina executada, carga de trabalho, qualidade preservada e escala.** Ele deve ser avaliado conjuntamente por qualidade, memória e tempo.

**Visual sugerido:** retomar a pergunta do slide 2, "Menos bits e menos pesos = inferência mais rápida?", e responder com um "**Não necessariamente.**" grande. Depois, a escada A → B → C final mostrando onde cada técnica parou:
- INT8 simulada e poda percentual: **A** (muda números);
- INT8 apenas dos pesos: **B** (comprime, mas desacelera);
- INT8 dinâmica e 2:4: chegam a **C** só no OPT-6.7B, **sem qualidade**.

**Animação sugerida:** o "?" do slide 2 volta e se transforma na resposta; as técnicas ocupam seus degraus finais.

**Fala (~50 s):** "Então, voltando à pergunta: menos bits e menos pesos significam inferência mais rápida? Não necessariamente. Mudar números, comprimir e acelerar são fenômenos diferentes. O ganho real depende da representação, da rotina que a GPU executa, da carga e da escala, e só vale se a qualidade se mantiver. Nos experimentos, velocidade e qualidade não vieram juntas no maior modelo."

---

### Slide 19 — Perspectivas futuras *(condensável com o 18)*
**Seção:** Conclusões

**Conteúdo:**
- Avaliar **outros critérios de seleção de pesos** para a poda 2:4 (ex.: métodos sensíveis às ativações, como Wanda, ou SparseGPT), para separar se o problema é o formato 2:4 ou a seleção simples por magnitude.
- Avaliar **outras implementações de quantização** (outros backends e kernels weight-only).
- Medir a **geração incremental completa** com cache de chaves/valores.
- Estender para **outras famílias de modelos**, GPUs e conjuntos de texto.

**Fala (~20 s):** "Como próximos passos: testar critérios de poda mais inteligentes no formato 2:4, outras implementações de quantização, a geração completa e outras famílias de modelos."

---

### Slide 20 — Referências
**Seção:** Referências

Formato ABNT, fonte menor mas legível, em ordem alfabética:

- ABADI, M. et al. TensorFlow: A System for Large-Scale Machine Learning. In: USENIX OSDI, 12., 2016. p. 265–283.
- HAN, S. et al. Learning both Weights and Connections for Efficient Neural Networks. NeurIPS, v. 28, 2015.
- HARRIS, C. R. et al. Array programming with NumPy. Nature, v. 585, p. 357–362, 2020.
- JACOB, B. et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR, 2018. p. 2704–2713.
- MERITY, S. et al. Pointer Sentinel Mixture Models. arXiv:1609.07843, 2016.
- NVIDIA. cuSPARSELt: A High-Performance CUDA Library for Sparse Matrix-Matrix Multiplication. Documentação técnica, 2026.
- PASZKE, A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, v. 32, 2019.
- PYTORCH FOUNDATION. Int8DynamicActivationInt8WeightConfig. Documentação TorchAO 0.17, 2026a.
- PYTORCH FOUNDATION. Int8WeightOnlyConfig. Documentação TorchAO 0.17, 2026b.
- VASWANI, A. et al. Attention Is All You Need. NeurIPS, v. 30, p. 5998–6008, 2017.
- ZHANG, S. et al. OPT: Open Pre-trained Transformer Language Models. arXiv:2205.01068, 2022.

**Visual sugerido:** duas colunas, sem animação pesada (talvez um fade simples).

---

### Slide 21 — Agradecimentos
**Seção:** Agradecimentos

**Conteúdo:**
- Ao orientador **Prof. Me. Walter Silva Oliveira**.
- Ao **LPCIAD — Laboratório de Projetos de Circuitos Integrados Analógicos e Digitais**.
- À **Universidade Católica de Santos** e ao COIC.
- [COMPLETAR: agência de fomento/bolsa, se houver; outras pessoas]
- "Obrigado!" + contato: **lucas.g@unisantos.br**

**Visual sugerido:** fechamento elegante que retome o fundo animado da capa (a matriz de atenção), desta vez "completa" e calma.

---

### Slides de reserva (depois dos agradecimentos, para perguntas)
Não contam no tempo. Acessíveis pela navegação normal ou por uma tecla (ex.: `B`).

- **Reserva A: placar de hipóteses.** Sustentadas: H1 (redução de precisão/pesos não implica redução de latência), H2 (compressão numérica, física e aceleração são distintas), H3 (aceleração depende de representação, kernel e backend), H6 (poda não estruturada não dá ganho físico automático), H8 (weight-only comprime e preserva qualidade sem acelerar), H9 (componentes têm sensibilidades diferentes). Parcialmente: H5 (workload influencia), H7 (2:4 é físico, mas qualidade depende da seleção), H12 (distribuições/outliers influenciam). Não sustentadas: H4 (crossover favorável nas operações isoladas), H10 (sensibilidade transferível entre escalas), H11 (híbrido com qualidade e speedup confirmado). Visual: placar com três cores.
- **Reserva B: ambiente técnico.** PyTorch 2.11 + CUDA 12.8 + cuDNN 9, TorchAO, Triton, cuSPARSELt; Docker/WSL2; GPU compute capability 8.9; clocks não fixados (ruído controlado por aquecimento, sincronização, repetições, GPU ociosa e bootstrap).
- **Reserva C: tabela completa** do mapa velocidade × qualidade (o dataset do slide 15).
- **Reserva D: memória nas operações isoladas.** Pico de memória vs. referência: projeção densa 0,80 (INT8) e 0,83 (2:4); autoatenção 0,64 (INT8) e 0,75 (2:4); armazenamento ~50% (INT8) e ~56% (2:4).

---

## 6. Rigor científico: o que NÃO pode mudar

O design é livre; isto não:

1. **Números exatamente como estão** neste documento (casas decimais, sinais, unidades). Em português, use **vírgula decimal** (1,756×; 165,05%) e ponto como separador de milhar (2.750,88%).
2. **"Aceleração confirmada"** só para casos com mediana ≥ 1,05 **e** IC 95% inteiro acima de 1. Nos híbridos do OPT-1.3B, dizer "mediana acima de 1, **aceleração não confirmada**", nunca "híbrido acelerou".
3. Não escrever que **"híbridos não funcionam"** em geral. O correto: "a política derivada do modelo menor **não se transferiu** ao OPT-6.7B nas configurações avaliadas".
4. Não generalizar o resultado de weight-only para **todas** as implementações: é "na implementação avaliada".
5. Não chamar a medida de modelo de "TTFT completo": é **"tempo até os valores do primeiro token" (prefill até o primeiro logit)**, sem tokenização, filas ou transmissão.
6. Não apresentar o speedup de 1,756× como recomendação prática: ele **falhou no critério de qualidade**.
7. Não dizer que a poda 2:4 é ruim em si: a degradação veio da **seleção simples por magnitude**, sem re-treinamento.
8. Não estender os ganhos de prefill para a geração completa (a medição da geração incremental foi limitada).
9. Termos técnicos estrangeiros em itálico quando aparecerem no texto (*pruning*, *weight-only*, *prefill*, *profiler*, *tokens*), com o termo em português sempre que possível, que é o padrão aprovado pelo meu orientador.

---

## 7. Resumo do que eu espero receber

- Um único arquivo HTML, 16:9, offline, com ~21 slides principais + reservas.
- Logo no canto superior esquerdo e "XII Encontro do Estudante Pesquisador" em todos os slides; azul institucional como base.
- Gráficos animados e precisos com os dados acima; a Tabela 1 (slide 15) como tabela de verdade.
- Animações em etapas controladas por clique/passador; notas do apresentador na tecla `N`.
- E, acima de tudo, **a sua melhor versão** de uma apresentação científica bonita, clara e memorável. Surpreenda.

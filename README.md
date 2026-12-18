# Vai chover amanhã? Previsão de chuva na Paraíba com Aprendizagem de Máquina

Projeto da disciplina **Aprendizagem de Máquina**, Centro de Informática da UFPB, semestre 2026.2.
Professores: Bruno Jefferson de Sousa Pessoa e Gilberto Farias de Sousa Filho.

## Pergunta

Usando as medições de **hoje** de uma estação meteorológica da Paraíba, **vai chover amanhã** nessa cidade?

- Classificação **binária**: `1` = amanhã terá precipitação diária ≥ 1 mm; `0` = não terá.
- **Usuário-alvo: o agricultor**, que decide quando plantar, irrigar ou adubar de acordo com a chuva esperada. Outras aplicações: defesa civil e gestão de açudes.

## Dados

Dados abertos das **estações meteorológicas automáticas do INMET** (portal de dados históricos), com leituras **horárias**.

| Código | Estação | Região |
|---|---|---|
| A310 | Areia | Brejo |
| A313 | Campina Grande | Agreste |
| A320 | João Pessoa | Litoral |
| A321 | Patos | Sertão |
| A333 | São Gonçalo | Sertão |
| A334 | Monteiro | Cariri |
| A348 | Cabaceiras | Cariri |
| A352 | Camaratuba | Litoral |
| A373 | Itaporanga | Sertão |

- **Período:** 01/01/2015 a 30/11/2026, com 106 arquivos (9 estações × 12 anos; Itaporanga só existe desde 03/11/2017) em [`dados_pb/`](dados_pb/). Os arquivos até 2018 têm formato um pouco diferente (colunas de data/hora e metadados), padronizado na leitura.
- **Formato:** 8 linhas de metadados (UF, código, latitude, longitude, altitude…), cabeçalho na linha 9, separador `;`, vírgula decimal, codificação latin-1 e ausentes como vazio ou `-9999`.

  ```python
  pd.read_csv(caminho, sep=";", decimal=",", encoding="latin-1", skiprows=8, na_values=["-9999"])
  ```

- **Qualidade:** a fração de horas sem leitura de chuva varia muito por estação **e por ano** (só São Gonçalo é boa em todos os anos). Critério adotado: manter todas as estações e descartar **dias** com menos de 18 h de leitura válida de chuva (~12.900 dias válidos no treino, ~1.875 no teste).

## Métrica e custo dos erros

A classe "chove" é minoria (~25% dos dias): um modelo que nunca prevê chuva acerta 74% no treino. Por isso a **acurácia sozinha engana**, e a métrica principal é o **F1** da classe "chove". Referências no treino: "nunca chove" F1 = 0; "amanhã = hoje" F1 ≈ 0,52 (o modelo precisa superar isso).

Para o agricultor, nas decisões em que uma chuva de ≥ 1 mm importa (pulverizar, adubar, secar a colheita, irrigar), o **falso negativo** (ser pego de surpresa pela chuva) é o erro mais caro, então o **recall** pesa um pouco mais. No fim, o limiar de decisão é analisado numa curva precisão × recall. O modelo não serve para decidir o plantio, que depende de chuvas bem maiores.

## Divisão treino / teste

Divisão **temporal**:

- **Treino:** 2015 a 2024 (até 30/12/2024, porque o rótulo de 31/12/2024 já é a chuva de 01/01/2025);
- **Teste:** 2025 + 2026 (até 30/11/2026), usado **só no final** para calcular as métricas.

A divisão temporal imita o uso real (prever o futuro a partir do passado) e evita vazamento entre dias vizinhos, que são correlacionados. O teste usa dois anos porque só 2026 teria ~210–260 dias chuvosos, e o F1 variaria ±0,05 por puro acaso; com 2025 + 2026, ±0,03. Os anos 2015–2019 foram incluídos para repor o treino e dar mais variedade de clima (seca de 2012–2017, El Niño de 2015–2016).

Todas as estações são treinadas **juntas**: cada linha é um par (estação, dia), e latitude, longitude e altitude entram como features. Isso aumenta o N disponível para a Regra de Ouro. No teste, as métricas também são analisadas **por cidade** (litoral × sertão).

## Pipeline planejado

1. **Carregamento:** `glob` + `read_csv` + coluna `estacao` + `pd.concat`.
2. **Qualidade:** % de ausentes por estação e ano; descarte de estações e anos ruins e de valores impossíveis.
3. **Horário → diário:** conversão de UTC para UTC−3; agregação por (estação, dia), com chuva somada e médias, máximas e mínimas das demais variáveis; descarte de dias com menos de 18 h de leitura válida de chuva.
4. **Rótulo:** `chuva_dia ≥ 1 mm`, deslocado um dia (`shift(-1)`) dentro de cada estação, reindexando as datas para tratar dias faltando.
5. **Features:** medições do dia, variação da pressão em relação a ontem, chuva acumulada em 3 dias, amplitude térmica, sazonalidade (seno e cosseno do dia do ano), lat/lon/alt.
6. **Análise exploratória (só no treino):** taxa de dias chuvosos por mês e por estação; correlação, removendo apenas as features redundantes entre si (|r| > ~0,9).
7. **Padronização:** `StandardScaler` ajustado **só no treino**.
8. **Rede neural** (Keras): arquitetura definida pela dimensão VC e pela Regra de Ouro (N ≥ 10·d_VC), com W = (p+1)·H + (H+1); curvas de E_in × E_out por época; justificativa de batch size e número de épocas.
9. **Árvore de decisão** (scikit-learn): árvore completa, E_in × E_out, e poda por Minimal Cost-Complexity (`ccp_alpha`) com validação cruzada K-fold.
10. **Comparação no teste:** acurácia, precisão, recall, F1, matriz de confusão, referência ingênua ("amanhã = hoje") e métricas por cidade.

## Estrutura do repositório

```
.
├── README.md
├── pipeline_inmet.txt                  # roteiro do pipeline e funções de cada etapa
├── Projeto_da_disciplina_2026.2.pdf    # enunciado
├── aprendizagem_de_maquina.ipynb       # notebook principal
└── dados_pb/                           # CSVs horários do INMET, 9 estações × 2015–2026
```

## Ambiente

Python 3.14 · pandas · NumPy · scikit-learn · Matplotlib · TensorFlow/Keras

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib tensorflow jupyter
```

## Andamento

- [x] Pergunta, dataset e pipeline definidos
- [x] Dados de 2015–2026 baixados e organizados em `dados_pb/`
- [x] Carregamento de todos os CSVs num único DataFrame
- [x] Qualidade dos dados: ausentes por estação e ano, dias aproveitáveis (≥ 18 h), valores impossíveis e critério de filtro
- [x] Agregação diária e criação do rótulo (verificado: y sempre do dia seguinte da mesma estação; 24,8% de dias chuvosos)
- [x] Features (com remoção das redundantes)
- [x] Matriz X, vetor y e divisão treino/teste (com e sem umidade)
- [x] Análise exploratória (só no treino): chuva por mês e região, persistência, boxplots por y
- [x] Padronização (StandardScaler ajustado só no treino; árvore usa os dados originais)
- [x] Rede neural (1 camada oculta, H = 40 sigmoide; Regra de Ouro, batch, épocas pelo menor E_out, comparação de H, limiar pela validação)
- [x] Árvore de decisão (árvore completa, poda por `ccp_alpha` com validação cruzada por ano, K = 10)
- [x] Comparação final no teste (2025–2026): rede neural sem umidade, F1 = 0,557, contra 0,540 da árvore e 0,518 da persistência
- [x] Justificativas em markdown no notebook (não há relatório separado)

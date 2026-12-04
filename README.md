# Laboratório 7: Modelos de ML, Streamlit e Governança de Dados

Tópicos em Ciência de Dados, UTFPR Santa Helena.
Lucas Silva Maués, RA 2476878.

App publicado: https://laboratorio-7-governanca.streamlit.app/

## O que é

App em Streamlit que treina quatro modelos de classificação no dataset Adult Income e mostra a governança dos dados: catálogo, qualidade, linhagem, monitoramento e políticas de uso.

- Dataset: Adult Income (censo dos EUA de 1994), `fetch_openml("adult", version=2)`
- Fonte: UCI Machine Learning Repository, via OpenML (id 1590)
- Licença dos dados: CC BY 4.0
- Alvo: `class`, renda anual acima de 50 mil dólares

## Abas

| Aba | O que mostra |
|---|---|
| Catálogo & Metadados | proprietário, curador, ficha de proveniência, dicionário de dados editável, glossário |
| Qualidade de Dados | completude, unicidade, validade, consistência, índice geral, regras e log de incidentes |
| Comparação de Modelos | métricas, barras, curvas ROC, features usadas e efeito da minimização no F1 |
| Linhagem & Versionamento | caminho dos dados, hash, registro de experimentos |
| Monitoramento (drift) | PSI por feature com deslocamento simulado e F1 em produção |
| Model Card & Políticas | base legal, retenção, matriz de acesso, parecer, Model Card e checklist |

## Como rodar

```
pip install -r requirements.txt
streamlit run app.py
```

## Dicionário de dados

| Coluna | Descrição | Classificação | Justificativa |
|---|---|---|---|
| `age` | Idade em anos | Pessoal | Art. 5, I: informação de pessoa identificável quando combinada com outras colunas. |
| `workclass` | Tipo de empregador (privado, governo, autônomo...) | Pessoal | Art. 5, I: situação de trabalho da pessoa. |
| `fnlwgt` | Peso amostral: quantas pessoas da população a linha representa | Interno | Não descreve a pessoa, é um número calculado pelo censo para a amostragem. |
| `education` | Maior nível de escolaridade | Pessoal | Art. 5, I: escolaridade da pessoa. |
| `education-num` | Escolaridade em número (1 a 16) | Pessoal | Art. 5, I: mesma informação de education, em forma numérica. |
| `marital-status` | Estado civil | Pessoal | Art. 5, I: não está na lista do art. 5, II, então não é sensível. |
| `occupation` | Ocupação | Pessoal | Art. 5, I: profissão da pessoa. |
| `relationship` | Papel da pessoa na família (marido, esposa, filho...) | Pessoal | Art. 5, I. Atenção: marido/esposa revela o sexo de forma indireta. |
| `race` | Raça declarada no censo | Pessoal sensível | Art. 5, II: origem racial ou étnica. |
| `sex` | Sexo | Pessoal sensível | Não está na lista do art. 5, II, mas trato como sensível pelo risco de discriminação (art. 6, IX). |
| `capital-gain` | Ganho de capital no ano, em dólares | Pessoal | Art. 5, I: dado financeiro da pessoa. |
| `capital-loss` | Perda de capital no ano, em dólares | Pessoal | Art. 5, I: dado financeiro da pessoa. |
| `hours-per-week` | Horas trabalhadas por semana | Pessoal | Art. 5, I: jornada de trabalho da pessoa. |
| `native-country` | País de origem | Pessoal sensível | Art. 5, II: indica origem étnica. |
| `class` | Alvo: renda anual acima ou abaixo de 50 mil dólares | Pessoal | Art. 5, I: faixa de renda da pessoa. |

A política de bloqueio do app tira das features as colunas classificadas como Pessoal sensível ou Identificador.

## Registro de experimentos

A pasta `registros/` guarda os experimentos em JSON, CSV e Parquet. Cada versão dos dados tem a sua pasta, com o começo do hash MD5 no nome.

## Referência dos dados

Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

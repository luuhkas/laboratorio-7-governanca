import os
import json
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Governança - Adult Income", layout="wide")
st.title("Adult Income: modelos de ML e governança de dados")

# metadados do dataset, aparecem no topo do app
FONTE = "UCI Machine Learning Repository, via OpenML (id 1590)"
LICENCA = "CC BY 4.0"
VERSAO = "adult, version=2"
ALVO = "class"
SEED = 42

NIVEIS = ["Público", "Interno", "Pessoal", "Pessoal sensível", "Identificador"]

# coluna -> (descricao, classificacao, justificativa)
DICIONARIO = {
    "age": ("Idade em anos", "Pessoal",
        "Art. 5, I: informação de pessoa identificável quando combinada com outras colunas."),
    "workclass": ("Tipo de empregador (privado, governo, autônomo...)", "Pessoal",
        "Art. 5, I: situação de trabalho da pessoa."),
    "fnlwgt": ("Peso amostral: quantas pessoas da população a linha representa", "Interno",
        "Não descreve a pessoa, é um número calculado pelo censo para a amostragem."),
    "education": ("Maior nível de escolaridade", "Pessoal",
        "Art. 5, I: escolaridade da pessoa."),
    "education-num": ("Escolaridade em número (1 a 16)", "Pessoal",
        "Art. 5, I: mesma informação de education, em forma numérica."),
    "marital-status": ("Estado civil", "Pessoal",
        "Art. 5, I: não está na lista do art. 5, II, então não é sensível."),
    "occupation": ("Ocupação", "Pessoal",
        "Art. 5, I: profissão da pessoa."),
    "relationship": ("Papel da pessoa na família (marido, esposa, filho...)", "Pessoal",
        "Art. 5, I. Atenção: marido/esposa revela o sexo de forma indireta."),
    "race": ("Raça declarada no censo", "Pessoal sensível",
        "Art. 5, II: origem racial ou étnica."),
    "sex": ("Sexo", "Pessoal sensível",
        "Não está na lista do art. 5, II, mas trato como sensível pelo risco de discriminação (art. 6, IX)."),
    "capital-gain": ("Ganho de capital no ano, em dólares", "Pessoal",
        "Art. 5, I: dado financeiro da pessoa."),
    "capital-loss": ("Perda de capital no ano, em dólares", "Pessoal",
        "Art. 5, I: dado financeiro da pessoa."),
    "hours-per-week": ("Horas trabalhadas por semana", "Pessoal",
        "Art. 5, I: jornada de trabalho da pessoa."),
    "native-country": ("País de origem", "Pessoal sensível",
        "Art. 5, II: indica origem étnica."),
    "class": ("Alvo: renda anual acima ou abaixo de 50 mil dólares", "Pessoal",
        "Art. 5, I: faixa de renda da pessoa."),
}

# ficha de proveniencia: pergunta -> resposta
PROVENIENCIA = {
    "Origem": "Censo dos EUA (Current Population Survey) de 1994, coletado pelo U.S. Census Bureau. "
        "Barry Becker extraiu os registros e ele e Ronny Kohavi doaram a base ao UCI em 1996.",
    "Finalidade original": "Estatística populacional. O uso em ML para estudo é compatível com a finalidade "
        "original (art. 6, I). Usar para decidir sobre uma pessoa (crédito, contratação) não é compatível.",
    "Licença": "CC BY 4.0 no UCI. Permite uso educacional e comercial, com citação da fonte.",
    "Transformações prévias": "Sim, e estão documentadas. A extração manteve só idade > 16, renda bruta > 100, "
        "peso > 1 e horas > 0. No UCI os valores desconhecidos viraram '?'. No OpenML o '?' virou valor ausente.",
    "Dados pessoais": "Não tem nome nem documento. Idade, sexo, raça, país, ocupação e escolaridade "
        "combinados podem reidentificar uma pessoa em grupos pequenos.",
    "Atualidade": "Dados de 1994. O limite de 50 mil dólares e o mercado de trabalho mudaram, "
        "então a base não representa a população de hoje.",
    "Responsáveis": "Proprietário e curador informados acima. Pedidos de titulares vão para o encarregado (DPO).",
}

GLOSSARIO = {
    "Renda alta": "Renda anual acima de 50 mil dólares (valor de 1994). É a classe positiva do modelo.",
    "Ganho de capital": "Lucro com venda de bens e investimentos no ano. Não inclui salário.",
    "Peso amostral (fnlwgt)": "Quantas pessoas da população aquela linha do censo representa.",
    "Classe de trabalho": "Tipo de empregador: empresa privada, governo ou conta própria.",
    "Titular": "A pessoa a quem os dados se referem (art. 5, V).",
    "Minimização": "Usar só os dados necessários para a finalidade (art. 6, III).",
    "Política de bloqueio": "Regra do app que tira das features as colunas Pessoal sensível e Identificador.",
    "Drift": "Mudança na distribuição dos dados de produção em relação aos dados de treino.",
}

# regras de validade: nome -> funcao que devolve True nas linhas que passam
REGRAS = {
    "idade entre 17 e 90": lambda d: d["age"].between(17, 90),
    "horas por semana entre 1 e 99": lambda d: d["hours-per-week"].between(1, 99),
    "education-num entre 1 e 16": lambda d: d["education-num"].between(1, 16),
    "ganho de capital abaixo do teto 99999": lambda d: d["capital-gain"] < 99999,
    "ganho e perda de capital não aparecem juntos": lambda d: ~((d["capital-gain"] > 0) & (d["capital-loss"] > 0)),
    "Husband é Male e Wife é Female": lambda d: ~(((d["relationship"] == "Husband") & (d["sex"] == "Female"))
                                                  | ((d["relationship"] == "Wife") & (d["sex"] == "Male"))),
}

# problemas encontrados no dataset completo e o que decidi fazer
INCIDENTES = [
    ["Completude", "workclass com 2.799 ausentes e occupation com 2.809", "Manter as linhas e tratar ausente como a categoria 'Desconhecido'"],
    ["Completude", "native-country com 857 ausentes", "Mesma decisão: categoria 'Desconhecido'"],
    ["Unicidade", "52 linhas duplicadas", "Remover antes de dividir treino e teste"],
    ["Validade", "capital-gain igual a 99999 em 244 linhas (teto do censo)", "Manter e registrar: o valor real é maior e não é conhecido"],
    ["Validade", "4 linhas com Husband/Female ou Wife/Male", "Manter: não dá para saber qual das duas colunas está errada"],
    ["Atualidade", "dados de 1994", "Usar só para estudo, registrado no Model Card"],
]

# classificacao -> quem pode ler, escrever e excluir
MATRIZ_ACESSO = [
    ["Público", "Todos", "Curador", "Curador"],
    ["Interno", "Equipe de dados", "Curador", "Curador"],
    ["Pessoal", "Equipe de dados", "Curador", "Proprietário"],
    ["Pessoal sensível", "Curador e encarregado (DPO)", "Curador", "Proprietário"],
    ["Identificador", "Curador", "Ninguém", "Proprietário"],
]

MODELOS = {
    "Regressão Logística": LogisticRegression(max_iter=1000),
    "Árvore de Decisão": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "k-NN": KNeighborsClassifier(n_neighbors=15),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}


@st.cache_data
def carregar():
    dados = fetch_openml("adult", version=2, as_frame=True)
    df = dados.frame
    # categoria vira texto comum, fica mais simples de comparar
    for col in df.select_dtypes("category"):
        df[col] = df[col].astype(object)
    return df


@st.cache_data
def calcular_hash(df):
    # mesmo conteudo da sempre o mesmo codigo
    return hashlib.md5(df.to_csv(index=False).encode()).hexdigest()


def preparar(X):
    num = list(X.select_dtypes("number").columns)
    cat = list(X.select_dtypes("object").columns)
    # numericas: mediana no ausente e padroniza. categoricas: ausente vira 'Desconhecido' e one-hot
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Desconhecido")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


@st.cache_resource
def treinar(df, features, nomes, teste, cv):
    X = df[list(features)]
    y = (df[ALVO] == ">50K").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=teste, stratify=y, random_state=SEED)
    prep = preparar(X)

    linhas, curvas, treinados = [], [], {}
    for nome in nomes:
        # clone: copia nova do modelo, senao um treino sobrescreve o outro
        pipe = Pipeline([("prep", prep), ("modelo", clone(MODELOS[nome]))])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)[:, 1]
        linha = {"modelo": nome,
                 "acurácia": accuracy_score(y_te, pred),
                 "precisão": precision_score(y_te, pred),
                 "recall": recall_score(y_te, pred),
                 "F1": f1_score(y_te, pred),
                 "ROC-AUC": roc_auc_score(y_te, prob)}
        if cv:
            linha["F1 (CV 5 folds)"] = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="f1").mean()
        linhas.append(linha)
        fpr, tpr, _ = roc_curve(y_te, prob)
        curvas.append(pd.DataFrame({"falsos positivos": fpr, "verdadeiros positivos": tpr, "modelo": nome}))
        treinados[nome] = pipe

    return {"metricas": pd.DataFrame(linhas), "roc": pd.concat(curvas), "modelos": treinados,
            "X_tr": X_tr, "X_te": X_te, "y_te": y_te}


@st.cache_data
def adivinhar(df, features, alvo, teste):
    # aqui o alvo e uma coluna bloqueada: as features que ficaram entregam ela?
    d = df.dropna(subset=[alvo])
    X = d[list(features)]
    y = d[alvo]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=teste, random_state=SEED)
    pipe = Pipeline([("prep", preparar(X)), ("modelo", LogisticRegression(max_iter=1000))])
    pipe.fit(X_tr, y_tr)
    # chute: responder sempre o valor mais comum
    chute = y_te.value_counts(normalize=True).max()
    return chute, accuracy_score(y_te, pipe.predict(X_te))


def psi(treino, prod):
    # faixas tiradas dos decis do treino
    cortes = np.unique(np.quantile(treino, np.linspace(0, 1, 11)))
    # variavel quase toda igual (capital-gain e quase tudo zero): uso 10 faixas de mesma largura
    if len(cortes) < 3:
        cortes = np.linspace(treino.min(), treino.max(), 11)
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.histogram(treino, cortes)[0] / len(treino)
    a = np.histogram(prod, cortes)[0] / len(prod)
    # faixa vazia daria log de zero
    e = np.clip(e, 0.0001, None)
    a = np.clip(a, 0.0001, None)
    return np.sum((a - e) * np.log(a / e))


def situacao(valor):
    if valor < 0.10:
        return "estável"
    if valor <= 0.25:
        return "atenção"
    return "mudança significativa"


df_todo = carregar()
# decisao do log de incidentes: tiro as duplicadas antes de tudo
df_limpo = df_todo.drop_duplicates()
colunas = [c for c in df_todo.columns if c != ALVO]

# barra lateral
st.sidebar.header("Configuração")
n = st.sidebar.slider("Tamanho da amostra", 1000, len(df_limpo), 10000, step=1000)
bloquear = st.sidebar.checkbox("Política: excluir Pessoal sensível e Identificador", value=True)
manual = st.sidebar.multiselect("Remover colunas manualmente (minimização)", colunas,
                                default=["fnlwgt", "education", "relationship"])
nomes = st.sidebar.multiselect("Modelos", list(MODELOS), default=list(MODELOS)[:4])
teste = st.sidebar.slider("Proporção de teste", 0.20, 0.40, 0.30, step=0.05)
cv = st.sidebar.checkbox("Validação cruzada (5 folds)", value=True)

# amostra com a mesma seed pra dar sempre as mesmas linhas
if n < len(df_limpo):
    df = df_limpo.sample(n, random_state=SEED)
else:
    df = df_limpo
codigo = calcular_hash(df)

c1, c2, c3 = st.columns(3)
c1.write("Fonte: " + FONTE)
c2.write("Licença: " + LICENCA)
c3.write("Versão: " + VERSAO + ", hash " + codigo[:8])

abas = st.tabs(["Catálogo & Metadados", "Qualidade de Dados", "Comparação de Modelos",
                "Linhagem & Versionamento", "Monitoramento (drift)", "Model Card & Políticas"])

with abas[0]:
    c1, c2 = st.columns(2)
    proprietario = c1.text_input("Proprietário dos dados", "U.S. Census Bureau")
    curador = c2.text_input("Curador dos dados", "Lucas Silva Maués")
    st.write(f"{df_todo.shape[0]} linhas e {df_todo.shape[1]} colunas. Alvo: {ALVO} (renda acima de 50 mil dólares por ano).")
    st.dataframe(df_todo.head(20))

    st.subheader("Ficha de proveniência")
    for pergunta in PROVENIENCIA:
        st.write("**" + pergunta + ":** " + PROVENIENCIA[pergunta])

    st.subheader("Dicionário de dados")
    # transformo o dicionario numa tabela, uma linha por coluna do dataset
    linhas = []
    for col in df_todo.columns:
        desc, classif, just = DICIONARIO[col]
        linhas.append([col, str(df_todo[col].dtype), desc, classif, just])
    tabela = pd.DataFrame(linhas, columns=["coluna", "tipo", "descrição", "classificação", "justificativa"])

    # tabela editavel, a classificacao so aceita os 5 niveis
    dic = st.data_editor(tabela, hide_index=True, disabled=["coluna", "tipo"],
        column_config={"classificação": st.column_config.SelectboxColumn(options=NIVEIS)})
    st.download_button("Exportar dicionário (.csv)", dic.to_csv(index=False),
                       "dicionario_dados.csv", "text/csv")

    st.subheader("Glossário de negócio")
    st.table(pd.DataFrame(list(GLOSSARIO.items()), columns=["termo", "significado"]))

# a classificacao do dicionario decide o que a politica bloqueia
sensiveis = list(dic[dic["classificação"].isin(["Pessoal sensível", "Identificador"])]["coluna"])
removidas = [c for c in colunas if (bloquear and c in sensiveis) or c in manual]
features = [c for c in colunas if c not in removidas]

with abas[1]:
    st.write("Medido no dataset completo, antes de qualquer tratamento.")
    completude = 1 - df_todo.isna().mean().mean()
    unicidade = 1 - df_todo.duplicated().mean()

    validade = []
    for regra in REGRAS:
        passa = REGRAS[regra](df_todo)
        validade.append([regra, passa.mean() * 100, int((~passa).sum())])
    validade = pd.DataFrame(validade, columns=["regra", "% que passa", "linhas que falham"])

    # coluna de texto com variantes que so mudam por maiuscula ou espaco
    com_variante = 0
    textos = df_todo.select_dtypes("object").columns
    for col in textos:
        valores = df_todo[col].dropna()
        if valores.nunique() != valores.str.strip().str.lower().nunique():
            com_variante += 1
    consistencia = 1 - com_variante / len(textos)

    indice = (completude + unicidade + validade["% que passa"].mean() / 100 + consistencia) / 4

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Completude", f"{completude:.2%}")
    c2.metric("Unicidade", f"{unicidade:.2%}")
    c3.metric("Validade", f"{validade['% que passa'].mean():.2f}%")
    c4.metric("Consistência", f"{consistencia:.2%}")
    c5.metric("Índice de qualidade", f"{indice:.2%}")

    st.subheader("Regras de validade")
    st.dataframe(validade, hide_index=True)

    st.subheader("Qualidade por coluna")
    por_coluna = pd.DataFrame({"% preenchido": (1 - df_todo.isna().mean()) * 100,
                               "ausentes": df_todo.isna().sum(),
                               "valores distintos": df_todo.nunique()})
    st.dataframe(por_coluna)

    st.subheader("Log de incidentes de qualidade")
    st.table(pd.DataFrame(INCIDENTES, columns=["dimensão", "problema", "decisão"]))

if len(nomes) == 0 or len(features) == 0:
    st.error("Escolha pelo menos um modelo e deixe pelo menos uma coluna.")
    st.stop()

res = treinar(df, tuple(features), tuple(nomes), teste, cv)
metricas = res["metricas"]

with abas[2]:
    st.subheader("Métricas no teste")
    st.dataframe(metricas, hide_index=True)
    positivos = (df[ALVO] == ">50K").mean()
    st.write(f"Só {positivos:.1%} das linhas são da classe >50K. Um modelo que respondesse sempre <=50K "
             f"teria acurácia de {1 - positivos:.1%} e F1 igual a zero, por isso comparo pelo F1.")

    longo = metricas.melt(id_vars="modelo", var_name="métrica", value_name="valor")
    st.plotly_chart(px.bar(longo, x="métrica", y="valor", color="modelo", barmode="group"))
    st.plotly_chart(px.line(res["roc"], x="falsos positivos", y="verdadeiros positivos",
                            color="modelo", title="Curvas ROC"))

    st.subheader("Features")
    st.write("Usadas:", ", ".join(features))
    st.write("Removidas:", ", ".join(removidas) if removidas else "nenhuma")

    st.subheader("Minimização × utilidade")
    # mesmo treino em 3 conjuntos de colunas, sem validacao cruzada pra ser rapido
    cenarios = {
        "todas as colunas": colunas,
        "política ligada": [c for c in colunas if c not in sensiveis],
        "política + remoção manual": [c for c in colunas if c not in sensiveis and c not in manual],
    }
    comparacao = pd.DataFrame({"modelo": nomes})
    for cenario in cenarios:
        r = treinar(df, tuple(cenarios[cenario]), tuple(nomes), teste, False)
        comparacao["F1 " + cenario] = r["metricas"]["F1"]
    st.dataframe(comparacao, hide_index=True)

    if st.checkbox("Calcular o F1 sem cada coluna (Regressão Logística)"):
        base = treinar(df, tuple(features), ("Regressão Logística",), teste, False)["metricas"]["F1"][0]
        efeito = []
        for col in features:
            resto = [c for c in features if c != col]
            f1 = treinar(df, tuple(resto), ("Regressão Logística",), teste, False)["metricas"]["F1"][0]
            efeito.append([col, f1, f1 - base])
        efeito = pd.DataFrame(efeito, columns=["coluna retirada", "F1 sem ela", "diferença"])
        st.write(f"F1 com todas as features atuais: {base:.3f}")
        st.dataframe(efeito.sort_values("diferença"), hide_index=True)

    st.subheader("Bloquear a coluna tira a informação?")
    bloqueadas = [c for c in sensiveis if c not in features]
    if len(bloqueadas) == 0:
        st.write("Nenhuma coluna sensível está fora do modelo.")
    elif st.checkbox("Testar se as features revelam as colunas bloqueadas"):
        # tento adivinhar cada coluna bloqueada usando so as features do modelo
        linhas = []
        for col in bloqueadas:
            chute, acerto = adivinhar(df, tuple(features), col, teste)
            linhas.append([col, chute, acerto, acerto - chute])
        revela = pd.DataFrame(linhas, columns=["coluna bloqueada", "chute", "acerto com as features", "diferença"])
        revela = revela.sort_values("diferença", ascending=False)
        st.dataframe(revela, hide_index=True)
        st.write("Chute é responder sempre o valor mais comum. Se o acerto fica bem acima do chute, "
                 "a coluna saiu do modelo mas a informação dela continua nas outras.")

        # o que o modelo preve para cada grupo, com a coluna e sem ela
        c1, c2 = st.columns(2)
        col_grupo = c1.selectbox("Grupos de", list(revela["coluna bloqueada"]))
        nome_grupo = c2.selectbox("Modelo avaliado", nomes)
        todas = treinar(df, tuple(colunas), tuple(nomes), teste, False)
        grupos = pd.DataFrame({
            "grupo": df.loc[res["X_te"].index, col_grupo],
            "% real": res["y_te"] * 100,
            "% previsto com todas as colunas": todas["modelos"][nome_grupo].predict(todas["X_te"]) * 100,
            "% previsto com as features atuais": res["modelos"][nome_grupo].predict(res["X_te"]) * 100,
        })
        resumo = grupos.groupby("grupo").mean()
        resumo.insert(0, "linhas no teste", grupos["grupo"].value_counts())
        st.write("Pessoas com renda >50K em cada grupo do teste:")
        st.dataframe(resumo)

with abas[3]:
    st.subheader("Linhagem")
    passos = [
        ["1", "Censo dos EUA de 1994 (CPS)", "coleta original"],
        ["2", "Extração de Barry Becker", "idade > 16, renda bruta > 100, peso > 1, horas > 0"],
        ["3", "UCI (1996)", "desconhecido vira '?', 48.842 linhas"],
        ["4", "OpenML adult versão 2", f"'?' vira ausente, {len(df_todo)} linhas"],
        ["5", "Remoção de duplicadas", f"{len(df_todo) - len(df_limpo)} linhas saem, ficam {len(df_limpo)}"],
        ["6", "Amostra", f"{len(df)} linhas, seed {SEED}"],
        ["7", "Minimização", f"{len(removidas)} colunas saem, ficam {len(features)} features"],
        ["8", "Divisão treino/teste", f"{1 - teste:.0%}/{teste:.0%} estratificada, seed {SEED}: {len(res['X_tr'])} e {len(res['X_te'])} linhas"],
        ["9", "Pipeline", "mediana e padronização nas numéricas, 'Desconhecido' e one-hot nas categóricas"],
        ["10", "Modelos", ", ".join(nomes)],
    ]
    st.table(pd.DataFrame(passos, columns=["passo", "etapa", "o que acontece"]))

    st.subheader("Versão dos dados")
    st.write("Hash MD5 dos dados usados no treino: " + codigo)

    st.subheader("Registro de experimentos")
    pasta = "registros/dados_" + codigo[:8]
    arquivo = pasta + "/experimentos.json"
    if os.path.exists(arquivo):
        registro = json.load(open(arquivo))
    else:
        registro = []

    if st.button("Registrar este experimento"):
        agora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for i in range(len(metricas)):
            linha = metricas.iloc[i].to_dict()
            linha.update({"data": agora, "hash_dados": codigo, "linhas": len(df), "seed": SEED,
                          "teste": teste, "features": ", ".join(features), "removidas": ", ".join(removidas),
                          "parametros": str(MODELOS[linha["modelo"]].get_params())})
            registro.append(linha)
        os.makedirs(pasta, exist_ok=True)
        json.dump(registro, open(arquivo, "w"), ensure_ascii=False, indent=1)
        # mesma tabela em csv e parquet, na pasta da versao dos dados
        pd.DataFrame(registro).to_csv(pasta + "/experimentos.csv", index=False)
        pd.DataFrame(registro).to_parquet(pasta + "/experimentos.parquet")
        st.success("Registrado em " + pasta)

    if registro:
        st.dataframe(pd.DataFrame(registro), hide_index=True)
        st.download_button("Baixar registro (.csv)", pd.DataFrame(registro).to_csv(index=False),
                           "experimentos.csv", "text/csv")

with abas[4]:
    numericas = list(res["X_tr"].select_dtypes("number").columns)
    if len(numericas) == 0:
        st.warning("Nenhuma feature numérica para monitorar.")
    else:
        c1, c2, c3 = st.columns(3)
        col_drift = c1.selectbox("Variável deslocada", numericas)
        desloc = c2.slider("Deslocamento (em desvios padrão)", -2.0, 2.0, 0.0, step=0.1)
        nome_drift = c3.selectbox("Modelo em produção", nomes)

        # producao simulada: o teste com uma variavel empurrada pra cima ou pra baixo
        X_prod = res["X_te"].copy()
        X_prod[col_drift] = X_prod[col_drift] + desloc * res["X_tr"][col_drift].std()

        linhas = []
        for col in numericas:
            valor = psi(res["X_tr"][col], X_prod[col])
            linhas.append([col, valor, situacao(valor)])
        tabela_psi = pd.DataFrame(linhas, columns=["feature", "PSI", "situação"])
        st.dataframe(tabela_psi, hide_index=True)

        modelo = res["modelos"][nome_drift]
        f1_teste = f1_score(res["y_te"], modelo.predict(res["X_te"]))
        f1_prod = f1_score(res["y_te"], modelo.predict(X_prod))
        c1, c2 = st.columns(2)
        c1.metric("F1 no teste", f"{f1_teste:.3f}")
        c2.metric("F1 em produção", f"{f1_prod:.3f}", f"{f1_prod - f1_teste:.3f}")

        maior = tabela_psi["PSI"].max()
        if maior < 0.10:
            st.success("Todas as features estáveis (PSI abaixo de 0,10).")
        elif maior <= 0.25:
            st.warning("Atenção: PSI entre 0,10 e 0,25. Avisar o curador e investigar a causa.")
        else:
            st.error("Mudança significativa: PSI acima de 0,25. Suspender o uso do modelo e retreinar.")

    st.subheader("Política de monitoramento proposta")
    st.write("Frequência: calcular o PSI de cada feature uma vez por mês, com os dados que chegaram no mês.")
    st.write("Abaixo de 0,10: nada a fazer, só registrar.")
    st.write("De 0,10 a 0,25: o curador é avisado e investiga a causa em até 15 dias.")
    st.write("Acima de 0,25, ou queda de F1 maior que 0,05: o proprietário e o comitê são avisados, "
             "o modelo é suspenso e só volta depois de retreinado e aprovado de novo.")

with abas[5]:
    st.subheader("Políticas de uso")
    finalidade = st.text_input("Finalidade", "Estudo dos fatores ligados à renda. Não usar para decidir sobre uma pessoa.")
    base_legal = st.selectbox("Base legal (LGPD)", [
        "Art. 7, IV e art. 11, II, c: estudos por órgão de pesquisa, com anonimização sempre que possível",
        "Art. 7, I: consentimento do titular",
        "Art. 7, IX: legítimo interesse do controlador",
    ])
    retencao = st.text_input("Retenção", "Amostra de treino e registros guardados por 2 anos, depois excluídos. Modelo revisado a cada 12 meses.")

    st.write("Matriz de acesso por classificação:")
    st.table(pd.DataFrame(MATRIZ_ACESSO, columns=["classificação", "ler", "escrever", "excluir"]))

    st.subheader("Parecer do comitê")
    parecer = st.selectbox("Decisão", ["Aprovar com condições", "Aprovar", "Reprovar"])
    condicoes = st.text_area("Condições", "Uso só para estudo. Colunas sensíveis bloqueadas. PSI mensal. "
                             "Elaborar o RIPD antes de qualquer uso com dados atuais. Repetir o teste das colunas bloqueadas "
                             "a cada retreino: hoje as features acertam o sexo de 78% das pessoas, contra 67% no chute.")

    st.subheader("Model Card")
    escolhido = st.selectbox("Modelo que vai para aprovação", nomes)
    melhor = metricas[metricas["modelo"] == escolhido].iloc[0]
    card = f"""# Model Card: {melhor['modelo']} no Adult Income

## Dados
- Fonte: {FONTE}
- Licença: {LICENCA}
- Versão: {VERSAO}, hash {codigo}
- Proprietário: {proprietario}
- Curador: {curador}
- Linhas usadas: {len(df)} (seed {SEED}), teste de {teste:.0%} estratificado

## Modelo
- Algoritmo: {melhor['modelo']}
- Features usadas: {", ".join(features)}
- Colunas removidas: {", ".join(removidas) if removidas else "nenhuma"}

## Desempenho no teste
- Acurácia: {melhor['acurácia']:.3f}
- Precisão: {melhor['precisão']:.3f}
- Recall: {melhor['recall']:.3f}
- F1: {melhor['F1']:.3f}
- ROC-AUC: {melhor['ROC-AUC']:.3f}

## Uso e limites
- Finalidade: {finalidade}
- Base legal: {base_legal}
- Retenção: {retencao}
- Limite: dados de 1994, dos EUA. Não representa a população de hoje.

## Monitoramento
- PSI mensal por feature. Atenção a partir de 0,10, suspensão acima de 0,25.

## Parecer do comitê
- {parecer}
- Condições: {condicoes}
"""
    st.markdown(card)
    st.download_button("Baixar Model Card (.md)", card, "model_card.md", "text/markdown")

    st.subheader("Checklist de governança")
    itens = ["Proprietário e curador definidos", "Proveniência e licença documentadas",
             "Dicionário com classificação justificada", "Qualidade medida e incidentes registrados",
             "Finalidade e base legal definidas", "Colunas sensíveis fora do modelo",
             "Experimento registrado com hash e seed", "Política de monitoramento definida",
             "Retenção e matriz de acesso definidas", "RIPD elaborado"]
    feitos = 0
    for item in itens:
        if st.checkbox(item):
            feitos += 1
    st.write(f"{feitos} de {len(itens)} itens marcados.")

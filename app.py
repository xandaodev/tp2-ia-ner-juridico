import html
import json

import pandas as pd
import streamlit as st
from transformers import pipeline

# trocar pelo modelo do grupo quando o treinamento terminar
MODELO = "pierreguillou/ner-bert-base-cased-pt-lenerbr"

# uma cor para cada classe do lener-br
CORES = {
    "PESSOA": "#ffd6a5",
    "ORGANIZACAO": "#a0c4ff",
    "LOCAL": "#caffbf",
    "TEMPO": "#fdffb6",
    "LEGISLACAO": "#ffadad",
    "JURISPRUDENCIA": "#d0c4ff",
}

EXEMPLOS = {
    "Ementa de recurso especial": (
        "RECURSO ESPECIAL. DIREITO DO CONSUMIDOR. RESPONSABILIDADE CIVIL. "
        "Trata-se de recurso especial interposto pelo Banco Horizonte S.A. contra acórdão "
        "do Tribunal de Justiça de Minas Gerais, que manteve a condenação ao pagamento de "
        "indenização a Carlos Eduardo Almeida. A responsabilidade do fornecedor é objetiva, "
        "nos termos do art. 14 do Código de Defesa do Consumidor, conforme entendimento "
        "firmado no REsp 1.197.929/PR e na Súmula 479 do STJ. Recurso especial não provido. "
        "Brasília, 15 de março de 2021."
    ),
    "Trecho de lei": (
        "Art. 5º Para os efeitos desta Lei, configura violência doméstica e familiar contra a "
        "mulher qualquer ação ou omissão baseada no gênero que lhe cause morte, lesão, "
        "sofrimento físico, sexual ou psicológico e dano moral ou patrimonial, observado o "
        "disposto no art. 226, § 8º, da Constituição Federal e na Lei nº 11.340, de 7 de "
        "agosto de 2006."
    ),
    "Decisão de primeira instância": (
        "Vistos. Maria Aparecida Souza ajuizou ação de cobrança em face do Município de "
        "São João del-Rei, alegando que prestou serviços à Secretaria Municipal de Saúde "
        "entre janeiro de 2019 e dezembro de 2020 sem receber a remuneração devida. "
        "Citado, o réu apresentou contestação. Aplica-se ao caso o art. 37 da Constituição "
        "Federal e o entendimento do Supremo Tribunal Federal no RE 705.140/RS. "
        "Ante o exposto, julgo procedente o pedido, nos termos do art. 487, I, do CPC."
    ),
}

st.set_page_config(page_title="NER Jurídico - LeNER-Br", page_icon="⚖️", layout="wide")


@st.cache_resource
def carregar_modelo():
    # carrega so uma vez e fica guardado na memoria
    # "first" usa o rotulo do primeiro pedaco de cada palavra, assim nao quebra palavras
    return pipeline("ner", model=MODELO, aggregation_strategy="first")


def dividir_texto(texto, tamanho=1000):
    # o bert so le 512 subtokens, entao textos grandes sao divididos em pedacos
    pedacos = []
    inicio = 0
    while inicio < len(texto):
        fim = min(inicio + tamanho, len(texto))
        if fim < len(texto):
            # tenta cortar numa quebra de linha ou espaco para nao partir palavra
            corte = texto.rfind("\n", inicio, fim)
            if corte <= inicio:
                corte = texto.rfind(" ", inicio, fim)
            if corte > inicio:
                fim = corte
        pedacos.append((inicio, texto[inicio:fim]))
        inicio = fim
    return pedacos


@st.cache_data(show_spinner=False)
def extrair_entidades(texto):
    ner = carregar_modelo()
    entidades = []
    for inicio, pedaco in dividir_texto(texto):
        if not pedaco.strip():
            continue
        for ent in ner(pedaco):
            # posicoes ajustadas para o texto inteiro
            ini = inicio + int(ent["start"])
            fim = inicio + int(ent["end"])
            entidades.append({
                "entidade": texto[ini:fim],
                "tipo": ent["entity_group"],
                "confianca": round(float(ent["score"]), 4),
                "inicio": ini,
                "fim": fim,
            })
    entidades.sort(key=lambda e: e["inicio"])

    # junta entidades do mesmo tipo que ficaram coladas uma na outra
    juntas = []
    for ent in entidades:
        if juntas and juntas[-1]["tipo"] == ent["tipo"] and juntas[-1]["fim"] == ent["inicio"]:
            ant = juntas[-1]
            ant["fim"] = ent["fim"]
            ant["entidade"] = texto[ant["inicio"]:ant["fim"]]
            ant["confianca"] = round(min(ant["confianca"], ent["confianca"]), 4)
        else:
            juntas.append(ent)
    return juntas


def destacar(texto, entidades):
    # monta o texto em html com as entidades marcadas
    partes = []
    pos = 0
    for ent in entidades:
        partes.append(html.escape(texto[pos:ent["inicio"]]))
        cor = CORES.get(ent["tipo"], "#e0e0e0")
        partes.append(
            f'<mark style="background:{cor}; color:#000; padding:2px 5px; border-radius:5px;">'
            f'{html.escape(ent["entidade"])} <b style="font-size:0.7em;">{ent["tipo"]}</b></mark>'
        )
        pos = ent["fim"]
    partes.append(html.escape(texto[pos:]))
    corpo = "".join(partes).replace("\n", "<br>")
    return f'<div style="line-height:2.2; font-size:1.05em;">{corpo}</div>'


# barra lateral
st.sidebar.title("⚖️ NER Jurídico")
st.sidebar.write("Extração de entidades em textos jurídicos com BERTimbau ajustado no LeNER-Br.")
st.sidebar.caption(f"Modelo: `{MODELO}`")

st.sidebar.subheader("Filtros")
tipos_escolhidos = st.sidebar.multiselect("Categorias", list(CORES), default=list(CORES))
confianca_min = st.sidebar.slider("Confiança mínima", 0.0, 1.0, 0.5, 0.05)

st.sidebar.subheader("Legenda")
for tipo, cor in CORES.items():
    st.sidebar.markdown(
        f'<span style="background:{cor}; color:#000; padding:2px 8px; border-radius:5px;">{tipo}</span>',
        unsafe_allow_html=True,
    )

# area principal
st.title("Extração Automática de Entidades Jurídicas")
st.write("Cole um texto jurídico (ementa, decisão, artigo de lei) ou escolha um exemplo.")

exemplo = st.selectbox("Texto de exemplo", ["(colar meu próprio texto)"] + list(EXEMPLOS))
texto = st.text_area(
    "Texto jurídico",
    value=EXEMPLOS.get(exemplo, ""),
    height=200,
    key=f"texto_{exemplo}",
)

if st.button("Analisar texto", type="primary"):
    if texto.strip():
        st.session_state["texto_analisado"] = texto
    else:
        st.warning("Cole um texto antes de analisar.")

if "texto_analisado" in st.session_state:
    texto_analisado = st.session_state["texto_analisado"]
    with st.spinner("Analisando o texto..."):
        entidades = extrair_entidades(texto_analisado)

    # aplica os filtros da barra lateral
    filtradas = [
        e for e in entidades
        if e["tipo"] in tipos_escolhidos and e["confianca"] >= confianca_min
    ]

    st.subheader("Resumo")
    colunas = st.columns(len(CORES))
    for col, tipo in zip(colunas, CORES):
        col.metric(tipo, sum(1 for e in filtradas if e["tipo"] == tipo))

    st.subheader("Texto com as entidades destacadas")
    st.markdown(destacar(texto_analisado, filtradas), unsafe_allow_html=True)

    st.subheader("Entidades encontradas")
    if filtradas:
        tabela = pd.DataFrame(filtradas)[["entidade", "tipo", "confianca", "inicio", "fim"]]
        st.dataframe(tabela, width="stretch", hide_index=True)

        # exportacao estruturada
        col1, col2 = st.columns(2)
        col1.download_button(
            "Baixar CSV",
            tabela.to_csv(index=False).encode("utf-8-sig"),
            file_name="entidades.csv",
            mime="text/csv",
        )
        col2.download_button(
            "Baixar JSON",
            json.dumps(filtradas, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="entidades.json",
            mime="application/json",
        )
    else:
        st.info("Nenhuma entidade encontrada com os filtros atuais.")

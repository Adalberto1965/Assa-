
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import math

st.set_page_config(
    page_title="ADS | Inteligência Geográfica de Coletas Assaí",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_ATUAL = pd.Timestamp.today().normalize()

st.title("ADS Logística Ambiental | Inteligência Geográfica de Coletas Assaí")

st.sidebar.header("Bases de dados")
historico_file = st.sidebar.file_uploader("Histórico de coletas (.xlsx)", type=["xlsx"])
lojas_file = st.sidebar.file_uploader("Relação de lojas com latitude/longitude (.xlsx)", type=["xlsx"])

st.sidebar.markdown("---")
raio_km = st.sidebar.slider("Raio para sugestão regional (km)", 5, 100, 25)
limite_alto = st.sidebar.slider("Score mínimo para prioridade alta", 50, 95, 75)

@st.cache_data
def carregar_excel(uploaded_file):
    return pd.read_excel(uploaded_file)

def normalizar_colunas(df):
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df

def preparar_historico(df):
    df = normalizar_colunas(df)
    df["DATA"] = pd.to_datetime(df["DATA"], errors="coerce", dayfirst=True)
    df["KG"] = pd.to_numeric(df["KG"], errors="coerce").fillna(0)
    return df.dropna(subset=["LOJA", "DATA"])

def preparar_lojas(df):
    df = normalizar_colunas(df)

    renomear = {}
    for col in df.columns:
        c = col.upper().strip()
        if c in ["LAT", "LATITUDE"]:
            renomear[col] = "LATITUDE"
        if c in ["LON", "LONG", "LNG", "LONGITUDE"]:
            renomear[col] = "LONGITUDE"

    df = df.rename(columns=renomear)

    for col in ["LATITUDE", "LONGITUDE"]:
        if col in df.columns:
            df[col] = (
                df[col].astype(str)
                .str.replace(",", ".", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def calcular_metricas(historico):
    h = historico.sort_values(["LOJA", "DATA"]).copy()
    h["DATA_ANTERIOR"] = h.groupby("LOJA")["DATA"].shift(1)
    h["INTERVALO_DIAS"] = (h["DATA"] - h["DATA_ANTERIOR"]).dt.days

    agg = h.groupby("LOJA").agg(
        total_coletas=("LOJA", "count"),
        total_kg=("KG", "sum"),
        kg_medio=("KG", "mean"),
        ultima_coleta=("DATA", "max"),
        primeira_coleta=("DATA", "min"),
        intervalo_medio=("INTERVALO_DIAS", "mean"),
        intervalo_desvio=("INTERVALO_DIAS", "std")
    ).reset_index()

    agg["dias_sem_coleta"] = (DATA_ATUAL - agg["ultima_coleta"]).dt.days
    agg["intervalo_medio"] = agg["intervalo_medio"].fillna(999)
    agg["intervalo_desvio"] = agg["intervalo_desvio"].fillna(0)

    agg["pressao_tempo"] = np.where(
        agg["intervalo_medio"] < 999,
        agg["dias_sem_coleta"] / agg["intervalo_medio"].replace(0, 1),
        0
    )

    base_kg = max(agg["kg_medio"].quantile(0.90), 1)
    base_desvio = max(agg["intervalo_desvio"].quantile(0.90), 1)

    agg["score_operacional"] = (
        45 * np.clip(agg["pressao_tempo"], 0, 2) / 2 +
        25 * np.clip(agg["total_coletas"] / 10, 0, 1) +
        20 * np.clip(agg["kg_medio"] / base_kg, 0, 1) +
        10 * np.clip(agg["intervalo_desvio"] / base_desvio, 0, 1)
    ).round(1)

    agg["probabilidade_coleta"] = agg["score_operacional"].clip(0, 100).round(1)

    agg["score_comercial"] = (
        45 * np.clip(agg["dias_sem_coleta"] / 240, 0, 1) +
        30 * np.where(agg["total_coletas"] <= 2, 1, 0) +
        15 * np.clip(agg["kg_medio"] / max(agg["kg_medio"].quantile(0.80), 1), 0, 1) +
        10 * np.where(agg["total_coletas"] == 1, 1, 0)
    ).round(1)

    def classificar(row):
        if row["score_operacional"] >= limite_alto:
            return "Prioridade de coleta"
        if row["score_comercial"] >= 60:
            return "Contato comercial"
        if row["total_coletas"] == 1:
            return "Monitorar nova/única"
        if row["dias_sem_coleta"] > 120:
            return "Adormecida"
        return "Operação normal"

    agg["status"] = agg.apply(classificar, axis=1)
    return agg

def haversine_km(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return np.nan
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def enriquecer(metricas, lojas):
    if "LOJA" not in lojas.columns:
        return metricas
    cols = [c for c in lojas.columns if c not in metricas.columns or c == "LOJA"]
    return metricas.merge(lojas[cols], on="LOJA", how="left")

def lojas_proximas(df, loja, raio):
    if "LATITUDE" not in df.columns or "LONGITUDE" not in df.columns:
        return pd.DataFrame()

    ref = df[df["LOJA"] == loja]
    if ref.empty:
        return pd.DataFrame()
    ref = ref.iloc[0]

    candidatos = df[df["LOJA"] != loja].copy()
    candidatos["distancia_km"] = candidatos.apply(
        lambda x: haversine_km(ref["LATITUDE"], ref["LONGITUDE"], x["LATITUDE"], x["LONGITUDE"]),
        axis=1
    )

    candidatos = candidatos.dropna(subset=["distancia_km"])
    candidatos = candidatos[candidatos["distancia_km"] <= raio].copy()

    candidatos["prioridade_rota"] = (
        candidatos["score_operacional"] * 0.60 +
        candidatos["score_comercial"] * 0.25 +
        (1 - np.clip(candidatos["distancia_km"] / max(raio, 1), 0, 1)) * 15
    ).round(1)

    return candidatos.sort_values(["prioridade_rota", "distancia_km"], ascending=[False, True])

if not historico_file:
    st.info("Envie a planilha de histórico de coletas para iniciar.")
    st.stop()

historico = preparar_historico(carregar_excel(historico_file))
metricas = calcular_metricas(historico)

if lojas_file:
    lojas = preparar_lojas(carregar_excel(lojas_file))
    base = enriquecer(metricas, lojas)
else:
    base = metricas

abas = st.tabs(["1. Prioridade de Coleta", "2. Mapa", "3. Contato Comercial", "4. Atualização"])

cols_base = [
    "LOJA", "status", "score_operacional", "probabilidade_coleta",
    "dias_sem_coleta", "total_coletas", "kg_medio", "intervalo_medio", "ultima_coleta"
]
for c in ["CIDADE", "UF", "ENDEREÇO", "ENDERECO", "CEP", "LATITUDE", "LONGITUDE", "LINK_GOOGLE_MAPS"]:
    if c in base.columns and c not in cols_base:
        cols_base.append(c)

with abas[0]:
    st.subheader("Lojas com maior probabilidade de necessidade de coleta")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lojas analisadas", f"{base['LOJA'].nunique():,.0f}")
    c2.metric("Prioridade alta", f"{(base['score_operacional'] >= limite_alto).sum():,.0f}")
    c3.metric("Kg histórico", f"{historico['KG'].sum():,.0f}")
    c4.metric("Última coleta", historico["DATA"].max().strftime("%d/%m/%Y"))

    top = base.sort_values("score_operacional", ascending=False)
    st.dataframe(top[cols_base].head(100), use_container_width=True)

    st.markdown("### Sugestões por proximidade real")
    loja_ref = st.selectbox("Escolha uma loja prioritária", top["LOJA"].head(100).tolist())
    sug = lojas_proximas(base, loja_ref, raio_km)

    if sug.empty:
        st.warning("Não foram encontradas lojas próximas com coordenadas válidas dentro do raio selecionado.")
    else:
        cols_sug = ["LOJA", "distancia_km", "prioridade_rota", "status", "score_operacional", "score_comercial", "dias_sem_coleta", "total_coletas", "kg_medio"]
        for c in ["CIDADE", "UF", "LATITUDE", "LONGITUDE", "LINK_GOOGLE_MAPS"]:
            if c in sug.columns and c not in cols_sug:
                cols_sug.append(c)

        st.dataframe(sug[cols_sug].head(30).round({"distancia_km": 2}), use_container_width=True)

        csv = sug[cols_sug].head(30).to_csv(index=False).encode("utf-8-sig")
        st.download_button("Baixar sugestão de rota CSV", csv, "sugestao_rota_ads_assai.csv", "text/csv")

with abas[1]:
    st.subheader("Mapa das lojas")

    if "LATITUDE" in base.columns and "LONGITUDE" in base.columns:
        mapa = base.dropna(subset=["LATITUDE", "LONGITUDE"]).copy()
        mapa = mapa.rename(columns={"LATITUDE": "lat", "LONGITUDE": "lon"})

        c1, c2, c3 = st.columns(3)
        c1.metric("Lojas com coordenadas", f"{len(mapa):,.0f}")
        c2.metric("Lojas sem coordenadas", f"{base['LOJA'].nunique() - len(mapa):,.0f}")
        c3.metric("Raio de análise", f"{raio_km} km")

        st.map(mapa[["lat", "lon"]], use_container_width=True)
    else:
        st.warning("A planilha de lojas precisa conter LATITUDE e LONGITUDE.")

with abas[2]:
    st.subheader("Lojas com sugestão de contato para gerar coletas")

    comercial = base.sort_values("score_comercial", ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Targets comerciais", f"{(comercial['score_comercial'] >= 60).sum():,.0f}")
    c2.metric("Lojas com coleta única", f"{(comercial['total_coletas'] == 1).sum():,.0f}")
    c3.metric("Adormecidas > 120 dias", f"{(comercial['dias_sem_coleta'] > 120).sum():,.0f}")

    cols_com = ["LOJA", "status", "score_comercial", "dias_sem_coleta", "total_coletas", "kg_medio", "ultima_coleta"]
    for c in ["CIDADE", "UF", "LATITUDE", "LONGITUDE", "LINK_GOOGLE_MAPS"]:
        if c in comercial.columns and c not in cols_com:
            cols_com.append(c)

    st.dataframe(comercial[cols_com].head(150), use_container_width=True)

    st.markdown("### Registro de ação comercial")
    with st.form("form_contato"):
        loja = st.selectbox("Loja contatada", comercial["LOJA"].tolist())
        resultado = st.selectbox("Resultado", [
            "Contato realizado",
            "Gerou solicitação de coleta",
            "Sem resposta",
            "Sem demanda no momento",
            "Agendar retorno",
            "Cadastro/endereço precisa correção"
        ])
        obs = st.text_area("Observação")
        ok = st.form_submit_button("Registrar contato")
        if ok:
            registro = pd.DataFrame([{
                "data_registro": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "loja": loja,
                "resultado": resultado,
                "observacao": obs
            }])
            st.success("Registro criado para controle operacional.")
            st.dataframe(registro, use_container_width=True)

with abas[3]:
    st.subheader("Realimentação do modelo")

    st.markdown("""
    **Rotina:**
    1. Registre cada nova coleta na base histórica.
    2. Informe origem: solicitação, previsão operacional ou contato comercial.
    3. Recarregue a planilha atualizada.
    4. O sistema recalcula os scores.
    5. Mensalmente, a base consolidada pode ser usada para retreinar o modelo.
    """)

    modelo = pd.DataFrame(columns=["LOJA", "DATA", "KG", "TIPO_RESIDUO", "ORIGEM", "ROTA", "VEICULO", "OBSERVACAO"])
    st.dataframe(modelo, use_container_width=True)

    st.download_button(
        "Baixar modelo CSV para novas coletas",
        modelo.to_csv(index=False).encode("utf-8-sig"),
        "modelo_novas_coletas.csv",
        "text/csv"
    )

    st.download_button(
        "Baixar ranking atual CSV",
        base.sort_values("score_operacional", ascending=False).to_csv(index=False).encode("utf-8-sig"),
        "ranking_ads_assai_geo.csv",
        "text/csv"
    )

import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="EdgeWatch AI | UTBIS Puebla",
    page_icon="🎓",
    layout="wide"
)

@st.cache_data(ttl=120)
def cargar_dataset():
    r = requests.get(f"{API_URL}/api/data", timeout=15)
    r.raise_for_status()
    return r.json()

st.title("🎓 EdgeWatch AI — Analítica Predictiva de Deserción Universitaria")
st.caption("UTBIS Puebla • Extracción de Conocimiento en Bases de Datos • Stack: AWS S3 + PostgreSQL/SQLAlchemy + FastAPI + Streamlit + ML Híbrido + Groq LPU")

try:
    data_api = cargar_dataset()
    df_all = pd.DataFrame(data_api["records"])
    estados = data_api["estados"]
    anios = sorted(data_api["anios"], reverse=True)
except Exception as e:
    st.error(f"No se pudo conectar con el backend FastAPI en {API_URL}: {e}")
    st.stop()

mapa_nombres = {e["nombre"]: e["cve_ent"] for e in estados}
lista_nombres = [e["nombre"] for e in estados]
idx_puebla = lista_nombres.index("Puebla") if "Puebla" in lista_nombres else 0
idx_nl = lista_nombres.index("Nuevo León") if "Nuevo León" in lista_nombres else 1

# Sidebar
st.sidebar.header("Filtros Territoriales")
entidad_nombre = st.sidebar.selectbox("Entidad Principal", lista_nombres, index=idx_puebla)
modo_ui = st.sidebar.radio(
    "Modo de Análisis",
    ["👤 Estado Independiente", "⚖️ Comparar con otro Estado"],
    index=0
)
es_comparativa = modo_ui.startswith("⚖️")
modo_api = "comparativa" if es_comparativa else "individual"

if es_comparativa:
    comp_nombre = st.sidebar.selectbox("Comparar contra", lista_nombres, index=idx_nl)
else:
    comp_nombre = lista_nombres[idx_nl]

anio = st.sidebar.selectbox("Ciclo Escolar", anios, index=0)

cve_ent = mapa_nombres[entidad_nombre]
cve_comp = mapa_nombres[comp_nombre]

st.sidebar.markdown("---")
st.sidebar.info(
    "**Ejes SEAES Integrados:**\n"
    "- **Equidad Social:** Brechas socioeconómicas y retención estudiantil.\n"
    "- **Vanguardia:** ML Híbrido (Gradient Boosting/RF + K-Means + PCA) + Copiloto RAG."
)

df_anio = df_all[df_all["anio"] == anio].copy()
df_rank_calc = df_anio.sort_values("tasa_desercion_anual", ascending=False).reset_index(drop=True)
rank_pos = int(df_rank_calc[df_rank_calc["cve_ent"] == cve_ent].index[0]) + 1

row_ent = df_anio[df_anio["cve_ent"] == cve_ent].iloc[0]
row_comp = df_anio[df_anio["cve_ent"] == cve_comp].iloc[0]
media_nac = df_anio["tasa_desercion_anual"].mean()

st.sidebar.download_button(
    label="⬇ Descargar Dataset Filtrado (CSV)",
    data=df_all[df_all["cve_ent"] == cve_ent].to_csv(index=False).encode("utf-8"),
    file_name=f"edgewatch_{entidad_nombre.lower().replace(' ', '_')}.csv",
    mime="text/csv",
    use_container_width=True
)

# KPIs Principales
mat_total = int(row_ent.get("matricula_total", row_ent.get("matricula", 367435)))
k1, k2, k3, k4 = st.columns(4)

if es_comparativa:
    st.subheader(f"Panorama Estructural Comparativo: {entidad_nombre} vs {comp_nombre} ({anio})")
    brecha = row_ent["tasa_desercion_anual"] - row_comp["tasa_desercion_anual"]
    k1.metric(f"Deserción {entidad_nombre}", f"{row_ent['tasa_desercion_anual']:.2f}%", f"Pred ML: {row_ent['desercion_predicha']:.2f}%")
    k2.metric(f"Deserción {comp_nombre}", f"{row_comp['tasa_desercion_anual']:.2f}%", f"Brecha: {brecha:+.2f} pp (Nac: {media_nac:.2f}%)")
else:
    st.subheader(f"Diagnóstico Estructural Individual: {entidad_nombre} ({anio})")
    diff_nac = row_ent["tasa_desercion_anual"] - media_nac
    k1.metric(f"Deserción {entidad_nombre}", f"{row_ent['tasa_desercion_anual']:.2f}%", f"Pred ML: {row_ent['desercion_predicha']:.2f}%")
    k2.metric(f"Ranking Nacional ({anio})", f"#{rank_pos} / 32", f"vs Media Nac. ({media_nac:.2f}%): {diff_nac:+.2f} pp")

k3.metric("Clúster de Riesgo (K-Means)", row_ent["cluster_riesgo"], f"Estrato Vul.: {row_ent['pct_estrato_bajo_mediobajo']:.1f}%")
k4.metric("Matrícula Universitaria", f"{mat_total:,}", f"Delitos/1k est.: {row_ent['tasa_delitos_por_1k_est']:.1f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Diagnóstico y Ranking",
    "🧬 2. Trayectoria y Modelos ML",
    "🎛️ 3. Simulador 'What-If' (ML)",
    "🤖 4. Copiloto IA (Groq RAG)",
    "🗄️ 5. Auditoría PostgreSQL (ORM)"
])

with tab1:
    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        if es_comparativa:
            st.markdown(f"#### Comparativa de Indicadores: {entidad_nombre} vs {comp_nombre}")
            df_comp = pd.DataFrame({
                "Indicador": ["Deserción Anual (%)", "Estrato Bajo/M-Bajo (%)", "Desocupación Juvenil (%)", "Estudia y Trabaja (%)", "Eficiencia Terminal (%)"],
                entidad_nombre: [
                    row_ent["tasa_desercion_anual"], row_ent["pct_estrato_bajo_mediobajo"],
                    row_ent["tasa_desocupacion_juvenil"], row_ent["tasa_estudia_y_trabaja"], row_ent["tasa_eficiencia_terminal"]
                ],
                comp_nombre: [
                    row_comp["tasa_desercion_anual"], row_comp["pct_estrato_bajo_mediobajo"],
                    row_comp["tasa_desocupacion_juvenil"], row_comp["tasa_estudia_y_trabaja"], row_comp["tasa_eficiencia_terminal"]
                ]
            })
            fig_bar = px.bar(
                df_comp.melt(id_vars="Indicador", var_name="Entidad", value_name="Valor"),
                x="Indicador", y="Valor", color="Entidad", barmode="group", template="plotly_dark"
            )
        else:
            st.markdown(f"#### Radiografía Estructural de {entidad_nombre} ({anio})")
            df_ind = pd.DataFrame({
                "Indicador": ["Deserción Anual (%)", "Estrato Bajo/M-Bajo (%)", "Desocupación Juvenil (%)", "Estudia y Trabaja (%)", "Eficiencia Terminal (%)"],
                "Valor (%)": [
                    row_ent["tasa_desercion_anual"], row_ent["pct_estrato_bajo_mediobajo"],
                    row_ent["tasa_desocupacion_juvenil"], row_ent["tasa_estudia_y_trabaja"], row_ent["tasa_eficiencia_terminal"]
                ]
            })
            fig_bar = px.bar(
                df_ind, x="Indicador", y="Valor (%)", color="Indicador", template="plotly_dark"
            )
            fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown(f"#### Ranking Nacional de Deserción ({anio})")
        df_rank = df_anio[["geo_name", "cluster_riesgo", "tasa_desercion_anual", "pct_estrato_bajo_mediobajo"]].sort_values(
            by="tasa_desercion_anual", ascending=False
        ).reset_index(drop=True)
        df_rank.index = df_rank.index + 1
        df_rank.columns = ["Entidad", "Clúster", "Deserción (%)", "Estrato Vul. (%)"]
        st.dataframe(df_rank, height=380, use_container_width=True)

with tab2:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Modelo Supervisado", "Gradient Boosting / RF", "5-Fold Cross-Validation")
    m2.metric("Bondad de Ajuste", "R² = 0.5406", "MAE = 2.57 pp")
    m3.metric("Segmentación K-Means", "k = 3 Clústeres", "Silueta = 0.462")
    m4.metric("Proyección PCA 2D", "78.4% Varianza", "PC1 (54.1%) + PC2 (24.3%)")

    c_ml1, c_ml2 = st.columns(2)
    with c_ml1:
        st.markdown("#### Segmentación Territorial K-Means (PCA 2D)")
        fig_pca = px.scatter(
            df_anio, x="pca_1", y="pca_2", color="cluster_riesgo", text="geo_name",
            color_discrete_map={"Riesgo Alto": "#ef4444", "Riesgo Moderado": "#f59e0b", "Riesgo Bajo": "#10b981"},
            template="plotly_dark"
        )
        fig_pca.update_traces(textposition="top center", marker=dict(size=10))
        st.plotly_chart(fig_pca, use_container_width=True)

    with c_ml2:
        if es_comparativa:
            st.markdown(f"#### Trayectoria Histórica: {entidad_nombre} vs {comp_nombre}")
            df_hist = df_all[df_all["cve_ent"].isin([cve_ent, cve_comp])].sort_values("anio")
        else:
            st.markdown(f"#### Trayectoria Histórica Individual: {entidad_nombre}")
            df_hist = df_all[df_all["cve_ent"] == cve_ent].sort_values("anio")
        fig_line = px.line(
            df_hist, x="anio", y="tasa_desercion_anual", color="geo_name", markers=True, template="plotly_dark",
            labels={"anio": "Ciclo", "tasa_desercion_anual": "Deserción (%)", "geo_name": "Entidad"}
        )
        st.plotly_chart(fig_line, use_container_width=True)

with tab3:
    st.markdown(f"#### Simulador de Políticas Públicas 'What-If' en {entidad_nombre}")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        s_est = st.slider("% Estrato Bajo + Medio-Bajo", 25.0, 92.0, float(row_ent["pct_estrato_bajo_mediobajo"]), 0.5)
        s_des = st.slider("Tasa Desocupación Juvenil (%)", 1.0, 16.0, float(row_ent["tasa_desocupacion_juvenil"]), 0.2)
        s_eyt = st.slider("Estudian y Trabajan (%)", 2.0, 25.0, float(row_ent["tasa_estudia_y_trabaja"]), 0.2)
    with col_s2:
        s_ing = st.slider("Ingreso Mensual Juvenil (MXN)", 2500.0, 16000.0, float(row_ent["ingreso_mensual_juvenil"]), 100.0)
        s_del = st.slider("Delitos por 1,000 Universitarios", 40.0, 1000.0, float(row_ent["tasa_delitos_por_1k_est"]), 10.0)
        s_efi = st.slider("Eficiencia Terminal (%)", 8.0, 32.0, float(row_ent["tasa_eficiencia_terminal"]), 0.2)

    if st.button("🚀 Ejecutar Simulación ML y Persistir en PostgreSQL", type="primary"):
        payload = {
            "cve_ent": int(cve_ent),
            "pct_estrato_bajo_mediobajo": s_est,
            "tasa_desocupacion_juvenil": s_des,
            "tasa_estudia_y_trabaja": s_eyt,
            "ingreso_mensual_juvenil": s_ing,
            "tasa_delitos_por_1k_est": s_del,
            "tasa_eficiencia_terminal": s_efi
        }
        try:
            r_sim = requests.post(f"{API_URL}/api/simulate", json=payload, timeout=15)
            r_sim.raise_for_status()
            res = r_sim.json()
            st.session_state["ultimo_sim"] = res
            est_impact = int(round(abs(res["delta_pp"] / 100.0) * mat_total))

            sm1, sm2, sm3 = st.columns(3)
            sm1.metric("Tasa Base (ML)", f"{res['desercion_base']:.2f}%")
            sm2.metric("Tasa Simulada", f"{res['desercion_simulada']:.2f}%", f"{res['delta_pp']:+.2f} pp", delta_color="inverse")
            sm3.metric("Clúster Resultante", res["cluster_simulado"], f"~{est_impact:,} estudiantes impactados")
            st.success(f"Simulación guardada en la base de datos (`simulaciones_whatif`) para {res['entidad']}.")
        except Exception as sim_err:
            st.error(f"Error al ejecutar simulación: {sim_err}")

with tab4:
    st.markdown("#### EdgeWatch AI Copilot (Groq LPU + AWS S3 RAG)")
    proveedor = st.selectbox("Motor de Inferencia", ["groq", "local", "gemini"], index=0)
    pregunta_default = (
        f"Analiza la situación de deserción en {entidad_nombre} frente a {comp_nombre} y propón 3 políticas públicas alineadas a SEAES."
        if es_comparativa else
        f"Analiza la situación de deserción en {entidad_nombre} frente al promedio nacional y propón 3 políticas públicas alineadas a SEAES."
    )
    pregunta = st.text_input("Escribe tu consulta estratégica:", value=pregunta_default)
    if st.button("💬 Consultar Copiloto IA", type="primary"):
        with st.spinner("Consultando Data Lake S3 y modelos ML..."):
            try:
                r_chat = requests.post(
                    f"{API_URL}/api/chat",
                    json={
                        "pregunta": pregunta,
                        "cve_ent": int(cve_ent),
                        "cve_comp": int(cve_comp),
                        "modo_vista": modo_api,
                        "proveedor": proveedor,
                        "api_key": None,
                        "contexto_simulador": st.session_state.get("ultimo_sim")
                    },
                    timeout=30
                )
                r_chat.raise_for_status()
                res_chat = r_chat.json()
                st.caption(f"Motor utilizado: {res_chat.get('motor', proveedor)}")
                st.markdown(res_chat.get("respuesta", "Sin respuesta."))
                ch = res_chat.get("chart") or {}
                vals = ch.get("values") or ch.get("data") or (ch.get("datasets")[0].get("data") if ch.get("datasets") else None)
                if ch.get("labels") and vals and len(ch["labels"]) == len(vals):
                    col_y = ch.get("title", "Indicador")
                    df_ch = pd.DataFrame({"Categoría": ch["labels"], col_y: vals})
                    st.plotly_chart(px.bar(df_ch, x="Categoría", y=col_y, template="plotly_dark"), use_container_width=True)
            except Exception as chat_err:
                st.error(f"Error al consultar el Copiloto IA: {chat_err}")

with tab5:
    st.markdown("#### Bitácora Transaccional en PostgreSQL (SQLAlchemy ORM)")
    if st.button("🔄 Actualizar Registros de Base de Datos"):
        st.rerun()

    hist = {"total_simulaciones": 0, "total_consultas_ia": 0, "simulaciones": [], "consultas_ia": []}
    try:
        r_hist = requests.get(f"{API_URL}/api/historial", timeout=10)
        if r_hist.status_code == 200 and r_hist.text.strip():
            hist = r_hist.json()
        else:
            st.warning(f"El backend devolvió HTTP {r_hist.status_code} al consultar la bitácora.")
    except Exception as hist_err:
        st.warning(f"No se pudo leer la bitácora en este momento: {hist_err}")

    h1, h2 = st.columns(2)
    h1.metric("Total Simulaciones Guardadas", hist.get("total_simulaciones", 0))
    h2.metric("Total Consultas IA Guardadas", hist.get("total_consultas_ia", 0))

    st.markdown("**Últimas Simulaciones 'What-If' (`simulaciones_whatif`)**")
    st.dataframe(pd.DataFrame(hist.get("simulaciones", [])), use_container_width=True)

    st.markdown("**Últimas Consultas del Copiloto IA (`bitacora_copiloto`)**")
    st.dataframe(pd.DataFrame(hist.get("consultas_ia", [])), use_container_width=True)
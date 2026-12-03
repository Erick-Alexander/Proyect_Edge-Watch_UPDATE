import io
import os
import json
import joblib
import boto3
import httpx
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Cargar variables desde .env ANTES de importar app.database para asegurar DATABASE_URL
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from sklearn.decomposition import PCA
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import init_db, get_db, SessionLocal, SimulacionLog, CopilotoLog
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional

BUCKET = "edgewatch-dw-304965862896-us-east-1-an"
s3 = boto3.client("s3")

init_db()
app = FastAPI(title="EdgeWatch AI v3.1")

print("[INFO] Cargando artefactos y predicciones desde S3...")
df_pred = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key="processed/edgewatch_predictions.parquet")["Body"].read()))
artefacto = joblib.load(io.BytesIO(s3.get_object(Bucket=BUCKET, Key="models/edgewatch_hybrid_model.joblib")["Body"].read()))
metrics_meta = json.loads(s3.get_object(Bucket=BUCKET, Key="models/edgewatch_metrics.json")["Body"].read().decode("utf-8"))

modelo_rf = artefacto["modelo_rf"]
kmeans = artefacto["kmeans"]
scaler = artefacto["scaler"]
FEATURES = artefacto["features"]
mapa_riesgo = artefacto["mapa_riesgo"]

# Ajustar PCA real sobre las variables escaladas históricas para proyecciones 2D exactas
_pca_2d = PCA(n_components=2)
_pca_2d.fit(scaler.transform(df_pred[FEATURES]))

GEOJSON_NAMES = {
    1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur",
    4: "Campeche", 5: "Coahuila", 6: "Colima", 7: "Chiapas", 8: "Chihuahua",
    9: "Ciudad de México", 10: "Durango", 11: "Guanajuato", 12: "Guerrero",
    13: "Hidalgo", 14: "Jalisco", 15: "México", 16: "Michoacán",
    17: "Morelos", 18: "Nayarit", 19: "Nuevo León", 20: "Oaxaca",
    21: "Puebla", 22: "Querétaro", 23: "Quintana Roo", 24: "San Luis Potosí",
    25: "Sinaloa", 26: "Sonora", 27: "Tabasco", 28: "Tamaulipas",
    29: "Tlaxcala", 30: "Veracruz", 31: "Yucatán", 32: "Zacatecas"
}
df_pred["geo_name"] = df_pred["cve_ent"].map(GEOJSON_NAMES)

# Precalcular estadísticas históricas por entidad una sola vez al arrancar el servidor
STATS_ENT = {}
for _cve_ent, _nombre in GEOJSON_NAMES.items():
    _hist = df_pred[df_pred["cve_ent"] == _cve_ent].sort_values("anio")
    if _hist.empty:
        continue
    _anios_h = _hist["anio"].values.astype(float)
    _exact_map = {int(r["anio"]): r for _, r in _hist.iterrows()}
    _feat_stats = {}
    for _feat in FEATURES:
        _vals = pd.to_numeric(_hist[_feat], errors="coerce").fillna(0).values.astype(float)
        _slope = float(np.polyfit(_anios_h, _vals, 1)[0]) if len(_anios_h) > 1 else 0.0
        _min_b, _max_b = float(_vals.min() * 0.75), float(_vals.max() * 1.25)
        if _min_b > _max_b:
            _min_b, _max_b = _max_b, _min_b
        _feat_stats[_feat] = (float(_vals[-1]), _slope, float(np.std(_vals)), _min_b, _max_b)
    STATS_ENT[_cve_ent] = {
        "nombre": _nombre,
        "last_anio": int(_anios_h[-1]),
        "exact_map": _exact_map,
        "feat_stats": _feat_stats
    }

PROJECT_MEMO = {}

class SimInput(BaseModel):
    cve_ent: int = 21
    pct_estrato_bajo_mediobajo: float
    tasa_desocupacion_juvenil: float
    tasa_estudia_y_trabaja: float
    ingreso_mensual_juvenil: float
    tasa_delitos_por_1k_est: float
    tasa_eficiencia_terminal: float

class ChatInput(BaseModel):
    pregunta: str
    cve_ent: int = 21
    cve_comp: int = 19
    modo_vista: str = "individual"
    proveedor: str = "groq"
    api_key: Optional[str] = None
    contexto_simulador: Optional[dict] = None

def construir_contexto_datos(cve_ent=21, cve_comp=19, modo_vista="individual", sim_ctx=None):
    ultimo_anio = int(df_pred["anio"].max())
    df_ult = df_pred[df_pred["anio"] == ultimo_anio].sort_values("tasa_desercion_anual", ascending=False).reset_index(drop=True)
    df_ult["ranking_nacional"] = df_ult.index + 1

    ent_row = df_ult[df_ult["cve_ent"] == cve_ent].iloc[0]
    media_nac_des = round(float(df_ult["tasa_desercion_anual"].mean()), 2)
    diff_nac_pp = round(float(ent_row["tasa_desercion_anual"]) - media_nac_des, 2)

    top5_riesgo = df_ult[["ranking_nacional", "geo_name", "tasa_desercion_anual", "pct_estrato_bajo_mediobajo", "cluster_riesgo"]].head(5).to_dict("records")
    top3_bajo = df_ult[["ranking_nacional", "geo_name", "tasa_desercion_anual"]].tail(3).to_dict("records")

    resumen = {
        "ciclo_escolar": ultimo_anio,
        "modo_vista": modo_vista,
        "entidad_principal": {
            "nombre": ent_row["geo_name"],
            "ranking_nacional": f"#{int(ent_row['ranking_nacional'])} de 32 (1 = mayor deserción)",
            "desercion_real_pct": round(float(ent_row["tasa_desercion_anual"]), 2),
            "desercion_predicha_rf_pct": round(float(ent_row["desercion_predicha"]), 2),
            "brecha_vs_media_nacional_pp": diff_nac_pp,
            "cluster_kmeans": ent_row["cluster_riesgo"],
            "matricula_total": int(ent_row["matricula_total"]),
            "pct_estrato_bajo_mediobajo": round(float(ent_row["pct_estrato_bajo_mediobajo"]), 2),
            "tasa_desocupacion_juvenil_pct": round(float(ent_row["tasa_desocupacion_juvenil"]), 2),
            "tasa_estudia_y_trabaja_pct": round(float(ent_row["tasa_estudia_y_trabaja"]), 2),
            "ingreso_mensual_juvenil_mxn": round(float(ent_row["ingreso_mensual_juvenil"]), 2),
            "delitos_por_1k_estudiantes": round(float(ent_row["tasa_delitos_por_1k_est"]), 2),
            "eficiencia_terminal_pct": round(float(ent_row["tasa_eficiencia_terminal"]), 2),
        },
        "referencia_nacional": {
            "media_desercion_pct": media_nac_des,
            "media_estrato_vulnerable_pct": round(float(df_ult["pct_estrato_bajo_mediobajo"].mean()), 2),
            "media_desocupacion_juvenil_pct": round(float(df_ult["tasa_desocupacion_juvenil"].mean()), 2),
            "media_delitos_por_1k_est": round(float(df_ult["tasa_delitos_por_1k_est"].mean()), 2),
        },
        "top5_mayor_desercion": top5_riesgo,
        "top3_menor_desercion": top3_bajo,
    }

    if modo_vista == "comparativa":
        comp_row = df_ult[df_ult["cve_ent"] == cve_comp].iloc[0]
        resumen["entidad_comparativa"] = {
            "nombre": comp_row["geo_name"],
            "ranking_nacional": f"#{int(comp_row['ranking_nacional'])} de 32",
            "desercion_real_pct": round(float(comp_row["tasa_desercion_anual"]), 2),
            "brecha_principal_vs_comparativa_pp": round(float(ent_row["tasa_desercion_anual"]) - float(comp_row["tasa_desercion_anual"]), 2),
            "cluster_kmeans": comp_row["cluster_riesgo"],
            "pct_estrato_bajo_mediobajo": round(float(comp_row["pct_estrato_bajo_mediobajo"]), 2),
            "tasa_desocupacion_juvenil_pct": round(float(comp_row["tasa_desocupacion_juvenil"]), 2),
            "delitos_por_1k_estudiantes": round(float(comp_row["tasa_delitos_por_1k_est"]), 2),
        }

    if sim_ctx:
        mat = int(ent_row["matricula_total"])
        estudiantes_impactados = int(round(abs(float(sim_ctx.get("delta_pp", 0)) / 100.0) * mat))
        resumen["escenario_simulador_whatif"] = {
            **sim_ctx,
            "estudiantes_retenidos_o_en_riesgo_estimados": estudiantes_impactados
        }

    return json.dumps(resumen, ensure_ascii=False)

def generar_chart_spec(pregunta: str, cve_ent: int, cve_comp: int, modo_vista="individual", sim_ctx=None):
    q = pregunta.lower()
    ultimo_anio = int(df_pred["anio"].max())
    df_ult = df_pred[df_pred["anio"] == ultimo_anio]
    ent = df_ult[df_ult["cve_ent"] == cve_ent].iloc[0]
    comp = df_ult[df_ult["cve_ent"] == cve_comp].iloc[0]

    if any(k in q for k in ["simula", "escenario", "politica", "política", "beca", "reducir", "bajar", "impacto"]) and sim_ctx:
        return {
            "title": f"Impacto del Escenario Simulado en {ent['geo_name']}",
            "type": "bar",
            "labels": ["Real 2026", "Base Modelo RF", "Escenario Simulado", "Promedio Nacional"],
            "values": [
                round(float(ent["tasa_desercion_anual"]), 2),
                round(float(sim_ctx.get("desercion_base", ent["desercion_predicha"])), 2),
                round(float(sim_ctx.get("desercion_simulada", ent["desercion_predicha"])), 2),
                round(float(df_ult["tasa_desercion_anual"].mean()), 2)
            ],
            "colors": ["#fb7185", "#fbbf24", "#10b981", "#38bdf8"]
        }

    if any(k in q for k in ["delito", "seguridad", "inseguridad", "violencia", "crimen"]):
        top_del = df_ult.sort_values("tasa_delitos_por_1k_est", ascending=False).head(7)
        if cve_ent not in top_del["cve_ent"].values:
            top_del = pd.concat([top_del.iloc[:6], df_ult[df_ult["cve_ent"] == cve_ent]])
        return {
            "title": f"Incidencia Delictiva por 1,000 Estudiantes ({ultimo_anio})",
            "type": "bar",
            "labels": top_del["geo_name"].tolist(),
            "values": [round(float(v), 1) for v in top_del["tasa_delitos_por_1k_est"]],
            "colors": ["#fb7185" if c == cve_ent else "#f59e0b" for c in top_del["cve_ent"]]
        }

    if any(k in q for k in ["top", "ranking", "estados", "lider", "líder", "peor", "mejor"]):
        top8 = df_ult.sort_values("tasa_desercion_anual", ascending=False).head(8)
        return {
            "title": f"Top 8 Estados con Mayor Deserción ({ultimo_anio})",
            "type": "bar",
            "labels": top8["geo_name"].tolist(),
            "values": [round(float(v), 2) for v in top8["tasa_desercion_anual"]],
            "colors": ["#fb7185" if c == cve_ent else "#6366f1" for c in top8["cve_ent"]]
        }

    if modo_vista == "comparativa":
        return {
            "title": f"Comparativa: {ent['geo_name']} vs {comp['geo_name']} ({ultimo_anio})",
            "type": "bar",
            "labels": [f"Deserción {ent['geo_name']}", f"Deserción {comp['geo_name']}", "Media Nacional", f"Estrato Vul. {ent['geo_name']}"],
            "values": [
                round(float(ent["tasa_desercion_anual"]), 2),
                round(float(comp["tasa_desercion_anual"]), 2),
                round(float(df_ult["tasa_desercion_anual"].mean()), 2),
                round(float(ent["pct_estrato_bajo_mediobajo"]), 2)
            ],
            "colors": ["#e6ff00", "#38bdf8", "#94a3b8", "#f43f5e"]
        }

    return {
        "title": f"Perfil Estructural: {ent['geo_name']} ({ultimo_anio})",
        "type": "bar",
        "labels": ["Deserción Real (%)", "Predicción RF (%)", "Media Nacional (%)", "Eficiencia Term. (%)"],
        "values": [
            round(float(ent["tasa_desercion_anual"]), 2),
            round(float(ent["desercion_predicha"]), 2),
            round(float(df_ult["tasa_desercion_anual"].mean()), 2),
            round(float(ent["tasa_eficiencia_terminal"]), 2)
        ],
        "colors": ["#e6ff00", "#38bdf8", "#94a3b8", "#10b981"]
    }

def respuesta_analitica_contextual(pregunta: str, cve_ent: int, cve_comp: int, modo_vista="individual", sim_ctx=None) -> str:
    ultimo_anio = int(df_pred["anio"].max())
    df_ult = df_pred[df_pred["anio"] == ultimo_anio].sort_values("tasa_desercion_anual", ascending=False).reset_index(drop=True)
    df_ult["rank"] = df_ult.index + 1
    ent = df_ult[df_ult["cve_ent"] == cve_ent].iloc[0]
    comp = df_ult[df_ult["cve_ent"] == cve_comp].iloc[0]
    nac = df_ult["tasa_desercion_anual"].mean()
    diff_nac = ent["tasa_desercion_anual"] - nac
    diff_comp = ent["tasa_desercion_anual"] - comp["tasa_desercion_anual"]

    if modo_vista == "comparativa":
        header = f"### Diagnóstico Comparativo: {ent['geo_name']} vs. {comp['geo_name']} ({ultimo_anio})\n\n"
        brecha_txt = (
            f"* **Brecha de Deserción:** {ent['geo_name']} registra **{ent['tasa_desercion_anual']:.2f}%** (lugar **#{int(ent['rank'])}/32**, predicción RF: **{ent['desercion_predicha']:.2f}%**), "
            f"ubicándose **{diff_nac:+.2f} pp** frente al promedio nacional (**{nac:.2f}%**) y **{diff_comp:+.2f} pp** frente a {comp['geo_name']} (**{comp['tasa_desercion_anual']:.2f}%**).\n"
        )
    else:
        header = f"### Diagnóstico Individual: {ent['geo_name']} ({ultimo_anio})\n\n"
        brecha_txt = (
            f"* **Indicador de Deserción:** {ent['geo_name']} registra **{ent['tasa_desercion_anual']:.2f}%** (lugar **#{int(ent['rank'])}/32** nacional, predicción RF: **{ent['desercion_predicha']:.2f}%**), "
            f"ubicándose **{diff_nac:+.2f} pp** respecto a la media nacional (**{nac:.2f}%**).\n"
        )

    res = (
        header
        + brecha_txt
        + f"* **Variables Clave ({ent['cluster_riesgo']}):** Estrato bajo/medio-bajo **{ent['pct_estrato_bajo_mediobajo']:.1f}%**, desocupación juvenil **{ent['tasa_desocupacion_juvenil']:.2f}%**, delitos/1k est. **{ent['tasa_delitos_por_1k_est']:.1f}**.\n"
        + "* **Recomendación SEAES:** Priorizar becas de manutención focalizadas al estrato vulnerable y tutorías tempranas en primeros semestres."
    )
    if sim_ctx:
        res += f"\n* **Simulador What-If:** La deserción proyectada cambia de **{sim_ctx['desercion_base']}%** a **{sim_ctx['desercion_simulada']}%** (**{sim_ctx['delta_pp']:+.2f} pp**, {sim_ctx['cluster_simulado']})."
    return res

@app.get("/api/data")
def get_all_data():
    anios = sorted([int(a) for a in df_pred["anio"].unique()])
    estados = [{"cve_ent": int(k), "nombre": v} for k, v in sorted(GEOJSON_NAMES.items(), key=lambda x: x[1])]
    records = df_pred[[
        "cve_ent", "entidad", "geo_name", "anio", "tasa_desercion_anual", "desercion_predicha",
        "cluster_id", "cluster_riesgo", "pca_1", "pca_2",
        "pct_estrato_bajo_mediobajo", "tasa_desocupacion_juvenil", "tasa_estudia_y_trabaja",
        "ingreso_mensual_juvenil", "horas_semanales_juvenil", "tasa_delitos_por_1k_est",
        "tasa_alto_impacto_por_1k_est", "tasa_eficiencia_terminal", "tasa_titulacion",
        "ratio_mujeres_matricula", "matricula_total", "egresados_total", "titulados_total"
    ]].round(4).to_dict("records")
    return {"anios": anios, "estados": estados, "metrics": metrics_meta, "records": records}

@app.post("/api/simulate")
def simulate(inp: SimInput):
    sub = df_pred[df_pred["cve_ent"] == inp.cve_ent].sort_values("anio")
    if sub.empty:
        raise HTTPException(status_code=404, detail="Entidad no encontrada")
    ent_last = sub.iloc[-1].copy()
    row = ent_last[FEATURES].copy()
    row["pct_estrato_bajo_mediobajo"] = inp.pct_estrato_bajo_mediobajo
    row["tasa_desocupacion_juvenil"] = inp.tasa_desocupacion_juvenil
    row["tasa_estudia_y_trabaja"] = inp.tasa_estudia_y_trabaja
    row["ingreso_mensual_juvenil"] = inp.ingreso_mensual_juvenil
    row["tasa_delitos_por_1k_est"] = inp.tasa_delitos_por_1k_est
    row["tasa_eficiencia_terminal"] = inp.tasa_eficiencia_terminal

    X_sim = pd.DataFrame([row[FEATURES]])
    pred = float(modelo_rf.predict(X_sim)[0])
    raw_cid = int(kmeans.predict(scaler.transform(X_sim))[0])
    cluster_lbl = mapa_riesgo.get(raw_cid, mapa_riesgo.get(str(raw_cid), "Riesgo Alto"))
    base_pred = float(ent_last["desercion_predicha"])

    delta_val = round(pred - base_pred, 2)
    db = SessionLocal()
    try:
        db.add(SimulacionLog(
            entidad=str(ent_last["geo_name"]),
            anio=int(ent_last["anio"]),
            desercion_base=round(base_pred, 2),
            desercion_simulada=round(pred, 2),
            delta_pp=delta_val,
            parametros_json=json.dumps(inp.model_dump())
        ))
        db.commit()
    except Exception as _db_err:
        db.rollback()
        print("[ERROR DB Simulacion]:", _db_err)
    finally:
        db.close()

    return {
        "entidad": ent_last["geo_name"],
        "desercion_simulada": round(pred, 2),
        "desercion_base": round(base_pred, 2),
        "delta_pp": delta_val,
        "cluster_simulado": cluster_lbl
    }

@app.get("/api/project")
def project_temporal(anio: int = 2030, mes: int = 8):
    cache_key = (int(anio), int(mes))
    if cache_key in PROJECT_MEMO:
        return PROJECT_MEMO[cache_key]

    factor_mes_map = {
        1: 1.08, 2: 1.05, 3: 0.96, 4: 0.92, 5: 0.90, 6: 0.95,
        7: 0.98, 8: 1.14, 9: 1.10, 10: 0.99, 11: 0.97, 12: 0.96
    }
    factor_mes = factor_mes_map.get(mes, 1.0)

    min_h = int(df_pred["anio"].min())
    max_h = int(df_pred["anio"].max())
    start_y = min(min_h, anio)
    end_y = max(max_h, anio)
    target_years = list(range(start_y, end_y + 1))

    synth_meta = []
    synth_rows = []
    for target_y in target_years:
        for cve_ent, info in STATS_ENT.items():
            if target_y not in info["exact_map"]:
                dt = target_y - info["last_anio"]
                amort = float(np.sign(dt) * (abs(dt) ** 0.72))
                ciclo_base = float(np.sin(dt * 1.35 + (cve_ent % 5)))
                x_row = {}
                for feat in FEATURES:
                    v_last, slope, std_v, min_b, max_b = info["feat_stats"][feat]
                    val_proj = v_last + (slope * amort * 0.55) + (std_v * 0.45 * ciclo_base)
                    x_row[feat] = float(np.clip(val_proj, min_b, max_b))
                synth_meta.append((target_y, cve_ent, x_row))
                synth_rows.append(x_row)

    synth_preds = {}
    if synth_rows:
        X_all = pd.DataFrame(synth_rows)[FEATURES]
        X_scaled = scaler.transform(X_all)
        rf_preds = modelo_rf.predict(X_all)
        km_preds = kmeans.predict(X_scaled)
        pca_coords = _pca_2d.transform(X_scaled)

        for idx, (ty, cve_ent, x_row) in enumerate(synth_meta):
            raw_cid = int(km_preds[idx])
            clus = mapa_riesgo.get(raw_cid, mapa_riesgo.get(str(raw_cid), "Riesgo Moderado"))
            synth_preds[(ty, cve_ent)] = (
                float(rf_preds[idx]),
                clus,
                float(pca_coords[idx][0]),
                float(pca_coords[idx][1]),
                x_row
            )

    def armar_anio(target_y: int, f_mes: float):
        out = []
        for cve_ent, info in STATS_ENT.items():
            if target_y in info["exact_map"]:
                row = info["exact_map"][target_y]
                des_real = float(row["tasa_desercion_anual"]) * f_mes
                des_pred = float(row["desercion_predicha"]) * f_mes
                pca1 = float(row["pca_1"]) + (f_mes - 1.0) * 2.5
                pca2 = float(row["pca_2"]) - (f_mes - 1.0) * 1.2
                clus = str(row["cluster_riesgo"])
                pct_vul = float(row["pct_estrato_bajo_mediobajo"])
                desoc = float(row["tasa_desocupacion_juvenil"])
                efic = float(row["tasa_eficiencia_terminal"])
            else:
                rf_base, clus, pca1, pca2, x_row = synth_preds[(target_y, cve_ent)]
                des_real = rf_base * f_mes
                des_pred = rf_base * f_mes
                pct_vul = x_row.get("pct_estrato_bajo_mediobajo", 50.0)
                desoc = x_row.get("tasa_desocupacion_juvenil", 5.0)
                efic = x_row.get("tasa_eficiencia_terminal", 18.0)

            out.append({
                "cve_ent": int(cve_ent),
                "geo_name": info["nombre"],
                "anio": int(target_y),
                "tasa_desercion_anual": round(des_real, 2),
                "desercion_predicha": round(des_pred, 2),
                "cluster_riesgo": clus,
                "pca_1": round(pca1, 4),
                "pca_2": round(pca2, 4),
                "pct_estrato_bajo_mediobajo": round(pct_vul, 2),
                "tasa_desocupacion_juvenil": round(desoc, 2),
                "tasa_eficiencia_terminal": round(efic, 2)
            })
        return out

    serie_anual = {str(y): armar_anio(y, factor_mes) for y in target_years}
    serie_mensual = {str(m): armar_anio(anio, factor_mes_map[m]) for m in range(1, 13)}

    resp = {
        "anio": anio,
        "mes": mes,
        "records": serie_anual[str(anio)],
        "serie_anual": serie_anual,
        "serie_mensual": serie_mensual
    }
    PROJECT_MEMO[cache_key] = resp
    return resp

def _log_copiloto_db(cve_ent: int, motor: str, pregunta: str, respuesta: str):
    db = SessionLocal()
    try:
        ent_nom = GEOJSON_NAMES.get(int(cve_ent), f"Entidad {cve_ent}")
        db.add(CopilotoLog(
            entidad=ent_nom,
            motor=str(motor)[:100],
            pregunta=str(pregunta),
            respuesta_resumen=str(respuesta)[:500]
        ))
        db.commit()
    except Exception as e:
        db.rollback()
        print("[ERROR DB Copiloto]:", e)
    finally:
        db.close()

@app.post("/api/chat")
async def chat_ai(req: ChatInput):
    # Releer .env por si se actualizó en caliente
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

    contexto = construir_contexto_datos(req.cve_ent, req.cve_comp, req.modo_vista, req.contexto_simulador)
    chart_spec = generar_chart_spec(req.pregunta, req.cve_ent, req.cve_comp, req.modo_vista, req.contexto_simulador)

    system_prompt = """Eres el motor analítico de EdgeWatch AI (UTBIS Puebla).
REGLAS ESTRICTAS DE RESPUESTA:
1. Ve directo al grano desde la primera palabra. Prohibido saludar, agradecer o dar introducciones ("Claro...", "Basado en los datos...", "A continuación...").
2. Responde ÚNICAMENTE con las cifras exactas del contexto JSON proporcionado. No inventes ni supongas datos externos.
3. Si el usuario hace una pregunta específica (ej. Top estados o evaluación del simulador), respóndela directamente con sus cifras exactas.
4. Usa siempre esta estructura ejecutiva (máximo 170 palabras en total):
   - **Diagnóstico Directo:** 2 viñetas con cifras exactas (%, ranking nacional y brecha en pp).
   - **Factor Crítico:** 1 viñeta identificando la variable socioeconómica o de seguridad determinante.
   - **Acciones SEAES (máx. 3):** Lista numerada de 1 línea por acción con impacto esperado."""

    user_prompt = f"DATOS REALES (AWS S3 + ML):\n{contexto}\n\nCONSULTA:\n{req.pregunta}"
    raw_key = (req.api_key or "").strip()

    # 1. GOOGLE GEMINI
    gem_key = raw_key if raw_key.startswith("AIza") else (raw_key if req.proveedor == "gemini" and raw_key else os.getenv("GEMINI_API_KEY", "").strip())
    if req.proveedor == "gemini" and gem_key:
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                for gem_model in ["gemini-2.5-flash", "gemini-2.0-flash"]:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent?key={gem_key}"
                    payload_gem = {
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 550}
                    }
                    r = await client.post(url, json=payload_gem)
                    data = r.json()
                    if "candidates" in data:
                        res = {
                            "respuesta": data["candidates"][0]["content"]["parts"][0]["text"],
                            "motor": f"Google Gemini ({gem_model} + S3 RAG)",
                            "chart": chart_spec
                        }
                        _log_copiloto_db(req.cve_ent, res["motor"], req.pregunta, res["respuesta"])
                        return res
                    print(f"[WARN] Gemini ({gem_model}):", data.get("error", {}).get("message", str(data)))
        except Exception as e:
            print(f"[WARN] Error de red Gemini: {e}")

    # 2. GROQ LPU
    groq_key = raw_key if raw_key.startswith("gsk_") else (raw_key if req.proveedor == "groq" and raw_key else os.getenv("GROQ_API_KEY", "").strip())
    if req.proveedor == "groq" and groq_key:
        try:
            groq_models = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
            async with httpx.AsyncClient(timeout=25.0) as client:
                for m_id in groq_models:
                    r = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        json={
                            "model": m_id,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            "temperature": 0.1,
                            "max_tokens": 1800, "reasoning_effort": "low"
                        }
                    )
                    data = r.json()
                    if "choices" in data:
                        res = {
                            "respuesta": data["choices"][0]["message"]["content"],
                            "motor": f"Groq LPU ({m_id} + S3 RAG)",
                            "chart": chart_spec
                        }
                        _log_copiloto_db(req.cve_ent, res["motor"], req.pregunta, res["respuesta"])
                        return res
                    print(f"[WARN] Groq ({m_id}):", data.get("error", {}).get("message", str(data)))
        except Exception as e:
            print(f"[WARN] Error de red Groq: {e}")

    # 3. MOTOR ANALÍTICO NATIVO (Respaldo garantizado)
    res = {
        "respuesta": respuesta_analitica_contextual(req.pregunta, req.cve_ent, req.cve_comp, req.modo_vista, req.contexto_simulador),
        "motor": "EdgeWatch Analytical Engine (S3 + Random Forest)",
        "chart": chart_spec
    }
    _log_copiloto_db(req.cve_ent, res["motor"], req.pregunta, res["respuesta"])
    return res

@app.get("/api/export/csv")
def export_csv(cve_ent: Optional[int] = None):
    sub = df_pred if not cve_ent else df_pred[df_pred["cve_ent"] == cve_ent]
    buf = io.StringIO()
    sub.to_csv(buf, index=False)
    fname = f"edgewatch_entidad_{cve_ent}.csv" if cve_ent else "edgewatch_nacional_32_estados.csv"
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={fname}"})

@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")

@app.get("/api/historial")
def api_historial(db: Session = Depends(get_db)):
    sims = db.query(SimulacionLog).order_by(SimulacionLog.id.desc()).limit(15).all()
    chats = db.query(CopilotoLog).order_by(CopilotoLog.id.desc()).limit(15).all()
    return {
        "total_simulaciones": db.query(SimulacionLog).count(),
        "total_consultas_ia": db.query(CopilotoLog).count(),
        "simulaciones": [
            {
                "id": s.id,
                "fecha": s.fecha.strftime("%Y-%m-%d %H:%M") if s.fecha else "",
                "entidad": s.entidad,
                "anio": s.anio,
                "base": s.desercion_base,
                "simulada": s.desercion_simulada,
                "delta_pp": s.delta_pp
            } for s in sims
        ],
        "consultas_ia": [
            {
                "id": c.id,
                "fecha": c.fecha.strftime("%Y-%m-%d %H:%M") if c.fecha else "",
                "entidad": c.entidad,
                "motor": c.motor,
                "pregunta": c.pregunta,
                "respuesta_resumen": c.respuesta_resumen or ""
            } for c in chats
        ]
    }
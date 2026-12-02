import io
import os
import json
import joblib
import boto3
import httpx
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import init_db, get_db, SimulacionLog, CopilotoLog
import json
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional

BUCKET = "edgewatch-dw-304965862896-us-east-1-an"
s3 = boto3.client("s3")

init_db()
app = FastAPI(title="EdgeWatch AI v2.0")

print("[INFO] Cargando artefactos y predicciones desde S3...")
df_pred = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key="processed/edgewatch_predictions.parquet")["Body"].read()))
artefacto = joblib.load(io.BytesIO(s3.get_object(Bucket=BUCKET, Key="models/edgewatch_hybrid_model.joblib")["Body"].read()))
metrics_meta = json.loads(s3.get_object(Bucket=BUCKET, Key="models/edgewatch_metrics.json")["Body"].read().decode("utf-8"))

modelo_rf = artefacto["modelo_rf"]
kmeans = artefacto["kmeans"]
scaler = artefacto["scaler"]
FEATURES = artefacto["features"]
mapa_riesgo = artefacto["mapa_riesgo"]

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
    proveedor: str = "groq"
    api_key: Optional[str] = None
    contexto_simulador: Optional[dict] = None

def construir_contexto_datos(cve_ent=21, cve_comp=19, sim_ctx=None):
    ultimo_anio = int(df_pred["anio"].max())
    df_ult = df_pred[df_pred["anio"] == ultimo_anio]
    ent_row = df_ult[df_ult["cve_ent"] == cve_ent].iloc[0]
    comp_row = df_ult[df_ult["cve_ent"] == cve_comp].iloc[0]
    top5_riesgo = df_ult.sort_values("tasa_desercion_anual", ascending=False)[["geo_name", "tasa_desercion_anual", "cluster_riesgo"]].head(5).to_dict("records")
    top5_bajo = df_ult.sort_values("tasa_desercion_anual", ascending=True)[["geo_name", "tasa_desercion_anual", "cluster_riesgo"]].head(5).to_dict("records")

    resumen = {
        "anio_actual": ultimo_anio,
        "metricas_modelos_cv": metrics_meta["metricas_cv"],
        "importancia_variables_pct": {k: round(v * 100, 2) for k, v in metrics_meta["feature_importance"].items()},
        "entidad_principal": {
            "nombre": ent_row["geo_name"],
            "desercion_real_pct": round(float(ent_row["tasa_desercion_anual"]), 2),
            "desercion_predicha_pct": round(float(ent_row["desercion_predicha"]), 2),
            "cluster_riesgo": ent_row["cluster_riesgo"],
            "matricula_total": int(ent_row["matricula_total"]),
            "pct_estrato_bajo_mediobajo": round(float(ent_row["pct_estrato_bajo_mediobajo"]), 2),
            "tasa_desocupacion_juvenil": round(float(ent_row["tasa_desocupacion_juvenil"]), 2),
            "tasa_estudia_y_trabaja": round(float(ent_row["tasa_estudia_y_trabaja"]), 2),
            "ingreso_mensual_juvenil": round(float(ent_row["ingreso_mensual_juvenil"]), 2),
            "tasa_delitos_por_1k_est": round(float(ent_row["tasa_delitos_por_1k_est"]), 2),
            "tasa_eficiencia_terminal": round(float(ent_row["tasa_eficiencia_terminal"]), 2),
        },
        "entidad_comparativa": {
            "nombre": comp_row["geo_name"],
            "desercion_real_pct": round(float(comp_row["tasa_desercion_anual"]), 2),
            "cluster_riesgo": comp_row["cluster_riesgo"],
            "pct_estrato_bajo_mediobajo": round(float(comp_row["pct_estrato_bajo_mediobajo"]), 2),
            "tasa_desocupacion_juvenil": round(float(comp_row["tasa_desocupacion_juvenil"]), 2),
            "tasa_delitos_por_1k_est": round(float(comp_row["tasa_delitos_por_1k_est"]), 2),
        },
        "promedio_nacional": {
            "desercion_pct": round(float(df_ult["tasa_desercion_anual"].mean()), 2),
            "pct_estrato_bajo_mediobajo": round(float(df_ult["pct_estrato_bajo_mediobajo"].mean()), 2),
            "tasa_desocupacion_juvenil": round(float(df_ult["tasa_desocupacion_juvenil"].mean()), 2),
            "tasa_delitos_por_1k_est": round(float(df_ult["tasa_delitos_por_1k_est"].mean()), 2),
        },
        "top5_mayor_desercion": top5_riesgo,
        "top5_menor_desercion": top5_bajo,
    }
    if sim_ctx:
        resumen["escenario_simulador_actual"] = sim_ctx
    return json.dumps(resumen, ensure_ascii=False)

def generar_chart_spec(pregunta: str, cve_ent: int, cve_comp: int, sim_ctx=None):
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

    return {
        "title": f"Comparativa: {ent['geo_name']} vs {comp['geo_name']} vs Nacional ({ultimo_anio})",
        "type": "grouped_bar",
        "labels": ["Deserción (%)", "Desocup. Juvenil (%)", "Estudia y Trabaja (%)", "Eficiencia Term. (%)"],
        "series": [
            {"name": ent["geo_name"], "data": [
                round(float(ent["tasa_desercion_anual"]), 2),
                round(float(ent["tasa_desocupacion_juvenil"]), 2),
                round(float(ent["tasa_estudia_y_trabaja"]), 2),
                round(float(ent["tasa_eficiencia_terminal"]), 2)
            ]},
            {"name": comp["geo_name"], "data": [
                round(float(comp["tasa_desercion_anual"]), 2),
                round(float(comp["tasa_desocupacion_juvenil"]), 2),
                round(float(comp["tasa_estudia_y_trabaja"]), 2),
                round(float(comp["tasa_eficiencia_terminal"]), 2)
            ]},
            {"name": "Promedio Nacional", "data": [
                round(float(df_ult["tasa_desercion_anual"].mean()), 2),
                round(float(df_ult["tasa_desocupacion_juvenil"].mean()), 2),
                round(float(df_ult["tasa_estudia_y_trabaja"].mean()), 2),
                round(float(df_ult["tasa_eficiencia_terminal"].mean()), 2)
            ]}
        ]
    }

def respuesta_analitica_contextual(pregunta: str, cve_ent: int, cve_comp: int, sim_ctx=None) -> str:
    ultimo_anio = int(df_pred["anio"].max())
    df_ult = df_pred[df_pred["anio"] == ultimo_anio].sort_values("tasa_desercion_anual", ascending=False).reset_index(drop=True)
    df_ult["rank"] = df_ult.index + 1
    ent = df_ult[df_ult["cve_ent"] == cve_ent].iloc[0]
    comp = df_ult[df_ult["cve_ent"] == cve_comp].iloc[0]
    nac = df_ult["tasa_desercion_anual"].mean()
    diff_nac = ent["tasa_desercion_anual"] - nac
    diff_comp = ent["tasa_desercion_anual"] - comp["tasa_desercion_anual"]
    res = (
        f"### Diagnóstico Ejecutivo: {ent['geo_name']} vs. {comp['geo_name']} ({ultimo_anio})\n\n"
        f"* **Brecha de Deserción:** {ent['geo_name']} registra **{ent['tasa_desercion_anual']:.2f}%** (lugar **#{int(ent['rank'])}/32**, predicción RF: **{ent['desercion_predicha']:.2f}%**), ubicándose **{diff_nac:+.2f} pp** frente al promedio nacional (**{nac:.2f}%**) y **{diff_comp:+.2f} pp** frente a {comp['geo_name']} (**{comp['tasa_desercion_anual']:.2f}%**).\n"
        f"* **Variables Clave ({ent['cluster_riesgo']}):** Estrato bajo/medio-bajo **{ent['pct_estrato_bajo_mediobajo']:.1f}%**, desocupación juvenil **{ent['tasa_desocupacion_juvenil']:.2f}%**, delitos/1k est. **{ent['tasa_delitos_por_1k_est']:.1f}**."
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
    try:
        from app.database import SessionLocal, SimulacionLog
        db = SessionLocal()
        db.add(SimulacionLog(
            entidad=str(ent_last["geo_name"]),
            anio=int(ent_last["anio"]),
            desercion_base=round(base_pred, 2),
            desercion_simulada=round(pred, 2),
            delta_pp=delta_val,
            parametros_json=json.dumps(inp.model_dump())
        ))
        db.commit()
        db.close()
    except Exception as _db_err:
        print("Aviso log simulacion:", _db_err)

    return {
        "entidad": ent_last["geo_name"],
        "desercion_simulada": round(pred, 2),
        "desercion_base": round(base_pred, 2),
        "delta_pp": delta_val,
        "cluster_simulado": cluster_lbl
    }


def _log_copiloto_db(cve_ent: int, motor: str, pregunta: str, respuesta: str):
    try:
        from app.database import SessionLocal, CopilotoLog
        db = SessionLocal()
        ent_nom = GEOJSON_NAMES.get(int(cve_ent), f"Entidad {cve_ent}")
        db.add(CopilotoLog(
            entidad=ent_nom,
            motor=str(motor)[:100],
            pregunta=str(pregunta),
            respuesta_resumen=str(respuesta)[:500]
        ))
        db.commit()
        db.close()
    except Exception as e:
        print("Aviso log copiloto:", e)

@app.post("/api/chat")
async def chat_ai(req: ChatInput):
    contexto = construir_contexto_datos(req.cve_ent, req.cve_comp, req.contexto_simulador)
    chart_spec = generar_chart_spec(req.pregunta, req.cve_ent, req.cve_comp, req.contexto_simulador)
    system_prompt = (
        "Eres EdgeWatch AI, científico de datos y asesor experto en política pública de educación superior en México. "
        "Responde de forma ejecutiva, directa y estructurada citando SIEMPRE los datos exactos del contexto JSON proporcionado."
    )
    user_prompt = f"CONTEXTO REAL (AWS S3 + MODELO ML):\n{contexto}\n\nPREGUNTA DEL USUARIO:\n{req.pregunta}"
    raw_key = (req.api_key or "").strip()

    groq_key = raw_key if raw_key.startswith("gsk_") else (raw_key if req.proveedor == "groq" and raw_key else os.getenv("GROQ_API_KEY", "").strip())
    if req.proveedor == "groq" and groq_key:
        try:
            groq_models = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
            last_err = ""
            async with httpx.AsyncClient(timeout=25.0) as client:
                for m_id in groq_models:
                    payload_groq = {
                        "model": m_id,
                        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                        "temperature": 0.3,
                        "max_tokens": 750
                    }
                    if "gpt-oss" in m_id:
                        payload_groq["reasoning_effort"] = "low"
                    r = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        json=payload_groq
                    )
                    data = r.json()
                    if "choices" in data:
                        res = {"respuesta": data["choices"][0]["message"]["content"], "motor": f"Groq LPU ({m_id} + S3 RAG)", "chart": chart_spec}
                        _log_copiloto_db(req.cve_ent, res["motor"], req.pregunta, res["respuesta"])
                        return res
                    last_err = data.get("error", {}).get("message", str(data))
            return {"respuesta": f"Aviso Groq API: {last_err}", "motor": "Error API", "chart": chart_spec}
        except Exception as e:
            return {"respuesta": f"Error de conexión con Groq: {e}", "motor": "Error Red", "chart": chart_spec}

    gem_key = raw_key if raw_key.startswith("AIza") else (raw_key if req.proveedor == "gemini" and raw_key else os.getenv("GEMINI_API_KEY", "").strip())
    if req.proveedor == "gemini" and gem_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
            async with httpx.AsyncClient(timeout=25.0) as client:
                r = await client.post(url, json={"contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}]})
                data = r.json()
                if "candidates" in data:
                    res = {"respuesta": data["candidates"][0]["content"]["parts"][0]["text"], "motor": "Google Gemini 2.5 Flash (S3 RAG)", "chart": chart_spec}
                    _log_copiloto_db(req.cve_ent, res["motor"], req.pregunta, res["respuesta"])
                    return res
                return {"respuesta": f"Aviso Gemini API: {data.get('error', {}).get('message', str(data))}", "motor": "Error API", "chart": chart_spec}
        except Exception as e:
            return {"respuesta": f"Error de conexión con Gemini: {e}", "motor": "Error Red", "chart": chart_spec}

    res = {
        "respuesta": respuesta_analitica_contextual(req.pregunta, req.cve_ent, req.cve_comp, req.contexto_simulador),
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
                "fecha": s.fecha.strftime("%Y-%m-%d %H:%M"),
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
                "fecha": c.fecha.strftime("%Y-%m-%d %H:%M"),
                "entidad": c.entidad,
                "motor": c.motor,
                "pregunta": c.pregunta
            } for c in chats
        ]
    }

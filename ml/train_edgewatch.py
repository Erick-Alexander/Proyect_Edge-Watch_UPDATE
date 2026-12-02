import io
import json
import joblib
import boto3
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BUCKET = "edgewatch-dw-304965862896-us-east-1-an"
s3 = boto3.client("s3")

# 1. Cargar Dataset Maestro desde S3
obj = s3.get_object(Bucket=BUCKET, Key="processed/edgewatch_master.parquet")
df = pd.read_parquet(io.BytesIO(obj["Body"].read()))
print(f"[INFO] Dataset maestro cargado: {df.shape}")

FEATURES = [
    "pct_estrato_bajo_mediobajo",
    "tasa_desocupacion_juvenil",
    "tasa_estudia_y_trabaja",
    "ingreso_mensual_juvenil",
    "horas_semanales_juvenil",
    "tasa_delitos_por_1k_est",
    "tasa_alto_impacto_por_1k_est",
    "ratio_mujeres_matricula",
    "tasa_eficiencia_terminal",
    "tasa_titulacion",
    "matricula_total"
]
FEATURES = [c for c in FEATURES if c in df.columns]
TARGET = "tasa_desercion_anual"

X = df[FEATURES].copy()
y = df[TARGET].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================================================
# 2. APRENDIZAJE NO SUPERVISADO: SEGMENTACIÓN DE ENTIDADES (K-MEANS + PCA)
# ==============================================================================
print("\n[1/2] Entrenando Clustering K-Means (k=3 perfiles de riesgo)...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
df["cluster_id"] = kmeans.fit_predict(X_scaled)

# Ordenar clústeres de menor a mayor deserción promedio (0=Bajo, 1=Medio, 2=Alto Riesgo)
orden = df.groupby("cluster_id")[TARGET].mean().sort_values().index.tolist()
mapa_riesgo = {orden[0]: "Riesgo Bajo", orden[1]: "Riesgo Moderado", orden[2]: "Riesgo Alto"}
mapa_num = {orden[0]: 0, orden[1]: 1, orden[2]: 2}
df["cluster_riesgo"] = df["cluster_id"].map(mapa_riesgo)
df["cluster_id"] = df["cluster_id"].map(mapa_num)

pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
df["pca_1"] = coords[:, 0]
df["pca_2"] = coords[:, 1]

print("   -> Perfil promedio por cluster:")
print(df.groupby("cluster_riesgo")[[TARGET, "pct_estrato_bajo_mediobajo", "tasa_desocupacion_juvenil", "tasa_delitos_por_1k_est"]].mean().round(2))

pue_cluster = df[df["cve_ent"] == 21].sort_values("anio").iloc[-1]
print(f"   -> Puebla (ultimo ciclo {int(pue_cluster['anio'])}): {pue_cluster['cluster_riesgo']} (Desercion: {pue_cluster[TARGET]:.2f}%)")

# ==============================================================================
# 3. APRENDIZAJE SUPERVISADO: BENCHMARK Y MODELO PREDICTIVO
# ==============================================================================
print("\n[2/2] Evaluando modelos supervisados (5-Fold Cross Validation)...")
modelos = {
    "Ridge_Regression": Ridge(alpha=10.0),
    "Random_Forest": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42),
    "Gradient_Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
resultados_cv = {}

for nombre, mod in modelos.items():
    X_in = X_scaled if "Ridge" in nombre else X
    scores = cross_validate(
        mod, X_in, y, cv=kf,
        scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
    )
    resultados_cv[nombre] = {
        "R2_CV": round(float(scores["test_r2"].mean()), 4),
        "MAE_CV": round(float(-scores["test_mae"].mean()), 4),
        "RMSE_CV": round(float(-scores["test_rmse"].mean()), 4)
    }
    print(f"   {nombre:20s} -> R2: {resultados_cv[nombre]['R2_CV']:.4f} | MAE: {resultados_cv[nombre]['MAE_CV']:.2f}% | RMSE: {resultados_cv[nombre]['RMSE_CV']:.2f}%")

# Entrenar modelo ganador (Random Forest) sobre todo el histórico para producción
rf_final = modelos["Random_Forest"].fit(X, y)
df["desercion_predicha"] = rf_final.predict(X)
df["residual_error"] = df[TARGET] - df["desercion_predicha"]

importancias = pd.Series(rf_final.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop Factores Explicativos (Feature Importance):")
for feat, imp in importancias.items():
    print(f"   - {feat:32s}: {imp*100:5.2f}%")

# ==============================================================================
# 4. GUARDAR ARTEFACTOS Y RESULTADOS EN S3
# ==============================================================================
artefacto = {
    "modelo_rf": rf_final,
    "kmeans": kmeans,
    "pca": pca,
    "scaler": scaler,
    "features": FEATURES,
    "mapa_riesgo": mapa_riesgo,
    "metricas_cv": resultados_cv
}
buf_job = io.BytesIO()
joblib.dump(artefacto, buf_job)
s3.put_object(Bucket=BUCKET, Key="models/edgewatch_hybrid_model.joblib", Body=buf_job.getvalue())

buf_pq = io.BytesIO()
df.to_parquet(buf_pq, index=False)
s3.put_object(Bucket=BUCKET, Key="processed/edgewatch_predictions.parquet", Body=buf_pq.getvalue())

meta = {
    "metricas_cv": resultados_cv,
    "feature_importance": {k: round(float(v), 4) for k, v in importancias.items()},
    "puebla_ultimo_anio": {
        "anio": int(pue_cluster["anio"]),
        "desercion_real": round(float(pue_cluster[TARGET]), 2),
        "desercion_predicha": round(float(df[df["cve_ent"] == 21].sort_values("anio").iloc[-1]["desercion_predicha"]), 2),
        "cluster_riesgo": pue_cluster["cluster_riesgo"]
    }
}
s3.put_object(Bucket=BUCKET, Key="models/edgewatch_metrics.json", Body=json.dumps(meta, indent=2).encode("utf-8"))
print("\n[OK] Modelos y predicciones guardados en S3 (models/ y processed/).")

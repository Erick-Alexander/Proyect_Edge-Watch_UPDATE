import io
import re
import zipfile
import unicodedata
import boto3
import numpy as np
import pandas as pd

BUCKET = "edgewatch-dw-304965862896-us-east-1-an"
PREFIX_RAW = "raw/"
PREFIX_OUT = "processed/"
s3 = boto3.client("s3")

ENTIDADES_CANON = {
    1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur",
    4: "Campeche", 5: "Coahuila", 6: "Colima", 7: "Chiapas", 8: "Chihuahua",
    9: "Ciudad de Mexico", 10: "Durango", 11: "Guanajuato", 12: "Guerrero",
    13: "Hidalgo", 14: "Jalisco", 15: "Mexico", 16: "Michoacan",
    17: "Morelos", 18: "Nayarit", 19: "Nuevo Leon", 20: "Oaxaca",
    21: "Puebla", 22: "Queretaro", 23: "Quintana Roo", 24: "San Luis Potosi",
    25: "Sinaloa", 26: "Sonora", 27: "Tabasco", 28: "Tamaulipas",
    29: "Tlaxcala", 30: "Veracruz", 31: "Yucatan", 32: "Zacatecas"
}

def norm_ent(txt):
    if pd.isna(txt):
        return None
    s = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode("ascii").lower().strip()
    s = re.sub(r"[^a-z\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    mapa = {
        "aguascalientes": 1, "baja california": 2, "baja california sur": 3,
        "campeche": 4, "coahuila": 5, "coahuila de zaragoza": 5, "colima": 6,
        "chiapas": 7, "chihuahua": 8, "ciudad de mexico": 9, "distrito federal": 9, "cdmx": 9,
        "durango": 10, "guanajuato": 11, "guerrero": 12, "hidalgo": 13,
        "jalisco": 14, "mexico": 15, "estado de mexico": 15, "edo de mexico": 15,
        "michoacan": 16, "michoacan de ocampo": 16, "morelos": 17, "nayarit": 18,
        "nuevo leon": 19, "oaxaca": 20, "puebla": 21, "queretaro": 22,
        "queretaro de arteaga": 22, "quintana roo": 23, "san luis potosi": 24,
        "sinaloa": 25, "sonora": 26, "tabasco": 27, "tamaulipas": 28,
        "tlaxcala": 29, "veracruz": 30, "veracruz de ignacio de la llave": 30,
        "yucatan": 31, "zacatecas": 32
    }
    return mapa.get(s)

def get_bytes(key):
    return io.BytesIO(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())

resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=PREFIX_RAW)
keys = [o["Key"] for o in resp.get("Contents", []) if not o["Key"].endswith("/") and "/~$" not in o["Key"]]
print(f"[INFO] Archivos en S3: {len(keys)}")

# 1. ANUIES
print("[1/4] Procesando ANUIES...")
anuies_keys = sorted([k for k in keys if "base_anuario_" in k and k.endswith(".xlsx")])
anuies_frames = []
for k in anuies_keys:
    m = re.search(r"base_anuario_(\d{4})-(\d{4})", k)
    if not m:
        continue
    anio = int(m.group(2))
    df = pd.read_excel(get_bytes(k), sheet_name="Base de datos")
    df["cve_ent"] = df["ENTIDAD"].apply(norm_ent)
    df = df.dropna(subset=["cve_ent"]).copy()
    df["cve_ent"] = df["cve_ent"].astype(int)
    df["anio"] = anio
    cols_num = [
        "Matrícula Mujeres", "Matrícula Hombres", "Matrícula Total",
        "Nuevo Ingreso Mujeres", "Nuevo Ingreso Hombres", "Nuevo Ingreso Total",
        "Egresados Mujeres", "Egresados Hombres", "Egresados Total",
        "Titulados Mujeres", "Titulados Hombres", "Titulados Total"
    ]
    for c in cols_num:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    anuies_frames.append(df[["cve_ent", "anio"] + cols_num])

df_anuies = pd.concat(anuies_frames, ignore_index=True).sort_values(["cve_ent", "anio"])
df_anuies.columns = [
    "cve_ent", "anio",
    "matricula_mujeres", "matricula_hombres", "matricula_total",
    "nuevo_ingreso_mujeres", "nuevo_ingreso_hombres", "nuevo_ingreso_total",
    "egresados_mujeres", "egresados_hombres", "egresados_total",
    "titulados_mujeres", "titulados_hombres", "titulados_total"
]

df_anuies["mat_prev"] = df_anuies.groupby("cve_ent")["matricula_total"].shift(1)
df_anuies["egr_prev"] = df_anuies.groupby("cve_ent")["egresados_total"].shift(1)
df_anuies["reingreso_actual"] = (df_anuies["matricula_total"] - df_anuies["nuevo_ingreso_total"]).clip(lower=0)
df_anuies["base_esperada"] = (df_anuies["mat_prev"] - df_anuies["egr_prev"]).replace(0, np.nan)

df_anuies["tasa_desercion_anual"] = (
    ((df_anuies["base_esperada"] - df_anuies["reingreso_actual"]) / df_anuies["base_esperada"]) * 100
).clip(lower=0, upper=65)
df_anuies["tasa_desercion_anual"] = df_anuies.groupby("cve_ent")["tasa_desercion_anual"].transform(
    lambda s: s.fillna(s.median())
)
df_anuies["tasa_eficiencia_terminal"] = (
    (df_anuies["egresados_total"] / df_anuies["matricula_total"].replace(0, np.nan)) * 100
).fillna(0)
df_anuies["tasa_titulacion"] = (
    (df_anuies["titulados_total"] / df_anuies["egresados_total"].replace(0, np.nan)) * 100
).fillna(0)
df_anuies["ratio_mujeres_matricula"] = (
    df_anuies["matricula_mujeres"] / df_anuies["matricula_total"].replace(0, np.nan)
).fillna(0.5)

df_anuies = df_anuies.drop(columns=["mat_prev", "egr_prev", "reingreso_actual", "base_esperada"])
print(f"   -> ANUIES listo: {df_anuies.shape}")

# 2. INEGI ESTRATO SOCIOECONOMICO
print("[2/4] Procesando INEGI Estrato Socioeconomico...")
inegi_keys = sorted([k for k in keys if "INEGI_exporta" in k])
df_inegi_est = pd.DataFrame({"cve_ent": list(ENTIDADES_CANON.keys())})
if inegi_keys:
    raw_lines = get_bytes(inegi_keys[-1]).read().decode("latin1", errors="ignore").splitlines()
    hdr_idx = next(i for i, l in enumerate(raw_lines) if "Aguascalientes" in l)
    cols_raw = [c.strip() for c in raw_lines[hdr_idx].split(",")]
    estratos = {}
    for l in raw_lines[hdr_idx + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 5 or not parts[0]:
            continue
        nombre_estrato = parts[0].lower()
        estratos[nombre_estrato] = {}
        for idx_col, col_name in enumerate(cols_raw):
            cve = norm_ent(col_name)
            if cve and idx_col < len(parts):
                val_str = parts[idx_col].split("|")[0].strip()
                try:
                    estratos[nombre_estrato][cve] = float(val_str)
                except ValueError:
                    estratos[nombre_estrato][cve] = np.nan
    tot = pd.Series(estratos.get("total", {}))
    bajo = pd.Series(estratos.get("bajo", {}))
    mbajo = pd.Series(estratos.get("medio bajo", {}))
    pct_vulnerable = ((bajo + mbajo) / tot * 100).rename("pct_estrato_bajo_mediobajo")
    df_inegi_est = df_inegi_est.merge(pct_vulnerable, left_on="cve_ent", right_index=True, how="left")
    df_inegi_est["pct_estrato_bajo_mediobajo"] = df_inegi_est["pct_estrato_bajo_mediobajo"].fillna(
        df_inegi_est["pct_estrato_bajo_mediobajo"].median()
    )
print(f"   -> INEGI listo: {df_inegi_est.shape}")

# 3. SESNSP SEGURIDAD
print("[3/4] Procesando SESNSP Seguridad...")
del_keys = sorted([k for k in keys if "Estatal-Delitos" in k])
df_seg = pd.DataFrame()
if del_keys:
    df_d = pd.read_excel(get_bytes(del_keys[-1]), sheet_name=0)
    meses = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
             "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]
    meses_ok = [m for m in meses if m in df_d.columns]
    for m in meses_ok:
        df_d[m] = pd.to_numeric(df_d[m], errors="coerce").fillna(0)
    df_d["total_anual"] = df_d[meses_ok].sum(axis=1)
    df_d["cve_ent"] = pd.to_numeric(df_d["Clave_Ent"], errors="coerce")
    df_d = df_d.dropna(subset=["cve_ent"]).copy()
    df_d["cve_ent"] = df_d["cve_ent"].astype(int)
    df_d["anio"] = pd.to_numeric(df_d["Año"], errors="coerce").astype(int)

    tot_del = df_d.groupby(["cve_ent", "anio"], as_index=False)["total_anual"].sum().rename(
        columns={"total_anual": "delitos_totales"}
    )
    alto_imp = df_d[
        df_d["Bien jurídico afectado"].astype(str).str.contains("vida|patrimonio|libertad", case=False, na=False)
    ].groupby(["cve_ent", "anio"], as_index=False)["total_anual"].sum().rename(
        columns={"total_anual": "delitos_alto_impacto"}
    )
    df_seg = tot_del.merge(alto_imp, on=["cve_ent", "anio"], how="left")
    if 2026 not in df_seg["anio"].values and 2025 in df_seg["anio"].values:
        d26 = df_seg[df_seg["anio"] == 2025].copy()
        d26["anio"] = 2026
        df_seg = pd.concat([df_seg, d26], ignore_index=True)
print(f"   -> SESNSP listo: {df_seg.shape}")

# 4. ENOE / ENOEN
print("[4/4] Procesando ENOE/ENOEN (4tos trimestres)...")
enoe_keys = sorted([k for k in keys if "enoe" in k.lower() and k.endswith(".zip")])
por_anio = {}
for k in enoe_keys:
    m = re.search(r"(20\d{2})_(\d)t", k.lower())
    if m:
        yr, tr = int(m.group(1)), int(m.group(2))
        if yr not in por_anio or tr > por_anio[yr][0]:
            por_anio[yr] = (tr, k)

enoe_rows = []
for yr, (tr, k) in sorted(por_anio.items()):
    fname = k.split("/")[-1]
    print(f"   Leyendo ENOE {yr} T{tr} ({fname})...")
    with zipfile.ZipFile(get_bytes(k)) as z:
        sdem_files = [
            f for f in z.namelist()
            if "sdem" in f.lower() and "catalogos" not in f.lower() and "diccionario" not in f.lower() and f.endswith(".csv")
        ]
        if not sdem_files:
            continue
        sdem_main = max(sdem_files, key=lambda f: z.getinfo(f).file_size)
        use_cols = lambda c: c.strip().upper() in {
            "ENT", "EDA", "CLASE1", "CLASE2", "CS_P17", "INGOCUP", "HRSOCUP", "FAC", "FAC_TRI", "FAC_MEN"
        }
        df_e = pd.read_csv(z.open(sdem_main), usecols=use_cols, encoding="latin1", low_memory=False)
        df_e.columns = [c.strip().upper() for c in df_e.columns]
        if "EDA" not in df_e.columns or "ENT" not in df_e.columns:
            continue
        df_e.columns = [c.upper() for c in df_e.columns]
        fac_col = next((c for c in ["FAC_TRI", "FAC", "FAC_MEN"] if c in df_e.columns), None)
        df_e["W"] = pd.to_numeric(df_e[fac_col], errors="coerce").fillna(1) if fac_col else 1.0
        for c in ["ENT", "EDA", "CLASE1", "CLASE2", "CS_P17", "INGOCUP", "HRSOCUP"]:
            if c in df_e.columns:
                df_e[c] = pd.to_numeric(df_e[c], errors="coerce")

        jov = df_e[(df_e["EDA"] >= 18) & (df_e["EDA"] <= 24) & (df_e["ENT"].between(1, 32))].copy()
        for ent_id, grp in jov.groupby("ENT"):
            w_tot = grp["W"].sum()
            pea = grp[grp["CLASE1"] == 1]["W"].sum()
            desoc = grp[grp["CLASE2"] == 2]["W"].sum()
            ocup = grp[grp["CLASE2"] == 1]
            est_trab = grp[(grp.get("CS_P17") == 1) & (grp["CLASE2"] == 1)]["W"].sum() if "CS_P17" in grp.columns else 0
            ing_valid = ocup[ocup["INGOCUP"] > 0]
            ing_prom = np.average(ing_valid["INGOCUP"], weights=ing_valid["W"]) if len(ing_valid) > 0 else np.nan
            hrs_valid = ocup[ocup["HRSOCUP"] > 0]
            hrs_prom = np.average(hrs_valid["HRSOCUP"], weights=hrs_valid["W"]) if len(hrs_valid) > 0 else np.nan

            enoe_rows.append({
                "cve_ent": int(ent_id),
                "anio": yr,
                "tasa_desocupacion_juvenil": (desoc / pea * 100) if pea > 0 else np.nan,
                "tasa_estudia_y_trabaja": (est_trab / w_tot * 100) if w_tot > 0 else np.nan,
                "ingreso_mensual_juvenil": ing_prom,
                "horas_semanales_juvenil": hrs_prom
            })

df_enoe = pd.DataFrame(enoe_rows)
print(f"   -> ENOE listo: {df_enoe.shape}")

# 5. ENSAMBLE MAESTRO Y EXPORTACION A S3
master = df_anuies.merge(df_inegi_est, on="cve_ent", how="left")
if not df_seg.empty:
    master = master.merge(df_seg, on=["cve_ent", "anio"], how="left")
if not df_enoe.empty:
    master = master.merge(df_enoe, on=["cve_ent", "anio"], how="left")

master["entidad"] = master["cve_ent"].map(ENTIDADES_CANON)
master["es_puebla"] = (master["cve_ent"] == 21).astype(int)

if "delitos_totales" in master.columns:
    master["tasa_delitos_por_1k_est"] = (master["delitos_totales"] / master["matricula_total"].replace(0, np.nan)) * 1000
    master["tasa_alto_impacto_por_1k_est"] = (master["delitos_alto_impacto"] / master["matricula_total"].replace(0, np.nan)) * 1000

num_cols = master.select_dtypes(include=[np.number]).columns
for c in num_cols:
    if c not in ["cve_ent", "anio", "es_puebla"]:
        master[c] = master.groupby("cve_ent")[c].transform(lambda s: s.ffill().bfill())
        master[c] = master[c].fillna(master[c].median())

front = ["cve_ent", "entidad", "anio", "es_puebla", "tasa_desercion_anual"]
rest = [c for c in master.columns if c not in front]
master = master[front + rest].sort_values(["anio", "cve_ent"]).reset_index(drop=True)

csv_buf = io.BytesIO(master.to_csv(index=False).encode("utf-8"))
s3.put_object(Bucket=BUCKET, Key=f"{PREFIX_OUT}edgewatch_master.csv", Body=csv_buf.getvalue())

pq_buf = io.BytesIO()
master.to_parquet(pq_buf, index=False)
s3.put_object(Bucket=BUCKET, Key=f"{PREFIX_OUT}edgewatch_master.parquet", Body=pq_buf.getvalue())

print("\n========================================================")
print(f"ETL COMPLETADO CON EXITO: {master.shape[0]} filas x {master.shape[1]} columnas")
print(f"Rango de anios: {master['anio'].min()} - {master['anio'].max()} | Entidades: {master['cve_ent'].nunique()}")
print(f"Guardado en s3://{BUCKET}/{PREFIX_OUT}edgewatch_master.parquet y .csv")
print("========================================================")
print("\nResumen Puebla vs Nacional (Promedio historico):")
cols_res = [c for c in ["tasa_desercion_anual", "tasa_eficiencia_terminal", "tasa_desocupacion_juvenil", "tasa_estudia_y_trabaja", "pct_estrato_bajo_mediobajo"] if c in master.columns]
print(master.groupby("es_puebla")[cols_res].mean().round(2))

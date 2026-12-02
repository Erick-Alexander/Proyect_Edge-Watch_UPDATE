import io
import zipfile
import boto3
import pandas as pd

BUCKET = "edgewatch-dw-304965862896-us-east-1-an"
PREFIX = "raw/"
s3 = boto3.client("s3")

resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=PREFIX)
archivos = [
    obj["Key"] for obj in resp.get("Contents", [])
    if not obj["Key"].endswith("/") and "/~$" not in obj["Key"]
]
print(f"Total de archivos validos en S3: {len(archivos)}")

def leer_s3_bytes(key):
    obj = s3.get_object(Bucket=BUCKET, Key=key)
    return io.BytesIO(obj["Body"].read())

def leer_excel_seguro(key, nrows=3):
    bio = leer_s3_bytes(key)
    for eng in ["openpyxl", "xlrd", None]:
        try:
            bio.seek(0)
            xl = pd.ExcelFile(bio, engine=eng)
            df = pd.read_excel(xl, sheet_name=xl.sheet_names[0], nrows=nrows)
            return xl.sheet_names, list(df.columns)
        except Exception:
            continue
    bio.seek(0)
    try:
        tablas = pd.read_html(bio)
        return ["HTML_TABLE"], list(tablas[0].columns)
    except Exception as e:
        return ["ERROR"], [str(e)]

print("\n=== 2. SEP 911 (Ejemplo Puebla) ===")
sep = sorted([k for k in archivos if "S311_EDO_21" in k])
if sep:
    hojas, cols = leer_excel_seguro(sep[0])
    print("Archivo:", sep[0], "| Hojas:", hojas)
    print("Columnas:", cols[:15])

print("\n=== 3. DELITOS E INEGI ===")
for kw in ["Estatal-Delitos", "RNID-Delitos", "INEGI_exporta"]:
    match = sorted([k for k in archivos if kw in k])
    if match:
        hojas, cols = leer_excel_seguro(match[0])
        print(f"{match[0]} -> Hojas: {hojas} | Columnas: {cols[:15]}")

print("\n=== 4. ENOE ===")
enoe = sorted([k for k in archivos if "enoe" in k.lower() and k.endswith(".zip")])
print(f"Total ZIPs ENOE: {len(enoe)}")
if enoe:
    with zipfile.ZipFile(leer_s3_bytes(enoe[-1]), "r") as z:
        csvs = [f for f in z.namelist() if f.endswith(".csv")]
        print("Ultimo ZIP:", enoe[-1], "| CSVs:", csvs)
        sdem = [f for f in csvs if "SDEM" in f.upper()]
        target = sdem[0] if sdem else csvs[0]
        df = pd.read_csv(z.open(target), nrows=3, encoding="latin1", low_memory=False)
        print(f"Columnas ({target}):", list(df.columns)[:20])

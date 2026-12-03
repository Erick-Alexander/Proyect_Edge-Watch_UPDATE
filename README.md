# EdgeWatch AI — Plataforma de Analítica Predictiva y Copiloto Ejecutivo para la Deserción Universitaria en México

**EdgeWatch AI** es una plataforma integral de ciencia de datos, aprendizaje automático híbrido e inteligencia artificial generativa (RAG determinista) diseñada para diagnosticar, simular y mitigar el abandono escolar en la educación superior en México a nivel entidad federativa, alineada con los criterios del Sistema de Evaluación y Acreditación de la Educación Superior (**SEAES**).

El sistema consolida datos oficiales de **ANUIES**, **INEGI** y **SESNSP** para las 32 entidades federativas, visibilizando asimetrías territoriales críticas (como el caso del estado de Puebla con una tasa del **13.54%** frente al **8.70%** nacional) y traduciéndolas en simulaciones prospectivas *What-If* y recomendaciones de política educativa auditables.

---

## Arquitectura del Sistema

* **Data Lake & Almacenamiento Analítico:** Amazon S3 (`Apache Parquet` y modelos serializados `.joblib`) con sincronización resiliente y respaldo de caché local (`data/cache/` y `data/processed/backup_edgewatch.json`) ante expiración de tokens temporales STS.
* **Modelado Híbrido de Machine Learning:**
  * *Regresión Supervisada:* Ensambles de árboles (`Random Forest` / `Gradient Boosting`) para estimación de impacto marginal ($R^2 = 0.5406$, $\text{MAE} = 2.57\text{ pp}$).
  * *Segmentación No Supervisada:* Agrupamiento `K-Means` ($k=3$, coeficiente de silueta $= 0.462$) para perfiles de riesgo estructural.
  * *Reducción Dimensional:* `PCA` reteniendo el $78.4\%$ de la varianza acumulada.
* **Backend API REST:** `FastAPI` + `Uvicorn` (ASGI) con validación estricta mediante `Pydantic` y documentación interactiva OpenAPI (`/docs`).
* **Copiloto Ejecutivo IA (RAG Determinista):** Inyección dinámica de contexto cuantitativo real desde el DataFrame maestro hacia `Groq LPU` con rotación automática de modelos (*Failover Chain*: `openai/gpt-oss-20b` $\rightarrow$ `qwen/qwen3.8-27b` $\rightarrow$ `openai/gpt-oss-120b`), respaldo alternativo en `Google Gemini 2.5 Flash` y motor analítico local determinista.
* **Persistencia y Auditoría:** Base de datos relacional `PostgreSQL` en `AWS RDS` (`SQLAlchemy`) para trazabilidad de simulaciones (`SimulacionLog`) y consultas al copiloto (`CopilotoLog`).
* **Capa de Presentación Dual:**
  * **Plataforma Web Unificada (Puerto `8000`):** HTML5, CSS3, JavaScript ES6+, `Leaflet.js` (mapa coroplético) y `Chart.js`.
  * **Dashboard Analítico (Puerto `8501`):** `Streamlit` + `Plotly` estructurado en 5 módulos temáticos.

---

## Requisitos Previos
Sistema Operativo: Ubuntu 22.04 / 24.04 LTS (recomendado para producción en AWS EC2) o Linux/macOS/Windows con Python 3.10+.

Base de Datos: Instancia PostgreSQL 14+ (local o gestionada en AWS RDS).

Llaves de API:

API Key de Groq Cloud (GROQ_API_KEY).

API Key de Google AI Studio / Gemini (GEMINI_API_KEY) (opcional como respaldo).

Credenciales de AWS IAM/STS (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY) (opcional si se opera con caché local/backup offline).

--- 

## Guía de Instalación y Despliegue

1. Clonar el repositorio y configurar el entorno virtual

git clone [https://github.com/Erick-Alexander/Proyect_Edge-Watch.git](https://github.com/Erick-Alexander/Proyect_Edge-Watch.git)
cd Proyect_Edge-Watch

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

2. Configurar variables de entorno y seguridad
Crea el archivo .env a partir de la plantilla documentada y restringe sus permisos de lectura:

cp .env.example .env
nano .env

Completa las variables requeridas dentro de .env:

# Base de datos PostgreSQL (AWS RDS o local)
DATABASE_URL=postgresql://usuario:password@host-rds:5432/edgewatch_db

# Motores de IA Generativa (Copiloto RAG)
GROQ_API_KEY=gsk_tu_llave_de_groq
GEMINI_API_KEY=AIza_tu_llave_de_gemini

# Almacenamiento Data Lake AWS S3
AWS_DEFAULT_REGION=us-east-1
S3_BUCKET_NAME=nombre-de-tu-bucket-edgewatch

3. Ejecución en Entorno de Desarrollo (Local)
Abre dos terminales con el entorno virtual activado (source venv/bin/activate):

Terminal 1 — Backend FastAPI + Web Unificada (Puerto 8000):

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
Terminal 2 — Dashboard Analítico Streamlit (Puerto 8501):

streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0

4. Despliegue en Producción en AWS EC2 con systemd
Para garantizar disponibilidad continua ante reinicios del servidor o cierre de sesiones SSH, configura ambos componentes como servicios nativos de Linux:

Crear el servicio del Backend (edgewatch-api.service):

sudo nano /etc/systemd/system/edgewatch-api.service
Ini, TOML
[Unit]
Description=EdgeWatch AI FastAPI Backend & Web Unificada
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/edgewatch
EnvironmentFile=/home/ubuntu/edgewatch/.env
ExecStart=/home/ubuntu/edgewatch/venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
Crear el servicio del Dashboard (edgewatch-ui.service):

sudo nano /etc/systemd/system/edgewatch-ui.service
Ini, TOML
[Unit]
Description=EdgeWatch AI Streamlit Analytics Dashboard
After=network.target edgewatch-api.service

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/edgewatch
EnvironmentFile=/home/ubuntu/edgewatch/.env
ExecStart=/home/ubuntu/edgewatch/venv/bin/streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
Habilitar e iniciar los servicios:

sudo systemctl daemon-reload
sudo systemctl enable edgewatch-api.service edgewatch-ui.service
sudo systemctl start edgewatch-api.service edgewatch-ui.service
Verificar estado y bitácoras en tiempo real:

sudo systemctl status edgewatch-api.service edgewatch-ui.service
journalctl -u edgewatch-api.service -f
Reglas de Red (AWS Security Group):
Asegúrate de habilitar únicamente los puertos de entrada indispensables en el Security Group de la instancia EC2:

22 (TCP) — Administración remota SSH.

8000 (TCP) — Plataforma Web Unificada y API REST.

8501 (TCP) — Dashboard Analítico Streamlit.

(El puerto 5432 de AWS RDS debe permanecer cerrado a Internet y permitir tráfico únicamente desde el Security Group de EC2).

Puntos de Acceso de la Plataforma
Plataforma Web Unificada (Mapa Territorial + Simulador + Copiloto): http://<IP_PUBLICA_EC2>:8000/

Documentación Interactiva API (Swagger UI): http://<IP_PUBLICA_EC2>:8000/docs

Dashboard Analítico en Streamlit: http://<IP_PUBLICA_EC2>:8501/

## Estructura del Repositorio

```text
Proyect_Edge-Watch/
├── app/
│   ├── main.py                 # Servidor FastAPI, endpoints REST, RAG y conexión RDS/S3
│   ├── models.py               # Modelos ORM SQLAlchemy (SimulacionLog, CopilotoLog)
│   └── index.html              # Interfaz Web Unificada (Leaflet + Chart.js)
├── data/
│   ├── cache/                  # Caché local sincronizada de artefactos .parquet y .joblib
│   └── processed/
│       └── backup_edgewatch.json # Respaldo offline estructurado del dataset maestro
├── streamlit_app.py            # Dashboard Analítico especializado de 5 pestañas
├── requirements.txt            # Dependencias exactas del entorno Python
├── .env.example                # Plantilla de variables de entorno
└── README.md                   # Documentación y guía de despliegue


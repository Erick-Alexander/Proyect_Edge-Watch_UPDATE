import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

RAW_DB_URL = os.getenv("DATABASE_URL", "").strip()
SQLITE_FALLBACK = f"sqlite:///{Path(__file__).resolve().parent.parent / 'edgewatch_audit.db'}"

def _build_engine():
    if RAW_DB_URL and not RAW_DB_URL.startswith("sqlite"):
        try:
            pg_engine = create_engine(
                RAW_DB_URL,
                connect_args={"connect_timeout": 3},
                pool_pre_ping=True
            )
            with pg_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            print("[INFO] Conectado a PostgreSQL correctamente.")
            return pg_engine
        except Exception as e:
            print(f"[WARN] PostgreSQL no accesible ({e}). Usando respaldo local SQLite.")
    return create_engine(SQLITE_FALLBACK, connect_args={"check_same_thread": False})

engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class SimulacionLog(Base):
    __tablename__ = "simulaciones_whatif"
    id = Column(Integer, primary_key=True, index=True)
    fecha = Column(DateTime, default=datetime.utcnow)
    entidad = Column(String(100))
    anio = Column(Integer)
    desercion_base = Column(Float)
    desercion_simulada = Column(Float)
    delta_pp = Column(Float)
    parametros_json = Column(Text)

class CopilotoLog(Base):
    __tablename__ = "bitacora_copiloto"
    id = Column(Integer, primary_key=True, index=True)
    fecha = Column(DateTime, default=datetime.utcnow)
    entidad = Column(String(100))
    motor = Column(String(100))
    pregunta = Column(Text)
    respuesta_resumen = Column(Text)

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
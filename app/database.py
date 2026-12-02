import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://edgewatch:edgewatch_utbis@localhost:5432/edgewatch_db"
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class SimulacionLog(Base):
    __tablename__ = "simulaciones_whatif"
    id = Column(Integer, primary_key=True, index=True)
    fecha = Column(DateTime, default=datetime.utcnow)
    entidad = Column(String(100), index=True)
    anio = Column(Integer)
    desercion_base = Column(Float)
    desercion_simulada = Column(Float)
    delta_pp = Column(Float)
    parametros_json = Column(Text)

class CopilotoLog(Base):
    __tablename__ = "bitacora_copiloto"
    id = Column(Integer, primary_key=True, index=True)
    fecha = Column(DateTime, default=datetime.utcnow)
    entidad = Column(String(100), index=True)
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

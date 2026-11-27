
import os
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import declarative_base, Mapped, mapped_column
from sqlalchemy.types import Text
from pydantic import BaseModel
from sqlalchemy.dialects.postgresql import JSONB
from dotenv import load_dotenv
load_dotenv()



DATABASE_URL = os.getenv("DATABASE_URL")

# ####### Handling Models ##############################

Base = declarative_base()

# Example Table Model (Using updated SQLAlchemy 2.0 Syntax)
class table_structure_config(Base):
    
    __tablename__ = "bot_chat_logs"

    user_id: Mapped[str] = mapped_column(default="6cafe168-545e-4695-87ba-18ecf8c5eac6")
    thread_id: Mapped[str] = mapped_column(index=True)
    user_question: Mapped[str] = mapped_column(Text)
    bot_answer: Mapped[str] = mapped_column(Text)
    timestamp: Mapped[str] = mapped_column(Text, primary_key=True, index=True)
    sources: Mapped[list] = mapped_column(
        JSONB,
        default=list,
        server_default= text("'[]'::jsonb"),
        nullable= False
    )
    
    
    
    
# ####### Handling Schema Validation ##############################

class table_fields_validation(BaseModel):
    user_id: str
    thread_id: str
    user_question: str
    bot_answer: str
    timestamp: str
    sources: list[dict] = []
   
    

# ####### Handling Sessions (Async) ##############################

# Async engine: psycopg 3 supports async, so the same "postgresql+psycopg://" URL works
async_engine = create_async_engine(
    DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1),
    echo=False,
    pool_pre_ping=True,                         # Neon closes idle connections; test before use
    connect_args={"prepare_threshold": None},   # Neon "-pooler" (PgBouncer) can't use prepared statements
)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    autoflush=False,
    expire_on_commit=False,   # Crucial for async: reading fields after commit must not trigger hidden DB calls
)


# Create tables if they don't exist (awaited once at app startup, in main.py lifespan)
async def init_models():
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# FastAPI dependency: one async session per request, closed automatically
async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
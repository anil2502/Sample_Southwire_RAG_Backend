
import os
import asyncio
import sys
# from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, Mapped, mapped_column, sessionmaker, Session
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
   
    

# ####### Handling Sessions ##############################

# *********** Below Non-Async Version code ******************
engine = create_engine(
    DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1),
    echo=False,
    pool_pre_ping=True,
    connect_args={"prepare_threshold": None},
)

SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    expire_on_commit=False,
)

# 4. Create tables if they don't exist
def init_models():
    Base.metadata.create_all(bind=engine)

init_models()
# 5. FastAPI dependency helper for sessions
def get_db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        
        
        
# # *********** Below Async Version code ******************
# from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
# async_engine = create_async_engine(
#     DATABASE_URL,
#     echo=False,  # Set to True if you want to see raw SQL logs in your terminal
# )


# AsyncSessionLocal = async_sessionmaker(
#     bind=async_engine,
#     class_=AsyncSession,
#     expire_on_commit=False  # Crucial for async: stops objects from expiring after commit
# )

# # Base = declarative_base()

# # 4. Async function to create tables if they don't exist 
# async def init_models():
#     async with async_engine.begin() as conn:
#         # This executes the table creation asynchronously
#         await conn.run_sync(Base.metadata.create_all)

# # 5. FastAPI Dependency helper for Async Sessions
# async def get_async_db():
#     async with AsyncSessionLocal() as session:
#         try:
#             yield session 
#         finally:
#             await session.close()
            




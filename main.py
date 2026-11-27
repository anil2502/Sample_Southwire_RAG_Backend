

import uuid
import json
import re, os
from datetime import datetime, timezone
from contextlib import asynccontextmanager


from fastapi import FastAPI, Request, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware


from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessageChunk, ToolMessage

from graph import build_graph, pool


from db_connect import (
    get_db, init_models, async_engine, AsyncSessionLocal,
    table_fields_validation, table_structure_config,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from dotenv import load_dotenv
load_dotenv()

Actuval_Auth_Token = f"Bearer {os.getenv('AUTH_TOKEN')}"

def require_token(Authorization: str = Header(default="")):
    if not Authorization or Actuval_Auth_Token != Authorization:
        raise HTTPException(status_code=401, detail="Unauthorized")
    

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup (runs once) ----
    await init_models()                     # create bot_chat_logs if missing
    app.state.graph = await build_graph()   # open pool, set up checkpointer, compile graph
    yield
    # ---- shutdown (runs once) ----
    await pool.close()
    await async_engine.dispose()


app = FastAPI(lifespan=lifespan, dependencies=[Depends(require_token)])


# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"]
# )

class ChatState_for_data_validation(BaseModel):
    text : str
    thread_id : str


FALLBACK_EMAIL = "CableTechSupport@southwire.com"

def pick_cited_sources(answer_text: str, retrieved_sources: list[dict]) -> list[dict]:
    # No answer, or the "contact support" fallback -> no sources
    if not answer_text or FALLBACK_EMAIL.lower() in answer_text.lower():
        return []

    # 5-digit SPEC numbers written in the answer, e.g. "per SPEC 10028"
    cited_ids = set(re.findall(r"(?<!\d)(\d{5})(?!\d)", answer_text))

    merged = {}
    for src in retrieved_sources:
        if src["spec_id"] not in cited_ids:
            continue
        entry = merged.setdefault(src["spec_id"], {
            "spec_id": src["spec_id"],
            "source": src["source"],
            "pages": set(),
        })
        entry["pages"].update(src["pages"])

    return [{**e, "pages": sorted(e["pages"])} for e in merged.values()]



@app.post("/AnswerGeneration")
async def answerGeneration(data: ChatState_for_data_validation, request: Request):

    graph = request.app.state.graph

    MSG_Obj = [
        HumanMessage(content = data.text)
    ]

    async def token_generator():
        config = {"configurable": {"thread_id": data.thread_id}}
        complete_bot_answer = ""
        retrieved_sources = []

        async for chunk, metadata in graph.astream(
            {"messages": MSG_Obj},
            stream_mode="messages",
            config=config
        ):
            # Tool result: keep its sources, don't show the raw spec text to the user
            if isinstance(chunk, ToolMessage):
                if chunk.artifact:
                    retrieved_sources.extend(chunk.artifact)
                continue

            # Answer text: stream it as one NDJSON "token" line
            if (
                isinstance(chunk, AIMessageChunk)
                and metadata.get("langgraph_node") == "chat_node"
                and chunk.content
            ):
                complete_bot_answer += chunk.content
                yield json.dumps({"type": "token", "content": chunk.content}) + "\n"

        # After the answer: send only the specs the answer actually cited
        final_sources = pick_cited_sources(complete_bot_answer, retrieved_sources)
        if final_sources:
            yield json.dumps({"type": "sources", "sources": final_sources}) + "\n"

        if complete_bot_answer:
            insert_new_recoard : table_fields_validation = table_structure_config(
                    user_id = "6cafe168-545e-4695-87ba-18ecf8c5eac6",
                    thread_id = data.thread_id,
                    user_question = data.text,
                    bot_answer = complete_bot_answer,
                    timestamp = datetime.now(timezone.utc).isoformat(),
                    sources= final_sources
                )

            # Own session: the save happens after streaming, when a request-scoped session may already be closed
            async with AsyncSessionLocal() as session:
                session.add(insert_new_recoard)
                await session.commit()

    return StreamingResponse(token_generator(), media_type="application/x-ndjson")


@app.get("/get_all_threads")
async def get_all_threads(request: Request, db: AsyncSession = Depends(get_db)):

    specific_thread_history = []
    sorted_unique_thread_ids = []
    specific_thread_history_object = await db.execute(select(table_structure_config))
    for i in specific_thread_history_object:
        
        specific_thread_history.append({
            "thread_id" : i[0].thread_id,
            "timestamp" : i[0].timestamp,
            "user_question" : i[0].user_question
        })
    sorted_history = sorted(specific_thread_history, key= lambda x: x["timestamp"])
    
    seen_thread_ids = []
    unique_threads = []

    for row in sorted_history:
        if row["thread_id"] not in seen_thread_ids:
            seen_thread_ids.append(row["thread_id"])
            unique_threads.append({
                "thread_id": row["thread_id"],
                "first_question": row["user_question"],
                "timestamp": row["timestamp"]
            })

    return unique_threads[::-1]
    



@app.get("/get_single_thread_by_id/{id}")
async def get_single_thread_by_id(id: str, request: Request, db: AsyncSession = Depends(get_db)):
    # config = {"configurable":{"thread_id": id}}
    specific_thread_history = []
    specific_thread_history_object = await db.execute(select(table_structure_config).where(table_structure_config.thread_id == id))
    
    for i in specific_thread_history_object:
               
        specific_thread_history.append({
            "user_id" : i[0].user_id,
            "thread_id" : i[0].thread_id,
            "user_question" : i[0].user_question,
            "bot_answer" : i[0].bot_answer,
            "timestamp" : i[0].timestamp,
            "sources" : i[0].sources or [],
        })
        
    sorted_history = sorted(specific_thread_history, key= lambda x: x["timestamp"])
    return sorted_history





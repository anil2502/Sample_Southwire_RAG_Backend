import os, re
import asyncio

from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings

from pinecone import Pinecone

# Must match the names you used when uploading
PINECONE_INDEX_NAME = "southwire-multimodal-rag"
PINECONE_NAMESPACE  = "southwire_first_namespace"
EMBEDDING_MODEL     = "text-embedding-3-small"

openai_key = os.getenv("OPENAI_API_KEY")

Embedding_model = OpenAIEmbeddings(model=EMBEDDING_MODEL)
# Thinking_model = ChatOpenAI(model='gpt-5.6-luna', api_key=openai_key)

# 1. Connect to the existing Pinecone index
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(PINECONE_INDEX_NAME)

vectorStore = PineconeVectorStore(
    index = index,
    embedding = Embedding_model,
    namespace = PINECONE_NAMESPACE
)

retriever = vectorStore.as_retriever(
    search_kwargs = {
        "k":8
    }
)

# 16. Format retrieved context
def format_context(retrieved_docs):
    parts = []

    for doc in retrieved_docs:   
        page = doc.metadata.get("page")
        source = doc.metadata.get("source")
        modality = doc.metadata.get("modality")
        
        parts.append(
            f"[ {source} | Page {page} | {modality.upper()}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(parts)


# Build a clean, de-duplicated source list from the retrieved chunks
def build_sources(retrieved_docs):
    grouped = {}

    for doc in retrieved_docs:
        spec_id = doc.metadata.get("spec_id")
        if spec_id is None:
            continue
        spec_id = str(spec_id).split(".")[0]          # "10028.0" -> "10028"

        entry = grouped.setdefault(spec_id, {
            "spec_id": spec_id,
            "source": doc.metadata.get("source"),
            "pages": set(),
        })

        page = doc.metadata.get("page")
        try:
            entry["pages"].add(int(page))             # Pinecone may return 2.0 -> 2
        except (TypeError, ValueError):
            pass

    return [{**e, "pages": sorted(e["pages"])} for e in grouped.values()]


@tool(response_format="content_and_artifact")
async def rag_tool(question: str):
    """
    This tool answers questions about Southwire building wire and cable spec sheets (SPEC 10000 to SPEC 10054),
    including THHN, XHHW-2, USE-2, NM-B (Romex), UF-B, SEU/SER and Mobile Home Feeder cables. It covers construction,
    ratings, dimensions, weights, ampacity, resistance and stock numbers.

    Extract the user's complete question as a clean string. Keep all technical details exactly as written
    (SPEC numbers, stock numbers, wire sizes, cable types, copper/aluminum). Remove filler words (e.g. "can you", "please")
    but keep the full meaning. Pass the result as the user_query parameter.

    Do NOT use this tool for:-
        — Products or SPEC numbers not in these 20 spec sheets
        — Pricing, availability or warranty
        — Other manufacturers' cables
        — General electrical or NEC questions not answered in the spec sheets
    """
    VALID_SPECS = {"10000","10003","10004","10005","10006","10010","10012","10015",
               "10020","10025","10026","10028","10033","10036","10037","10040",
               "10041","10050","10051","10054"}
    
    spec_ids = [s for s in re.findall(r"(?<![\d.])(\d{5})(?!\.?\d)", question)
            if s in VALID_SPECS]
    
    spec_ids = list(dict.fromkeys(spec_ids))
    
    speck_chunks = []
    
    # NOTE: langchain-pinecone's native async (.ainvoke) closes its HTTP session after the first
    # query and then fails with "Session is closed". So we run the normal (sync) search in a
    # background thread with asyncio.to_thread: the event loop is still never blocked.
    if spec_ids:
        # Search all requested specs at the same time (in parallel), not one after another
        tasks = [
            asyncio.to_thread(
                vectorStore.as_retriever(
                    search_kwargs={"k": 8, "filter": {"spec_id": spec_id}}
                ).invoke,
                question,
            )
            for spec_id in spec_ids
        ]
        results = await asyncio.gather(*tasks)
        for docs in results:
            speck_chunks.extend(docs)

        if not speck_chunks:
            speck_chunks = await asyncio.to_thread(retriever.invoke, question)
    else:
        speck_chunks = await asyncio.to_thread(retriever.invoke, question)
    
    context = format_context(speck_chunks)
    sources = build_sources(speck_chunks)

    content = f"User query: {question}\n\n{context}"

    return content, sources
    


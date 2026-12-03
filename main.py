from fastapi import FastAPI, HTTPException

from langchain_core.documents import Document

from schemas import IndexRequest, RetrieveRequest, RetrieveResponse, DocumentModel
from service import HybridRetrieverService, hybrid_retrieve, set_retriever
from config import settings

app = FastAPI(title="RAG Retrieval & Indexing API")

@app.get("/health")
async def health():
    return {"status": "healthy", "config": settings.dict()}

@app.post("/index")
async def index_documents(request: IndexRequest):
    try:
        # Convert Pydantic models to LangChain Documents
        docs = [Document(page_content=d.page_content, metadata=d.metadata) for d in request.documents]
        
        # Initialize retriever (this builds and saves the index)
        set_retriever(HybridRetrieverService(documents=docs, rebuild_cache=request.rebuild_cache))
        
        return {"message": f"Successfully indexed {len(docs)} documents."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(request: RetrieveRequest):
    try:
        results = hybrid_retrieve(
            query=request.query,
            top_k=request.top_k,
            semantic_weight=request.semantic_weight,
            lexical_weight=request.lexical_weight,
            enable_rerank=request.enable_rerank
        )
        
        # Convert results to response model
        doc_models = [DocumentModel(page_content=d.page_content, metadata=d.metadata) for d in results["documents"]]
        
        return RetrieveResponse(
            query=request.query,
            documents=doc_models,
            scores=results["scores"],
            trace=results["trace"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
from typing import Optional, List, Any
import logging

from mcp_manager import MCPManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MCP Service", version="1.0.0")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global MCP manager
mcp_manager = MCPManager()


# Request/Response Models
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    client_code: Optional[str] = "default"
    user_id: Optional[str] = "default"


class ChatResponse(BaseModel):
    success: bool
    message: str
    session_id: str
    tool_calls_count: int = 0
    tools_used: List[str] = []
    charts: List[Any] = []  # NEW: chart data for frontend visualization
    error: Optional[str] = None


# Endpoints
@app.on_event("startup")
async def startup_event():
    """Initialize MCP connections on startup"""
    logger.info("Starting MCP Service...")
    await mcp_manager.initialize()
    logger.info("MCP Service ready!")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down MCP Service...")
    await mcp_manager.cleanup()


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    is_healthy = await mcp_manager.health_check()
    if not is_healthy:
        raise HTTPException(status_code=503, detail="Service unhealthy")
    return {"status": "healthy", "service": "mcp"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process chat message"""
    try:
        result = await mcp_manager.process_message(
            message=request.message,
            session_id=request.session_id,
            client_code=request.client_code,
            user_id=request.user_id
        )
        return result
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session history"""
    history = await mcp_manager.get_session_history(session_id)
    return {"session_id": session_id, "history": history}


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear session"""
    await mcp_manager.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
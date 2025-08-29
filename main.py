"""Main FastAPI application for the chatbot API."""

import logging
import time
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import config
from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    HealthResponse,
    ErrorResponse
)
from services import openrouter_service, embedding_service

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown."""
    # Startup
    logger.info("Starting Chatbot API server...")
    
    # Validate configuration
    missing_config = config.validate_config()
    if missing_config:
        logger.warning(f"Missing configuration: {missing_config}")
        logger.warning("Some features may not work properly")
    
    # Initialize embedding service if using local model
    if config.EMBEDDING_TYPE == "local":
        try:
            logger.info("Initializing local embedding model...")
            # The embedding service is already initialized in services.py
            logger.info("Local embedding model ready")
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {e}")
    
    logger.info("Chatbot API server started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Chatbot API server...")


# Initialize FastAPI app
app = FastAPI(
    title="Chatbot API",
    description="OpenAI-compatible API with OpenRouter integration and fallback support",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)


async def verify_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)) -> bool:
    """Verify API key if configured."""
    if not config.API_KEY:
        return True  # No authentication required if API_KEY is not set
    
    if not credentials:
        raise HTTPException(status_code=401, detail="Missing API key")
    
    if credentials.credentials != config.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return True


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Global exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": {"message": "Internal server error", "type": "internal_error"}}
    )





@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    request: ChatCompletionRequest,
    authorized: bool = Depends(verify_api_key)
):
    """Create a chat completion using OpenRouter."""
    try:
        # Use default model if none specified
        model_to_use = request.model or config.DEFAULT_CHAT_MODEL
        logger.info(f"Chat completion request for model: {model_to_use}")
        
        # Validate that we have OpenRouter configuration
        if not config.OPENROUTER_API_KEY:
            raise HTTPException(
                status_code=503,
                detail="OpenRouter API key not configured"
            )
        
        response = await openrouter_service.create_chat_completion(request)
        logger.info(f"Chat completion successful for model: {response.model}")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat completion: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error creating chat completion: {str(e)}"
        )


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(
    request: EmbeddingRequest,
    authorized: bool = Depends(verify_api_key)
):
    """Create embeddings using the configured embedding service."""
    try:
        logger.info(f"Embedding request for model: {request.model}")
        
        # Validate embedding configuration based on type
        if config.EMBEDDING_TYPE == "api" and not config.EMBEDDING_API_KEY:
            raise HTTPException(
                status_code=503,
                detail="Embedding API key not configured for API-based embeddings"
            )
        elif config.EMBEDDING_TYPE == "local":
            # For local embeddings, we don't need an API key but we need sentence-transformers
            from services import SENTENCE_TRANSFORMERS_AVAILABLE
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise HTTPException(
                    status_code=503,
                    detail="sentence-transformers not available for local embeddings. Please install with: pip install sentence-transformers"
                )
        
        response = await embedding_service.create_embeddings(request)
        logger.info(f"Embedding creation successful for model: {request.model}")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in embedding creation: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error creating embeddings: {str(e)}"
        )


@app.get("/v1/models")
async def list_models(authorized: bool = Depends(verify_api_key)):
    """List available models."""
    # This is a simplified response. In a real implementation,
    # you might want to fetch actual model lists from OpenRouter
    return {
        "object": "list",
        "data": [
            {
                "id": "deepseek/deepseek-chat-v3.1:free",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "deepseek"
            },
            {
                "id": "openai/gpt-4",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "openai"
            },
            {
                "id": "openai/gpt-3.5-turbo",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "openai"
            },
            {
                "id": "anthropic/claude-3-opus",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "anthropic"
            },
            {
                "id": "anthropic/claude-3-sonnet",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "anthropic"
            }
        ]
    }


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Chatbot API is running",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG,
        log_level="info"
    )

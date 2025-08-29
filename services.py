"""Service layer for handling external API calls."""

import time
import uuid
import httpx
import asyncio
from typing import List, Dict, Any, Optional
import logging

from config import config
from models import (
    ChatCompletionRequest, 
    ChatCompletionResponse, 
    EmbeddingRequest, 
    EmbeddingResponse,
    Choice,
    Message,
    Usage,
    EmbeddingData
)

logger = logging.getLogger(__name__)

# Try to import sentence-transformers for local embeddings
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available. Local embeddings will not work.")


class OpenRouterService:
    """Service for handling OpenRouter API calls with concurrent fallback mechanism."""
    
    def __init__(self):
        self.base_url = config.OPENROUTER_BASE_URL
        self.api_key = config.OPENROUTER_API_KEY
        self.max_retries = config.MAX_RETRIES
        self.timeout = config.RETRY_TIMEOUT
        self.fast_fallback_timeout = config.FAST_FALLBACK_TIMEOUT
        self.enable_fallback = config.ENABLE_FALLBACK
        self.default_model = config.DEFAULT_CHAT_MODEL
        self.fallback_model = config.FALLBACK_CHAT_MODEL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Chatbot API"
        }
    
    async def create_chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Create a chat completion with concurrent fallback after 10 seconds."""
        # Use default model if none specified
        original_model = request.model or self.default_model
        
        # If fallback is disabled or same model, use simple approach
        if (not self.enable_fallback or 
            not self.fallback_model or 
            self.fallback_model == original_model):
            return await self._attempt_completion(request, original_model)
        
        # Concurrent approach: start primary, then fallback after timeout
        logger.info(f"Starting primary request with model: {original_model}")
        
        # Create tasks for both primary and fallback
        primary_task = asyncio.create_task(
            self._attempt_completion(request, original_model),
            name=f"primary-{original_model}"
        )
        
        fallback_task = None
        fallback_started = False
        
        try:
            # Wait for primary with fast timeout
            try:
                result = await asyncio.wait_for(primary_task, timeout=self.fast_fallback_timeout)
                logger.info(f"Primary model {original_model} completed within {self.fast_fallback_timeout}s")
                return result
            except asyncio.TimeoutError:
                # Primary is taking too long, start fallback
                logger.warning(f"Primary model {original_model} taking >10s, starting fallback: {self.fallback_model}")
                fallback_task = asyncio.create_task(
                    self._attempt_completion(request, self.fallback_model),
                    name=f"fallback-{self.fallback_model}"
                )
                fallback_started = True
                
                # Wait for either primary or fallback to complete
                pending_tasks = [primary_task]
                if fallback_task:
                    pending_tasks.append(fallback_task)
                
                done, pending = await asyncio.wait(
                    pending_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=self.timeout - self.fast_fallback_timeout
                )
                
                if done:
                    # Get the first completed result
                    completed_task = next(iter(done))
                    result = await completed_task
                    
                    # Cancel pending tasks
                    for task in pending:
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                    
                    model_used = "primary" if completed_task.get_name().startswith("primary") else "fallback"
                    logger.info(f"Request completed using {model_used} model")
                    return result
                else:
                    # Both tasks timed out
                    primary_task.cancel()
                    if fallback_task:
                        fallback_task.cancel()
                    raise Exception(f"Both primary ({original_model}) and fallback ({self.fallback_model}) models timed out")
                    
        except Exception as e:
            # Handle cases where primary fails immediately
            if not fallback_started and self.enable_fallback:
                logger.warning(f"Primary model {original_model} failed: {str(e)}")
                logger.info(f"Attempting fallback to model: {self.fallback_model}")
                try:
                    return await self._attempt_completion(request, self.fallback_model)
                except Exception as fallback_error:
                    logger.error(f"Fallback model {self.fallback_model} also failed: {str(fallback_error)}")
                    raise Exception(f"Both primary ({original_model}) and fallback ({self.fallback_model}) models failed")
            else:
                raise e
        finally:
            # Cleanup any remaining tasks
            if primary_task and not primary_task.done():
                primary_task.cancel()
                try:
                    await primary_task
                except asyncio.CancelledError:
                    pass
            if fallback_task and not fallback_task.done():
                fallback_task.cancel()
                try:
                    await fallback_task
                except asyncio.CancelledError:
                    pass
    
    async def _attempt_completion(self, request: ChatCompletionRequest, model: str) -> ChatCompletionResponse:
        """Attempt completion with retry logic for a specific model."""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Attempt {attempt + 1}/{self.max_retries} for model: {model}")
                
                async with httpx.AsyncClient() as client:
                    # Convert request to OpenRouter format
                    openrouter_request = {
                        "model": model,
                        "messages": [{"role": msg.role, "content": msg.content} for msg in request.messages],
                        "temperature": request.temperature,
                        "max_tokens": request.max_tokens,
                        "top_p": request.top_p,
                        "frequency_penalty": request.frequency_penalty,
                        "presence_penalty": request.presence_penalty,
                        "stop": request.stop,
                        "stream": request.stream,
                    }
                    
                    # Remove None values
                    openrouter_request = {k: v for k, v in openrouter_request.items() if v is not None}
                    
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=openrouter_request,
                        headers=self.headers,
                        timeout=self.timeout
                    )
                    
                    response.raise_for_status()
                    data = response.json()
                    
                    # Convert OpenRouter response to our format
                    return ChatCompletionResponse(
                        id=data.get("id", str(uuid.uuid4())),
                        object="chat.completion",
                        created=data.get("created", int(time.time())),
                        model=data.get("model", model),
                        choices=[
                            Choice(
                                index=choice["index"],
                                message=Message(
                                    role=choice["message"]["role"],
                                    content=choice["message"]["content"]
                                ),
                                finish_reason=choice.get("finish_reason")
                            )
                            for choice in data.get("choices", [])
                        ],
                        usage=Usage(
                            prompt_tokens=data.get("usage", {}).get("prompt_tokens", 0),
                            completion_tokens=data.get("usage", {}).get("completion_tokens", 0),
                            total_tokens=data.get("usage", {}).get("total_tokens", 0)
                        )
                    )
                    
            except httpx.TimeoutException as e:
                last_exception = e
                logger.warning(f"Timeout on attempt {attempt + 1} for model {model}: {str(e)}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(min(2 ** attempt, 5))  # Exponential backoff, max 5s
                    
            except httpx.HTTPStatusError as e:
                last_exception = e
                error_msg = f"HTTP {e.response.status_code}"
                try:
                    error_detail = e.response.json()
                    error_msg += f": {error_detail}"
                except:
                    error_msg += f": {e.response.text}"
                    
                logger.warning(f"HTTP error on attempt {attempt + 1} for model {model}: {error_msg}")
                
                # Don't retry on 4xx errors (client errors) except rate limits
                if 400 <= e.response.status_code < 500 and e.response.status_code != 429:
                    raise Exception(f"Client error for model {model}: {error_msg}")
                    
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(min(2 ** attempt, 5))
                    
            except Exception as e:
                last_exception = e
                logger.warning(f"Unexpected error on attempt {attempt + 1} for model {model}: {str(e)}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(min(2 ** attempt, 5))
        
        # If we get here, all retries failed
        raise Exception(f"All {self.max_retries} attempts failed for model {model}. Last error: {str(last_exception)}")


class EmbeddingService:
    """Service for handling embedding creation using either local models or API calls."""
    
    def __init__(self):
        self.embedding_type = config.EMBEDDING_TYPE
        self.model_name = config.EMBEDDING_MODEL
        self.base_url = config.EMBEDDING_BASE_URL
        self.api_key = config.EMBEDDING_API_KEY
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Initialize local model if using sentence-transformers
        self.local_model = None
        if self.embedding_type == "local":
            self._initialize_local_model()
    
    def _initialize_local_model(self):
        """Initialize the local sentence-transformers model."""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise Exception("sentence-transformers not available. Please install it with: pip install sentence-transformers")
        
        try:
            logger.info(f"Loading local embedding model: {self.model_name}")
            self.local_model = SentenceTransformer(self.model_name)
            logger.info(f"Successfully loaded local embedding model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load local model {self.model_name}: {str(e)}")
            raise Exception(f"Failed to load local model {self.model_name}: {str(e)}")
    
    async def create_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Create embeddings using either local model or API."""
        if self.embedding_type == "local":
            return await self._create_local_embeddings(request)
        else:
            return await self._create_api_embeddings(request)
    
    async def _create_local_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Create embeddings using local sentence-transformers model."""
        try:
            if self.local_model is None:
                raise Exception("Local model not initialized")
            
            # Handle both string and list inputs
            if isinstance(request.input, str):
                texts = [request.input]
            else:
                texts = request.input
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(texts)} text(s)")
            embeddings = self.local_model.encode(texts, convert_to_tensor=False)
            
            # Convert to list format if numpy array
            if hasattr(embeddings, 'tolist'):
                embeddings = embeddings.tolist()
            
            # Create response data
            embedding_data = []
            for i, embedding in enumerate(embeddings):
                embedding_data.append(
                    EmbeddingData(
                        object="embedding",
                        embedding=embedding,
                        index=i
                    )
                )
            
            # Estimate token usage (rough approximation)
            total_chars = sum(len(text) for text in texts)
            estimated_tokens = total_chars // 4  # Rough approximation: 4 chars per token
            
            return EmbeddingResponse(
                object="list",
                data=embedding_data,
                model=request.model or self.model_name,
                usage=Usage(
                    prompt_tokens=estimated_tokens,
                    completion_tokens=0,
                    total_tokens=estimated_tokens
                )
            )
            
        except Exception as e:
            logger.error(f"Error creating local embeddings: {str(e)}")
            raise Exception(f"Error creating local embeddings: {str(e)}")
    
    async def _create_api_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Create embeddings using external API (OpenAI, etc.)."""
        try:
            async with httpx.AsyncClient() as client:
                # Prepare the embedding request
                embedding_request = {
                    "model": request.model or self.model_name,
                    "input": request.input,
                    "encoding_format": request.encoding_format,
                    "dimensions": request.dimensions,
                    "user": request.user
                }
                
                # Remove None values
                embedding_request = {k: v for k, v in embedding_request.items() if v is not None}
                
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    json=embedding_request,
                    headers=self.headers,
                    timeout=60.0
                )
                
                response.raise_for_status()
                data = response.json()
                
                # Convert response to our format
                return EmbeddingResponse(
                    object="list",
                    data=[
                        EmbeddingData(
                            object="embedding",
                            embedding=item["embedding"],
                            index=item["index"]
                        )
                        for item in data.get("data", [])
                    ],
                    model=data.get("model", request.model or self.model_name),
                    usage=Usage(
                        prompt_tokens=data.get("usage", {}).get("prompt_tokens", 0),
                        completion_tokens=data.get("usage", {}).get("completion_tokens", 0),
                        total_tokens=data.get("usage", {}).get("total_tokens", 0)
                    )
                )
                
        except httpx.HTTPStatusError as e:
            logger.error(f"Embedding API error: {e.response.status_code} - {e.response.text}")
            raise Exception(f"Embedding API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Error calling embedding service: {str(e)}")
            raise Exception(f"Error calling embedding service: {str(e)}")


# Global service instances
openrouter_service = OpenRouterService()
embedding_service = EmbeddingService()

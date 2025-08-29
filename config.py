"""Configuration module for the chatbot API."""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Application configuration class."""
    
    # OpenRouter Configuration
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    
    # Default Chat Model Configuration
    DEFAULT_CHAT_MODEL: str = os.getenv("DEFAULT_CHAT_MODEL", "deepseek/deepseek-chat-v3.1:free")
    FALLBACK_CHAT_MODEL: str = os.getenv("FALLBACK_CHAT_MODEL", "openai/gpt-3.5-turbo")
    
    # Retry Configuration
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
    RETRY_TIMEOUT: float = float(os.getenv("RETRY_TIMEOUT", "30.0"))
    FAST_FALLBACK_TIMEOUT: float = float(os.getenv("FAST_FALLBACK_TIMEOUT", "10.0"))
    ENABLE_FALLBACK: bool = os.getenv("ENABLE_FALLBACK", "True").lower() == "true"
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    EMBEDDING_TYPE: str = os.getenv("EMBEDDING_TYPE", "api")  # "local" or "api"
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", "")
    EMBEDDING_BASE_URL: str = os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")
    
    # Server Configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # API Configuration
    API_KEY: Optional[str] = os.getenv("API_KEY")
    
    @classmethod
    def validate_config(cls) -> list[str]:
        """Validate required configuration and return list of missing items."""
        missing = []
        
        if not cls.OPENROUTER_API_KEY:
            missing.append("OPENROUTER_API_KEY")
            
        # Only require embedding API key for API-based embeddings
        if cls.EMBEDDING_TYPE == "api" and not cls.EMBEDDING_API_KEY:
            missing.append("EMBEDDING_API_KEY")
            
        return missing


# Global config instance
config = Config()

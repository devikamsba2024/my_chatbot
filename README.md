# Chatbot API

A Python-based chatbot API that provides OpenAI-compatible endpoints with OpenRouter integration for chat completions and configurable embedding services.

## Features

- **OpenAI-Compatible API**: Fully compatible with OpenAI's chat completions and embeddings API
- **OpenRouter Integration**: Routes chat completion requests to OpenRouter for access to multiple LLM providers
- **Concurrent Fallback**: Automatic fallback to secondary model if primary takes >10 seconds
- **Configurable Models**: Default and fallback models configurable via environment variables
- **Local Embeddings**: Support for sentence-transformers models without external API calls
- **Retry Logic**: Intelligent retry with exponential backoff for failed requests
- **Authentication**: Optional API key authentication
- **Error Handling**: Comprehensive error handling and logging
- **CORS Support**: Cross-origin resource sharing enabled
- **Health Checks**: Built-in health check endpoint

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Configuration**
   
   Copy `env_example.txt` to `.env` and configure your API keys:
   
   ```bash
   cp env_example.txt .env
   ```
   
   Edit `.env` with your actual API keys:
   ```
   # OpenRouter Configuration
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
   
   # Default and Fallback Models
   DEFAULT_CHAT_MODEL=deepseek/deepseek-chat-v3.1:free
   FALLBACK_CHAT_MODEL=openai/gpt-3.5-turbo
   
   # Fallback Configuration
   MAX_RETRIES=3
   RETRY_TIMEOUT=30.0
   FAST_FALLBACK_TIMEOUT=10.0
   ENABLE_FALLBACK=True
   
   # Embedding Configuration (Local)
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   EMBEDDING_TYPE=local
   
   # Server Configuration
   HOST=0.0.0.0
   PORT=8000
   DEBUG=False
   
   # Optional API Key
   API_KEY=your_api_key_here
   ```

3. **Run the Server**
   ```bash
   python main.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

## API Endpoints

### Chat Completions

**POST** `/v1/chat/completions`

Create a chat completion using OpenRouter. Fully compatible with OpenAI's chat completions API.

Example request:
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "model": "openai/gpt-3.5-turbo",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0.7,
    "max_tokens": 150
  }'
```

### Embeddings

**POST** `/v1/embeddings`

Create embeddings using the configured embedding service.

Example request:
```bash
curl -X POST "http://localhost:8000/v1/embeddings" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "model": "text-embedding-ada-002",
    "input": "The quick brown fox jumps over the lazy dog"
  }'
```

### Models

**GET** `/v1/models`

List available models.

### Health Check

**GET** `/health`

Check the health status of the API.

### Documentation

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Concurrent Fallback Mechanism

The API features an intelligent fallback system that ensures fast response times:

### How It Works

1. **Primary Request**: API starts request with your default model
2. **10-Second Monitor**: If primary model takes >10 seconds, fallback automatically starts
3. **Race to Complete**: Both models run concurrently, first to complete wins
4. **Automatic Cleanup**: Slower request is automatically cancelled

### Configuration Example

```env
DEFAULT_CHAT_MODEL=deepseek/deepseek-chat-v3.1:free    # Fast, free model
FALLBACK_CHAT_MODEL=openai/gpt-3.5-turbo              # Reliable backup
FAST_FALLBACK_TIMEOUT=10.0                            # Seconds before fallback
ENABLE_FALLBACK=True                                   # Enable/disable fallback
```

### Benefits

- **Reliability**: Never stuck waiting for a slow/failed model
- **Performance**: Always get the fastest response available
- **Cost Optimization**: Use free models as primary, paid as backup
- **Zero Latency**: Fallback starts immediately when needed

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENROUTER_API_KEY` | Your OpenRouter API key | Yes |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL | No (default: https://openrouter.ai/api/v1) |
| `DEFAULT_CHAT_MODEL` | Primary model for chat completions | No (default: deepseek/deepseek-chat-v3.1:free) |
| `FALLBACK_CHAT_MODEL` | Backup model for fallback | No (default: openai/gpt-3.5-turbo) |
| `MAX_RETRIES` | Number of retry attempts | No (default: 3) |
| `RETRY_TIMEOUT` | Timeout for individual requests (seconds) | No (default: 30.0) |
| `FAST_FALLBACK_TIMEOUT` | Seconds before triggering fallback | No (default: 10.0) |
| `ENABLE_FALLBACK` | Enable/disable fallback mechanism | No (default: True) |
| `EMBEDDING_MODEL` | Embedding model name | No (default: text-embedding-ada-002) |
| `EMBEDDING_TYPE` | "local" or "api" | No (default: api) |
| `EMBEDDING_API_KEY` | API key for embedding service | Conditional* |
| `EMBEDDING_BASE_URL` | Base URL for embedding service | No (default: https://api.openai.com/v1) |
| `HOST` | Server host | No (default: 0.0.0.0) |
| `PORT` | Server port | No (default: 8000) |
| `DEBUG` | Enable debug mode | No (default: False) |
| `API_KEY` | Optional API key for authentication | No |

*Required only if `EMBEDDING_TYPE=api`

## Usage with OpenAI Python Client

You can use this API as a drop-in replacement for OpenAI's API:

```python
import openai

client = openai.OpenAI(
    api_key="YOUR_API_KEY",
    base_url="http://localhost:8000/v1"
)

# Chat completion
response = client.chat.completions.create(
    model="openai/gpt-3.5-turbo",
    messages=[
        {"role": "user", "content": "Hello, how are you?"}
    ]
)

# Embeddings
embedding_response = client.embeddings.create(
    model="text-embedding-ada-002",
    input="Hello world"
)
```

## Error Handling

The API provides comprehensive error handling with appropriate HTTP status codes:

- `401`: Unauthorized (invalid API key)
- `400`: Bad Request (invalid request format)
- `500`: Internal Server Error
- `503`: Service Unavailable (missing configuration)

## Logging

The application uses Python's built-in logging module. Logs include:
- Request information
- Error details
- Configuration validation warnings

## Security

- Optional API key authentication
- CORS support for web applications
- Input validation using Pydantic models
- Secure headers for external API calls

## Development

### Project Structure

```
chatbot/
├── main.py              # FastAPI application
├── config.py            # Configuration management
├── models.py            # Pydantic models
├── services.py          # External API services
├── requirements.txt     # Python dependencies
├── env_example.txt      # Environment configuration example
└── README.md           # This file
```

### Adding New Features

1. Add new Pydantic models in `models.py`
2. Implement service logic in `services.py`
3. Add API endpoints in `main.py`
4. Update configuration in `config.py` if needed

## License

This project is open source and available under the MIT License.

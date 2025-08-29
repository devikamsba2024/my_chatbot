"""Test script for the chatbot API."""

import asyncio
import httpx
import json
from typing import Dict, Any


async def test_health_endpoint(base_url: str = "http://localhost:8000") -> Dict[str, Any]:
    """Test the health endpoint."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{base_url}/health")
        return {
            "status_code": response.status_code,
            "response": response.json() if response.status_code == 200 else response.text
        }


async def test_chat_completion(base_url: str = "http://localhost:8000", api_key: str = None) -> Dict[str, Any]:
    """Test the chat completion endpoint."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    payload = {
        "model": "deepseek/deepseek-chat-v3.1:free",
        "messages": [
            {"role": "user", "content": "Hello! Can you tell me a short joke?"}
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=30.0
            )
            return {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
        except Exception as e:
            return {
                "status_code": None,
                "error": str(e)
            }


async def test_embeddings(base_url: str = "http://localhost:8000", api_key: str = None) -> Dict[str, Any]:
    """Test the embeddings endpoint."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    payload = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "input": "Hello world, this is a test message for embedding."
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{base_url}/v1/embeddings",
                json=payload,
                headers=headers,
                timeout=30.0
            )
            return {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
        except Exception as e:
            return {
                "status_code": None,
                "error": str(e)
            }


async def test_models_endpoint(base_url: str = "http://localhost:8000", api_key: str = None) -> Dict[str, Any]:
    """Test the models endpoint."""
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{base_url}/v1/models", headers=headers)
            return {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
        except Exception as e:
            return {
                "status_code": None,
                "error": str(e)
            }


async def main():
    """Run all tests."""
    base_url = "http://localhost:8000"
    api_key = None  # Set this if you have API_KEY configured in your .env
    
    print("🚀 Testing Chatbot API")
    print("=" * 50)
    
    # Test health endpoint
    print("1. Testing Health Endpoint...")
    health_result = await test_health_endpoint(base_url)
    print(f"   Status: {health_result['status_code']}")
    if health_result['status_code'] == 200:
        print(f"   Response: {json.dumps(health_result['response'], indent=2)}")
    else:
        print(f"   Error: {health_result['response']}")
    print()
    
    # Test models endpoint
    print("2. Testing Models Endpoint...")
    models_result = await test_models_endpoint(base_url, api_key)
    print(f"   Status: {models_result['status_code']}")
    if models_result['status_code'] == 200:
        models = models_result['response']['data']
        print(f"   Available models: {len(models)}")
        for model in models[:3]:  # Show first 3 models
            print(f"     - {model['id']}")
    else:
        print(f"   Error: {models_result.get('response', models_result.get('error'))}")
    print()
    
    # Test chat completion (will likely fail without proper API keys)
    print("3. Testing Chat Completion Endpoint...")
    chat_result = await test_chat_completion(base_url, api_key)
    print(f"   Status: {chat_result['status_code']}")
    if chat_result['status_code'] == 200:
        response_content = chat_result['response']['choices'][0]['message']['content']
        print(f"   Response: {response_content}")
    else:
        print(f"   Error: {chat_result.get('response', chat_result.get('error'))}")
    print()
    
    # Test embeddings (will likely fail without proper API keys)
    print("4. Testing Embeddings Endpoint...")
    embed_result = await test_embeddings(base_url, api_key)
    print(f"   Status: {embed_result['status_code']}")
    if embed_result['status_code'] == 200:
        embedding_length = len(embed_result['response']['data'][0]['embedding'])
        print(f"   Embedding dimension: {embedding_length}")
    else:
        print(f"   Error: {embed_result.get('response', embed_result.get('error'))}")
    print()
    
    print("✅ Test completed!")
    print("\nNote: Chat completion and embedding tests will fail if you haven't configured")
    print("the OPENROUTER_API_KEY and EMBEDDING_API_KEY in your .env file.")


if __name__ == "__main__":
    asyncio.run(main())

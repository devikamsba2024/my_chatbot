#!/usr/bin/env python3
"""Example usage of the Chatbot API."""

import asyncio
import httpx
import json
from typing import List


class ChatbotClient:
    """Simple client for the Chatbot API."""
    
    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = None):
        self.base_url = base_url
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
    
    async def chat_completion(self, model: str, messages: List[dict], **kwargs) -> dict:
        """Create a chat completion."""
        payload = {
            "model": model,
            "messages": messages,
            **kwargs
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=self.headers,
                timeout=30.0
            )
            response.raise_for_status()
            return response.json()
    
    async def create_embedding(self, text: str, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> dict:
        """Create embeddings for text."""
        payload = {
            "model": model,
            "input": text
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/embeddings",
                json=payload,
                headers=self.headers,
                timeout=30.0
            )
            response.raise_for_status()
            return response.json()
    
    async def list_models(self) -> dict:
        """List available models."""
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/v1/models",
                headers=self.headers
            )
            response.raise_for_status()
            return response.json()


async def example_chat_completion():
    """Example: Chat completion with DeepSeek."""
    print("💬 Chat Completion Example")
    print("-" * 40)
    
    client = ChatbotClient()
    
    # Simple conversation
    messages = [
        {"role": "user", "content": "Explain quantum computing in simple terms"}
    ]
    
    response = await client.chat_completion(
        model="deepseek/deepseek-chat-v3.1:free",
        messages=messages,
        temperature=0.7,
        max_tokens=200
    )
    
    print(f"Model: {response['model']}")
    print(f"Response: {response['choices'][0]['message']['content']}")
    print(f"Tokens used: {response['usage']['total_tokens']}")
    print()


async def example_conversation():
    """Example: Multi-turn conversation."""
    print("🗣️  Multi-turn Conversation Example")
    print("-" * 40)
    
    client = ChatbotClient()
    
    # Multi-turn conversation
    messages = [
        {"role": "user", "content": "What's the capital of France?"},
    ]
    
    # First response
    response1 = await client.chat_completion(
        model="deepseek/deepseek-chat-v3.1:free",
        messages=messages
    )
    
    # Add assistant response to conversation
    messages.append(response1['choices'][0]['message'])
    
    # Follow-up question
    messages.append({"role": "user", "content": "What's the population of that city?"})
    
    response2 = await client.chat_completion(
        model="deepseek/deepseek-chat-v3.1:free",
        messages=messages
    )
    
    print("Conversation:")
    for i, msg in enumerate(messages):
        if msg['role'] == 'user':
            print(f"User: {msg['content']}")
        elif msg['role'] == 'assistant' and i < len(messages) - 1:  # Don't print the last assistant message twice
            print(f"Assistant: {msg['content']}")
    
    print(f"Assistant: {response2['choices'][0]['message']['content']}")
    print()


async def example_embeddings():
    """Example: Creating embeddings."""
    print("🔤 Embedding Example")
    print("-" * 40)
    
    client = ChatbotClient()
    
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "Natural language processing is a field of artificial intelligence",
        "Machine learning models can understand and generate text"
    ]
    
    embeddings = []
    for text in texts:
        response = await client.create_embedding(text)
        embedding = response['data'][0]['embedding']
        embeddings.append(embedding)
        print(f"Text: {text}")
        print(f"Embedding dimension: {len(embedding)}")
        print(f"First 5 values: {embedding[:5]}")
        print()
    
    # Calculate similarity between first two embeddings
    import numpy as np
    
    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    similarity = cosine_similarity(embeddings[0], embeddings[1])
    print(f"Similarity between text 1 and 2: {similarity:.4f}")
    print()


async def example_models():
    """Example: List available models."""
    print("📋 Available Models")
    print("-" * 40)
    
    client = ChatbotClient()
    
    response = await client.list_models()
    
    for model in response['data']:
        print(f"Model: {model['id']}")
        print(f"Owner: {model['owned_by']}")
        print()


async def main():
    """Run all examples."""
    print("🤖 Chatbot API Usage Examples")
    print("=" * 50)
    print()
    
    try:
        await example_models()
        await example_chat_completion()
        await example_conversation()
        await example_embeddings()
        
        print("✅ All examples completed successfully!")
        
    except httpx.ConnectError:
        print("❌ Error: Could not connect to the API server.")
        print("   Make sure the server is running with: python main.py")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())

#!/usr/bin/env python3
"""Test script for the concurrent fallback mechanism."""

import asyncio
import httpx
import time
from typing import Dict, Any


async def test_concurrent_fallback(base_url: str = "http://localhost:8000") -> Dict[str, Any]:
    """Test the concurrent fallback mechanism."""
    headers = {"Content-Type": "application/json"}
    
    # Test with a request that might trigger fallback
    payload = {
        "model": "deepseek/deepseek-chat-v3.1:free",  # Primary model
        "messages": [
            {"role": "user", "content": "Write a detailed explanation of quantum computing, including its principles, applications, and current challenges. Make this response comprehensive and technical."}
        ],
        "temperature": 0.7,
        "max_tokens": 500
    }
    
    start_time = time.time()
    
    async with httpx.AsyncClient() as client:
        try:
            print("🚀 Starting chat completion request...")
            print(f"Primary model: {payload['model']}")
            print(f"Request time: {time.strftime('%H:%M:%S')}")
            print("-" * 50)
            
            response = await client.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=60.0
            )
            
            end_time = time.time()
            duration = end_time - start_time
            
            if response.status_code == 200:
                data = response.json()
                model_used = data.get("model", "unknown")
                content = data["choices"][0]["message"]["content"]
                
                print(f"✅ Request completed successfully!")
                print(f"Duration: {duration:.2f} seconds")
                print(f"Model used: {model_used}")
                print(f"Response length: {len(content)} characters")
                print(f"Tokens used: {data.get('usage', {}).get('total_tokens', 'unknown')}")
                
                # Check if fallback was likely used based on timing
                if duration > 10:
                    print("🔄 Likely fallback was triggered due to timing")
                else:
                    print("⚡ Primary model responded quickly")
                
                print("\nFirst 200 characters of response:")
                print(f'"{content[:200]}..."')
                
                return {
                    "status": "success",
                    "duration": duration,
                    "model_used": model_used,
                    "response_length": len(content),
                    "fallback_triggered": duration > 10
                }
            else:
                print(f"❌ Request failed with status: {response.status_code}")
                print(f"Response: {response.text}")
                return {
                    "status": "failed",
                    "status_code": response.status_code,
                    "response": response.text
                }
                
        except Exception as e:
            end_time = time.time()
            duration = end_time - start_time
            print(f"❌ Request failed with exception: {str(e)}")
            print(f"Duration before failure: {duration:.2f} seconds")
            return {
                "status": "error",
                "error": str(e),
                "duration": duration
            }


async def test_multiple_requests():
    """Test multiple requests to see fallback behavior."""
    print("🧪 Testing Concurrent Fallback Mechanism")
    print("=" * 60)
    print()
    
    # Test 1: Normal request
    print("Test 1: Standard request")
    result1 = await test_concurrent_fallback()
    print()
    
    # Test 2: Request with no model specified (should use default)
    print("Test 2: Request with no model specified (uses default)")
    headers = {"Content-Type": "application/json"}
    payload = {
        "messages": [
            {"role": "user", "content": "What is the capital of Japan?"}
        ],
        "temperature": 0.7,
        "max_tokens": 50
    }
    
    start_time = time.time()
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                "http://localhost:8000/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=30.0
            )
            
            end_time = time.time()
            duration = end_time - start_time
            
            if response.status_code == 200:
                data = response.json()
                model_used = data.get("model", "unknown")
                content = data["choices"][0]["message"]["content"]
                
                print(f"✅ Default model test successful!")
                print(f"Duration: {duration:.2f} seconds")
                print(f"Model used: {model_used}")
                print(f"Response: {content}")
            else:
                print(f"❌ Default model test failed: {response.status_code}")
                
        except Exception as e:
            print(f"❌ Default model test error: {str(e)}")
    
    print()
    print("📊 Test Summary:")
    print("-" * 30)
    if result1.get("status") == "success":
        print(f"✅ Primary test: {result1['duration']:.2f}s using {result1['model_used']}")
        if result1.get("fallback_triggered"):
            print("🔄 Fallback mechanism was likely triggered")
        else:
            print("⚡ Primary model responded within timeout")
    else:
        print(f"❌ Primary test failed: {result1.get('error', 'Unknown error')}")


async def test_config_display():
    """Display current configuration."""
    print("⚙️  Current Configuration")
    print("-" * 30)
    
    # Read config from the running server
    async with httpx.AsyncClient() as client:
        try:
            # Test health endpoint first
            health_response = await client.get("http://localhost:8000/health")
            if health_response.status_code == 200:
                print("✅ Server is running")
                
                # Check models endpoint to see configuration
                models_response = await client.get("http://localhost:8000/v1/models")
                if models_response.status_code == 200:
                    data = models_response.json()
                    models = [model["id"] for model in data["data"]]
                    print(f"📋 Available models: {len(models)}")
                    for model in models[:3]:  # Show first 3
                        print(f"   - {model}")
                    if len(models) > 3:
                        print(f"   - ... and {len(models) - 3} more")
                else:
                    print("❌ Could not fetch models")
            else:
                print("❌ Server is not responding")
                
        except Exception as e:
            print(f"❌ Could not connect to server: {str(e)}")
            print("   Make sure the server is running with: python main.py")


if __name__ == "__main__":
    async def main():
        await test_config_display()
        print()
        await test_multiple_requests()
        
        print()
        print("🎯 How the fallback mechanism works:")
        print("1. Primary model starts immediately")
        print("2. If primary takes >10s, fallback model starts")
        print("3. First model to complete wins")
        print("4. Other model request is cancelled")
        print()
        print("Configure via .env:")
        print("- FAST_FALLBACK_TIMEOUT=10.0 (seconds before fallback)")
        print("- DEFAULT_CHAT_MODEL=deepseek/deepseek-chat-v3.1:free")
        print("- FALLBACK_CHAT_MODEL=openai/gpt-3.5-turbo")
        print("- ENABLE_FALLBACK=True")
    
    asyncio.run(main())

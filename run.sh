#!/bin/bash

# Chatbot API Startup Script

echo "🚀 Starting Chatbot API..."

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚠️  Warning: .env file not found!"
    echo "   Please copy env_example.txt to .env and configure your API keys:"
    echo "   cp env_example.txt .env"
    echo ""
fi

# Check if virtual environment should be used
if [ -d "venv" ]; then
    echo "📦 Activating virtual environment..."
    source venv/bin/activate
fi

# Install dependencies if requirements.txt is newer than the last install
if [ requirements.txt -nt .install_timestamp ] || [ ! -f .install_timestamp ]; then
    echo "📚 Installing/updating dependencies..."
    pip install -r requirements.txt
    touch .install_timestamp
fi

# Start the server
echo "🌟 Starting FastAPI server..."
echo "   API Documentation: http://localhost:8000/docs"
echo "   Health Check: http://localhost:8000/health"
echo "   Press Ctrl+C to stop"
echo ""

python main.py

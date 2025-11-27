#!/bin/bash
# Simple run script for the Retail Analytics Copilot

set -e

echo "=== Retail Analytics Copilot Setup ==="
echo ""

# Check if we're in the right directory
if [ ! -f "run_agent_hybrid.py" ]; then
    echo "Error: Please run this script from the project root directory"
    exit 1
fi

# Step 1: Check Python
echo "1. Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi
echo "   ✓ Python found: $(python3 --version)"

# Step 2: Install dependencies
echo ""
echo "2. Installing dependencies..."
if [ ! -d "venv" ]; then
    echo "   Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate
pip install -q -r requirements.txt
echo "   ✓ Dependencies installed"

# Step 3: Check database
echo ""
echo "3. Checking database..."
if [ ! -f "data/northwind.sqlite" ]; then
    echo "   Downloading database..."
    mkdir -p data
    curl -L -o data/northwind.sqlite \
        https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
    echo "   ✓ Database downloaded"
else
    echo "   ✓ Database exists"
fi

# Step 4: Check Ollama
echo ""
echo "4. Checking Ollama..."
if ! command -v ollama &> /dev/null; then
    echo "   ⚠ Warning: Ollama not found"
    echo "   Install from: https://ollama.com"
    echo "   Then run: ollama pull phi3.5:3.8b-mini-instruct-q4_K_M"
    USE_OLLAMA=false
else
    if ollama list | grep -q "phi3.5"; then
        echo "   ✓ Ollama model found"
        USE_OLLAMA=true
    else
        echo "   ⚠ Model not found. Run: ollama pull phi3.5:3.8b-mini-instruct-q4_K_M"
        USE_OLLAMA=false
    fi
fi

# Step 5: Run the agent
echo ""
echo "5. Running agent..."
echo "   Command: python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl"
echo ""

python run_agent_hybrid.py \
    --batch sample_questions_hybrid_eval.jsonl \
    --out outputs_hybrid.jsonl

echo ""
echo "=== Done! ==="
echo "Results saved to: outputs_hybrid.jsonl"
echo "View results: cat outputs_hybrid.jsonl | python3 -m json.tool"


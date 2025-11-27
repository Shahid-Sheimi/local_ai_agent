# Setup Instructions - Step by Step

## Quick Setup (Automated)

Run the automated setup script:
```bash
./run.sh
```

This will:
- Check Python installation
- Create virtual environment (optional)
- Install dependencies
- Download database if needed
- Check Ollama setup
- Run the agent

## Manual Setup (Step by Step)

### 1. Install Python Dependencies

```bash
# Navigate to project directory
cd /home/shahid-hussain/Documents/test

# Install packages
pip install -r requirements.txt
```

**Or use a virtual environment (recommended):**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install Ollama

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS:**
```bash
brew install ollama
```

**Windows:**
Download installer from https://ollama.com/download

### 3. Start Ollama and Pull Model

```bash
# Start Ollama server (in one terminal)
ollama serve

# In another terminal, pull the model
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

**Note:** Keep `ollama serve` running while using the agent.

### 4. Verify Database

```bash
# Check if database exists
ls data/northwind.sqlite

# If missing, download it:
mkdir -p data
curl -L -o data/northwind.sqlite \
  https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

### 5. Run the Agent

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl
```

## What to Expect

### Successful Run Output:
```
Setting up LLM...
LLM configured successfully
Initializing agent...
Agent initialized
Processing questions from sample_questions_hybrid_eval.jsonl...

[1] Processing: rag_policy_beverages_return_days
Question: According to the product policy, what is the return window (days) for unopened Beverages? Return an integer.
Answer: 14
Confidence: 0.85

[2] Processing: hybrid_top_category_qty_summer_1997
...

Writing results to outputs_hybrid.jsonl...
Completed! Processed 6 questions.
```

### Output File Format:
```json
{"id":"rag_policy_beverages_return_days","final_answer":14,"sql":"","confidence":0.85,"explanation":"...","citations":["product_policy::chunk0"]}
{"id":"hybrid_top_category_qty_summer_1997","final_answer":{"category":"Beverages","quantity":1234},"sql":"SELECT ...","confidence":0.78,"explanation":"...","citations":["Orders","Order Details","Products","marketing_calendar::chunk0"]}
...
```

## Troubleshooting

### Problem: "ModuleNotFoundError: No module named 'dspy'"

**Solution:**
```bash
pip install -r requirements.txt
```

### Problem: "Could not connect to Ollama"

**Solutions:**
1. Make sure Ollama is running: `ollama serve`
2. Check if it's accessible: `curl http://localhost:11434/api/tags`
3. Verify model is installed: `ollama list`

### Problem: "Database not found"

**Solution:**
```bash
mkdir -p data
curl -L -o data/northwind.sqlite \
  https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

### Problem: Agent runs but gives errors

The agent has fallback mechanisms. Even if Ollama fails, it will:
- Use heuristic-based routing
- Use template-based SQL generation
- Still produce answers (with lower confidence)

Check the output file - it should contain results even if some steps failed.

### Problem: Slow performance

- First run is slower (model initialization)
- Without GPU, expect 5-30 seconds per question
- Consider running optimization: `python agent/optimize_router.py` (one-time, improves routing)

## Testing Individual Components

### Test Database Connection:
```bash
python3 -c "from agent.tools.sqlite_tool import SQLiteTool; tool = SQLiteTool('data/northwind.sqlite'); print('✓ Database OK')"
```

### Test Document Retrieval:
```bash
python3 -c "from agent.rag.retrieval import TFIDFRetriever; r = TFIDFRetriever('docs'); chunks = r.retrieve('beverages return policy', 3); print(f'✓ Retrieved {len(chunks)} chunks')"
```

### Test Ollama Connection:
```bash
ollama run phi3.5:3.8b-mini-instruct-q4_K_M "Hello"
```

## Next Steps

1. **Review Results**: Check `outputs_hybrid.jsonl`
2. **View Trace** (if used): `cat trace.log`
3. **Optimize Router** (optional): `python agent/optimize_router.py`
4. **Add Custom Questions**: Edit `sample_questions_hybrid_eval.jsonl`

## System Requirements

- **Python**: 3.8+
- **RAM**: 16GB recommended (8GB minimum)
- **Disk**: ~5GB free (for model + database)
- **OS**: Linux, macOS, or Windows
- **Network**: Required only for initial setup (downloading model/database)


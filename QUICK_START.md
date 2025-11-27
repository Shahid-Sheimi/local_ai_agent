# Quick Start Guide

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Internet connection (for initial setup only)

## Step 1: Install Dependencies

```bash
# Navigate to the project directory
cd /home/shahid-hussain/Documents/test

# Install Python packages
pip install -r requirements.txt
```

If you encounter permission issues, use:
```bash
pip install --user -r requirements.txt
```

## Step 2: Setup Ollama (Local LLM)

### Install Ollama

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS:**
```bash
brew install ollama
```

**Windows:**
Download from https://ollama.com/download

### Pull the Required Model

```bash
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

This will download the Phi-3.5 model (~2.3GB). Make sure Ollama is running:
```bash
ollama serve
```

(Keep this terminal open, or run it in the background)

## Step 3: Verify Database

The database should already be in `data/northwind.sqlite`. If it's missing:

```bash
mkdir -p data
curl -L -o data/northwind.sqlite \
  https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

## Step 4: Verify Documents

Check that all 4 document files exist:
```bash
ls docs/*.md
```

You should see:
- `docs/marketing_calendar.md`
- `docs/kpi_definitions.md`
- `docs/catalog.md`
- `docs/product_policy.md`

## Step 5: Run the Agent

### Basic Run

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl
```

### With Trace Logging (Optional)

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl \
  --trace-file trace.log
```

## Step 6: Check Results

After running, check the output:
```bash
cat outputs_hybrid.jsonl
```

Or view formatted:
```bash
python -m json.tool outputs_hybrid.jsonl
```

## Troubleshooting

### Issue: "Could not connect to Ollama"

**Solution:**
1. Make sure Ollama is running: `ollama serve`
2. Check if model is installed: `ollama list`
3. If model is missing: `ollama pull phi3.5:3.8b-mini-instruct-q4_K_M`

### Issue: "Database not found"

**Solution:**
```bash
mkdir -p data
curl -L -o data/northwind.sqlite \
  https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

### Issue: "Module not found" errors

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: Agent runs but produces errors

The agent has fallback mechanisms. If Ollama fails, it will use heuristic-based approaches. Check the output - it should still produce answers, though with lower confidence.

## Optional: Run DSPy Optimization

To optimize the Router module (improves routing accuracy):

```bash
python agent/optimize_router.py
```

This will:
1. Evaluate baseline router performance
2. Optimize using MIPRO/BootstrapFewShot
3. Show before/after metrics

**Note:** This requires Ollama to be running and may take a few minutes.

## Expected Output

Each line in `outputs_hybrid.jsonl` will look like:

```json
{
  "id": "rag_policy_beverages_return_days",
  "final_answer": 14,
  "sql": "",
  "confidence": 0.85,
  "explanation": "According to product policy, unopened beverages have a 14-day return window.",
  "citations": ["product_policy::chunk0"]
}
```

## Performance Notes

- **First run**: May be slower as models initialize
- **Subsequent runs**: Faster due to caching
- **Without Ollama**: Falls back to heuristics (lower accuracy but still functional)
- **Processing time**: ~5-30 seconds per question depending on complexity

## Next Steps

- Review `outputs_hybrid.jsonl` for results
- Check `trace.log` (if created) for detailed execution trace
- Modify questions in `sample_questions_hybrid_eval.jsonl` to test custom queries

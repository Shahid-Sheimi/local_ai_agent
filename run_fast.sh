#!/bin/bash
# Fast mode - uses heuristics instead of slow LLM calls

echo "Running in FAST mode (heuristics only, no LLM calls)..."
echo "This will be faster but may have lower accuracy."
echo ""

# Set environment variable to skip LLM
export DSPY_SKIP_LLM=1

python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl

echo ""
echo "Done! Check outputs_hybrid.jsonl for results."


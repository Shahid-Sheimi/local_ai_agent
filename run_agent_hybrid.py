"""Main entrypoint for the retail analytics copilot."""
import json
import click
from pathlib import Path
import dspy
from agent.graph_hybrid import HybridAgent


def setup_llm():
    """Setup local LLM via Ollama."""
    try:
        # Try Ollama first with timeout
        import os
        # Set timeout for Ollama requests (30 seconds)
        os.environ.setdefault('OLLAMA_TIMEOUT', '30')
        
        lm = dspy.LM(model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M")
        
        # Test connection with a quick call
        try:
            test_result = lm("test", max_tokens=5)
            print("✓ LLM connection verified")
        except Exception as test_e:
            print(f"⚠ LLM connection test failed: {test_e}")
            print("⚠ Will use fallback heuristics (slower but functional)")
            return None
        
        return lm
    except Exception as e:
        print(f"Warning: Could not connect to Ollama: {e}")
        print("Using fallback mode - will use heuristics instead of LLM")
        return None


@click.command()
@click.option('--batch', required=True, type=click.Path(exists=True), help='Input JSONL file with questions')
@click.option('--out', required=True, type=click.Path(), help='Output JSONL file')
@click.option('--trace-file', type=click.Path(), help='Optional: Save trace logs to file')
def main(batch: str, out: str, trace_file: str = None):
    """Run the retail analytics copilot on a batch of questions."""
    # Setup paths
    batch_path = Path(batch)
    out_path = Path(out)
    
    # Ensure output directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup LLM
    print("Setting up LLM...")
    llm = setup_llm()
    
    if llm:
        dspy.configure(lm=llm)
        print("LLM configured successfully")
    else:
        print("Warning: Running without LLM - some features may not work")
    
    # Initialize agent
    print("Initializing agent...")
    db_path = Path(__file__).parent / "data" / "northwind.sqlite"
    docs_dir = Path(__file__).parent / "docs"
    
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    
    agent = HybridAgent(str(db_path), str(docs_dir), llm=llm)
    print("Agent initialized")
    
    # Process questions
    print(f"Processing questions from {batch_path}...")
    results = []
    
    with open(batch_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                question_data = json.loads(line)
                qid = question_data["id"]
                question = question_data["question"]
                format_hint = question_data["format_hint"]
                
                print(f"\n[{line_num}] Processing: {qid}")
                print(f"Question: {question}")
                
                # Process through agent
                result = agent.process(question, format_hint)
                
                # Build output
                output = {
                    "id": qid,
                    "final_answer": result["final_answer"],
                    "sql": result["sql"],
                    "confidence": round(result["confidence"], 2),
                    "explanation": result["explanation"],
                    "citations": result["citations"]
                }
                
                results.append(output)
                print(f"Answer: {result['final_answer']}")
                print(f"Confidence: {result['confidence']:.2f}")
                
                # Log trace if verbose (optional - can be enabled with --verbose flag)
                if result.get("trace"):
                    print(f"Trace: {' -> '.join(result['trace'][-3:])}")  # Show last 3 steps
                
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                import traceback
                traceback.print_exc()
                # Create error output
                output = {
                    "id": question_data.get("id", f"error_{line_num}"),
                    "final_answer": None,
                    "sql": "",
                    "confidence": 0.0,
                    "explanation": f"Error: {str(e)}",
                    "citations": []
                }
                results.append(output)
    
    # Write results
    print(f"\nWriting results to {out_path}...")
    with open(out_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    # Optionally save trace logs
    if trace_file:
        trace_path = Path(trace_file)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with open(trace_path, 'w') as f:
            for i, result in enumerate(results):
                if result.get("trace"):
                    f.write(f"=== Question {i+1}: {result['id']} ===\n")
                    f.write("\n".join(result["trace"]))
                    f.write("\n\n")
        print(f"Trace logs saved to {trace_path}")
    
    print(f"Completed! Processed {len(results)} questions.")


if __name__ == "__main__":
    main()


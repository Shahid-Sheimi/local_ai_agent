"""DSPy optimization script for Router module."""
import dspy
from agent.dspy_signatures import Router, RouterSignature


def create_training_set():
    """Create training examples for router optimization."""
    examples = [
        # RAG-only questions
        dspy.Example(question="According to the product policy, what is the return window for beverages?", route="rag").with_inputs("question"),
        dspy.Example(question="What does the marketing calendar say about Summer Beverages?", route="rag").with_inputs("question"),
        dspy.Example(question="Per the KPI definitions, how is AOV calculated?", route="rag").with_inputs("question"),
        dspy.Example(question="What is the return policy for perishables?", route="rag").with_inputs("question"),
        
        # SQL-only questions
        dspy.Example(question="List all products in the database.", route="sql").with_inputs("question"),
        dspy.Example(question="How many orders were placed in 1997?", route="sql").with_inputs("question"),
        dspy.Example(question="Show me all customers from USA.", route="sql").with_inputs("question"),
        
        # Hybrid questions
        dspy.Example(question="During Summer Beverages 1997, which category had highest sales?", route="hybrid").with_inputs("question"),
        dspy.Example(question="What was the AOV during Winter Classics 1997?", route="hybrid").with_inputs("question"),
        dspy.Example(question="Total revenue from Beverages during Summer Beverages 1997 dates.", route="hybrid").with_inputs("question"),
        dspy.Example(question="Top customer by gross margin in 1997 using the KPI definition.", route="hybrid").with_inputs("question"),
        dspy.Example(question="Which product category had the highest quantity during the Summer Beverages campaign?", route="hybrid").with_inputs("question"),
    ]
    return examples


def optimize_router(llm, num_iterations=5):
    """
    Optimize Router module using DSPy optimizer.
    
    Uses BootstrapFinetune or MIPRO if available, otherwise uses BootstrapFewShot.
    
    Args:
        llm: DSPy language model
        num_iterations: Number of optimization iterations
    
    Returns:
        Optimized Router module
    """
    # Configure DSPy
    dspy.configure(lm=llm)
    
    # Create training set
    trainset = create_training_set()
    
    # Initialize router
    router = Router()
    
    # Try to use MIPRO optimizer (more advanced)
    try:
        from dspy.teleprompt import MIPRO
        
        optimizer = MIPRO(
            metric=lambda example, pred, trace=None: 1.0 if pred.route == example.route else 0.0,
            num_candidates=10,
            init_temperature=1.0,
        )
        
        print(f"Using MIPRO optimizer with {len(trainset)} examples...")
        optimized_router = optimizer.compile(
            router,
            trainset=trainset,
            num_iterations=num_iterations
        )
    except ImportError:
        # Fallback to BootstrapFewShot
        from dspy.teleprompt import BootstrapFewShot
        
        optimizer = BootstrapFewShot(
            metric=lambda example, pred, trace=None: 1.0 if pred.route == example.route else 0.0,
        )
        
        print(f"Using BootstrapFewShot optimizer with {len(trainset)} examples...")
        optimized_router = optimizer.compile(
            router,
            trainset=trainset
        )
    
    print("Optimization complete!")
    return optimized_router


def evaluate_router(router, test_examples):
    """Evaluate router on test examples."""
    correct = 0
    total = len(test_examples)
    results = []
    
    for example in test_examples:
        pred = router.forward(example.question)
        is_correct = pred == example.route
        if is_correct:
            correct += 1
        results.append({
            "question": example.question[:50] + "...",
            "expected": example.route,
            "predicted": pred,
            "correct": is_correct
        })
    
    accuracy = correct / total if total > 0 else 0.0
    print(f"\nRouter accuracy: {accuracy:.2%} ({correct}/{total})")
    print("\nDetailed results:")
    for r in results:
        status = "✓" if r["correct"] else "✗"
        print(f"  {status} Expected: {r['expected']}, Predicted: {r['predicted']}")
    return accuracy


if __name__ == "__main__":
    # Setup LLM
    try:
        llm = dspy.LM(model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M")
    except Exception as e:
        print(f"Error setting up LLM: {e}")
        print("Please ensure Ollama is running with phi3.5 model")
        exit(1)
    
    # Create test set (separate from training)
    test_examples = [
        dspy.Example(question="What is the return policy for beverages?", route="rag").with_inputs("question"),
        dspy.Example(question="Top 3 products by revenue.", route="sql").with_inputs("question"),
        dspy.Example(question="AOV during Winter Classics 1997 campaign.", route="hybrid").with_inputs("question"),
        dspy.Example(question="According to the marketing calendar, what dates were Summer Beverages?", route="rag").with_inputs("question"),
        dspy.Example(question="List all customers.", route="sql").with_inputs("question"),
        dspy.Example(question="Revenue from Beverages during Summer Beverages 1997.", route="hybrid").with_inputs("question"),
    ]
    
    # Evaluate BEFORE optimization
    print("=" * 60)
    print("BEFORE OPTIMIZATION")
    print("=" * 60)
    baseline_router = Router()
    baseline_accuracy = evaluate_router(baseline_router, test_examples)
    
    # Optimize router
    print("\n" + "=" * 60)
    print("OPTIMIZING ROUTER")
    print("=" * 60)
    optimized_router = optimize_router(llm, num_iterations=5)
    
    # Evaluate AFTER optimization
    print("\n" + "=" * 60)
    print("AFTER OPTIMIZATION")
    print("=" * 60)
    optimized_accuracy = evaluate_router(optimized_router, test_examples)
    
    # Show improvement
    print("\n" + "=" * 60)
    print("METRIC DELTA")
    print("=" * 60)
    print(f"Before: {baseline_accuracy:.2%} ({baseline_accuracy * len(test_examples):.0f}/{len(test_examples)})")
    print(f"After:  {optimized_accuracy:.2%} ({optimized_accuracy * len(test_examples):.0f}/{len(test_examples)})")
    improvement = optimized_accuracy - baseline_accuracy
    print(f"Delta:  {improvement:+.2%} ({improvement * len(test_examples):+.0f} questions)")
    print("=" * 60)


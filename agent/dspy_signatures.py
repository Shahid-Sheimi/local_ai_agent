"""DSPy signatures and modules for the retail analytics copilot."""
import dspy
from typing import Literal, Optional
import json


class RouterSignature(dspy.Signature):
    """Route questions to appropriate handler."""
    question: str = dspy.InputField(desc="User question about retail analytics")
    route: Literal["rag", "sql", "hybrid"] = dspy.OutputField(desc="Route: 'rag' for doc-only, 'sql' for DB-only, 'hybrid' for both")


class PlannerSignature(dspy.Signature):
    """Extract constraints and planning information from question and context."""
    question: str = dspy.InputField(desc="User question")
    retrieved_context: str = dspy.InputField(desc="Retrieved document chunks")
    date_range: Optional[str] = dspy.OutputField(desc="Date range in format 'YYYY-MM-DD to YYYY-MM-DD' or None")
    kpi_formula: Optional[str] = dspy.OutputField(desc="KPI formula name (AOV, GrossMargin) or None")
    categories: Optional[str] = dspy.OutputField(desc="Comma-separated product categories or None")
    entities: Optional[str] = dspy.OutputField(desc="Other entities mentioned (customer names, product names, etc.) or None")


class NLToSQLSignature(dspy.Signature):
    """Generate SQL query from natural language question."""
    question: str = dspy.InputField(desc="User question")
    schema: str = dspy.InputField(desc="Database schema information")
    constraints: str = dspy.InputField(desc="Extracted constraints (dates, KPIs, categories)")
    sql_query: str = dspy.OutputField(desc="Valid SQLite query")


class SynthesizerSignature(dspy.Signature):
    """Synthesize final answer from SQL results and context."""
    question: str = dspy.InputField(desc="Original question")
    sql_results: str = dspy.InputField(desc="SQL query results as JSON")
    retrieved_context: str = dspy.InputField(desc="Retrieved document chunks")
    format_hint: str = dspy.InputField(desc="Expected output format")
    final_answer: str = dspy.OutputField(desc="Final answer matching format_hint")
    explanation: str = dspy.OutputField(desc="Brief explanation (1-2 sentences)")


class Router(dspy.Module):
    """Route questions to appropriate handler."""
    
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(RouterSignature)
        self._llm_available = True
    
    def __call__(self, question: str) -> str:
        """Route question (callable interface)."""
        return self.forward(question)
    
    def forward(self, question: str) -> str:
        """Route question."""
        # Try LLM, but use fast heuristics if it fails or is slow
        if self._llm_available:
            try:
                # Quick heuristic check first - if obvious, skip LLM
                question_lower = question.lower()
                if any(word in question_lower for word in ["policy", "return", "days", "according to"]):
                    return "rag"  # Fast path for obvious RAG questions
                
                # Try LLM for less obvious cases
                result = self.classify(question=question)
                route = result.route.lower()
                
                # Validate route
                if route in ["rag", "sql", "hybrid"]:
                    return route
            except Exception:
                # LLM failed or too slow, disable for future calls
                self._llm_available = False
                # Fall through to heuristics
        
        # Heuristic fallback (faster, always works)
        question_lower = question.lower()
        if any(word in question_lower for word in ["policy", "return", "days", "according to"]):
            return "rag"
        elif any(word in question_lower for word in ["top", "revenue", "total", "sum", "count"]):
            return "hybrid"
        else:
            return "hybrid"


class Planner(dspy.Module):
    """Extract constraints from question and context."""
    
    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(PlannerSignature)
    
    def __call__(self, question: str, retrieved_context: str) -> dict:
        """Callable interface."""
        return self.forward(question, retrieved_context)
    
    def forward(self, question: str, retrieved_context: str) -> dict:
        """Extract constraints."""
        result = self.extract(question=question, retrieved_context=retrieved_context)
        
        return {
            "date_range": result.date_range if result.date_range and result.date_range.lower() != "none" else None,
            "kpi_formula": result.kpi_formula if result.kpi_formula and result.kpi_formula.lower() != "none" else None,
            "categories": result.categories.split(",") if result.categories and result.categories.lower() != "none" else [],
            "entities": result.entities.split(",") if result.entities and result.entities.lower() != "none" else []
        }


class NLToSQL(dspy.Module):
    """Generate SQL from natural language."""
    
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(NLToSQLSignature)
    
    def __call__(self, question: str, schema: str, constraints: dict) -> str:
        """Callable interface."""
        return self.forward(question, schema, constraints)
    
    def forward(self, question: str, schema: str, constraints: dict) -> str:
        """Generate SQL query."""
        constraints_str = json.dumps(constraints, indent=2)
        result = self.generate(question=question, schema=schema, constraints=constraints_str)
        
        # Clean SQL query
        sql = result.sql_query.strip()
        # Remove markdown code blocks if present
        if sql.startswith("```"):
            sql = sql.split("```")[1]
            if sql.startswith("sql"):
                sql = sql[3:].strip()
        sql = sql.strip()
        
        return sql


class Synthesizer(dspy.Module):
    """Synthesize final answer."""
    
    def __init__(self):
        super().__init__()
        self.synthesize = dspy.ChainOfThought(SynthesizerSignature)
    
    def __call__(self, question: str, sql_results: list, retrieved_context: str, format_hint: str) -> dict:
        """Callable interface."""
        return self.forward(question, sql_results, retrieved_context, format_hint)
    
    def forward(self, question: str, sql_results: list, retrieved_context: str, format_hint: str) -> dict:
        """Synthesize answer."""
        sql_results_str = json.dumps(sql_results, indent=2) if sql_results else "[]"
        
        result = self.synthesize(
            question=question,
            sql_results=sql_results_str,
            retrieved_context=retrieved_context,
            format_hint=format_hint
        )
        
        # Parse final_answer based on format_hint
        try:
            final_answer = self._parse_answer(result.final_answer, format_hint)
        except:
            final_answer = result.final_answer
        
        return {
            "final_answer": final_answer,
            "explanation": result.explanation
        }
    
    def _parse_answer(self, answer_str: str, format_hint: str) -> any:
        """Parse answer string to match format_hint."""
        answer_str = answer_str.strip()
        
        # Remove markdown code blocks if present
        if answer_str.startswith("```"):
            answer_str = answer_str.split("```")[1]
            if "json" in answer_str.lower():
                answer_str = answer_str.split("\n", 1)[1] if "\n" in answer_str else answer_str
        
        if format_hint == "int":
            # Extract integer
            import re
            match = re.search(r'\d+', answer_str)
            return int(match.group()) if match else 0
        
        elif format_hint == "float":
            # Extract float
            import re
            match = re.search(r'\d+\.?\d*', answer_str)
            return round(float(match.group()), 2) if match else 0.0
        
        elif format_hint.startswith("{") and format_hint.endswith("}"):
            # Parse JSON object
            try:
                return json.loads(answer_str)
            except:
                # Try to extract from text
                import re
                # Look for key-value pairs
                result = {}
                for key in ["category", "quantity", "customer", "margin", "product", "revenue"]:
                    pattern = f'"{key}":\\s*"([^"]+)"|{key}:\\s*([^,}}]+)'
                    match = re.search(pattern, answer_str, re.IGNORECASE)
                    if match:
                        value = match.group(1) or match.group(2)
                        value = value.strip().strip('"').strip("'")
                        if key in ["quantity", "margin", "revenue"]:
                            try:
                                result[key] = float(value)
                            except:
                                result[key] = value
                        else:
                            result[key] = value
                return result
        
        elif format_hint.startswith("list[{"):
            # Parse list of objects
            try:
                return json.loads(answer_str)
            except:
                # Try to extract list items
                import re
                items = []
                # Look for multiple objects
                pattern = r'\{[^}]+\}'
                matches = re.findall(pattern, answer_str)
                for match in matches:
                    try:
                        items.append(json.loads(match))
                    except:
                        pass
                return items
        
        return answer_str


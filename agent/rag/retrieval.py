"""RAG retrieval system using TF-IDF."""
import re
from pathlib import Path
from typing import List, Dict, Tuple
from collections import Counter
import math


class Chunk:
    """Represents a document chunk."""
    
    def __init__(self, id: str, content: str, source: str, score: float = 0.0):
        self.id = id
        self.content = content
        self.source = source
        self.score = score
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'content': self.content,
            'source': self.source,
            'score': self.score
        }


class TFIDFRetriever:
    """TF-IDF based retriever for document chunks."""
    
    def __init__(self, docs_dir: str):
        """Initialize retriever with documents directory."""
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Chunk] = []
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.chunk_vectors: List[Dict[str, float]] = []
        
        self._load_documents()
        self._build_index()
    
    def _load_documents(self):
        """Load and chunk documents."""
        chunk_id = 0
        
        for doc_file in self.docs_dir.glob("*.md"):
            content = doc_file.read_text()
            source = doc_file.stem
            
            # Split into paragraphs
            paragraphs = re.split(r'\n\s*\n', content)
            
            for para in paragraphs:
                para = para.strip()
                if len(para) > 20:  # Skip very short paragraphs
                    chunk = Chunk(
                        id=f"{source}::chunk{chunk_id}",
                        content=para,
                        source=source
                    )
                    self.chunks.append(chunk)
                    chunk_id += 1
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        text = text.lower()
        # Remove punctuation and split
        text = re.sub(r'[^\w\s]', ' ', text)
        return [w for w in text.split() if len(w) > 2]
    
    def _build_index(self):
        """Build TF-IDF index."""
        # Build vocabulary
        all_tokens = []
        chunk_tokens = []
        
        for chunk in self.chunks:
            tokens = self._tokenize(chunk.content)
            chunk_tokens.append(tokens)
            all_tokens.extend(tokens)
        
        # Create vocabulary
        token_counts = Counter(all_tokens)
        self.vocab = {token: idx for idx, token in enumerate(token_counts.keys())}
        
        # Calculate IDF
        num_chunks = len(self.chunks)
        for token in self.vocab:
            doc_freq = sum(1 for tokens in chunk_tokens if token in tokens)
            self.idf[token] = math.log(num_chunks / (1 + doc_freq))
        
        # Build TF vectors for each chunk
        for tokens in chunk_tokens:
            tf = Counter(tokens)
            max_tf = max(tf.values()) if tf else 1
            
            vector = {}
            for token, count in tf.items():
                if token in self.vocab:
                    tf_score = count / max_tf
                    idf_score = self.idf.get(token, 0)
                    vector[token] = tf_score * idf_score
            
            self.chunk_vectors.append(vector)
    
    def _cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """Calculate cosine similarity between two vectors."""
        all_keys = set(vec1.keys()) | set(vec2.keys())
        
        dot_product = sum(vec1.get(k, 0) * vec2.get(k, 0) for k in all_keys)
        norm1 = math.sqrt(sum(v * v for v in vec1.values()))
        norm2 = math.sqrt(sum(v * v for v in vec2.values()))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Chunk]:
        """
        Retrieve top-k chunks for a query.
        
        Returns:
            List of Chunk objects with scores
        """
        # Build query vector
        query_tokens = self._tokenize(query)
        query_tf = Counter(query_tokens)
        max_tf = max(query_tf.values()) if query_tf else 1
        
        query_vector = {}
        for token, count in query_tf.items():
            if token in self.vocab:
                tf_score = count / max_tf
                idf_score = self.idf.get(token, 0)
                query_vector[token] = tf_score * idf_score
        
        # Calculate similarities
        scores = []
        for i, chunk_vec in enumerate(self.chunk_vectors):
            similarity = self._cosine_similarity(query_vector, chunk_vec)
            scores.append((similarity, i))
        
        # Sort by score and return top-k
        scores.sort(reverse=True)
        
        results = []
        for score, idx in scores[:top_k]:
            chunk = self.chunks[idx]
            chunk.score = score
            results.append(chunk)
        
        return results


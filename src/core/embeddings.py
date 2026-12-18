import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union, Tuple
import torch


class EmbeddingGenerator:
    """
    Generate embeddings using HuggingFace sentence transformers.
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize embedding generator.
        
        Args:
            model_name: HuggingFace model identifier
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def embed_texts(self, texts: Union[str, List[str]], 
                   batch_size: int = 32,
                   show_progress: bool = False,
                   normalize: bool = True) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: L2-normalize embeddings for cosine similarity
        
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        
        return embeddings
    
    def embed_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Embed a single text."""
        return self.embed_texts([text], normalize=normalize)[0]
    
    def similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
        
        Returns:
            Similarity score in [-1, 1]
        """
        embeddings = self.embed_texts([text1, text2], normalize=True)
        norm_prod = np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        if norm_prod == 0:
            return 0.0
        sim = np.dot(embeddings[0], embeddings[1]) / norm_prod
        return float(sim)
    
    def batch_similarity(self, text1: str, texts: List[str]) -> np.ndarray:
        """
        Compute cosine similarity between one text and multiple texts.
        
        Args:
            text1: Reference text
            texts: List of texts to compare
        
        Returns:
            Array of similarity scores
        """
        emb1 = self.embed_single(text1, normalize=True)
        embs2 = self.embed_texts(texts, normalize=True)
        
        norm1 = np.linalg.norm(emb1)
        if norm1 == 0:
            return np.zeros(len(texts), dtype=np.float32)
        emb1_norm = emb1 / norm1

        norms2 = np.linalg.norm(embs2, axis=1, keepdims=True)
        safe_norms2 = np.where(norms2 == 0, 1.0, norms2)
        embs2_norm = embs2 / safe_norms2
        
        similarities = np.dot(embs2_norm, emb1_norm)
        return similarities
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim
    
    def set_device(self, device: str = 'cpu'):
        """Set device for model (cpu or cuda)."""
        self.model.to(device)
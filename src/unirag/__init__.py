"""University RAG with version-aware evidence gating."""

from .gate import EvidenceGate
from .pipeline import RAGPipeline

__all__ = ["EvidenceGate", "RAGPipeline"]
__version__ = "0.1.0"


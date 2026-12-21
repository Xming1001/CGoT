"""BiLayer-R1 for TKGQA.

Run from the repository root with Python 3.10 or later.

    python -m bi_layer_agent.preflight --dataset cron --split test
    python -m unittest discover -s tests -t .
    python -m bi_layer_agent.eval --help

The graph and lexical engine use the standard library. For local neural rollouts
use PyTorch, transformers 4.56, accelerate and faiss-cpu. LoRA updates also
require peft. Online GRPO uses the external Temp-R1 verl package.
"""
from .schema import QueryEdge, TemporalFact, TimeSpan, TimelineConstraint, parse_span
from .bi_layer_graph import BiLayerEvidenceGraph
from .bi_layer_env import BiLayerEnv
from .readout import readout
from .hybrid_engine import HybridEngine, VocabGrounder

__all__ = ["BiLayerEvidenceGraph", "BiLayerEnv", "HybridEngine", "VocabGrounder", "readout",
           "QueryEdge", "TemporalFact", "TimeSpan", "TimelineConstraint", "parse_span"]

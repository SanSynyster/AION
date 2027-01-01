"""Optional local neural reranking contracts and providers."""

from aion.retrieval.reranking.candidate_pool import (
    CandidateComponentProvenance,
    CandidatePoolConfiguration,
    CandidatePoolDiagnostics,
    CandidatePoolResult,
    PoolCandidate,
    build_candidate_pool,
    component_rankings_from_results,
    sqlite_canonical_text_resolver,
)
from aion.retrieval.reranking.contracts import (
    PairScore,
    PairScoringRequest,
    RerankerConfiguration,
    RerankerModelIdentity,
    RerankerScoreSemantics,
    RerankingCandidate,
    RerankingResult,
    RuntimeExecutionIdentity,
)
from aion.retrieval.reranking.engine import (
    LearnedRankedCandidate,
    LearnedRerankingResult,
    RerankingEngineTiming,
    rerank_candidate_pool,
)
from aion.retrieval.reranking.score_store import PairScoreStore, StoredPairScore

__all__ = [
    "CandidateComponentProvenance",
    "CandidatePoolConfiguration",
    "CandidatePoolDiagnostics",
    "CandidatePoolResult",
    "LearnedRankedCandidate",
    "LearnedRerankingResult",
    "PairScore",
    "PairScoreStore",
    "PairScoringRequest",
    "PoolCandidate",
    "RerankerConfiguration",
    "RerankerModelIdentity",
    "RerankerScoreSemantics",
    "RerankingCandidate",
    "RerankingEngineTiming",
    "RerankingResult",
    "RuntimeExecutionIdentity",
    "StoredPairScore",
    "build_candidate_pool",
    "component_rankings_from_results",
    "rerank_candidate_pool",
    "sqlite_canonical_text_resolver",
]

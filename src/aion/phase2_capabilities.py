"""Typed Phase 2 capability configuration for ordinary research runtimes.

Serializable profile definitions contain existing research action contracts.
Live stores and providers are supplied separately by the application.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from aion.research_plans import (
    AdaptiveCorpusRetrievalInputs,
    CorpusRetrievalInputs,
    PrepareCorpusRetrievalInputs,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ProfileName = Literal["lexical", "fast", "hybrid", "quality", "adaptive"]
CapabilityStatus = Literal[
    "not_configured",
    "configured",
    "dependency_unavailable",
    "configuration_incompatible",
    "corpus_unavailable",
    "collection_unavailable",
    "index_missing",
    "index_stale",
    "preparation_available",
    "index_ready",
]


def _fingerprint(payload: object, prefix: str) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _profile_request_payload(profile: Phase2RetrievalProfile) -> dict[str, object]:
    if profile.retrieval_request is not None:
        request = profile.retrieval_request.model_dump(mode="json")
        # The planner supplies the query. Descriptor generations are mutable
        # execution state and are recorded in each action output instead.
        for key in (
            "query",
            "expected_index_identity",
            "dense_expected_index_identity",
        ):
            request.pop(key, None)
    else:
        assert profile.adaptive_request is not None
        request = profile.adaptive_request.model_dump(mode="json")
        adaptive = request["request"]
        assert isinstance(adaptive, dict)
        for key in (
            "request_id",
            "original_query",
            "requirement_set",
            "query_analysis",
            "expected_canonical_state_identity",
        ):
            adaptive.pop(key, None)
    return request


class Phase2RetrievalProfile(BaseModel):
    """One named preset assembled from existing typed action inputs.

    ``retrieval_request.query`` is a caller-supplied example/template value;
    G3 replaces it with the planner's exact query before action dispatch. For
    adaptive requests the complete AION-016 request is retained as a typed
    policy/resource template and G3 constructs its query-bound request.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: ProfileName
    profile_id: NonEmpty
    corpus_identity: NonEmpty
    retrieval_request: CorpusRetrievalInputs | None = None
    adaptive_request: AdaptiveCorpusRetrievalInputs | None = None
    preparation: PrepareCorpusRetrievalInputs | None = None
    reranker_configuration_identity: NonEmpty | None = None

    @model_validator(mode="after")
    def profile_contract_matches(self) -> Phase2RetrievalProfile:
        if self.name == "adaptive":
            if self.adaptive_request is None or self.retrieval_request is not None:
                raise ValueError("adaptive profile requires only adaptive_request")
            if self.adaptive_request.request.caller_initial_strategy == "automatic":
                raise ValueError(
                    "adaptive profile requires an explicit initial retrieval strategy"
                )
            if self.preparation is not None and (
                self.preparation.collection_id
                != self.adaptive_request.request.collection_id
            ):
                raise ValueError("adaptive preparation collection differs from request")
            return self
        if self.retrieval_request is None or self.adaptive_request is not None:
            raise ValueError("non-adaptive profile requires retrieval_request")
        request = self.retrieval_request
        if request.profile != self.name:
            raise ValueError("profile label differs from retrieval request profile")
        if not isinstance(request.retrieval_configuration_id, str):
            raise TypeError(
                "profile request cannot contain unresolved output references"
            )
        if request.dense_configuration_id is not None and not isinstance(
            request.dense_configuration_id, str
        ):
            raise TypeError(
                "profile request cannot contain unresolved output references"
            )
        if self.preparation is not None and (
            self.preparation.collection_id != request.collection_id
        ):
            raise ValueError("preparation collection differs from retrieval request")
        if request.rerank_candidates and self.reranker_configuration_identity is None:
            raise ValueError(
                "reranking profile requires a reranker configuration identity"
            )
        if self.name == "quality" and (
            request.candidate_pool is None
            or request.context_expansion is None
            or request.context_selection is None
        ):
            raise ValueError("quality profile requires pool and context configuration")
        if self.name == "quality" and not request.rerank_candidates:
            raise ValueError(
                "quality profile requires an explicitly configured reranker"
            )
        if self.preparation is not None:
            expected_mode = {
                "lexical": "sparse",
                "fast": "dense",
                "hybrid": "hybrid",
                "quality": request.retrieval_mode,
            }[self.name]
            if self.preparation.retrieval_mode != expected_mode:
                raise ValueError("preparation mode differs from profile retrieval mode")
        if request.retrieval_mode in {"dense", "hybrid"} and (
            self.preparation is None or self.preparation.embedding_space is None
        ):
            raise ValueError(
                "dense profiles require an embedding-space preparation configuration"
            )
        return self

    @property
    def configuration_identity(self) -> str:
        payload = {
            "name": self.name,
            "profile_id": self.profile_id,
            "corpus_identity": self.corpus_identity,
            "request": _profile_request_payload(self),
            "preparation": (
                self.preparation.model_dump(mode="json")
                if self.preparation is not None
                else None
            ),
            "reranker_configuration_identity": self.reranker_configuration_identity,
        }
        return _fingerprint(payload, "aion-phase2-profile-v1")

    def request_for_query(self, query: str) -> CorpusRetrievalInputs:
        """Bind an ordinary planner query to this existing retrieval contract."""
        if self.retrieval_request is None:
            raise ValueError("adaptive profiles use AdaptiveRetrievalRequest")
        return CorpusRetrievalInputs.model_validate(
            self.retrieval_request.model_dump(mode="python") | {"query": query}
        )


class Phase2ResearchConfiguration(BaseModel):
    """Serializable application profile catalogue; contains no live clients."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    configuration_id: NonEmpty
    corpus_identity: NonEmpty
    operation_store_identity: NonEmpty | None = None
    profiles: tuple[Phase2RetrievalProfile, ...] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def profiles_are_unique_and_bound(self) -> Phase2ResearchConfiguration:
        names = [item.name for item in self.profiles]
        identities = [item.profile_id for item in self.profiles]
        if len(set(names)) != len(names) or len(set(identities)) != len(identities):
            raise ValueError("Phase 2 profile names and IDs must be unique")
        if any(item.corpus_identity != self.corpus_identity for item in self.profiles):
            raise ValueError("all profiles must bind the configured canonical corpus")
        return self

    @property
    def configuration_identity(self) -> str:
        payload = {
            "configuration_id": self.configuration_id,
            "corpus_identity": self.corpus_identity,
            "operation_store_identity": self.operation_store_identity,
            "profiles": [
                {
                    "name": item.name,
                    "profile_id": item.profile_id,
                    "configuration_identity": item.configuration_identity,
                }
                for item in sorted(self.profiles, key=lambda row: row.name)
            ],
        }
        return _fingerprint(payload, "aion-phase2-config-v1")

    def profile(self, profile_id: str) -> Phase2RetrievalProfile:
        for profile in self.profiles:
            if profile.profile_id == profile_id:
                return profile
        raise KeyError(f"unknown Phase 2 profile ID: {profile_id}")


class Phase2Capability(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    profile: ProfileName
    profile_id: NonEmpty
    profile_configuration_identity: NonEmpty
    status: CapabilityStatus
    executable: bool
    preparation_available: bool = False
    neural_reranking: bool = False
    reasons: tuple[NonEmpty, ...] = ()


class Phase2CapabilityProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    configuration_identity: NonEmpty
    corpus_configured: bool
    capabilities: tuple[Phase2Capability, ...]

    @property
    def available_profiles(self) -> tuple[str, ...]:
        return tuple(item.profile for item in self.capabilities if item.executable)


@dataclass(frozen=True)
class Phase2RuntimeDependencies:
    """Injected runtime-only objects; never serialized into a run or session."""

    corpus_identity: str
    corpus_store: object
    dense_index_manager: object | None = None
    embedding_provider: object | None = None
    reranker_provider: object | None = None

    def __post_init__(self) -> None:
        if not self.corpus_identity.strip():
            raise ValueError("corpus_identity must be nonempty")
        if (
            self.dense_index_manager is not None
            and self.dense_index_manager.store is not self.corpus_store
        ):
            raise ValueError("dense index manager must use the configured corpus")
        if self.embedding_provider is not None and self.dense_index_manager is not None:
            bound = self.dense_index_manager.embedding_provider
            if bound is not None and bound is not self.embedding_provider:
                raise ValueError(
                    "embedding provider differs from dense manager binding"
                )


@dataclass(frozen=True)
class ResolvedPhase2Runtime:
    """One profile selection plus its non-serializable injected dependencies."""

    configuration: Phase2ResearchConfiguration
    profile: Phase2RetrievalProfile | None
    capability: Phase2Capability | None
    dependencies: Phase2RuntimeDependencies | None

    @property
    def capability_projection(self) -> Phase2CapabilityProjection:
        resolver = Phase2CapabilityResolver(self.configuration, self.dependencies)
        return resolver.describe(
            profile_ids=(self.profile.profile_id,) if self.profile is not None else None
        )

    def production_runtime_kwargs(self) -> dict[str, object]:
        if self.dependencies is None:
            return {}
        result: dict[str, object] = {"corpus_store": self.dependencies.corpus_store}
        profiles = (
            (self.profile,) if self.profile is not None else self.configuration.profiles
        )
        needs_dense = any(
            (
                profile.retrieval_request is not None
                and profile.retrieval_request.retrieval_mode in {"dense", "hybrid"}
            )
            or (
                profile.adaptive_request is not None
                and any(
                    item.capability in {"dense", "hybrid"}
                    and item.status == "available"
                    for item in profile.adaptive_request.request.capabilities
                )
            )
            for profile in profiles
        )
        needs_reranker = any(
            profile.reranker_configuration_identity is not None
            or (
                profile.retrieval_request is not None
                and profile.retrieval_request.rerank_candidates
            )
            or (
                profile.adaptive_request is not None
                and any(
                    item.capability == "reranker" and item.status == "available"
                    for item in profile.adaptive_request.request.capabilities
                )
            )
            for profile in profiles
        )
        if needs_dense:
            if self.dependencies.dense_index_manager is not None:
                result["dense_index_manager"] = self.dependencies.dense_index_manager
            elif self.dependencies.embedding_provider is not None:
                result["embedding_provider"] = self.dependencies.embedding_provider
        if needs_reranker and self.dependencies.reranker_provider is not None:
            result["reranker_provider"] = self.dependencies.reranker_provider
        return result


class Phase2CapabilityResolver:
    """Read-only profile and index readiness checks; never prepares resources."""

    def __init__(
        self,
        configuration: Phase2ResearchConfiguration,
        dependencies: Phase2RuntimeDependencies | None,
    ) -> None:
        self.configuration = configuration
        self.dependencies = dependencies

    def resolve(
        self, profile_id: str, expected_configuration_identity: str | None = None
    ) -> ResolvedPhase2Runtime:
        profile = self.configuration.profile(profile_id)
        if (
            expected_configuration_identity is not None
            and expected_configuration_identity
            != self.configuration.configuration_identity
        ):
            raise ValueError("Phase 2 configuration fingerprint changed")
        capability = self._describe_profile(profile)
        return ResolvedPhase2Runtime(
            configuration=self.configuration,
            profile=profile,
            capability=capability,
            dependencies=self.dependencies,
        )

    def resolve_catalog(
        self, expected_configuration_identity: str | None = None
    ) -> ResolvedPhase2Runtime:
        """Bind an enabled catalogue before a planner selects one profile."""
        if (
            expected_configuration_identity is not None
            and expected_configuration_identity
            != self.configuration.configuration_identity
        ):
            raise ValueError("Phase 2 configuration fingerprint changed")
        return ResolvedPhase2Runtime(
            configuration=self.configuration,
            profile=None,
            capability=None,
            dependencies=self.dependencies,
        )

    def describe(
        self, *, profile_ids: tuple[str, ...] | None = None
    ) -> Phase2CapabilityProjection:
        profiles = self.configuration.profiles
        if profile_ids is not None:
            selected_ids = set(profile_ids)
            profiles = tuple(
                profile for profile in profiles if profile.profile_id in selected_ids
            )
        return Phase2CapabilityProjection(
            configuration_identity=self.configuration.configuration_identity,
            corpus_configured=self.dependencies is not None,
            capabilities=tuple(self._describe_profile(item) for item in profiles),
        )

    def _describe_profile(self, profile: Phase2RetrievalProfile) -> Phase2Capability:
        reasons: list[str] = []
        if self.dependencies is None:
            return Phase2Capability(
                profile=profile.name,
                profile_id=profile.profile_id,
                profile_configuration_identity=profile.configuration_identity,
                status="dependency_unavailable",
                executable=False,
                reasons=("canonical corpus runtime dependency is not configured",),
            )
        dependencies = self.dependencies
        if dependencies.corpus_identity != self.configuration.corpus_identity:
            return self._unavailable(
                profile,
                "configuration_incompatible",
                "injected corpus identity differs from configured corpus identity",
            )
        try:
            request = profile.retrieval_request
            collection_id = (
                request.collection_id
                if request is not None
                else profile.adaptive_request.request.collection_id  # type: ignore[union-attr]
            )
            dependencies.corpus_store.get_collection(collection_id)
        except Exception as error:  # noqa: BLE001 - project a typed unavailable status
            return self._unavailable(
                profile,
                "collection_unavailable",
                f"configured collection is unavailable ({type(error).__name__})",
            )

        request = profile.retrieval_request
        if request is None:
            adaptive = profile.adaptive_request
            assert adaptive is not None
            needs_dense = any(
                capability.capability in {"dense", "hybrid"}
                and capability.status == "available"
                for capability in adaptive.request.capabilities
            )
            needs_reranker = any(
                capability.capability == "reranker" and capability.status == "available"
                for capability in adaptive.request.capabilities
            )
        else:
            needs_dense = request.retrieval_mode in {"dense", "hybrid"}
            needs_reranker = request.rerank_candidates

        if needs_dense:
            manager = dependencies.dense_index_manager
            provider = dependencies.embedding_provider or getattr(
                manager, "embedding_provider", None
            )
            if manager is None and provider is None:
                return self._unavailable(
                    profile,
                    "dependency_unavailable",
                    "dense retrieval requires a compatible embedding provider and index manager",
                )
            preparation = profile.preparation
            expected_space = (
                preparation.embedding_space.identity
                if preparation is not None and preparation.embedding_space is not None
                else None
            )
            actual_space = getattr(getattr(provider, "space", None), "identity", None)
            if (
                provider is not None
                and expected_space is not None
                and actual_space != expected_space
            ):
                return self._unavailable(
                    profile,
                    "configuration_incompatible",
                    "embedding provider identity differs from configured embedding space",
                )
            if manager is not None:
                if manager.store is not dependencies.corpus_store:
                    return self._unavailable(
                        profile,
                        "configuration_incompatible",
                        "dense index manager uses a different canonical corpus",
                    )
                if provider is None:
                    return self._unavailable(
                        profile,
                        "dependency_unavailable",
                        "dense retrieval requires a query embedding provider",
                    )

        neural_reranking = False
        if needs_reranker:
            provider = dependencies.reranker_provider
            actual_identity = getattr(
                getattr(provider, "configuration", None),
                "configuration_identity",
                None,
            )
            if provider is None:
                return self._unavailable(
                    profile,
                    "dependency_unavailable",
                    "configured profile requires a neural reranker that is unavailable",
                )
            if (
                profile.reranker_configuration_identity is not None
                and actual_identity != profile.reranker_configuration_identity
            ):
                return self._unavailable(
                    profile,
                    "configuration_incompatible",
                    "reranker model/revision configuration identity differs",
                )
            neural_reranking = True

        freshness = self._index_freshness(profile)
        if freshness is not None:
            status, reason = freshness
            if status != "index_ready":
                can_prepare = profile.preparation is not None and (
                    profile.preparation.prepare_missing
                    if status == "index_missing"
                    else profile.preparation.refresh_stale
                )
                return Phase2Capability(
                    profile=profile.name,
                    profile_id=profile.profile_id,
                    profile_configuration_identity=profile.configuration_identity,
                    status="preparation_available" if can_prepare else status,
                    executable=False,
                    preparation_available=can_prepare,
                    neural_reranking=neural_reranking,
                    reasons=(reason,),
                )

        return Phase2Capability(
            profile=profile.name,
            profile_id=profile.profile_id,
            profile_configuration_identity=profile.configuration_identity,
            status="index_ready",
            executable=True,
            neural_reranking=neural_reranking,
            reasons=tuple(reasons),
        )

    def _index_freshness(
        self, profile: Phase2RetrievalProfile
    ) -> tuple[Literal["index_missing", "index_stale", "index_ready"], str] | None:
        request = profile.retrieval_request
        if request is None:
            adaptive = profile.adaptive_request
            assert adaptive is not None
            action = adaptive.request.caller_initial_strategy
            if action == "automatic":
                return None
            capability = adaptive.request.capability(action)
            if capability is None or capability.status != "available":
                return (
                    "index_missing",
                    f"adaptive initial {action} capability is not available",
                )
            store = self.dependencies.corpus_store  # type: ignore[union-attr]
            if action in {"sparse", "hybrid"}:
                sparse_id = (
                    capability.configuration_id
                    if action == "sparse"
                    else dict(capability.component_configuration_ids).get("sparse")
                )
                if sparse_id is None:
                    return "index_missing", "adaptive sparse index identity is missing"
                if sparse_id == "sqlite-fts5-bm25-literal-v1":
                    if store.lexical_index_identity() is None:
                        return (
                            "index_missing",
                            "adaptive legacy lexical index is missing",
                        )
                else:
                    try:
                        descriptor = store.get_index_descriptor(sparse_id)
                    except Exception as error:  # noqa: BLE001 - descriptor lookup only
                        return (
                            "index_missing",
                            f"adaptive lexical descriptor unavailable ({type(error).__name__})",
                        )
                    expected = capability.expected_index_identity
                    if expected is not None and expected != descriptor.index_identity:
                        return "index_stale", "adaptive lexical index identity differs"
                    if (
                        store.chunk_generation(
                            descriptor.configuration.chunking_configuration_id
                        )
                        != descriptor.built_generation
                    ):
                        return "index_stale", "adaptive lexical index is stale"
            if action in {"dense", "hybrid"}:
                dense_id = (
                    capability.configuration_id
                    if action == "dense"
                    else dict(capability.component_configuration_ids).get("dense")
                )
                manager = self.dependencies.dense_index_manager  # type: ignore[union-attr]
                if manager is None or dense_id is None:
                    return "index_missing", "adaptive dense index is unavailable"
                try:
                    descriptor = manager.get_descriptor(dense_id)
                except Exception as error:  # noqa: BLE001 - descriptor lookup only
                    return (
                        "index_missing",
                        f"adaptive dense descriptor unavailable ({type(error).__name__})",
                    )
                expected = capability.expected_index_identity
                if expected is not None and expected != descriptor.index_identity:
                    return "index_stale", "adaptive dense index identity differs"
                if (
                    manager.store.chunk_generation(
                        descriptor.configuration.chunking_configuration_id
                    )
                    != descriptor.built_chunk_generation
                    or manager.current_mapping_generation(dense_id)
                    != descriptor.built_mapping_generation
                ):
                    return "index_stale", "adaptive dense index is stale"
            return "index_ready", f"adaptive initial {action} indexes are fresh"
        store = self.dependencies.corpus_store  # type: ignore[union-attr]
        checks: list[tuple[bool, str]] = []
        if request.retrieval_mode in {"sparse", "hybrid"}:
            if request.retrieval_configuration_id == "sqlite-fts5-bm25-literal-v1":
                identity = store.lexical_index_identity()
                if identity is None:
                    return "index_missing", "legacy lexical index is unavailable"
                if request.expected_index_identity is not None and (
                    request.expected_index_identity != identity
                ):
                    return "index_stale", "configured lexical index identity differs"
                checks.append((True, "legacy lexical index is available"))
            else:
                try:
                    descriptor = store.get_index_descriptor(
                        request.retrieval_configuration_id
                    )
                except Exception as error:  # noqa: BLE001 - only descriptor lookup
                    return (
                        "index_missing",
                        f"lexical index descriptor unavailable ({type(error).__name__})",
                    )
                if request.expected_index_identity is not None and (
                    request.expected_index_identity != descriptor.index_identity
                ):
                    return (
                        "index_stale",
                        "configured lexical descriptor identity differs",
                    )
                if (
                    store.chunk_generation(
                        descriptor.configuration.chunking_configuration_id
                    )
                    != descriptor.built_generation
                ):
                    return "index_stale", "lexical index generation is stale"
                checks.append((True, "lexical index descriptor is fresh"))
        if request.retrieval_mode in {"dense", "hybrid"}:
            manager = self.dependencies.dense_index_manager  # type: ignore[union-attr]
            configuration_id = request.dense_configuration_id
            try:
                descriptor = manager.get_descriptor(configuration_id)
            except Exception as error:  # noqa: BLE001 - only descriptor lookup
                return (
                    "index_missing",
                    f"dense index descriptor unavailable ({type(error).__name__})",
                )
            if request.dense_expected_index_identity is not None and (
                request.dense_expected_index_identity != descriptor.index_identity
            ):
                return "index_stale", "configured dense descriptor identity differs"
            if (
                manager.store.chunk_generation(
                    descriptor.configuration.chunking_configuration_id
                )
                != descriptor.built_chunk_generation
            ):
                return "index_stale", "dense index chunk generation is stale"
            current_mapping_generation = manager.current_mapping_generation(
                configuration_id
            )
            if current_mapping_generation != descriptor.built_mapping_generation:
                return "index_stale", "dense index mapping generation is stale"
            checks.append((True, "dense index descriptor is fresh"))
        return "index_ready", "; ".join(reason for _, reason in checks)

    @staticmethod
    def _unavailable(
        profile: Phase2RetrievalProfile,
        status: Literal[
            "dependency_unavailable",
            "configuration_incompatible",
            "collection_unavailable",
            "corpus_unavailable",
        ],
        reason: str,
    ) -> Phase2Capability:
        return Phase2Capability(
            profile=profile.name,
            profile_id=profile.profile_id,
            profile_configuration_identity=profile.configuration_identity,
            status=status,
            executable=False,
            reasons=(reason,),
        )

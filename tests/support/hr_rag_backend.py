"""Synthetic RAG subprocess, run with the entitlement project's src on PYTHONPATH."""

import asyncio
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from app.demo_entitled_rag import DemoEmbedder, demo_issuer
from app.services.document_ingestion_service import AssetBinding
from app.services.elastic_vector_store_service import ActiveGeneration, EntitledSearchService
from app.vector_store.connection import ElasticsearchTransport
from helios.ingestion.entitlements import RawChunk, create_secured_chunks
from helios.policy.authorization import AuthorizationProjector
from helios.policy.compiler import MatchKeyEncoder, PolicyCompiler
from helios.policy.evaluator import PolicyEvaluator
from helios.policy.manifest import ManifestResource
from helios.policy.model import (
    AttributeBag,
    CanonicalPolicy,
    Leaf,
    NamespacedSet,
    Operator,
    Scope,
    SubjectFacts,
    default_registry,
)
from helios.vector_store.providers.elasticsearch import ElasticsearchReader, ElasticsearchWriter

_POLICIES = {
    "compensation": (
        "Compensation policy",
        "Employee compensation statements are issued in March.",
    ),
    "benefits": (
        "Benefits FAQ",
        "The standard dental benefits plan covers two cleanings annually.",
    ),
    "learning-development": ("Learning policy", "The annual training budget is 500 demo credits."),
    "payroll": ("Payroll FAQ", "Payroll closes at noon on the second Monday of each month."),
    "time-leave": ("Leave policy", "Submit a planned leave request at least five days in advance."),
    "performance-career": ("Performance guide", "Performance reviews take place in October."),
    "talent-acquisition": ("Recruiting guide", "The recruiting lead approves each requisition."),
    "employee-relations": (
        "Employee relations FAQ",
        "The employee relations team handles grievances.",
    ),
    "onboarding": (
        "Onboarding checklist",
        "New hires receive the onboarding checklist on day one.",
    ),
    "core-hr": ("Employee records FAQ", "Update your home address through employee self-service."),
    "workforce-planning": (
        "Workforce planning guide",
        "Teams review their headcount plans each quarter.",
    ),
    "workplace-safety": (
        "Workplace safety policy",
        "Report a safety incident through the incident portal.",
    ),
}
_ROLE = {"employee": "employee", "manager": "manager", "outside": "outside"}


def _facts(principal: str) -> SubjectFacts:
    attributes = AttributeBag(
        {"app_role": NamespacedSet({"HR": frozenset({_ROLE[principal]})})},
        frozenset({"app_role"}),
    )
    return SubjectFacts(principal, 1, attributes, ())


class _Guard:
    def __init__(self, generation: ActiveGeneration) -> None:
        self.generation = generation

    async def assert_current(self, generation: ActiveGeneration, facts: SubjectFacts) -> None:
        if generation != self.generation or facts != _facts(facts.subject_id):
            raise PermissionError("Synthetic active generation or principal changed")


def _matches(document: Any, query: Mapping[str, Any]) -> bool:
    kind, spec = next(iter(query.items()))
    if kind == "bool":
        return all(_matches(document, clause) for clause in spec.get("filter", [])) and sum(
            _matches(document, clause) for clause in spec.get("should", [])
        ) >= spec.get("minimum_should_match", 0)
    field = spec["field"] if kind == "exists" else next(iter(spec))
    value = document
    for part in field.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    if kind == "exists":
        return value is not None
    if kind == "term":
        return value == spec[field]
    if kind == "terms":
        return not set(value if isinstance(value, list) else [value]).isdisjoint(spec[field])
    if kind == "range":
        operator, bound = next(iter(spec[field].items()))
        if isinstance(value, str):
            value, bound = datetime.fromisoformat(value), datetime.fromisoformat(bound)
        if operator == "lte":
            return value <= bound
        if operator == "gt":
            return value > bound
    raise AssertionError(f"Unexpected fixture filter: {query}")


class _MemoryElastic:
    """Implement the adapter's filter subset for fixture requests, without a search engine."""

    def __init__(self) -> None:
        self.documents: dict[str, dict[str, Mapping[str, object]]] = {}

    async def create_private_index(self, *, index: str, mappings: Any, settings: Any) -> None:
        self.documents[index] = {}

    async def bulk_create(
        self, *, index: str, documents: Sequence[tuple[str, Mapping[str, object]]]
    ) -> list[dict[str, int]]:
        self.documents[index].update(documents)
        return [{"status": 201} for _ in documents]

    async def refresh(self, *, index: str) -> None:
        assert index in self.documents

    async def count(self, *, index: str) -> int:
        return len(self.documents[index])

    async def set_write_block(self, *, index: str, enabled: bool) -> None:
        assert enabled and index in self.documents

    async def search(self, *, alias: str, body: Any, **_options: Any) -> dict[str, object]:
        predicate = body["knn"]["filter"] if "knn" in body else body["query"]["bool"]["filter"][0]
        hits = [
            {"_index": alias, "_id": chunk_id, "_source": document}
            for chunk_id, document in self.documents[alias].items()
            if _matches(document, predicate)
        ]
        return {
            "timed_out": False,
            "_shards": {"failed": 0},
            "hits": {"hits": hits[: body["size"]]},
        }


class _RecordingReaderTransport:
    def __init__(self, transport: Any) -> None:
        self.transport = transport
        self.searches: list[dict[str, str]] = []
        self.predicates: list[Mapping[str, object]] = []

    async def search(
        self,
        *,
        alias: str,
        body: Any,
        headers: Mapping[str, str],
        allow_partial_search_results: bool,
    ) -> Mapping[str, object]:
        assert not allow_partial_search_results and headers["Authorization"].startswith("Bearer ")
        vector = "knn" in body
        self.searches.append({"alias": alias, "branch": "vector" if vector else "lexical"})
        self.predicates.append(
            body["knn"]["filter"] if vector else body["query"]["bool"]["filter"][0]
        )
        return await self.transport.search(
            alias=alias, body=body, headers=headers, allow_partial_search_results=False
        )


async def _retrieve(request: dict[str, Any], prefix: str, transport: Any) -> dict[str, object]:
    domain = request["domain"]
    docs = [(f"{domain}-policy", *_POLICIES[domain], ("employee", "manager"))]
    if domain == "compensation":
        docs.append(
            (
                "compensation-manager-guide",
                "Compensation manager guide",
                "MANAGER-ONLY-MERIT-MATRIX: managers use the compensation merit matrix "
                "during calibration.",
                ("manager",),
            )
        )

    registry = default_registry()
    compiler = PolicyCompiler(
        registry, MatchKeyEncoder(b"synthetic-fixture-key-material!!", key_version="k1")
    )
    embedder = DemoEmbedder()
    bindings = []
    chunks = []
    for doc_id, title, content, roles in docs:
        digest = hashlib.sha256(content.encode()).hexdigest()
        policy = CanonicalPolicy(
            domain=domain,
            cell=domain,
            policy_id=doc_id,
            revision=1,
            action="VIEW",
            purpose="hr-guidance",
            grant=Leaf("app_role", Operator.CONTAINS_ANY, roles, Scope.GLOBAL_SUBJECT, "HR"),
            denies=(),
            effective_start=datetime(2020, 1, 1, tzinfo=UTC),
            effective_end=datetime(2100, 1, 1, tzinfo=UTC),
            approved=True,
            source_acl_digest=digest,
        )
        resource = ManifestResource(
            domain=domain,
            document_id=doc_id,
            document_version="1",
            document_name=title,
            policy_id=doc_id,
            policy_revision=1,
            classification="TEST",
            source_id="synthetic",
            source_acl_digest=digest,
            purpose=policy.purpose,
        )
        binding = AssetBinding(UUID(int=1), doc_id, resource, policy, digest)
        bindings.append(binding)
        (embedding,) = await embedder.embed((f"{title} {content}",))
        chunk = RawChunk(
            doc_id + "-c1",
            content,
            embedding,
            section_ref="s1",
            keywords=(domain,),
            lineage={
                "source_id": str(binding.source_id),
                "asset_id": doc_id,
                "source_sha256": digest,
            },
        )
        chunks.extend(
            create_secured_chunks(
                compiled=compiler.compile(policy, vocab_epoch=1),
                chunks=(chunk,),
                generation=1,
                document_id=doc_id,
                document_version="1",
                document_name=title,
                embedding_version=embedder.version,
                effective_start=policy.effective_start,
                effective_end=policy.effective_end,
            )
        )

    generation = ActiveGeneration(1, "synthetic", 1, 1, tuple(bindings))
    writer = ElasticsearchWriter(
        transport=transport,
        index_prefix_by_cell={domain: prefix},
        embedding_dimensions=embedder.dimensions,
        replicas=0,
    )
    index = await writer.seal(await writer.stage(tuple(chunks)))
    recorder = _RecordingReaderTransport(transport)
    service = EntitledSearchService(
        compiler=compiler,
        projector=AuthorizationProjector(PolicyEvaluator(registry)),
        embedder=embedder,
        guard=_Guard(generation),
        reader=ElasticsearchReader(
            transport=recorder,
            alias_by_cell={domain: index},
            jwt_issuer=demo_issuer(),
            embedding_dimensions=embedder.dimensions,
        ),
    )
    batch = await service.search(generation, _facts(request["principal"]), request["question"])
    if recorder.predicates:
        assert len(recorder.predicates) == 2 and recorder.predicates[0] == recorder.predicates[1]
    return {
        "hits": [
            {
                "domain": domain,
                "document_id": hit.document_id,
                "document_version": hit.document_version,
                "chunk_id": hit.chunk_id,
                "title": hit.document_name,
                "section": hit.section_ref,
                "text": hit.content,
            }
            for hit in batch.hits
        ],
        "searches": recorder.searches,
    }


async def _run(request: dict[str, Any]) -> dict[str, object]:
    domain = request["domain"]
    if domain not in _POLICIES:
        raise ValueError("Unsupported synthetic HR domain")
    prefix = f"helios-demo-{domain}-{uuid4().hex}"
    if request["port"] is None:
        return await _retrieve(request, prefix, _MemoryElastic())

    from elasticsearch import AsyncElasticsearch

    port = int(request["port"])
    if not 1 <= port <= 65535:
        raise ValueError("Elasticsearch test port is invalid")
    async with AsyncElasticsearch(
        f"http://127.0.0.1:{port}", max_retries=0, request_timeout=10
    ) as client:
        transport = ElasticsearchTransport(client, index_prefix=prefix, strip_demo_headers=True)
        try:
            return await _retrieve(request, prefix, transport)
        finally:
            await client.options(ignore_status=404).indices.delete(index=f"{prefix}-g1")


if __name__ == "__main__":
    print(json.dumps(asyncio.run(_run(json.load(sys.stdin)))))

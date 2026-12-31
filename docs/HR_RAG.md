# Testing Helios with entitled HR search

The integration uses the planner and worker in this repository and the policy compiler,
authorization projector, generation guard, and Elasticsearch adapter in the sibling `helios`
checkout. `apps/hr_rag.py` supplies a read-only `search_hr_policies` tool. The host binds it to one
question and the authenticated caller's search callback. The tool takes no arguments, so a model
cannot supply an employee ID, role, index, or Elasticsearch query.

## Run the synthetic evaluation

Use a Python 3.12+ interpreter when running both projects. The test subprocess loads the RAG
project from its own source directory because both projects expose a Python package named `helios`.
Neither package needs to be installed into the other project's environment. By default the tests
look for a sibling checkout. Set `HELIOS_RAG_REPO` to use a different path.

```bash
source .venv/bin/activate
python -m pytest tests/e2e/test_hr_rag.py -rs
```

The suite uses synthetic policies, a manager guide, and FAQs. It runs both Elasticsearch request
builders and the real ACL projection, candidate filter construction, RRF fusion, and evidence
release checks against a fixture transport. Scripted models exercise the actual harness without
an API key. Cases cover twelve HR domains, a two-domain question, the same compensation request
from three principals, missing access, revocation between lookup and release, fabricated citations,
direct-answer bypass, and failure of one domain in a cross-domain lookup. The compensation test
also checks that the manager-only excerpt never reaches an unauthorized worker and that raw
excerpts stay out of other model requests.

To exercise the official Elasticsearch client and a real search engine, start a **disposable,
loopback-only Elasticsearch 8.x test node** and use an interpreter with the sibling project's
`elasticsearch[async]` integration dependency installed. The evaluation writes synthetic data
only, with a unique `helios-demo-*` index per lookup, then deletes that exact index. Use a dedicated
local node that allows the demo transport to connect without authentication.

```bash
HELIOS_RAG_PYTHON=/path/to/rag-env/bin/python \
HELIOS_RAG_TEST_ELASTIC_PORT=9200 \
python -m pytest tests/e2e/test_hr_rag.py -k entitled_hr_rag -rs
```

This loopback mode tests Elasticsearch mappings, indexing, BM25, vector search, and request
filters. Production acceptance requires a separate JWT/DLS test on the deployed version and
license with the ordinary restricted read identity. Use the RAG project's Elasticsearch security
runbook for that setup. The fixture transport gives no relevance or latency benchmark.

## Run the HR RAG smoke test with OpenAI

1. Activate the harness environment with `source .venv/bin/activate`. Use Python 3.12 or later
   for the sibling retrieval checkout. If it lives elsewhere, export `HELIOS_RAG_REPO` with its
   path.
2. Load `OPENAI_API_KEY` from your secret store into the shell. The API project needs credits
   and access to the selected models. This profile uses GPT-6.3 Astra for planning, verification,
   and synthesis, and GPT-6 Luna for worker attempts with Astra as the fallback.
   [OpenAI model catalog](https://developers.openai.com/api/docs/models)
3. From the harness checkout, select the models and run the smoke test. The `openai/responses/`
   prefix tells LiteLLM to send structured output and function calls through the OpenAI Responses
   API. [LiteLLM Responses routing](https://docs.litellm.ai/blog/gpt-6-2-instructions-caching-incident)

```bash
export HELIOS_PLANNER_MODEL=openai/responses/gpt-6.3-astra
export HELIOS_VERIFIER_MODEL="$HELIOS_PLANNER_MODEL"
export HELIOS_SYNTHESIZER_MODEL="$HELIOS_PLANNER_MODEL"
export HELIOS_WORKER_MODELS="[\"openai/responses/gpt-6-luna\",\"$HELIOS_PLANNER_MODEL\"]"

python -m pytest tests/e2e/test_hr_rag.py -m live -k test_openai_hr_rag -x -rs -s
```

The four cases check an employee's public compensation citation, a manager's additional
restricted citation, an unentitled caller's abstention, and citations spanning compensation
and dental benefits. Look for `4 passed`. The test prints each case's status and document IDs.
The fixtures use synthetic HR content and deterministic embeddings. OpenAI runs the planner,
worker, verifier and synthesizer.

To use the real Elasticsearch engine with the same synthetic corpus, set
`HELIOS_RAG_PYTHON` and `HELIOS_RAG_TEST_ELASTIC_PORT` as shown above and rerun the same command.
To isolate a provider or harness setup failure before testing retrieval, run the general live
smoke test with the same model settings.

```bash
python -m pytest tests/live/test_live.py -m live -k test_live_smoke -rs
```

If pytest skips, check the key, checkout path and `-m live`. A provider model-access error
calls for a model enabled for the API key's project. Check that project's quota and credits if
the provider returns an insufficient-quota error. If LiteLLM raises `No module named 'mcp'`
before the first request, install its optional `mcp` extra in the evaluation environment with
`python -m pip install 'litellm[mcp]'`, then rerun the test.

## Search layout and routing

Start with a versioned index and an exact read alias per HR domain and security cell, such as
`hr-compensation-us-active`. Resolve those aliases in the retrieval service. Query text names a
topic, while trusted identity and purpose select the cells that caller can use. Keep jurisdiction,
language, document type, effective dates, and policy metadata on each chunk. Make the chunk ID,
document version, and section reference stable enough to cite the exact source. Start with one
primary shard per small cell and review actual shard size and load before creating more. Domains
with the same trust boundary and very small corpora can share a physical index if the retrieval
and native DLS filters independently enforce their domain and cell. Keep sensitive compensation
and employee-relations cells separate when they have different access or operational boundaries.
[Elastic shard sizing](https://www.elastic.co/docs/deploy-manage/production-guidance/optimize-performance/size-shards)

The example uses a keyword router with twelve domain categories. It searches one domain for a
clear query and at most two in parallel for a cross-domain query. An unknown or broader request
asks the user to narrow the topic. For production, evaluate the router on real intents and synonyms
before replacing these rules with a classifier. Constrain any classifier to the domain taxonomy,
intersect its candidates with approved routes, and keep the clarification path.

Within each approved route, apply the same entitlement, publication, and validity predicates to
BM25 and inside `knn.filter`. Reuse the adapter's reciprocal rank fusion and keep candidate
windows small enough to meet latency targets. Native DLS is the independent enforcement layer.
Use exact-alias read-only roles and check that no additional role grants unrestricted index access.
[Elastic kNN pre-filtering](https://www.elastic.co/docs/solutions/search/vector/knn/filtered-knn-search)
[Elastic document-level security](https://www.elastic.co/docs/deploy-manage/users-roles/cluster-or-deployment-auth/controlling-access-at-document-field-level)

## Bind the existing retrieval service

Host the harness and the RAG backend in separate environments. In the existing RAG service,
authenticate the caller, resolve their current authoritative facts, and select the active
generation and `EntitledSearchService` for each allowed domain/cell. Call
`EntitledSearchService.search(generation, facts, question)` and map the admitted hits to the public
`Evidence` fields. Keep ACL keys, JWTs, embeddings, and registry internals in that service.

On the harness side, supply a callback backed by the authenticated retrieval client. The example
shows the expected response shape through `Evidence`. The transport and caller context belong to
the host application.

```python
from apps.hr_rag import Evidence, answer_hr_question


async def answer(question, authenticated_user, retrieval_client):
    async def search(domain, query):
        rows = await retrieval_client.search_as(authenticated_user, domain, query)
        return tuple(Evidence(**row) for row in rows)

    return await answer_hr_question(
        question, user_id=authenticated_user.id, search=search
    )
```

Each invocation has a private, in-memory harness session and exposes only the checked result to
the caller. The model chooses references. The host rejects invented references, requires evidence
for both routed domains on a two-domain question, and checks the selected excerpts again with
the entitlement-aware backend before release. The prototype returns extractive answers. It
does not approve paraphrased policy claims. Render quotations as text and use model providers
approved to process the admitted content.

At higher traffic, replace the second full search with a release-time check of the selected
document versions and chunks against the current caller epoch and active generation. Track
domain-routing accuracy and fan-out, entitled recall at K, citation precision, unsupported
answer and leakage rates, and retrieval and end-to-end p95 latency. Measure those against a
judged set that contains realistic policy questions, near-duplicate versions, and positive and
negative entitlement cases. Require zero unauthorized chunks at both the worker and response
boundaries before enabling restricted HR content.

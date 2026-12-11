# References

This document records the research papers, standards, and open-source projects referenced by `agentic-vault-prompt-router` (v0.3.0). All runtime code uses Python 3.10+ standard library only; entries below represent algorithmic inspirations, evaluation baselines, and security standards rather than runtime dependencies or copied code. Reported metrics from cited works are not claimed for this plugin.

## Calibration, Cascading, and Escalation Verification

| Source | Role | Repository mapping |
|---|---|---|
| [UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing (Kotte, arXiv:2605.18796)](https://arxiv.org/abs/2605.18796) | Adopted pattern (stdlib PAVA isotonic calibration & margin uncertainty) | `prompt_router/calibration.py` (`margin`, `fit_isotonic`, `calibrate_score`, `expected_calibration_error`), `prompt_router/evaluate.py` (`_eval_calibration_cascade`) |
| [Calibration-Aware Uncertainty Cascades for Efficient Heterogeneous Model Collaboration (Zhang et al., arXiv:2609.11446)](https://arxiv.org/abs/2609.11446) | Adopted pattern (post-hoc per-model reliability scale & cascade policy) | `prompt_router/calibration.py` (`reliability`, `should_escalate`, `arbitrate_cascade`), `prompt_router/router.py` (`_route`) |
| [Evaluating Escalation Signals for LLM Routing: Targets, Controls, and Five Ways to Fool Yourself (Pishehvar et al., arXiv:2610.07354)](https://arxiv.org/abs/2610.07354) | Evaluation control protocol (surface-difficulty baseline & headroom check) | `prompt_router/evaluate.py` (`_eval_calibration_cascade`), `eval/dataset.json` (`calibration_cascade`) |
| [A Unified Approach to Routing and Cascading for LLMs (Dekoninck et al., arXiv:2410.10347)](https://arxiv.org/abs/2410.10347) | Design background (unifying single-choice routing and sequential cascading) | `prompt_router/router.py` (`_route`) |
| [CP-Router: An Uncertainty-Aware Router Between LLM and LRM (arXiv:2505.19970)](https://arxiv.org/abs/2505.19970) | Design background (entropy and training-free uncertainty routing) | `prompt_router/calibration.py` (`normalized_entropy`) |
| [Agreement-Based Cascading for Efficient Inference (arXiv:2407.02348)](https://arxiv.org/abs/2407.02348) | Adopted pattern (explicit `[agreed]` / `[conflict]` cascade reporting) | `prompt_router/calibration.py` (`answers_agree`, `arbitrate_cascade`), `prompt_router/router.py` (`_route`) |

## Hybrid Tool Retrieval, Reranking, and Abstention

| Source | Role | Repository mapping |
|---|---|---|
| [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods (Cormack et al., SIGIR 2009, doi:10.1145/1571941.1572114)](https://doi.org/10.1145/1571941.1572114) | Adopted algorithm (BM25 + dense cosine RRF fusion) | `prompt_router/catalog.py` (`bm25_scores`, `reciprocal_rank_fusion`, `candidates`) |
| [Towards Trustworthy Reranking: A Simple yet Effective Abstention Mechanism (arXiv:2402.12997)](https://arxiv.org/abs/2402.12997) | Adopted pattern (black-box API reranker score cutoff & abstention) | `prompt_router/providers.py` (`rerank_scored`), `prompt_router/catalog.py` (`filter_reranked`), `prompt_router/router.py` (`_tools`) |
| [ScaleMCP: Dynamic and Auto-Synchronizing Model Context Protocol Tools for LLM Agents (arXiv:2505.06416)](https://arxiv.org/abs/2505.06416) | Adopted pattern (Tool Document Weighted Average multi-view tool embedding) | `prompt_router/catalog.py` (`entries_with_examples`, `document_vectors`), `prompt_router/index.py` |
| [Instinct-Reranker: From Ranking to Decisions in Retrieval (arXiv:2612.00868)](https://arxiv.org/abs/2612.00868) | Design background (distinguishing candidate ordering from keep/abstain thresholds) | `prompt_router/catalog.py` (`filter_reranked`), `prompt_router/router.py` (`_tools`) |
| [RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation (arXiv:2505.03275)](https://arxiv.org/abs/2505.03275) | Design background (external retrieval and top-k tool injection) | `prompt_router/catalog.py`, `prompt_router/router.py` (`_tool_result`) |
| [Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models (ToolRet, arXiv:2503.01763)](https://arxiv.org/abs/2503.01763) | Evaluation background (hybrid exact-slug and Korean/English tool retrieval testing) | `prompt_router/evaluate.py` (`_eval_tool_retrieval`), `eval/dataset.json` (`tool_retrieval`) |
| [MCP-Zero: Active Tool Discovery for Autonomous LLM Agents (arXiv:2506.01056)](https://arxiv.org/abs/2506.01056) | Design background (bounded on-demand tool discovery architecture) | `prompt_router/router.py` (`_tools`) |
| [Search Engines Never Say No: How Frozen Agents React When the Retrieval Tool Refuses (arXiv:2610.05348)](https://arxiv.org/abs/2610.05348) | Adopted pattern (explicit abstention guidance to prevent hallucinated tool calls) | `prompt_router/router.py` (`_tools`), `prompt_router/evaluate.py` (`_eval_tool_retrieval`) |
| [ai3inc/opentoolsearch](https://github.com/ai3inc/opentoolsearch) | Model family & retrieval reference (0.6B embed/rerank ecosystem) | `prompt_router/providers.py` (`EMBED`, `RERANK`), `prompt_router/catalog.py` |

## Verified Caching, Privacy Minimization, and Unicode Security

| Source | Role | Repository mapping |
|---|---|---|
| [vCache: Verified Semantic Prompt Caching (Schroeder et al., arXiv:2502.03771)](https://arxiv.org/abs/2502.03771) | Adopted pattern (opt-in local decision cache with per-entry error bound `delta`) | `prompt_router/cache.py` (`cache_get`, `cache_put`, `cache_record_feedback`), `prompt_router/router.py` |
| [Semantic Caches for LLM Web Services Leave Their Error Budget Unspent (Surplus, Cui et al., arXiv:2611.02498)](https://arxiv.org/abs/2611.02498) | Adopted pattern (realized error ledger & automatic eviction on error-budget breach) | `prompt_router/cache.py` (`cache_record_feedback`), `prompt_router/evaluate.py` (`_eval_verified_cache`) |
| [Minim: Privacy-Aware Minimal View for Agents via Trusted Local Sanitization (Zhang et al., arXiv:2606.13949)](https://arxiv.org/abs/2606.13949) | Adopted pattern (opt-in 3-tier local sanitization: keep / abstract PII / hard-block secrets) | `prompt_router/inputs.py` (`SECRET_HARD_BLOCK`, `_PII_REDACTORS`, `sanitize_excerpt_text`, `prepare`) |
| [PrivacyGuard: Device-Side PII Protection for Cloud-Based Mobile GUI Agents (arXiv:2610.16778)](https://arxiv.org/abs/2610.16778) | Design background (device-side PII redaction before remote calls) | `prompt_router/inputs.py` (`sanitize_excerpt_text`) |
| [Unicode Technical Standard #39: Unicode Security Mechanisms](https://www.unicode.org/reports/tr39/) | Adopted security baseline (`NFKC`, invisible `Cf`/BiDi/Tag character detection before scanning) | `prompt_router/inputs.py` (`has_stealth_unicode`, `normalize_for_scan`, `contains_private`) |
| [Defending Against Indirect Prompt Injection Attacks With Spotlighting (Hines et al., arXiv:2403.14720)](https://arxiv.org/abs/2403.14720) | Adopted security baseline (delimiter spoof rejection & data-only prompt framing) | `prompt_router/inputs.py` (`_DELIM_SPOOF`), `prompt_router/router.py` (`_choice`, `_tool_result`) |

## Open-Source Routing & Benchmark References

| Source | Role | Repository mapping |
|---|---|---|
| [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) | Architectural reference (signal pipeline, circuit breaker, structured telemetry) | `prompt_router/cache.py` (`circuit_*`, `record_telemetry`), `prompt_router/router.py` |
| [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter) | Evaluation reference (unified offline router benchmark structure) | `prompt_router/evaluate.py` |
| [aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router) | Design reference (lightweight local route matching & threshold calibration) | `prompt_router/calibration.py`, `prompt_router/inputs.py` |
| [lm-sys/RouteLLM (arXiv:2406.18665)](https://github.com/lm-sys/RouteLLM) · [paper](https://arxiv.org/abs/2406.18665) | Evaluation reference (strong/weak routing accuracy vs strong-model call rate) | `prompt_router/evaluate.py` (`_eval_calibration_cascade`) |
| [withmartian/routerbench (arXiv:2403.12031)](https://github.com/withmartian/routerbench) · [paper](https://arxiv.org/abs/2403.12031) | Evaluation reference (multi-model cost-quality evaluation framing) | `prompt_router/evaluate.py` (`_eval_calibration_cascade`) |
| [langchain-ai/langgraph-bigtool](https://github.com/langchain-ai/langgraph-bigtool) | Architectural reference (persistent tool catalog indexing & dynamic retrieval) | `prompt_router/catalog.py`, `prompt_router/index.py` |

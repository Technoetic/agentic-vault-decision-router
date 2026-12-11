# References

This document records the research papers, standards, and open-source projects referenced by `agentic-vault-decision-router` (v0.5.0, formerly `agentic-vault-prompt-router`). All runtime code uses Python 3.10+ standard library only; entries below represent algorithmic inspirations, evaluation baselines, and security standards rather than runtime dependencies or copied code. Reported metrics from cited works are not claimed for this plugin.

## Calibration, Cascading, and Escalation Verification

| Source | Role | Repository mapping |
|---|---|---|
| [UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing (Kotte, arXiv:2605.18796)](https://arxiv.org/abs/2605.18796) | Adopted pattern (stdlib PAVA isotonic calibration & margin uncertainty) | `decision_router/calibration.py` (`margin`, `fit_isotonic`, `calibrate_score`, `expected_calibration_error`), `decision_router/evaluate.py` (`_eval_calibration_cascade`) |
| [Calibration-Aware Uncertainty Cascades for Efficient Heterogeneous Model Collaboration (Zhang et al., arXiv:2609.11446)](https://arxiv.org/abs/2609.11446) | Adopted pattern (post-hoc per-model reliability scale & cascade policy) | `decision_router/calibration.py` (`reliability`, `should_escalate`, `arbitrate_cascade`), `decision_router/router.py` (`_route`) |
| [Evaluating Escalation Signals for LLM Routing: Targets, Controls, and Five Ways to Fool Yourself (Pishehvar et al., arXiv:2610.07354)](https://arxiv.org/abs/2610.07354) | Evaluation control protocol (surface-difficulty baseline & headroom check) | `decision_router/evaluate.py` (`_eval_calibration_cascade`), `eval/dataset.json` (`calibration_cascade`) |
| [A Unified Approach to Routing and Cascading for LLMs (Dekoninck et al., arXiv:2410.10347)](https://arxiv.org/abs/2410.10347) | Design background (unifying single-choice routing and sequential cascading) | `decision_router/router.py` (`_route`) |
| [CP-Router: An Uncertainty-Aware Router Between LLM and LRM (arXiv:2505.19970)](https://arxiv.org/abs/2505.19970) | Design background (entropy and training-free uncertainty routing) | `decision_router/calibration.py` (`normalized_entropy`) |
| [Agreement-Based Cascading for Efficient Inference (arXiv:2407.02348)](https://arxiv.org/abs/2407.02348) | Adopted pattern (explicit `[agreed]` / `[conflict]` cascade reporting) | `decision_router/calibration.py` (`answers_agree`, `arbitrate_cascade`), `decision_router/router.py` (`_route`) |
| [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance (Chen, Zaharia & Zou, arXiv:2305.05176)](https://arxiv.org/abs/2305.05176) | Adopted pattern (cheap-first model ladder, confidence-scored escalation, per-query cost budget) | `decision_router/calibration.py` (`escalation_thresholds`, `max_escalations`, `cost_budget`, `should_escalate`), `decision_router/router.py` (`_route` ladder) |
| [MetaLLM: Let the Language Models (Meta-LLM) Choose (Nguyen et al., arXiv:2407.10834)](https://arxiv.org/abs/2407.10834) | Adopted pattern (multi-armed bandit online model selection; cascade agreement as proxy reward) | `decision_router/bandit.py` (`Bandit`, `bandit_reward`), `decision_router/router.py` (`_route`) |
| [AutoMix: Automatically Mixing Language Models (Madaan et al., NeurIPS 2024, arXiv:2310.12963)](https://arxiv.org/abs/2310.12963) | Adopted pattern (meta-verification of noisy cascade signals: margin + entropy re-check on disagreement) | `decision_router/calibration.py` (`meta_score`, `arbitrate_cascade`), `decision_router/router.py` (`_route`) |
| [Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing (Ding et al., ICLR 2024, arXiv:2404.14618)](https://arxiv.org/abs/2404.14618) | Adopted pattern (quality dial: one runtime posture moving threshold and escalation budget together; quality-gap evaluation) | `decision_router/calibration.py` (`QUALITY_DIALS`), `decision_router/evaluate.py` (`_eval_quality_dial`) |

## Hybrid Tool Retrieval, Reranking, and Abstention

| Source | Role | Repository mapping |
|---|---|---|
| [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods (Cormack et al., SIGIR 2009, doi:10.1145/1571941.1572114)](https://doi.org/10.1145/1571941.1572114) | Adopted algorithm (BM25 + dense cosine RRF fusion) | `decision_router/catalog.py` (`bm25_scores`, `reciprocal_rank_fusion`, `candidates`) |
| [Towards Trustworthy Reranking: A Simple yet Effective Abstention Mechanism (arXiv:2402.12997)](https://arxiv.org/abs/2402.12997) | Adopted pattern (black-box API reranker score cutoff & abstention) | `decision_router/providers.py` (`rerank_scored`), `decision_router/catalog.py` (`filter_reranked`), `decision_router/router.py` (`_tools`) |
| [ScaleMCP: Dynamic and Auto-Synchronizing Model Context Protocol Tools for LLM Agents (arXiv:2505.06416)](https://arxiv.org/abs/2505.06416) | Adopted pattern (Tool Document Weighted Average multi-view tool embedding) | `decision_router/catalog.py` (`entries_with_examples`, `document_vectors`), `decision_router/index.py` |
| [Instinct-Reranker: From Ranking to Decisions in Retrieval (arXiv:2612.00868)](https://arxiv.org/abs/2612.00868) | Design background (distinguishing candidate ordering from keep/abstain thresholds) | `decision_router/catalog.py` (`filter_reranked`), `decision_router/router.py` (`_tools`) |
| [RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation (arXiv:2505.03275)](https://arxiv.org/abs/2505.03275) | Design background (external retrieval and top-k tool injection) | `decision_router/catalog.py`, `decision_router/router.py` (`_tool_result`) |
| [Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models (ToolRet, arXiv:2503.01763)](https://arxiv.org/abs/2503.01763) | Evaluation background (hybrid exact-slug and Korean/English tool retrieval testing) | `decision_router/evaluate.py` (`_eval_tool_retrieval`), `eval/dataset.json` (`tool_retrieval`) |
| [MCP-Zero: Active Tool Discovery for Autonomous LLM Agents (arXiv:2506.01056)](https://arxiv.org/abs/2506.01056) | Design background (bounded on-demand tool discovery architecture) | `decision_router/router.py` (`_tools`) |
| [Search Engines Never Say No: How Frozen Agents React When the Retrieval Tool Refuses (arXiv:2610.05348)](https://arxiv.org/abs/2610.05348) | Adopted pattern (explicit abstention guidance to prevent hallucinated tool calls) | `decision_router/router.py` (`_tools`), `decision_router/evaluate.py` (`_eval_tool_retrieval`) |
| [ai3inc/opentoolsearch](https://github.com/ai3inc/opentoolsearch) | Model family & retrieval reference (0.6B embed/rerank ecosystem) | `decision_router/providers.py` (`EMBED`, `RERANK`), `decision_router/catalog.py` |

## Verified Caching, Privacy Minimization, and Unicode Security

| Source | Role | Repository mapping |
|---|---|---|
| [vCache: Verified Semantic Prompt Caching (Schroeder et al., arXiv:2502.03771)](https://arxiv.org/abs/2502.03771) | Adopted pattern (opt-in local decision cache with per-entry error bound `delta`) | `decision_router/cache.py` (`cache_get`, `cache_put`, `cache_record_feedback`), `decision_router/router.py` |
| [Semantic Caches for LLM Web Services Leave Their Error Budget Unspent (Surplus, Cui et al., arXiv:2611.02498)](https://arxiv.org/abs/2611.02498) | Adopted pattern (realized error ledger & automatic eviction on error-budget breach) | `decision_router/cache.py` (`cache_record_feedback`), `decision_router/evaluate.py` (`_eval_verified_cache`) |
| [Minim: Privacy-Aware Minimal View for Agents via Trusted Local Sanitization (Zhang et al., arXiv:2606.13949)](https://arxiv.org/abs/2606.13949) | Adopted pattern (opt-in 3-tier local sanitization: keep / abstract PII / hard-block secrets) | `decision_router/inputs.py` (`SECRET_HARD_BLOCK`, `_PII_REDACTORS`, `sanitize_excerpt_text`, `prepare`) |
| [PrivacyGuard: Device-Side PII Protection for Cloud-Based Mobile GUI Agents (arXiv:2610.16778)](https://arxiv.org/abs/2610.16778) | Design background (device-side PII redaction before remote calls) | `decision_router/inputs.py` (`sanitize_excerpt_text`) |
| [Unicode Technical Standard #39: Unicode Security Mechanisms](https://www.unicode.org/reports/tr39/) | Adopted security baseline (`NFKC`, invisible `Cf`/BiDi/Tag character detection before scanning) | `decision_router/inputs.py` (`has_stealth_unicode`, `normalize_for_scan`, `contains_private`) |
| [Defending Against Indirect Prompt Injection Attacks With Spotlighting (Hines et al., arXiv:2403.14720)](https://arxiv.org/abs/2403.14720) | Adopted security baseline (delimiter spoof rejection & data-only prompt framing) | `decision_router/inputs.py` (`_DELIM_SPOOF`), `decision_router/router.py` (`_choice`, `_tool_result`) |

## Open-Source Routing & Benchmark References

| Source | Role | Repository mapping |
|---|---|---|
| [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) | Architectural reference (signal pipeline, circuit breaker, structured telemetry) | `decision_router/cache.py` (`circuit_*`, `record_telemetry`), `decision_router/router.py` |
| [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter) | Evaluation reference (unified offline router benchmark structure) | `decision_router/evaluate.py` |
| [aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router) | Design reference (lightweight local route matching & threshold calibration) | `decision_router/calibration.py`, `decision_router/inputs.py` |
| [lm-sys/RouteLLM (arXiv:2406.18665)](https://github.com/lm-sys/RouteLLM) · [paper](https://arxiv.org/abs/2406.18665) | Evaluation reference (strong/weak routing accuracy vs strong-model call rate) | `decision_router/evaluate.py` (`_eval_calibration_cascade`) |
| [withmartian/routerbench (arXiv:2403.12031)](https://github.com/withmartian/routerbench) · [paper](https://arxiv.org/abs/2403.12031) | Evaluation reference (multi-model cost-quality evaluation framing) | `decision_router/evaluate.py` (`_eval_calibration_cascade`) |
| [langchain-ai/langgraph-bigtool](https://github.com/langchain-ai/langgraph-bigtool) | Architectural reference (persistent tool catalog indexing & dynamic retrieval) | `decision_router/catalog.py`, `decision_router/index.py` |
| [BerriAI/litellm (MIT)](https://github.com/BerriAI/litellm) | Adopted pattern only (ordered model fallback, `allowed_fails` + cooldown circuit, per-model cost telemetry) — no runtime dependency; the router stays stdlib-only | `decision_router/providers.py` (`FALLBACK_ORDER`, `TRANSIENT_CODES`, `estimate_cost`), `decision_router/cache.py` (`circuit_record_failure`), `decision_router/router.py` (`_decide_with_fallback`) |

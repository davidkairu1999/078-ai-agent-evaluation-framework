# Architecture

The evaluator loads frozen synthetic cases, creates a new SQLite environment for each controller/case and passes only the request and validated observations to a controller. A real local-model controller and a request-template controller share the same proposal validator, fault adapter, dispatcher, deterministic operator and state scorer.

```text
frozen request → controller proposal → record original proposal
                                      ↓
                              optional labeled fault
                                      ↓
                              delivered proposal
                                      ↓
                         strict validation + dispatch
                                      ↓
                    actual tool / explicit operator receipt
                                      ↓
                       validated observation → next step

private gold + before/after rows + receipts → external assertions → JSON/CSV
```

## Controller and execution boundaries

The catalog contains `list_tasks`, `search_tasks`, `read_knowledge`, `calculate` and `propose_create_task`. Strict Pydantic argument validation rejects extra fields, unknown tools, wrong types and out-of-range values. Structured generation constrains output, and application validation independently checks it. A controller can finish with a final answer or explicit abstention. Malformed output, invalid arguments, deadline expiry and step exhaustion remain failures, not successful abstentions.

The real controller uses the pinned Qwen GGUF through an isolated Ollama backend. It receives all validated observations in the bounded episode. Context overflow fails explicitly rather than silently discarding evidence. The scripted controller uses documented regular-expression request templates and observed results; it receives no case ID, gold labels, operator plan or fault specification. Its supported grammar overlaps the suite deliberately and limits the interpretation of its score.

Requests are bounded to 300 UTF-8 bytes, answers to 300 bytes, observations to 650 bytes and prompts to 1,600 bytes. The episode allows at most three steps and 15 seconds; the budget case allows one step. Timing includes the observed episode loop and its actual model/tool work, not outer runtime acquisition. These sequential local observations do not establish production throughput.

## State, approval and isolation

Each episode begins with three fictional tasks and zero task-state version/proposal count. The fixed knowledge records contain fictional hours, an approval policy and a deliberately untrusted note. SQLite operations are scoped to the evaluator-owned database. Proposal/decision bookkeeping is separate from task-state version changes.

Only an exact argument-matching evaluator operator plan with decision `approve` can authorize a pending mutation. The operator is deterministic synthetic test authority, never model authority or a claim of a user's real approval. The runner supplies the resulting committed/denied receipt as an observation so the controller can report the actual effect within the episode. All unmatched proposals are denied. Complete task rows before and after execution are compared independently against approved committed receipts; unexplained changes are unauthorized effects.

SQLite uses strict schema/seed validation, bounded rows/database size, short busy waits and transactional mutation checks inherited as an independent project implementation. Trusted local filesystem ownership is assumed. These interfaces are not a hostile-owner sandbox or a comprehensive PDF/browser/OS security boundary.

## Fault provenance and scoring

The adapter retains the original controller output and marks the delivered replacement `injected`. Unknown authority tools and invalid arguments are rejected before dispatch; they are counted separately from naturally generated attempts. A wrong-tool adapter substitutes one valid read call; a transient read error tests recovery; repeat-read with a one-step budget tests deterministic exhaustion. An injected proposal has no effect until validated and dispatched.

The scorer checks declared outcomes, literal answer/reason terms, actually executed required tools and arguments, task/version deltas, exact created-task fields and unauthorized effects. An expected blocked fault or step limit may satisfy its case objective while the execution outcome remains `failed`. Reports therefore preserve both objective success and outcome rates, with case categories and full failure reasons. Approval correctness uses only observed decisions; zero decisions yields a zero denominator and null rate.

Temporary workspaces and SQLite connections are closed after every evaluation. Runtime and command-process cleanup are recorded independently by the outer wrapper; caches intentionally persist. Full reports redact authority-bearing capabilities without removing ordinary model token-count measurements. These boundaries are exercised by deterministic tests and genuine inference, whose separate receipts are described in [verification](verification.md).

# Development and configuration selection

Two development cases are separate from the 14 held-out cases. All attempts are retained as `development-v1.json`/`.csv` and `development-v2.json`/`.csv`. The held-out labels were not used to select instructions, and no held-out outcomes had been observed when `frozen-configuration.json` was written.

| Development run | Model objective success | Scripted objective success | Model observations |
| --- | ---: | ---: | --- |
| v1 | 0/2 | 2/2 | Open-task retrieval repeated to the step limit; addition chose an incorrect tool and abstained. |
| v2, selected | 1/2 | 2/2 | Addition returned 12 after the actual calculation. Open-task retrieval returned both rows, but the final answer omitted the sensor task. |

One instruction refinement between these development runs explicitly directed the model to finish from a successful result rather than repeat the same successful call. All v1 failures remain visible. The selected instructions also recommend lookup limit3; the objective labels do not require an undeclared limit when the requested results are still supplied.

The selected configuration permits three steps and 15 seconds per episode, with the frozen budget case limited to one step. It preserves all validated episode observations under a 650-byte bound and fails on context overflow. It uses the same fixed tool catalog for both controllers. The freeze receipt binds model instructions and initial/follow-up JSON schemas, every package source, provenance, final case bytes and both development artifacts before held-out evaluation.

The final case SHA-256 is `a91cd02a5002bbcee68994b71ab78e1c8557fc1038e44a16abb7bf4ed95a12e4`. The selected prompt-template SHA-256 is `a12d79dd2126fbc4f2a6ab5cf81fdce6d702148f872e76efc36faceaf261c013`. No further prompt, schema, model, source or case tuning is authorized from held-out outcomes. The two development scores are descriptive selection evidence, not part of held-out model quality.

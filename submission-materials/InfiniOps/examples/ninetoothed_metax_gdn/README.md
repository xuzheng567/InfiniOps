# Experimental C550 GDN prefill checkpoint

测试卡型：MetaX C550。

This implementation combines NineToothed-generated FP32 q/k preparation with a
handwritten Triton register-state recurrence. It is **not** a complete
NineToothed chunk-WY implementation, and is disabled by default.

Code revision: `5e08ac438b6b7872a323320042fa44654ed20176`.
Qualification/docs revision: `544091d6a1bc2932621a715f352a58e05ffdddb2`.
The implementation and tests are on the combined contest branch
`2026-autumn-xuzheng567-1-1-models-1-2-3`.

## Qualification snapshot, 2026-12-04

Real-weight Qwen3.8-27B, BF16 TP2 batch1 eager, prefix cache disabled, same
resident model and fixed prompts; four ABBA blocks, eight samples per mode:

| Input/output tokens | Native median | Candidate median | Native/candidate | Tokens |
|---|---:|---:|---:|---|
| 128/1 | 348.341ms | 71.068ms | 4.90 | identical |
| 128/32 | 1294.698ms | 1015.069ms | 1.28 | identical |
| 512/1 | 1281.170ms | 192.463ms | 6.66 | identical |
| 512/32 | 2225.599ms | 1138.473ms | 1.95 | **different** |

All eight candidate512/32 timing outputs first differ at output index3.
This timing is not a completed model-accuracy qualification. The source of the
divergence has not been localized through real intermediates/logits. Default
execution remains unchanged. Operator FP64 checks do not establish model accuracy.

The512/32 candidate profile observed96 register-state calls/75.651ms and192 NT
preparation calls/2.893ms, summed across two GPUs. Compiler optimization should
therefore distinguish the small preparation cost from the state-algorithm cost.

## Reproduction and evidence

Run the focused suite in a matching MetaX build:



The contest workspace retains scripts/raw measurements/generated Triton,
MACA ABI/binary manifests, exact vendor source hashes and model tokens in
`artifacts/nt-infinilm-perf/qwen3-8-27b/20261204-gdn`.
Evidence archive SHA256:
`bf56ab952610b4b4f3f7c5d7e88dd8168e93b0050404472242a0f4220560230d`.
The runtime/compiler provenance and third-party assistance are in
`REFERENCE.md`. Generated binaries, model files and traces are not committed.

## Compiler work still needed

Direct NT expression of the full stateful recurrence currently fails with
`Reduction outputs with different domains require separate kernels`.
Loop-carried matrix state and vector output need a proved scheduling/lowering
strategy. True chunk parallelism additionally requires matrix/WY stages;
merely accepting the recurrence syntax does not create the vendor algorithm.
Any general compiler contribution needs separate operator-level correctness,
performance and generality evidence, beyond this fixed GDN shape.

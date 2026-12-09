# MAJ-06 — Classical Baseline and Reconstruction Diagnosis

## Status

Pending independent diagnostic verification.

## Problem Statement

The original classical QIM extractor exhibited nonzero BER even under clean conditions, where no external degradation was applied.

This introduces ambiguity into the comparative evaluation because the learned decoder may compensate for reconstruction-induced errors, external degradation-induced errors, or an interaction between the two.

The investigation must establish the source and magnitude of reconstruction-related errors before renewing the comparative evaluation.

## Original Evidence

| Measurement              | Classical |   Neural |
| ------------------------ | --------: | -------: |
| Clean test BER           |  0.054516 | 0.000188 |
| Perfect payload recovery |   284/500 |  488/500 |

Previous development diagnostics identified luminance clipping as an important source of clean recovery errors. However, these findings must be independently reproduced before selecting an implementation repair.

## Relevant Existing Files

- `src/watermark/embedding.py`
- `tests/test_embedding.py`
- `scripts/diagnose_clean_roundtrip.py`
- `experiments/run1_clean_roundtrip_diagnostic/diagnostic_summary.json`

The original diagnostic outputs must be preserved.

## Investigation Stages

### Stage 1 — Direct QIM Verification

**Objective:** Establish whether QIM embedding and analytical extraction operate correctly on coefficients without image reconstruction.

**Tasks:**

- [ ] Understand the existing QIM embedding function.
- [ ] Understand the existing QIM extraction function.
- [ ] Inspect the existing QIM unit tests.
- [ ] Execute the existing QIM unit tests.
- [ ] Investigate boundary cases, negative coefficients, and different quantization step sizes.
- [ ] Document results.

**Expected outcome:** Correctly embedded bits should be recoverable directly from unmodified quantized coefficients.

**Results:** Pending.

### Stage 2 — Reconstruction Round-Trip Diagnosis

**Objective:** Determine where coefficient changes introduce bit errors.

The following intermediate stages will be examined:

| Stage | Description                                        |
| ----- | -------------------------------------------------- |
| A     | Quantized coefficients immediately after embedding |
| B     | Reconstruction through IDWT before clipping        |
| C     | Luminance clipping                                 |
| D     | Color-space conversion to RGB                      |
| E     | Complete image-domain classical extraction         |

**Tasks:**

- [ ] Inspect the existing round-trip diagnostic script.
- [ ] Preserve archived diagnostic outputs.
- [ ] Reproduce the original diagnostic.
- [ ] Expand diagnosis using development images.
- [ ] Measure coefficient displacement and BER at each intermediate stage.
- [ ] Analyze the relationship between saturation and recovery errors.
- [ ] Identify the first reproducible error-producing stage.

**Results:** Pending.

### Stage 3 — Shared Embedder Repair

**Objective:** Investigate methods for reducing reconstruction-induced errors without compromising visual fidelity.

**Tasks:**

- [ ] Document confirmed error mechanisms.
- [ ] Identify candidate repairs.
- [ ] Evaluate candidates using development data.
- [ ] Measure clean BER and perfect payload recovery.
- [ ] Measure PSNR and SSIM.
- [ ] Conduct no-embedding fidelity controls under MAJ-07.
- [ ] Select a justified repair.
- [ ] Add regression tests.

**Results:** Pending.

No repair will be adopted solely because it improves BER. Visual fidelity, methodological fairness, reproducibility, and implementation implications must also be considered.

### Stage 4 — Renewed Comparative Evaluation

**Objective:** Determine whether learned bit decisions retain an advantage after improving the shared embedding pipeline.

**Prerequisites:**

- [ ] Complete reconstruction diagnosis.
- [ ] Validate the selected embedding repair.
- [ ] Recalibrate embedding strength.
- [ ] Regenerate development samples.
- [ ] Train and validate the revised neural decoder.
- [ ] Establish appropriate non-neural comparison baselines.
- [ ] Freeze the renewed experimental methodology.
- [ ] Reserve a fresh untouched test set.

The final evaluation will include clean images and the original 12 degradation conditions, alongside the additional validation required by the TA review.

**Results:** Pending.

## Decision Gates

1. Confirm QIM correctness before attributing errors to reconstruction.
2. Reproduce reconstruction errors before modifying the embedder.
3. Validate candidate repairs on development data before renewed training.
4. Freeze the revised methodology before accessing confirmatory evaluation data.
5. Update scientific conclusions only after obtaining the new experimental results.

## Current Conclusion

The original experiment established comparative extraction performance under the original implementation.

Whether the neural advantage persists after minimizing reconstruction-induced errors remains an open experimental question.

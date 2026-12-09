# Technical Adviser Revision Checklist

## Status Legend

- DOCUMENTED — Addressed through manuscript revisions in V3.
- PARTIAL — Acknowledged or partially addressed in V3.
- PENDING — Additional work or experimental validation required.
- VERIFIED — Independently verified during post-defense revisions.
- OPTIONAL — Research extension beyond the current experimental scope.

## Phase 0 — Repository and Documentation

- [x] Identify the correct research branch (`dataset-merge`).
- [x] Create the revision branch (`research/ta-revisions`).
- [x] Create the baseline tag (`baseline/ta-revision-start`).
- [x] Verify baseline and working branch commit hashes.
- [x] Publish the revision branch.
- [ ] Confirm the baseline tag is published.
- [ ] Complete revision documentation.
- [ ] Commit initial documentation.

## Phase 1 — Reconstruction Diagnosis and Fidelity Controls

### MAJ-06 — Imperfect Classical Baseline

**V3 status:** PARTIAL

- [ ] Verify direct QIM embedding and extraction.
- [ ] Reproduce the original clean round-trip diagnostic.
- [ ] Trace coefficient changes throughout reconstruction.
- [ ] Analyze reconstruction errors relative to saturation.
- [ ] Identify and validate the primary causes of clean BER.
- [ ] Document diagnostic findings.

### MAJ-07 — Visual Fidelity Attribution

**V3 status:** PARTIAL

- [ ] Perform a no-embedding reconstruction control.
- [ ] Calculate control PSNR and SSIM.
- [ ] Calculate luminance-only PSNR.
- [ ] Generate local difference maps.
- [ ] Distinguish watermark modification from reconstruction distortion.

## Phase 2 — Embedding Repair and Recalibration

### MAJ-06 — Baseline Repair

- [ ] Investigate candidate reconstruction repairs.
- [ ] Compare candidate repairs using development images.
- [ ] Verify zero or near-zero classical clean BER, where achievable.
- [ ] Add regression tests.
- [ ] Document the selected repair and rationale.

### MIN-13 — Embedding Strength Selection

- [ ] Define the calibration protocol before evaluation.
- [ ] Establish a justified visual fidelity criterion.
- [ ] Reevaluate quantization step sizes.
- [ ] Select and document the revised embedding configuration.

### MIN-16 — Saturation Distribution

- [ ] Analyze development and evaluation saturation distributions.
- [ ] Investigate calibration sensitivity to saturation.

## Phase 3 — Comparative Decoder Validation

### MAJ-03 — Alternative Decision Rules

**V3 status:** PARTIAL

- [ ] Standardize decoder terminology.
- [ ] Regenerate development samples using the revised embedder.
- [ ] Retrain the selected-coefficient neural decoder.
- [ ] Evaluate calibrated threshold decisions.
- [ ] Evaluate phase-bin lookup.
- [ ] Evaluate k-nearest neighbors.
- [ ] Evaluate logistic regression.
- [ ] Establish a fair comparative evaluation protocol.

## Phase 4 — Generalizability and Renewed Evaluation

### MAJ-02 — Multiple Experimental Configurations

**V3 status:** PARTIAL

- [ ] Parameterize location keys.
- [ ] Parameterize balanced test payloads.
- [ ] Parameterize model training seeds.
- [ ] Design the repeated-run protocol.
- [ ] Reserve a fresh untouched evaluation set.
- [ ] Freeze the revised methodology.
- [ ] Evaluate the required configurations.
- [ ] Report variation across configurations.

### MIN-17 — JPEG70 Performance Reversal

- [ ] Investigate the JPEG70 performance pattern.
- [ ] Evaluate consistency across experimental configurations.

### Full Comparative Evaluation

- [ ] Clean
- [ ] JPEG90
- [ ] JPEG70
- [ ] JPEG50
- [ ] Resize75
- [ ] Resize50
- [ ] Resize25
- [ ] Crop Mild
- [ ] Crop Moderate
- [ ] Crop Severe
- [ ] Reencode1
- [ ] Reencode2
- [ ] Reencode3

## Phase 5 — Practical Evaluation

### MAJ-04 — Detection and False Positives

**V3 status:** PENDING

- [ ] Evaluate unwatermarked images.
- [ ] Evaluate incorrect location keys.
- [ ] Establish a detection threshold using separate calibration data.
- [ ] Measure true-positive and false-positive rates.

### MAJ-05 — Computational Performance

**V3 status:** PARTIAL

- [ ] Evaluate direct or batched neural inference.
- [ ] Measure end-to-end extraction latency.
- [ ] Measure decision-only latency.
- [ ] Improve memory measurements.
- [ ] Improve CPU utilization measurements.

## Phase 6 — Statistical Analysis

### MAJ-09 — Chance-Level Conditions

**V3 status:** PARTIAL

- [ ] Calculate exact 12-condition macro BER.
- [ ] Calculate supplementary eight-condition macro BER.
- [ ] Analyze cropping separately as a synchronization limitation.

### MAJ-10 — Perfect Payload Recovery

**V3 status:** PARTIAL

- [ ] Generate per-image bit-error distributions.
- [ ] Compare perfect payload recovery.
- [ ] Interpret BER and exact recovery jointly.

### MIN-15 — Statistical Uncertainty

- [ ] Calculate paired confidence intervals.
- [ ] Define the statistical testing family.
- [ ] Account for repeated observations across configurations.
- [ ] Report effect sizes and corrected significance results.

## Remaining Documentation and Reproducibility

| ID     | Concern                           | V3 Status  |
| ------ | --------------------------------- | ---------- |
| MAJ-01 | Illustration-domain claims        | DOCUMENTED |
| MAJ-08 | Single-coefficient embedding      | DOCUMENTED |
| MIN-01 | Simulated degradation terminology | DOCUMENTED |
| MIN-02 | Exact crop geometry               | PARTIAL    |
| MIN-03 | Foundational citations            | PARTIAL    |
| MIN-04 | Additional related work           | PENDING    |
| MIN-05 | Explicit research contribution    | DOCUMENTED |
| MIN-06 | Ethics and data usage             | PARTIAL    |
| MIN-07 | Environment and dataset versions  | PARTIAL    |
| MIN-08 | Development subset selection      | PARTIAL    |
| MIN-09 | Wavelet and subband justification | DOCUMENTED |
| MIN-10 | Resizing interpolation kernels    | PENDING    |
| MIN-11 | Fixed-key security limitations    | DOCUMENTED |
| MIN-12 | Decoder terminology               | PARTIAL    |
| MIN-14 | Methodology freeze evidence       | PARTIAL    |
| MIN-18 | Reference verification            | PENDING    |

## Editorial Revisions

- [ ] EDI-01 — Condense to publication venue length.
- [x] EDI-02 — Revise abstract.
- [ ] EDI-03 — Verify author and affiliation formatting.
- [ ] EDI-04 — Remove redundant explanations.
- [ ] EDI-05 — Verify section cross-references.
- [ ] EDI-06 — Verify table pagination.
- [ ] EDI-07 — Verify equation formatting.
- [ ] EDI-08 — Verify subsection lettering.
- [ ] EDI-09 — Clarify development-stage terminology.
- [x] EDI-10 — Remove duplicated SD explanation.
- [x] EDI-11 — Standardize SD reporting.
- [ ] EDI-12 — Add qualitative image comparisons.
- [ ] EDI-13 — Verify Figure 7 labels.
- [ ] EDI-14 — Verify Figure 8 caption placement.

## Optional Research Extensions

These are not prerequisites for the initial reconstruction investigation.

- Photographic control corpus, if broader domain claims are pursued.
- Repetition and spread embedding.
- Error-correcting codes.
- Crop resynchronization.
- Additional wavelet and subband configurations.
- Period-matched phase features.
- Actual social media platform processing.
- Combined degradation pipelines.
- Higher-resolution images.
- OCR integration.

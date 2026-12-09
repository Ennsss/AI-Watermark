# Post-Defense Experiment Log

## Purpose

This log records experimental procedures, configurations, observations, failures, results, and decisions made during the post-defense research revisions.

Each experiment should be traceable to its source code version, configuration, input data, and saved outputs.

## Experiment Naming Convention

Use the following format:

`MAJ06-D001`

Where:

- `MAJ06` identifies the corresponding TA revision.
- `D` identifies a diagnostic experiment.
- `001` identifies the experiment sequence.

Experiment categories:

- D — Diagnosis
- R — Repair
- C — Calibration
- T — Training
- E — Evaluation
- A — Analysis

## Original Research Reference

| Metric                           | Original Result |
| -------------------------------- | --------------: |
| Test images                      |             500 |
| Evaluation conditions            |              13 |
| Embedding strength               |              24 |
| Payload length                   |        128 bits |
| Classical clean BER              |        0.054516 |
| Neural clean BER                 |        0.000188 |
| Classical clean perfect recovery |         284/500 |
| Neural clean perfect recovery    |         488/500 |
| Classical attack-only macro BER  |        0.270757 |
| Neural attack-only macro BER     |        0.245167 |
| Relative BER reduction           |           9.45% |
| Mean PSNR                        |      55.7971 dB |
| Mean SSIM                        |        0.999110 |

These results are retained as the original research benchmark and must not be overwritten.

## Entry 000 — Repository Initialization

**Date:** 2026-12-10

**Type:** Repository and documentation setup

**Revision branch:** `research/ta-revisions`

**Baseline tag:** `baseline/ta-revision-start`

**Baseline commit:** `fc16689647bd84abfae186ba77759afd1cb3c704`

### Actions

- Created the post-defense research revision branch.
- Created a baseline tag to preserve the starting implementation.
- Verified that the original branch, revision branch, and baseline tag reference the same commit.
- Established a dedicated revision documentation structure.

### Outcome

The original research implementation remains preserved. A separate working branch is available for technical investigations.

### Decision

Begin with MAJ-06 reconstruction diagnosis before modifying the embedding algorithm or conducting multiple-configuration experiments.

No new experimental tests were performed during initialization.

---

## Experiment Entry Template

Copy this template for each subsequent experiment.

### Experiment ID

**Date:**

**Related TA revision:**

**Status:**

**Git commit:**

**Experiment script:**

**Execution command:**

**Output directory:**

**Environment:**

### Objective

What question is this experiment attempting to answer?

### Hypothesis

What outcome is expected, and why?

### Configuration

Record the dataset subset, embedding strength, payload, location key, random seeds, model checkpoint, and other relevant parameters.

### Procedure

Describe the experimental steps.

### Results

Record measured values and reference saved output files.

### Interpretation

Explain what the results support and what remains uncertain.

### Decision

State whether the hypothesis was supported, whether additional investigation is required, and whether any implementation change is justified.

### Next Action

Identify the next experimental step.

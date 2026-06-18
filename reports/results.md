# Stain experiment — results

The **clean comparison is the external column** (CRC-VAL-HE-7K: normalised, 50 disjoint patients) — both arms see identical inputs there. The *in-domain* column is each arm's own held-out test **in its own stain domain** (the no-norm arm's is NONORM); it is an upper-bound reference, not patient-disjoint, and not directly comparable across arms.

| Arm | In-domain bal-acc | **External bal-acc** | External macro-F1 | External macro-AUC |
|---|---|---|---|---|
| no-norm | 0.996 | **0.615** | 0.555 | 0.954 |
| Macenko | 0.999 | **0.911** | 0.908 | 0.986 |

![Held-out-patient generalisation](figures/generalisation_gap.png)

**What this shows.** On the held-out-patient set (CRC-VAL-HE-7K), training on Macenko-normalised tiles raises balanced accuracy from 0.615 (no-norm) to 0.911 — stain normalisation improves cross-patient generalisation. The no-norm model additionally pays a realistic train-raw / test-normalised domain-shift penalty (a deployed system would normalise its inputs). In-domain test scores are upper bounds (not patient-disjoint) and the no-norm in-domain test is in the NONORM domain, so the cross-arm comparison to read is the external one.

![Training stability](figures/learning_curves.png)

*Learning curves are a hygiene figure: they show training was stable and not overfitting, with both arms on shared axes.*

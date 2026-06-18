# histotile — H&E tissue-tile classification with a stain-generalisation study

[![tests](https://github.com/SenyuZ/histotile/actions/workflows/ci.yml/badge.svg)](https://github.com/SenyuZ/histotile/actions/workflows/ci.yml)

I built histotile to answer a question that matters in computational pathology: does stain
normalisation help a model generalise to patients it has never seen, and where does the
model look when it decides?

**[▶ Live demo](https://histotile.streamlit.app)**  ·  9-class colorectal H&E  ·  ResNet18  ·  held-out-patient validation

| | |
|---|---|
| Task | 9-class colorectal histopathology tile classification |
| Data | NCT-CRC-HE-100K (train) · CRC-VAL-HE-7K (external, 50 disjoint patients) |
| Model | ResNet18 transfer learning + from-scratch Grad-CAM |
| Result | Macenko stain normalisation lifts external balanced accuracy 0.615 → 0.911 (+0.30) on a patient-disjoint cohort; both arms ~0.99 in-domain |

The two arms train on the public NCT-CRC-HE-100K dataset (Kather et al., CC BY 4.0): the
Macenko-normalised release for one arm, the NONORM release for the other. I verified the two
releases share zero filenames (each was randomised independently), so tiles cannot be matched
across them and each arm gets its own split. The shared, clean comparison is the external
CRC-VAL-HE-7K (50 disjoint patients, a separate release with zero overlap). Full provenance
and licences are in [`DATASET.md`](DATASET.md).

It is a small, reproducible Python package: config-driven CLIs, a manifest-based
non-destructive data split, ResNet18 transfer learning with a from-scratch CNN baseline,
balanced and macro metrics with AUC, from-scratch Grad-CAM, and a controlled
stain-normalisation experiment with a held-out-patient test set. I adapted the ML engine
from my own [`solarsoil`](../solar_panels) project, so my portfolio reads as one codebase.

> **Status (v1, complete).** The full stain experiment ran on the complete 100K and NONORM
> releases on Apple-Silicon MPS; all figures below are real, with full numbers in
> [`reports/results.md`](reports/results.md). The demo runs locally as well as
> [hosted](https://histotile.streamlit.app), and the package ships 13/13 passing unit tests.
> v2 will add an HED stain-augmentation arm and a UMAP feature-space figure.

---

## Data at a glance

NCT-CRC is nine colorectal tissue classes of 224×224 H&E tiles. They are visually distinct
but moderately imbalanced (`DEB` and `STR` are under-represented while `BACK` is trivially
separable), which is why I report balanced accuracy and macro-F1 instead of raw accuracy.

![Sample tiles by class](reports/figures/tile_montage.png)
![Class balance](reports/figures/class_balance.png)

*Real figures, generated from CRC-VAL-HE-7K by `scripts/make_eda_figures.py`.*

---

## The idea: does stain normalisation help generalise to unseen patients?

A tile classifier on its own is easy. The harder question is whether stain normalisation
improves cross-patient generalisation, so I trained two models that differ only in the
stain of their training data:

* Macenko arm: trained on NCT-CRC-HE-100K (Macenko-normalised)
* no-norm arm: trained on NCT-CRC-HE-100K-NONORM (the same images, not normalised)

One data fact shaped the whole design. The normalised and NONORM releases are the same
images with independently randomised filenames (I checked: zero filename overlap). So a
tile and its un-normalised twin can no longer be matched up. That rules out a shared
normalised internal test, because you cannot hold specific images out of the no-norm arm's
training without knowing which NONORM files they are. The design follows from that:

* each arm gets an independent stratified split within its own release (train/val/test);
* the clean, shared comparison is the external CRC-VAL-HE-7K, which is normalised, covers
  50 disjoint patients, and is a separate release with zero overlap with either 100K. Both
  arms are scored on identical inputs there, and this is the patient-disjoint headline;
* each arm also reports its own in-domain held-out test as a reference ceiling (the no-norm
  arm's sits in the NONORM domain, so it is not cross-comparable).

The no-norm arm carries a realistic train-raw / test-normalised domain-shift penalty on the
external set. That is the setting a deployed system runs in, since it normalises its inputs,
so I state the penalty instead of hiding it.

The headline figure is held-out-patient generalisation: each arm's external (CRC-VAL-HE-7K)
balanced accuracy, with the in-domain test shown as a faded reference. It is generated into
`reports/figures/generalisation_gap.png` by `scripts/run_stain_experiment.py`.

I wanted the captions to carry information instead of just labelling the axes. So the
experiment writes a number-driven sentence under the comparison (which way it points and
why), and captions the Grad-CAM grid with what the model attends to on tumour and stroma
tiles. Those one or two sentences are where the domain reading happens, and they were the
part I cared about most.

### Macenko normalisation

![Raw vs Macenko](reports/figures/stain_macenko.png)

*Top: raw NONORM tiles, with the real stain variation visible (bright-red muscle, varied
pinks and purples). Bottom: the same tiles Macenko-normalised onto a common reference,
which collapses that variation. This is the variation the no-norm model fails to handle on
new patients. I use `torchstain` only for this figure and the demo toggle;
training reads pre-normalised tiles and never normalises per batch.*

## Highlights

| Capability | What it does | Module |
|---|---|---|
| 9-class tile classification | ResNet18 transfer learning, two-stage fine-tuning | `histotile.train` · `models.cnn` |
| From-scratch baseline | small 4-block CNN on a 27k subset, to quantify what transfer buys | `models.cnn:SmallCNN` |
| Stain normalisation | Macenko (via `torchstain`); raw-vs-Macenko training arms | `preprocess.stain` |
| Robust evaluation | balanced accuracy, macro-F1, macro-OVR-AUC, confusion matrices, external held-out-patient test | `metrics` · `evaluate` |
| Generalisation study | held-out-patient stain experiment (no-norm vs Macenko) plus comparison chart | `scripts/run_stain_experiment.py` · `viz.gap` |
| Explainability | from-scratch Grad-CAM overlays and grid | `explain.gradcam` |
| EDA and training hygiene | class balance · per-class tile montage · learning curves (both arms, shared axes) | `viz.eda` · `viz.curves` |

`build_model` also exposes `efficientnet_b0` (the architecture code is backbone-agnostic),
but I chose not to benchmark a second backbone. Another accuracy number is low-return next
to the stain-generalisation result and would just spend MPS compute.

Engineering: config-driven CLIs, fixed seeds, a non-destructive manifest split, CUDA/MPS/CPU
support, best/last checkpoints, metric history (JSON and CSV), and unit tests.

## Repository layout

```
histotile/
├── src/histotile/
│   ├── data/        fetch (Zenodo) · manifest · datasets (root-swappable)
│   ├── preprocess/  stain.py   Macenko normaliser + HED augment + before/after figure
│   ├── models/      cnn.py     resnet18 / efficientnet_b0 / smallcnn
│   ├── explain/     gradcam.py
│   ├── viz/         eda.py · gap.py
│   ├── engine.py    train/inference loops + checkpoint IO
│   ├── metrics.py   balanced-acc / macro-F1 / macro-OVR-AUC / confusion
│   ├── train.py · evaluate.py · predict.py        (CLIs)
├── configs/         resnet18_macenko · resnet18_nonorm · cnn_scratch
├── scripts/         run_stain_experiment.py
├── tests/           models · metrics · stain
├── DATASET.md  ·  reports/results.md  ·  manifests/
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",viz,demo" for the v2 UMAP + Streamlit extras
pytest                            # unit tests (no data needed)
```

## Usage

```bash
# 1. Fetch data (~16–18 GB for all; 7k is the smallest, good for a first look)
histotile-fetch --dataset all --out data

# 2. Manifests are built automatically by the experiment; to build them manually
#    (one independent split per release — paths are relative to each release root):
histotile-manifest --data-root data/NCT-CRC-HE-100K        --out manifests/nct_crc_100k_norm.csv   --kind internal
histotile-manifest --data-root data/NCT-CRC-HE-100K-NONORM --out manifests/nct_crc_100k_nonorm.csv --kind internal
histotile-manifest --data-root data/CRC-VAL-HE-7K          --out manifests/crc_val_7k.csv          --kind external

# 3. Run the whole stain experiment (train both arms + evaluate in-domain + external + figure)
python scripts/run_stain_experiment.py --data-dir data
#    …or a fast wiring test first:
python scripts/run_stain_experiment.py --data-dir data --smoke

# 4. Architecture baseline (subset): from-scratch CNN vs ResNet18 on the same 27k tiles
histotile-train --config configs/cnn_scratch.yaml
histotile-train --config configs/resnet18_macenko.yaml --subset-per-class 3000 --out-dir artifacts/resnet18_subset

# 5. Predict + Grad-CAM on a tile
histotile-predict --model artifacts/resnet18_macenko/model.pth --image some_tile.tif --gradcam
```

## Results

Both ResNet18 arms were trained on the full 100K and NONORM releases (Apple-Silicon MPS).
The headline metric is balanced accuracy, because raw accuracy is inflated by the trivially
separable `BACK` class. The external column is the clean cross-arm comparison (identical
held-out-patient inputs). The in-domain column is each arm's own held-out test in its own
stain domain; it serves as a reference and is not comparable across arms.

| Arm | In-domain bal-acc | External bal-acc | External macro-F1 | External macro-AUC |
|---|---|---|---|---|
| no-norm | 0.996 | 0.615 | 0.555 | 0.954 |
| Macenko | 0.999 | 0.911 | 0.908 | 0.986 |

![Held-out-patient generalisation](reports/figures/generalisation_gap.png)

Both models score around 0.99 on their in-domain test. But on a new patient cohort the
no-norm model collapses to 0.615 balanced accuracy while the Macenko model holds at 0.911,
a +0.30 generalisation gain from stain normalisation. It is the failure mode stain
normalisation is meant to prevent: train on raw tiles, overfit to the training set's stain,
then fail on patients stained differently. (The no-norm arm also pays the train-raw /
test-normalised domain-shift penalty a deployed system avoids by normalising its inputs.)

The confusion matrices show where the no-norm model breaks down compared with the Macenko
model on held-out patients (row-normalised):

| no-norm: scattered, stain-driven errors | Macenko: clean diagonal |
|---|---|
| ![no-norm external confusion](reports/figures/confusion_nonorm_external.png) | ![Macenko external confusion](reports/figures/confusion_macenko_external.png) |

Under stain shift the no-norm model sends `BACK`→`DEB` (background read as debris),
`ADI`→`MUS`, `LYM`→`DEB` and `STR`→`MUS`, while tumour (`TUM`) survives. With normalisation
the diagonal is clean, and the only soft spot is `STR`↔`MUS` (stroma versus smooth muscle),
a known morphological similarity.

### Interpretability: where the model looks

![Grad-CAM grid](reports/figures/gradcam_grid.png)

Grad-CAM on held-out tiles (Macenko model), titled *true → predicted*. Green is correct, red
marks the two known weak spots (`STR→TUM`, `LYM→DEB`). On tumour and epithelium the model
attends to dense nuclei and glandular structure, and largely ignores the background.

<details><summary>Training-stability (learning curves)</summary>

![Learning curves](reports/figures/learning_curves.png)

Both arms on shared axes: stable convergence, validation tracking training, no overfitting.
</details>

## Interactive demo

**Live demo:** <https://histotile.streamlit.app>
&nbsp;|&nbsp; **Run locally:** `streamlit run app/streamlit_app.py`
&nbsp;|&nbsp; deploy notes: [`DEPLOY.md`](DEPLOY.md)

You drop in a tile (or pick an example) and get the predicted tissue class, the class
probabilities, and a Grad-CAM overlay, with a live Macenko toggle so you can watch stain
normalisation change both the input and the prediction. The trained model is committed under
`app/model/`, so the hosted app is self-contained: no GPU, and CPU inference is sub-second.

![Streamlit demo](reports/figures/demo_screenshot.png)

## Three caveats (they are part of the methodology)

1. In-domain splits are not patient-disjoint. The 100K release doesn't expose reliable
   per-tile patient ids, so each arm's in-domain test is an optimistic upper bound.
   `CRC-VAL-HE-7K` (50 disjoint patients, a separate release) is the true held-out test,
   which is why the external comparison is the number that matters.
2. The two 100K releases have non-corresponding filenames: the same images, randomly renamed
   (I verified zero overlap). So there is no shared internal test across arms. Each arm uses
   its own split, the external 7K is the shared clean comparison, and the no-norm arm's
   in-domain test (NONORM domain) serves only as a reference.
3. The two sets differ in intrinsic difficulty. CRC-VAL-HE-7K has been found to have higher
   class separability than the 100K, so they are not equivalent benchmarks. The external
   result may come out smaller or less intuitive than expected; I report whatever it is and
   don't tune for a clean story.

## Roadmap

- v1 (done): EDA → Macenko vs no-norm → ResNet18 (plus from-scratch CNN baseline) → balanced
  and macro metrics, AUC and confusion → external held-out-patient validation and gap chart →
  Grad-CAM → Streamlit demo (hosted on Community Cloud) → tests.
- v2: HED stain-augmentation arm (plus Macenko+HED) for a 4-condition matrix, and a UMAP
  feature-space figure for the stain "batch effect".

## References

- Kather JN, Halama N, Marx A. *100,000 histological images of human colorectal
  cancer and healthy tissue.* Zenodo (2018); Kather et al., *PLoS Medicine* 2019.
- Macenko M et al. *A method for normalizing histology slides for quantitative
  analysis.* ISBI 2009.
- Vahadane A et al. *Structure-preserving color normalization…* IEEE TMI 2016.
- Tellez D et al. *Quantifying the effects of data augmentation and stain color
  normalization in CNNs for computational pathology.* Medical Image Analysis 2019.
- Selvaraju RR et al. *Grad-CAM: Visual explanations from deep networks…* ICCV 2017.

## Licence & acknowledgements

Code under MIT. The NCT-CRC data is CC BY 4.0 (Kather et al.); see
[`DATASET.md`](DATASET.md). The ML engine is adapted from my `solarsoil` project.

# Dataset — NCT-CRC-HE-100K (colorectal cancer H&E tiles)

All data comes from the public **NCT-CRC** collection (Kather, Halama & Marx),
hosted on Zenodo: <https://doi.org/10.5281/zenodo.1214456>. Images are 224×224
H&E-stained tiles at 0.5 µm/px (~20×), labelled into 9 tissue classes.

| Class | Tissue |
|---|---|
| `ADI`  | adipose |
| `BACK` | background (no tissue) |
| `DEB`  | debris |
| `LYM`  | lymphocytes |
| `MUC`  | mucus |
| `MUS`  | smooth muscle |
| `NORM` | normal colon mucosa |
| `STR`  | cancer-associated stroma |
| `TUM`  | colorectal adenocarcinoma epithelium (tumour) |

## Three releases, three roles

| Release | Size | Role in this project |
|---|---|---|
| **NCT-CRC-HE-100K** | 100,000 tiles (Macenko-normalised) | the **Macenko** training arm |
| **NCT-CRC-HE-100K-NONORM** | same 100,000 tiles, *not* colour-normalised | the **no-normalisation** training arm |
| **CRC-VAL-HE-7K** | 7,180 tiles, 50 disjoint patients (normalised) | the **external held-out-patient test set** |

⚠️ **The 100K and its NONORM twin are the same images but with *independently
re-randomised filenames* — verified zero filename overlap.** There is no recoverable
correspondence between a normalised tile and its NONORM version. So each training arm
gets its **own** stratified split within its own release, and the shared clean
comparison is the external `CRC-VAL-HE-7K` (see the README's experiment design).

## Download

```bash
histotile-fetch --dataset all --out data        # ~16–18 GB total
# or one at a time; 7k is the smallest and a good first test:
histotile-fetch --dataset 7k --out data
```

## Two honest caveats (stated up front because they matter)

1. **Patient leakage in the in-domain splits.** The 100K release does not expose
   reliable per-tile patient ids, so each arm's in-domain train/val/test split is
   **not patient-disjoint**. In-domain metrics are therefore optimistic **upper
   bounds**. `CRC-VAL-HE-7K` (50 disjoint patients) is the true held-out-patient test
   set, which is exactly why the **external comparison** is the meaningful number.

2. **The two sets differ in intrinsic difficulty.** Independent analysis has found
   `CRC-VAL-HE-7K` to have *higher* class separability than the 100K set — they are
   not equivalent benchmarks. So the external result may be smaller or less intuitive
   than naively expected; we report whatever it is rather than tuning for a clean
   number.

## Licence

NCT-CRC is released under **CC BY 4.0**. Please cite Kather et al. (2019) if you
use it. Raw images are **not** committed to this repo (see `.gitignore`); only the
manifest CSVs (split metadata, no pixels) are version-controlled.

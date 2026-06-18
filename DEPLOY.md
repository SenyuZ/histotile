# Deploying the demo to Streamlit Community Cloud

The interactive demo (`app/streamlit_app.py`) is set up to run on the free
[Streamlit Community Cloud](https://share.streamlit.io) with **no extra work** —
the model and dependencies are already in the repo.

## What's already wired for hosting

- **Model**: the 43 MB ResNet18 (Macenko) checkpoint is committed at
  `app/model/resnet18_macenko.pth` (un-ignored in `.gitignore`), so the app loads it
  with no download step. The app falls back to a local `artifacts/` model if present.
- **Dependencies**: [`requirements.txt`](requirements.txt) pins **CPU-only** torch
  (`torch==2.12.0+cpu`, `torchvision==0.27.0+cpu`) plus the minimal runtime set.
- **Imports**: the app prepends `src/` to `sys.path`, so `histotile` imports without
  the package being pip-installed on the cloud.
- **Device**: `get_device("auto")` returns CPU on the cloud; inference + Grad-CAM for a
  single tile are sub-second.

## Steps

1. Push this repo to a **public** GitHub repository.
2. Go to <https://share.streamlit.io> → sign in with GitHub → **New app**.
3. Select the repo and branch (`main`); set **Main file path** to `app/streamlit_app.py`.
4. Open **Advanced settings** and choose **Python 3.12**.
   ⚠️ This matters: the pinned CPU torch wheels exist for cp311/cp312 only — a Python
   3.13 runtime will fail to resolve `torch==2.12.0+cpu`.
5. **Deploy**. The first build installs CPU torch and takes ~1–2 minutes.
6. Copy the resulting `https://<app>.streamlit.app` URL into the README badge/link.

## Troubleshooting

- **Build can't find torch** → confirm Python is set to 3.12 in Advanced settings.
- **Out of memory** → the free tier is ~1 GB RAM; ResNet18 + the single-tile pipeline
  fits, but avoid loading multiple models. The Macenko reference and model are cached
  with `@st.cache_resource`.
- **Model not found** → confirm `app/model/resnet18_macenko.pth` is committed
  (`git ls-files app/model/` should list it; the `.gitignore` has a `!` exception).

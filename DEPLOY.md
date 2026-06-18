# Hosting the demo (Streamlit Community Cloud)

The interactive demo (`app/streamlit_app.py`) runs on the free
[Streamlit Community Cloud](https://share.streamlit.io) with no extra setup, since
the model and dependencies are already in the repo.
Live app: <https://histotile.streamlit.app>.

## What's wired for hosting

- **Model**: the 43 MB ResNet18 (Macenko) checkpoint is committed at
  `app/model/resnet18_macenko.pth` (un-ignored in `.gitignore`), so the app loads it
  with no download step. The app falls back to a local `artifacts/` model if present.
- **Dependencies**: [`requirements.txt`](requirements.txt) pins **CPU-only** torch
  (`torch==2.12.0+cpu`, `torchvision==0.27.0+cpu`) plus the minimal runtime set.
- **Imports**: the app prepends `src/` to `sys.path`, so `histotile` imports without
  the package being pip-installed on the cloud.
- **Device**: `get_device("auto")` returns CPU on the cloud; inference + Grad-CAM for a
  single tile are sub-second.
- **Runtime**: pin **Python 3.12** in the app's Advanced settings. The pinned CPU
  torch wheels exist for cp311/cp312 only, so a Python 3.13 runtime fails to resolve
  `torch==2.12.0+cpu`.

## Troubleshooting

- **Build can't find torch** → confirm Python is set to 3.12 in Advanced settings.
- **Out of memory** → the free tier is ~1 GB RAM; ResNet18 + the single-tile pipeline
  fits, but avoid loading multiple models. The Macenko reference and model are cached
  with `@st.cache_resource`.
- **Model not found** → confirm `app/model/resnet18_macenko.pth` is committed
  (`git ls-files app/model/` should list it; the `.gitignore` has a `!` exception).

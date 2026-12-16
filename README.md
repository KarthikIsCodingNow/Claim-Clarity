# ClaimClarity

Web app and Manifest V3 Chrome extension for inspecting dark, noisy, or low-contrast auto insurance claim photos without altering pixel dimensions or using generative models.

- **Live Demo**: https://claimclarity-v1.vercel.app
- **Repository**: https://github.com/KarthikIsCodingNow/Claim-Clarity

Outputs are review aids only. Original uploads are kept untouched alongside SHA-256 checksums.

## What It Does

- **1:1 Image Enhancement (`enhancer.py`)**:
  - **LAB CLAHE (`classic_clahe`)**: Applies bilateral denoising and Contrast Limited Adaptive Histogram Equalization on the `L` (luminance) channel while locking `A` and `B` chrominance channels so paint colors do not shift. Runs everywhere, including lightweight serverless environments.
  - **Neural Curve Estimation (`neural_dce` / `hybrid_forensic`)**: When PyTorch and local checkpoints (`models/*.pth`) are present, runs `ClaimDCE-Net` (7-layer symmetric CNN predicting 8-iteration pixel-wise quadratic curve maps) and optional high-pass scratch isolation.
- **Multi-Task Appraisal (`model.py`)**: Local PyTorch mode loads `ClaimMultiTaskAssessor`, `ClaimDamageClassifier`, and `ClaimVehicleRecognizer` for damage mode, severity, vehicle type, and accident verification. Serverless deployments without PyTorch fall back to deterministic LAB CLAHE mode.
- **Proof Sheets & Chain of Custody**: Computes SHA-256 hashes for input and output images and renders side-by-side comparison PNGs via `POST /api/proof-sheet`.
- **Upload Validation (`app.py`)**: Checks magic bytes (JPEG, PNG, WEBP), file extensions, and image dimensions (16×16 min, 8192×8192 / 36 MP max), with per-IP rate limiting (35 req/min) and security headers.
- **Chrome Extension (`extension/`)**: Manifest V3 extension with an `Alt+C` lasso overlay (`content.js`) that captures any region on any tab, sends it to the active backend (auto-detecting local `127.0.0.1:5001` first, then falling back to the live Vercel deployment), and displays a before/after split slider in the popup.

## Repository Layout

```text
├── api/index.py                 # Vercel serverless WSGI entrypoint
├── app.py                       # Flask app, validation, rate limiting, and API routes
├── enhancer.py                  # LAB CLAHE pipeline, optional PyTorch inference, proof sheets
├── model.py                     # PyTorch architectures (ClaimDCE_Net, ClaimMultiTaskAssessor, etc.)
├── train.py                     # Training script for local checkpoints
├── generate_samples.py          # Generates calibration sample images in static/samples/
├── test_app.py                  # Unittest verification suite
├── templates/index.html         # Web UI, Evidence Lab, and Chrome Extension download/guide
├── static/
│   ├── app.css, app.js          # Frontend styles and interactive split/loupe controls
│   ├── downloads/               # Packaged claimclarity-extension.zip
│   ├── extension-guide/         # Step-by-step installation diagrams and preview
│   └── samples/                 # Sample claim scenarios
├── extension/                   # Manifest V3 Chrome extension source
├── models/                      # Local .pth weights (gitignored) and metadata JSON files
├── requirements.txt             # Serverless dependencies (Flask, Pillow, NumPy, OpenCV headless)
├── requirements-local.txt       # Full local dependencies (+ PyTorch, torchvision)
├── vercel.json                  # Vercel routing and function bundling config
└── runclaim                     # Local launcher script (./runclaim --help)
```

## Local Setup

### Quick Start

```bash
./runclaim
```

`./runclaim` sets up `.venv`, installs dependencies, generates sample images if needed, and starts Flask on `http://127.0.0.1:5001`.

### Manual Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt   # Use requirements.txt for CLAHE-only without PyTorch
python generate_samples.py
PORT=5001 python app.py
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` | `5001` | Port used when running `python app.py` directly. |

### Running Tests

```bash
.venv/bin/python -m unittest test_app.py -v
```

*(Note: `test_claims_search_and_detail` expects the optional `datasets/claim-images/archive/insurance_claims_dataset.csv` file locally.)*

## Chrome Extension Setup

You can download the packaged zip directly from the web app at `/static/downloads/claimclarity-extension.zip` (or `/download/extension`), or load the `extension/` directory directly from this repo:

1. Download and unzip `claimclarity-extension.zip` (or clone the repo and use `extension/`).
2. Open `chrome://extensions/` in Chrome, Brave, or Edge and enable **Developer mode** (top-right).
3. Click **Load unpacked** and select the folder containing `manifest.json`.
4. Pin **ClaimClarity AI** to your toolbar and press `Alt+C` on any page to circle and enhance an image.

By default, `extension/background.js` checks `http://127.0.0.1:5001/api/health` first (700 ms timeout) and automatically falls back to `https://claimclarity-v1.vercel.app` if no local server is running.

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Web interface and extension download/install guide |
| `GET` | `/download/extension` | Downloads `claimclarity-extension.zip` |
| `POST` | `/api/enhance` | Enhances an uploaded image (`file` or base64) or `sample_id`; returns base64 PNG + metadata |
| `POST` | `/api/proof-sheet` | Generates and downloads a side-by-side comparison PNG proof sheet |
| `GET` | `/api/samples` | Lists built-in calibration claim scenarios |
| `GET` | `/api/model-info` | Returns `ClaimDCE-Net` status and metadata |
| `GET` | `/api/classifier-info` | Returns multi-task classifier status and class definitions |
| `GET` | `/api/claims/search` | Searches local reference claims CSV (if present) |
| `GET` | `/api/claims/<claim_id>` | Fetches a single claim record from the local reference CSV |
| `GET` | `/health`, `/api/health` | Service readiness, OpenCV/NumPy/PyTorch status, and security flags |

## Vercel Deployment

The project is configured for Vercel Python serverless deployment:

- `api/index.py` exports the Flask `app` instance from `app.py`.
- `requirements.txt` includes only `flask`, `pillow`, `numpy`, and `opencv-python-headless` so the Python lambda stays well under Vercel's 250 MB unzipped bundle limit.
- `vercel.json` bundles `templates/**`, `static/**`, and `models/*.json` with `api/index.py` and rewrites all routes through Flask.
- `.vercelignore` excludes `docs/`, `scripts/`, `node_modules/`, `.venv/`, `datasets/`, `testapp/`, and `models/*.pth`.

To deploy with Vercel CLI:

```bash
npx vercel --prod
```

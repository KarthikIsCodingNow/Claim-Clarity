# ClaimClarity AI

ClaimClarity AI is a forensic photo-enhancement and damage-appraisal web app built for auto insurance review workflows. It helps adjusters inspect dark, shadowed, or noisy claimant photos—such as wheel wells, undercarriages, hail dents, and hairline panel scratches—without altering pixel dimensions, shifting paint colors, or running generative models that could invent damage.

> Review aid only: enhanced outputs support human adjuster inspection. Original claimant files remain untouched alongside SHA-256 checksums and are never replaced.

## Strengths & Core Capabilities

- **Non-Generative Forensic Enhancement (`ClaimDCE-Net` + `enhancer.py`)**:
  - Avoids GANs and diffusion models so no synthetic textures or false scratches are introduced into evidence.
  - Combines an edge-gated gradient pre-filter with **ClaimDCE-Net** (`models/claim_dce_model.pth`, 79,422 parameters), a 7-layer symmetrical CNN trained zero-reference to predict 8-iteration pixel-wise quadratic tone-curve maps.
  - Operates in CIE LAB space, adjusting only Luminance (`L`) while locking Chrominance (`A`/`B`) so factory vehicle paint shades stay true and specular highlights do not clip.
  - Enforces strict **1:1 resolution preservation** (`w x h` input == `w x h` output) and outputs lossless PNGs.
- **4-Head Multi-Task Damage Appraisal (`ClaimMultiTaskAssessor`)**:
  - Shared 4-block convolutional backbone (`models/multitask_assessor.pth`, 464,630 parameters) running concurrent predictions for:
    1. Accident Verification (`87.3%` validation accuracy)
    2. Impact Severity (`65.6%` validation accuracy — Fatal / Severe / Minor)
    3. Vehicle Category (`62.4%` validation accuracy — Light / Heavy / Motorcycle)
    4. Perspective & Damage Mode (6 classes — Front/Rear Breakage, Crushed, Normal)
- **Chain-of-Custody & Proof Sheets**:
  - Computes SHA-256 digests for both the original upload and enhanced result.
  - Generates side-by-side comparative review proof sheets via `POST /api/proof-sheet` for claim files.
- **Security Hardened Upload Pipeline (`app.py`)**:
  - Validates uploads using magic-byte signatures and decompression-bomb pixel guards, enforces per-IP rate limiting, and adds security headers.
- **Manifest V3 Chromium Capture Extension (`extension/`)**:
  - Lets adjusters circle and capture vehicle images directly from any browser tab and send them to the local ClaimClarity server for instant enhancement and appraisal.

## Repository Layout

```text
├── app.py                   # Flask server, upload validation, rate limiting, API routes
├── model.py                 # ClaimDCE-Net & ClaimMultiTaskAssessor PyTorch architectures
├── enhancer.py              # Edge-gated LAB enhancement and proof-sheet rendering
├── train.py                 # Training script for curve estimation and multi-task heads
├── generate_samples.py      # Generates calibration sample scenarios under static/samples/
├── test_app.py              # Automated Flask & pipeline verification suite
├── templates/index.html     # Web UI with scenario browser, interactive lens, and audit view
├── static/                  # CSS, JS, and calibration claim sample photos
├── extension/               # Manifest V3 Chromium extension for region capture
├── models/                  # Trained .pth checkpoints and classifier_metadata.json
└── runclaim                 # CLI launcher (./runclaim --help)
```

## API Endpoints

- `GET /` — Web interface
- `POST /api/enhance` — Accepts an image upload or sample ID and returns the enhanced PNG, SHA-256 digests, and 4-head appraisal predictions
- `POST /api/proof-sheet` — Generates a side-by-side comparison proof sheet
- `GET /api/samples` — Lists built-in calibration scenarios
- `GET /api/model-info` & `GET /api/classifier-info` — Model checkpoint and class metadata
- `GET /api/claims/search` & `GET /api/claims/<claim_id>` — Searches the local reference claims dataset
- `GET /health` & `GET /api/health` — Readiness and hardware accelerator check (MPS / CUDA / CPU)

## Running Locally

Using the launcher script (sets up `.venv`, verifies checkpoints, generates samples, and starts on port `5001`):

```bash
./runclaim
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_samples.py
PORT=5001 python app.py
```

Run the automated test suite:

```bash
./runclaim --test
```

### Loading the Chromium Extension

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `extension/`.
3. Keep the Flask server running on `http://127.0.0.1:5001`, then open the extension popup on any page to launch the region scanner.

# ClaimClarity AI

ClaimClarity AI is a forensic photo-enhancement and damage-appraisal web app built for auto insurance review workflows. It improves visibility in dark, noisy, or underexposed claimant photos without altering image dimensions, shifting vehicle paint colors, or running generative models that could hallucinate damage.

> Review aid only: enhanced outputs are meant to help human adjusters inspect dark areas such as wheel wells, door panels, and undercarriages. Original images are kept untouched alongside SHA-256 checksums.

## How It Works

The app avoids GANs or diffusion upscalers because synthetic textures break evidentiary integrity. Instead, `enhancer.py` and `model.py` combine deterministic image processing with two lightweight PyTorch CNNs:

1. **Pre-filtering (`enhancer.py`)**: Validates uploads via magic bytes and pixel limits, preserves 1:1 resolution (`w x h` in == `w x h` out), and runs edge-gated gradient filtering in CIE LAB space so luminance recovery does not smear paint color or amplify flat-region sensor noise.
2. **ClaimDCE-Net (`models/claim_dce_model.pth`, ~79k params)**: A 7-layer symmetrical CNN trained zero-reference to estimate 8-iteration quadratic tone-curve maps, lifting shadows without clipping specular highlights.
3. **ClaimMultiTaskAssessor (`models/multitask_assessor.pth`, ~464k params)**: A shared 4-block conv backbone with four classification heads for accident confirmation, severity rating, vehicle class, and front/rear damage mode.
4. **Proof Sheets & Audit**: Outputs lossless PNGs, computes SHA-256 digests for both input and output, and builds side-by-side comparison sheets via `/api/proof-sheet`.

## Repository Layout

```text
├── app.py                   # Flask server, upload validation, rate limiting, API routes
├── model.py                 # ClaimDCE-Net & ClaimMultiTaskAssessor definitions
├── enhancer.py              # Edge-gated LAB enhancement and proof-sheet rendering
├── train.py                 # Training script for curve estimation and multi-task heads
├── generate_samples.py      # Generates calibration sample photos under static/samples/
├── test_app.py              # Automated Flask & pipeline verification tests
├── templates/index.html     # Web UI
├── static/                  # CSS, JS, and sample claim images
├── extension/               # Manifest V3 Chromium extension for capturing page regions
├── models/                  # Trained .pth checkpoints and classifier metadata
└── runclaim                 # Helper launcher script (./runclaim --help)
```

## API Endpoints

- `GET /` — Web interface
- `POST /api/enhance` — Accepts an image upload or sample ID and returns the enhanced image, SHA-256 hashes, and multi-task predictions
- `POST /api/proof-sheet` — Generates a side-by-side comparison sheet for claim files
- `GET /api/samples` — Lists built-in calibration scenarios
- `GET /api/model-info` & `GET /api/classifier-info` — Checkpoint and class metadata
- `GET /api/claims/search` & `GET /api/claims/<claim_id>` — Searches the local claims reference dataset
- `GET /health` — Server health check

## Running Locally

Using the launcher script (creates `.venv`, installs dependencies, and starts on port `5001`):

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

Run tests with:

```bash
./runclaim --test
```

### Chromium Extension

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. Keep the Flask server running on `http://127.0.0.1:5001`, then launch the scanner from the extension popup on any page containing vehicle images.

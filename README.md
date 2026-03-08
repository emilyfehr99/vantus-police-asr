## Vantus Police ASR – Domain‑Adapted Whisper for Police Radio

This repository is the **dedicated model development project** for improving the Vantus Pilot P1 audio pipeline’s speech‑to‑text (ASR) on noisy police radio audio.

The goal is to:
- **Adapt a pre‑trained Whisper model** to the acoustic/domain characteristics of police and emergency radio.
- Use the **`trentmkelly/police-scanner-audio`** dataset (50,000+ hours) for **unsupervised / pseudo‑labeled adaptation**.
- Provide a **fine‑tuned checkpoint** that can be loaded in the browser via `@xenova/transformers` and plugged into the existing Vantus partner site (`AudioDemo`).

> All heavy work is intended to run in GitHub (GitHub Codespaces / cloud runners), not on a local laptop.

---

### Repository layout

- `requirements.txt` – Python dependencies for training / analysis.
- `data_loader.py` – Dataset loading, resampling to 16 kHz, segmentation into short chunks.
- `train.py` – Fine‑tuning script for domain adaptation using pseudo‑labels.
- `evaluate.py` – WER / CER evaluation on a small manually‑transcribed hold‑out set.
- `export_model.py` – Export/publish the fine‑tuned model for use with `@xenova/transformers`.
- `docs/integrate_whisper.md` – How to plug the new model into the Vantus web app.

You can add additional utilities as needed (e.g. `generate_pseudo_labels.py`, analysis notebooks, etc.).

---

### 1. Environment setup (GitHub‑first)

This project assumes you run it in a **remote environment with GPU support**, e.g.:

- GitHub Codespaces with a GPU‑enabled machine type.
- A self‑hosted runner attached to GitHub Actions.
- A cloud VM you connect to (and keep in sync with this repo).

Basic setup:

```bash
git clone https://github.com/<your-org>/vantus-police-asr.git
cd vantus-police-asr

python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

pip install -U pip
pip install -r requirements.txt
```

You will also need **FFmpeg** installed in the environment for audio handling (e.g. `sudo apt-get install ffmpeg` in a Codespace devcontainer).

---

### 2. Data loading & segmentation

`data_loader.py` is responsible for:

- Loading `trentmkelly/police-scanner-audio` via `datasets`.
- Casting audio to 16 kHz mono (Whisper’s expected rate).
- Segmenting long (~30 min) MP3s into shorter clips (e.g. 15–30 seconds).

Example (pseudo‑usage):

```bash
python data_loader.py \
  --dataset trentmkelly/police-scanner-audio \
  --split train \
  --max-files 200 \
  --segment-seconds 20 \
  --output parquet_segments/
```

This will create a local HF dataset (e.g. Parquet/Arrow) with `audio` + optional `pseudo_transcript` columns that `train.py` can consume.

---

### 3. Pseudo‑labelled domain adaptation (train.py)

Because `trentmkelly/police-scanner-audio` has no transcripts, we adapt Whisper using **pseudo‑labels**:

1. **Base model**: choose a pre‑trained Whisper checkpoint (e.g. `openai/whisper-small`).
2. **Pseudo‑label generation** (Option B in the spec):
   - Run the base model over a large subset of segmented clips.
   - Keep only high‑confidence predictions (e.g. average log‑probability above a threshold, or use Whisper’s confidence fields).
   - Store these as `pseudo_transcript`.
3. **Fine‑tune**:
   - Use `train.py` (HF `transformers` + `accelerate`) to fine‑tune a copy of the base model on those (audio, pseudo_transcript) pairs.
   - This nudges the encoder/decoder toward the police radio acoustic/jargon domain.

Example invocation (after you have a segmented + pseudo‑labeled dataset on disk):

```bash
accelerate launch train.py \
  --model-id openai/whisper-small \
  --train-dataset-path parquet_segments_pseudo/ \
  --output-dir runs/whisper-small-police-scanner \
  --num-train-steps 20000
```

The script is written so you can switch model sizes and training hyper‑parameters via CLI flags or a config file.

---

### 4. Evaluation (evaluate.py)

To know if the adaptation actually helped, you **must** have a small manually‑transcribed test set:

- ~1–2 hours of diverse police radio segments.
- Held out from any pseudo‑labelling and training.

`evaluate.py`:

- Loads this test set (audio + human transcripts).
- Computes **WER** and **CER** using standard ASR metrics.
- Compares:
  - Baseline Whisper (e.g. `openai/whisper-small`).
  - Fine‑tuned Whisper (e.g. `runs/whisper-small-police-scanner`).

Example:

```bash
python evaluate.py \
  --base-model openai/whisper-small \
  --finetuned-model runs/whisper-small-police-scanner \
  --test-dataset-path eval_manual_chicago/
```

---

### 5. Export & integration with Vantus web app

Once you are satisfied with evaluation metrics:

- Use `export_model.py` to:
  - Push the fine‑tuned model to the Hugging Face Hub (recommended), **or**
  - Export to ONNX / TF.js if you want pure on‑device inference without HTTP calls.
- Follow `docs/integrate_whisper.md` for:
  - Updating the **model ID** used by `@xenova/transformers` in the Vantus partner site.
  - Any changes to keyword handling based on observed error patterns.

This separation keeps **model R&D** here in `vantus-police-asr` while the **user‑facing UI and rule engine** remain in the Vantus Vercel project.


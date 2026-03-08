## Integrating the Fine‑Tuned Whisper Model into the Vantus Web App

Once you have a fine‑tuned Whisper model for police radio (from this repo), you can plug it into the **Vantus Pilot P1** audio demo as the primary ASR engine.

---

### 1. Publish the model

The simplest integration path is:

1. Use `export_model.py` to push the fine‑tuned checkpoint to the Hugging Face Hub:

   ```bash
   python export_model.py \
     --model-dir runs/whisper-small-police-scanner \
     --push-to-hub-id your-org/vantus-whisper-small-police-scanner
   ```

2. Confirm that the repo (e.g. `your-org/vantus-whisper-small-police-scanner`) is visible and that the model card correctly documents:
   - Base model (e.g. `openai/whisper-small`).
   - Dataset used for adaptation (`trentmkelly/police-scanner-audio`).
   - Any caveats / limitations.

---

### 2. Load via @xenova/transformers in the browser

In the Vantus partner site (Vercel app), ASR is handled via `@xenova/transformers` in `AudioDemo.tsx` for file uploads.

To use the fine‑tuned model:

1. Replace the model ID currently passed to `pipeline('automatic-speech-recognition', ...)` with your Hub model:

   ```ts
   // Before:
   const asr = await pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en');

   // After:
   const asr = await pipeline(
     'automatic-speech-recognition',
     'your-org/vantus-whisper-small-police-scanner'
   );
   ```

2. Ensure the model repo on the Hub:
   - Has `trust_remote_code` disabled (for transformers.js compatibility), or
   - Follows the standard Whisper config/layout so `@xenova/transformers` can load it.

3. If you exported an ONNX‑optimized version for transformers.js, point to that model instead (see transformers.js docs for ONNX model loading).

---

### 3. Verify keyword spotting behaviour

Because the front‑end already:

- Uses **expanded urgent/warning keyword lists** tailored to police radio.
- Includes **fuzzy matching** (Levenshtein‑based) to catch minor ASR errors.

You should:

1. Re‑run a small suite of test clips (or the new police‑scanner‑based benchmarks) against the updated front‑end.
2. Confirm:
   - Urgent phrases like “shots fired”, “officer down”, “send backup”, “I’m hit” are more reliably detected.
   - False positives on routine radio chatter remain low.

If you observe systematic mis‑transcriptions even with the fine‑tuned model (e.g. “code 3” → “cold three”), add those variants to the keyword lists in `AudioDemo.tsx` to preserve recall.

---

### 4. Keep model R&D and UI decoupled

- All **training, pseudo‑labelling, evaluation, and exporting** should stay in this repo (`vantus-police-asr`).
- The **Vercel site** should only:
  - Reference the **final model ID**.
  - Consume transcripts and confidences.
  - Apply rule‑based escalation, logging, and UI logic.

This separation lets you iterate on the model (new checkpoints, new datasets, improved training) without destabilising the production UI, while still making it easy to swap in a better ASR backend.


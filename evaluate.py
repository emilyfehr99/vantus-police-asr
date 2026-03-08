"""
Evaluation script for comparing baseline vs fine-tuned Whisper on
a small manually-transcribed police radio test set.

The test set should be a local HF dataset (load_from_disk) with:
  - an 'audio' column (Audio feature, 16 kHz mono recommended)
  - a 'transcript' column with human-written text
"""

import argparse
from typing import Dict, Any

import numpy as np
import torch
from datasets import load_from_disk
from jiwer import wer, cer
from transformers import WhisperProcessor, WhisperForConditionalGeneration


def transcribe_dataset(ds, model_id: str) -> Dict[int, str]:
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    preds = {}
    for i in range(len(ds)):
        ex = ds[i]
        audio = ex["audio"]
        arr = np.asarray(audio["array"], dtype=np.float32)
        inputs = processor.feature_extractor(
            arr, sampling_rate=audio["sampling_rate"], return_tensors="pt"
        ).input_features.to(device)

        with torch.no_grad():
            generated_ids = model.generate(inputs)
        transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[
            0
        ]
        preds[i] = transcription.strip()
    return preds


def compute_metrics(refs, hyps) -> Dict[str, float]:
    return {
        "wer": float(wer(refs, hyps)),
        "cer": float(cer(refs, hyps)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-dataset-path",
        type=str,
        required=True,
        help="Path to manually-transcribed test dataset (load_from_disk).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="openai/whisper-small",
        help="Baseline Whisper model ID.",
    )
    parser.add_argument(
        "--finetuned-model",
        type=str,
        required=True,
        help="Fine-tuned Whisper model path or Hub ID.",
    )
    args = parser.parse_args()

    print(f"[Eval] Loading test dataset from {args.test_dataset_path}")
    ds = load_from_disk(args.test_dataset_path)["test"]

    refs = [ex["transcript"].strip() for ex in ds]

    print(f"[Eval] Transcribing with base model: {args.base_model}")
    base_hyps = transcribe_dataset(ds, args.base_model)
    base_metrics = compute_metrics(refs, [base_hyps[i] for i in range(len(ds))])
    print(f"[Base] WER: {base_metrics['wer']:.4f}, CER: {base_metrics['cer']:.4f}")

    print(f"[Eval] Transcribing with fine-tuned model: {args.finetuned_model}")
    ft_hyps = transcribe_dataset(ds, args.finetuned_model)
    ft_metrics = compute_metrics(refs, [ft_hyps[i] for i in range(len(ds))])
    print(f"[FT]   WER: {ft_metrics['wer']:.4f}, CER: {ft_metrics['cer']:.4f}")


if __name__ == "__main__":
    main()


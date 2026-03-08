"""
Domain adaptation / pseudo-labelled fine-tuning for Whisper on
`trentmkelly/police-scanner-audio`.

This script assumes you have already created a *segmented* dataset on disk
using `data_loader.py`, and optionally added a `pseudo_transcript` column
via a separate pseudo-labelling step.

You can:
  - Run pseudo-labelling offline (e.g., another script that runs a base
    Whisper model over `audio` and writes `pseudo_transcript` for high-
    confidence segments).
  - Point this script at that dataset to fine-tune a Whisper checkpoint.
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, Any

import torch
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)


@dataclass
class DataCollatorWhisper:
    processor: WhisperProcessor

    def __call__(self, features):
        audio_inputs = [f["input_features"] for f in features]
        labels = [f["labels"] for f in features]

        batch = {
            "input_features": torch.stack([torch.tensor(a) for a in audio_inputs]),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        return batch


def prepare_dataset_for_training(
    dataset_path: str,
    processor: WhisperProcessor,
    text_column: str = "pseudo_transcript",
) -> Any:
    ds = load_from_disk(dataset_path)["train"]

    # Filter out rows with missing/empty transcripts
    def _filter(example: Dict[str, Any]) -> bool:
        txt = example.get(text_column, "")
        return isinstance(txt, str) and len(txt.strip()) > 0

    ds = ds.filter(_filter)

    def _prepare(batch: Dict[str, Any]) -> Dict[str, Any]:
        audio = batch["audio"]
        # processor.feature_extractor expects a list of arrays
        inputs = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
        )
        input_features = inputs.input_features[0]

        with processor.as_target_processor():
            label_ids = processor(
                batch[text_column],
                return_tensors="pt",
            ).input_ids[0]

        return {
            "input_features": input_features,
            "labels": label_ids,
        }

    ds = ds.map(
        _prepare,
        remove_columns=[c for c in ds.column_names if c not in ("audio", text_column)],
    )
    ds.set_format(type="torch")
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        type=str,
        default="openai/whisper-small",
        help="Base Whisper model ID from Hugging Face Hub.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to segmented + pseudo-labelled dataset on disk (from data_loader + pseudo-labelling).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/whisper-small-police-scanner",
        help="Directory to save fine-tuned model.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="pseudo_transcript",
        help="Name of the column containing target transcripts.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[Model] Loading base Whisper model: {args.model_id}")
    processor = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id)

    # Recommended Whisper settings
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    print(f"[Data] Preparing dataset from {args.dataset_path}")
    train_ds = prepare_dataset_for_training(
        dataset_path=args.dataset_path,
        processor=processor,
        text_column=args.text_column,
    )

    print(f"[Data] Training samples: {len(train_ds)}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        logging_steps=50,
        save_steps=500,
        save_total_limit=3,
        prediction_loss_only=True,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
    )

    data_collator = DataCollatorWhisper(processor)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=data_collator,
        tokenizer=processor.tokenizer,
    )

    print("[Train] Starting fine-tuning...")
    trainer.train()
    print("[Train] Finished.")

    print(f"[Save] Saving model + processor to {args.output_dir}")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("[Done]")


if __name__ == "__main__":
    main()


"""
Export / publish a fine-tuned Whisper model for use in the Vantus web app.

Typical usage:
  - Push the fine-tuned checkpoint to the Hugging Face Hub.
  - Optionally export to ONNX for use with transformers.js / @xenova/transformers.
"""

import argparse

from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Local directory with fine-tuned model (trainer.save_model output).",
    )
    parser.add_argument(
        "--push-to-hub-id",
        type=str,
        default=None,
        help="If set, push model + processor to this Hub repo (e.g. your-org/vantus-whisper-police-small).",
    )
    args = parser.parse_args()

    print(f"[Export] Loading fine-tuned model from {args.model_dir}")
    model = WhisperForConditionalGeneration.from_pretrained(args.model_dir)
    processor = WhisperProcessor.from_pretrained(args.model_dir)

    if args.push_to_hub_id:
        print(f"[Hub] Pushing model to {args.push_to_hub_id}")
        model.push_to_hub(args.push_to_hub_id)
        processor.push_to_hub(args.push_to_hub_id)
        print("[Hub] Push complete.")
    else:
        print("[Export] No --push-to-hub-id provided; nothing to do.")


if __name__ == "__main__":
    main()


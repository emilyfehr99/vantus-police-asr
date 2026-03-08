"""
Data loader and segmentation utilities for `trentmkelly/police-scanner-audio`.

This module:
  - Loads the HF dataset.
  - Resamples audio to 16 kHz mono (Whisper default).
  - Segments long ~30 min MP3s into shorter chunks (e.g. 15–30 seconds).

It produces a *local* HF dataset (Arrow/Parquet) that train.py can consume
for pseudo-labelling and fine-tuning.
"""

import argparse
import os
from typing import Dict, Any

import numpy as np
import librosa
from datasets import Audio, Dataset, DatasetDict, load_dataset


def segment_audio(
    audio_array: np.ndarray,
    sampling_rate: int,
    segment_seconds: int,
) -> Dict[str, Any]:
    """
    Segment a long audio array into fixed-length chunks.
    Returns a dict with 'audio' as a list of segments.
    """
    segment_length = segment_seconds * sampling_rate
    total = len(audio_array)
    segments = []
    for start in range(0, total, segment_length):
        end = start + segment_length
        if end - start < segment_length // 2:
            break  # drop very short tail segments
        chunk = audio_array[start:end]
        segments.append({"array": chunk, "sampling_rate": sampling_rate})
    return {"segments": segments}


def prepare_dataset(
    dataset_name: str,
    split: str,
    max_files: int,
    segment_seconds: int,
    output_dir: str,
) -> None:
    """
    Stream police-scanner-audio, take the first `max_files` examples,
    resample to 16 kHz mono, segment each into shorter clips, and
    save the resulting segmented dataset locally.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"[HF] Loading dataset {dataset_name} ({split}) in streaming mode...")
    stream = load_dataset(dataset_name, split=split, streaming=True)

    # Convert a subset to an in-memory Dataset for processing/saving.
    rows = []
    for i, row in enumerate(stream):
        rows.append(row)
        if max_files and i + 1 >= max_files:
            break

    if not rows:
        raise RuntimeError("No rows loaded from dataset; check dataset_name/split.")

    base_ds = Dataset.from_list(rows)
    print(f"[HF] Loaded {len(base_ds)} base rows.")

    # Keep Audio column as paths only; we will decode with librosa to avoid torchcodec issues.
    base_ds = base_ds.cast_column("audio", Audio(sampling_rate=16000, mono=True, decode=False))

    def _map_segment(batch: Dict[str, Any]) -> Dict[str, Any]:
        audio = batch["audio"]
        # audio is a dict with 'path' (local cached file); decode via librosa
        path = audio.get("path")
        if not path:
            raise ValueError("Expected 'audio' to contain a 'path' field.")
        arr, sr = librosa.load(path, sr=16000, mono=True)
        seg = segment_audio(arr.astype(np.float32), sr, segment_seconds=segment_seconds)
        # Flatten segments so each row becomes multiple segment rows.
        out_audio = []
        dataset_id = []
        city = []
        path = []
        for s in seg["segments"]:
            out_audio.append(s)
            dataset_id.append(batch.get("id", ""))
            city.append(batch.get("city", ""))
            path.append(batch.get("path", ""))
        return {
            "audio": out_audio,
            "source_id": dataset_id,
            "city": city,
            "source_path": path,
        }

    print(f"[Seg] Segmenting audio into {segment_seconds}s clips at 16 kHz...")
    segmented = base_ds.map(
        _map_segment,
        batched=True,
        remove_columns=base_ds.column_names,
    )

    print(f"[Seg] Resulting segments: {len(segmented)}")

    ds_dict = DatasetDict({"train": segmented})
    print(f"[Save] Saving Arrow dataset to {output_dir} ...")
    ds_dict.save_to_disk(output_dir)
    print("[Done] Segmented dataset saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="trentmkelly/police-scanner-audio",
        help="Hugging Face dataset name.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=200,
        help="Max number of long recordings to sample (0 = all, but beware of size).",
    )
    parser.add_argument(
        "--segment-seconds",
        type=int,
        default=20,
        help="Length of each segment in seconds.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/segments_police_scanner",
        help="Directory to save the processed dataset.",
    )
    args = parser.parse_args()

    prepare_dataset(
        dataset_name=args.dataset,
        split=args.split,
        max_files=args.max_files,
        segment_seconds=args.segment_seconds,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()


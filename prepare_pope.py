import argparse
import io
import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image


DEFAULT_CONFIG_TO_GLOB = {
    "default": {
        "test": "data/test-*.parquet",
    },
    "full": {
        "adversarial": "Full/adversarial-*.parquet",
        "popular": "Full/popular-*.parquet",
        "random": "Full/random-*.parquet",
    },
}


def sanitize_filename(text: str) -> str:
    safe = []
    for ch in str(text):
        if ch.isalnum() or ch in {"-", "_"}:
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe)


def resolve_parquet_files(source_root: Path, config: str, split: str) -> list[Path]:
    try:
        pattern = DEFAULT_CONFIG_TO_GLOB[config][split]
    except KeyError as exc:
        raise ValueError(f"Unsupported POPE config/split combination: {config}/{split}") from exc

    parquet_files = sorted(source_root.glob(pattern))
    if not parquet_files:
        raise FileNotFoundError(
            f"Could not find POPE parquet files under {source_root} with pattern `{pattern}`"
        )
    return parquet_files


def load_source_dataframe(parquet_files: list[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(parquet_file) for parquet_file in parquet_files]
    if not frames:
        raise ValueError("No parquet frames were loaded for POPE.")
    return pd.concat(frames, ignore_index=True)


def extract_image_payload(image_value):
    if isinstance(image_value, dict):
        img_bytes = image_value.get("bytes")
        img_path = image_value.get("path")
        return img_bytes, img_path
    if isinstance(image_value, bytes):
        return image_value, None
    return None, None


def save_image(image_value, output_path: Path) -> None:
    img_bytes, img_path = extract_image_payload(image_value)

    if img_bytes:
        with Image.open(io.BytesIO(img_bytes)) as img:
            img.convert("RGB").save(output_path, format="JPEG")
        return

    if img_path:
        source_path = Path(img_path)
        if source_path.exists():
            shutil.copy2(source_path, output_path)
            return

    raise ValueError(f"Unsupported or missing POPE image payload for {output_path.name}")


def build_unified_records(df: pd.DataFrame, images_dir: Path) -> list[dict]:
    records = []
    images_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in df.iterrows():
        row_id = row.get("question_id") or row.get("id") or f"pope_{idx:06d}"
        image_name = f"{sanitize_filename(row_id)}.jpg"
        image_output_path = images_dir / image_name
        if not image_output_path.exists():
            save_image(row["image"], image_output_path)

        record = {
            "id": str(row.get("id") or row_id),
            "question": row["question"],
            "labels": row["answer"],
            "image_path": image_name,
        }
        if "category" in row and pd.notna(row["category"]):
            record["category"] = row["category"]
        records.append(record)

    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=str, default="./data/pope")
    parser.add_argument("--config", type=str, default="default", choices=["default", "full"])
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="For config=default use `test`; for config=full use one of adversarial/popular/random.",
    )
    parser.add_argument("--output_root", type=str, default="./data/pope")
    parser.add_argument("--output_name", type=str, default="data.json")
    args = parser.parse_args()

    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    parquet_files = resolve_parquet_files(source_root, args.config, args.split)
    df = load_source_dataframe(parquet_files)

    images_dir = output_root / "images"
    records = build_unified_records(df, images_dir)

    output_json = output_root / args.output_name
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=4)

    print(f"Saved {len(records)} samples to {output_json}")
    print(f"Images directory ready at {images_dir}")


if __name__ == "__main__":
    main()

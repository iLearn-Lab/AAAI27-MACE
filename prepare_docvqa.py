import argparse
import json
import shutil
from pathlib import Path


DEFAULT_SPLIT_TO_FILE = {
    "train": "train_v1.0_withQT.json",
    "val": "val_v1.0_withQT.json",
    "test": "test_v1.0.json",
}


def load_source_annotations(source_root: Path, split: str) -> dict:
    qas_dir = source_root / "spdocvqa_qas"
    qas_file = qas_dir / DEFAULT_SPLIT_TO_FILE[split]
    if not qas_file.exists():
        raise FileNotFoundError(f"Missing annotation file: {qas_file}")
    with qas_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_unified_records(source_payload: dict) -> list[dict]:
    records = []
    for item in source_payload["data"]:
        image_name = Path(item["image"]).name
        answers = item.get("answers") or []
        record = {
            "id": str(item["questionId"]).zfill(10),
            "question": item["question"],
            "labels": answers,
            "image_path": image_name,
        }
        records.append(record)
    return records


def ensure_images_entry(source_root: Path, target_root: Path, mode: str) -> None:
    source_images = source_root / "spdocvqa_images"
    target_images = target_root / "images"
    if not source_images.exists():
        raise FileNotFoundError(f"Missing image directory: {source_images}")

    if target_images.is_symlink():
        return

    if target_images.exists():
        if target_images.is_dir():
            is_empty_dir = not any(target_images.iterdir())
            if not is_empty_dir:
                return
            target_images.rmdir()
        else:
            return

    if mode == "symlink":
        target_images.symlink_to(source_images.resolve(), target_is_directory=True)
        return

    if mode == "copy":
        shutil.copytree(source_images, target_images)
        return

    raise ValueError(f"Unsupported images mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=str, default="./data/docvqa")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--output_root", type=str, default="./data/docvqa")
    parser.add_argument("--output_name", type=str, default="data.json")
    parser.add_argument("--images_mode", type=str, default="symlink", choices=["symlink", "copy"])
    args = parser.parse_args()

    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    source_payload = load_source_annotations(source_root, args.split)
    records = build_unified_records(source_payload)

    output_json = output_root / args.output_name
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=4)

    ensure_images_entry(source_root, output_root, args.images_mode)

    print(f"Saved {len(records)} samples to {output_json}")
    print(f"Images directory ready at {output_root / 'images'}")


if __name__ == "__main__":
    main()

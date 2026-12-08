import argparse
import json
import shutil
from pathlib import Path


DEFAULT_SPLIT_TO_FILE = {
    "test": "test_questions.jsonl",
}


def load_source_questions(source_root: Path, split: str) -> list[dict]:
    questions_file = source_root / DEFAULT_SPLIT_TO_FILE[split]
    if not questions_file.exists():
        raise FileNotFoundError(f"Missing VSTAR questions file: {questions_file}")

    records = []
    with questions_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {questions_file}:{line_no}") from exc
    return records


def build_unified_records(source_root: Path, source_payload: list[dict]) -> tuple[list[dict], list[str]]:
    records = []
    image_paths = []

    for idx, item in enumerate(source_payload):
        image_path = item.get("image")
        question = item.get("text")
        label = item.get("label")
        if not image_path or not question or label is None:
            raise ValueError(f"Invalid VSTAR item at index {idx}: {item}")

        image_file = source_root / image_path
        if not image_file.exists():
            raise FileNotFoundError(f"Missing VSTAR image: {image_file}")

        record = {
            "id": str(item.get("question_id", idx)),
            "question": question,
            "labels": [str(label)],
            "image_path": image_path,
            "category": item.get("category", ""),
        }
        records.append(record)
        image_paths.append(image_path)

    return records, image_paths


def ensure_images_entry(
    source_root: Path,
    target_root: Path,
    image_paths: list[str],
    mode: str,
) -> None:
    target_images = target_root / "images"

    if target_images.exists() and target_images.resolve() == source_root.resolve():
        return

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
        target_images.symlink_to(source_root.resolve(), target_is_directory=True)
        return

    if mode == "copy":
        target_images.mkdir(parents=True, exist_ok=True)
        for rel_path in sorted(set(image_paths)):
            source_file = source_root / rel_path
            target_file = target_images / rel_path
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, target_file)
        return

    raise ValueError(f"Unsupported images mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=str, default="./data/vstar_raw")
    parser.add_argument("--split", type=str, default="test", choices=list(DEFAULT_SPLIT_TO_FILE.keys()))
    parser.add_argument("--output_root", type=str, default="./data/vstar")
    parser.add_argument("--output_name", type=str, default="data.json")
    parser.add_argument("--images_mode", type=str, default="symlink", choices=["symlink", "copy"])
    args = parser.parse_args()

    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    source_payload = load_source_questions(source_root, args.split)
    records, image_paths = build_unified_records(source_root, source_payload)

    output_json = output_root / args.output_name
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=4)

    ensure_images_entry(source_root, output_root, image_paths, args.images_mode)

    print(f"Saved {len(records)} samples to {output_json}")
    print(f"Images directory ready at {output_root / 'images'}")


if __name__ == "__main__":
    main()

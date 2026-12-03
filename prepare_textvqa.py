"""Prepare the official TextVQA validation annotations for the Qwen example."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("data/textvqa"))
    args = parser.parse_args()

    with args.annotations.open(encoding="utf-8") as source:
        annotations = json.load(source)["data"]

    records = []
    for index, sample in enumerate(annotations):
        image_name = f"{sample['image_id']}.jpg"
        image = args.output_root / "images" / image_name
        if not image.is_file():
            raise FileNotFoundError(f"Missing TextVQA image: {image}")
        records.append({
            "id": f"{index:010d}",
            "question": sample["question"],
            "labels": sample["answers"],
            "image_path": image_name,
        })

    output = args.output_root / "data.json"
    with output.open("w", encoding="utf-8") as target:
        json.dump(records, target, indent=2, ensure_ascii=False)
    print(f"Prepared {len(records)} examples in {output}")


if __name__ == "__main__":
    main()

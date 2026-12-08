# Data preparation

Download the datasets from the links in the [README](../README.md). Each benchmark is prepared as `data/<dataset>/data.json` with the corresponding images under `data/<dataset>/images/`. Dataset images and model weights are not bundled.

- **TextVQA:** Follow the README for the 5,000 validation samples.
- **DocVQA (Task 1):** Extract `spdocvqa_qas/val_v1.0_withQT.json` and `spdocvqa_images/` under a common directory, then run `python prepare_docvqa.py --source_root /path/to/docvqa --split val`. The expected count is 5,349.
- **POPE:** Download the default subset's `data/test-*.parquet` files, keeping their relative paths, then run `python prepare_pope.py --source_root /path/to/pope --config default --split test`. The expected count is 9,000.
- **V\*:** Use the benchmark distribution containing `test_questions.jsonl` and the image files referenced by it. Run `python prepare_vstar.py --source_root /path/to/vstar`. The expected count is 191.

`bash scripts/run.sh --list` lists the released configurations. MMMU and Qwen/V\* are not included in this release. Use `--dry-run` to inspect settings without loading data or models and `--limit` for smoke tests. The selected configuration, predictions, and scores are saved in a new directory under `outputs/`.

The evaluator uses the original reporting rules: at least one normalized reference match for TextVQA, normalized substring matching for DocVQA, yes/no accuracy for POPE, and answer-option matching for V\*.

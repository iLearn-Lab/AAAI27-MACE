"""Select one MACE main-table model and benchmark."""

import argparse
import json
from pathlib import Path

from .profiles import LLAVA, PROFILES, QWEN, SIZES, describe, with_size


def main():
    p = argparse.ArgumentParser(prog='bash scripts/run.sh', description=__doc__)
    p.add_argument('--model', default=QWEN, choices=(QWEN, LLAVA))
    p.add_argument('--dataset', default='textvqa', choices=SIZES)
    p.add_argument('--data', type=Path, help='Directory containing data.json and images/.')
    p.add_argument('--output', type=Path, help='New directory for predictions and scores.')
    p.add_argument('--limit', type=int, default=0, help='Use the first N examples for a smoke test; 0 runs the evaluation split.')
    p.add_argument('--list', action='store_true', help='List available model and dataset pairs.')
    p.add_argument('--dry-run', action='store_true', help='Print the resolved profile without loading data or a model.')
    args = p.parse_args()
    if args.list:
        for model, dataset in PROFILES:
            print(f'{model:18s} {dataset}')
        return

    profile = PROFILES.get((args.model, args.dataset))
    if profile is None:
        p.error(f'{args.model}/{args.dataset} is not available. See --list.')
    profile = with_size(profile)
    if not 0 <= args.limit <= profile.evaluated:
        p.error(f'--limit must be between 0 and {profile.evaluated}.')
    model_path = 'qwen' if args.model == QWEN else 'llava'
    data = args.data or Path('data') / args.dataset
    out = args.output or Path('outputs') / f'{model_path}_{args.dataset}'
    if args.dry_run:
        print(json.dumps({**describe(profile), 'data': str(data), 'output': str(out), 'limit': args.limit}, indent=2))
        return
    from .runner import run

    try:
        run(profile, data, out, args.limit)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()

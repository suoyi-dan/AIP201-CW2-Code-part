"""Evaluate rerun checkpoints and rebuild statistics without replacing submitted evidence."""
import argparse
import json
from pathlib import Path

from cw2.analysis import aggregate_results, export_subgroup_diagnostics
from cw2.data import sha256
from cw2.evaluation import export_test_predictions

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, default=Path('runs_reproduction'))
    parser.add_argument('--output', type=Path, default=Path('results_reproduction'))
    parser.add_argument('--data-root', type=Path,
                        help='Prepared image data; required only when predictions must be generated.')
    args = parser.parse_args()
    runs = ROOT / args.runs
    output = ROOT / args.output
    data = ROOT / args.data_root if args.data_root is not None else ROOT / 'data_metadata'
    if output.exists():
        raise FileExistsError('Choose a new results directory; existing evidence is never overwritten.')
    for method in ('scratch', 'frozen'):
        for seed in (42, 43, 44):
            run = runs / f'{method}_seed{seed}'
            metrics_path = run / 'test' / 'metrics.json'
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
                if metrics['checkpoint_sha256'] != sha256(run / 'best.pt'):
                    raise ValueError(f'Saved predictions do not match the checkpoint: {run.name}')
            else:
                if args.data_root is None:
                    raise ValueError('Provide --data-root to evaluate newly trained checkpoints.')
                export_test_predictions(run / 'best.pt', data, run / 'test')
    summary, paired = aggregate_results(ROOT, data, runs_root=runs, output_root=output)
    subgroup = export_subgroup_diagnostics(ROOT, runs_root=runs, output_root=output)
    print(json.dumps({'runs': summary, 'paired': paired, 'subgroup': subgroup}, indent=2))


if __name__ == '__main__':
    main()

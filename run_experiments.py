"""Execute the supplied training notebooks in fresh Jupyter kernels."""
import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import nbformat
from traitlets.config import Config
from cw2.notebooks import execute_notebook

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--output-root', default='runs')
    parser.add_argument('--executed-root', default='executed_notebooks')
    parser.add_argument('--data-root', type=Path, help='Prepared data path, relative to this project by default.')
    args = parser.parse_args()
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.environ['IPYTHONDIR'] = str(ROOT / '_checks' / 'ipython')
    os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / '_checks' / 'jupyter_runtime')
    output = ROOT / args.executed_root
    output.mkdir(parents=True, exist_ok=True)
    config = Config()
    config.KernelManager.transport_encryption = 'auto'
    for seed in args.seeds:
        for method, filename in [('scratch', '01_train_scratch.ipynb'),
                                  ('frozen', '02_train_frozen.ipynb')]:
            destination = output / f'{method}_seed{seed}.ipynb'
            history_path = ROOT / args.output_root / f'{method}_seed{seed}' / 'history.json'
            expected = 60 if method == 'scratch' else 30
            if history_path.exists():
                history = json.loads(history_path.read_text())
                if len(history['val_loss']) == expected and destination.exists():
                    print(f'Already complete: {method}, seed {seed}', flush=True)
                    continue
                raise RuntimeError(f'Existing incomplete run needs review: {method}, seed {seed}')
            notebook = nbformat.read(ROOT / filename, as_version=4)
            for cell in notebook.cells:
                if cell.cell_type == 'code':
                    cell.source = re.sub(r'^SEED = \d+', f'SEED = {seed}', cell.source, flags=re.M)
                    cell.source = re.sub(r'^RUN_TRAINING = (?:False|True)', 'RUN_TRAINING = True', cell.source, flags=re.M)
                    cell.source = re.sub(r"^OUTPUT_ROOT = .*", f'OUTPUT_ROOT = PROJECT / {args.output_root!r}', cell.source, flags=re.M)
                    if args.data_root is not None:
                        cell.source = re.sub(r'^DATA_ROOT = .*',
                            f'DATA_ROOT = PROJECT / {args.data_root.as_posix()!r}', cell.source, flags=re.M)
            print(f'Starting {method}, seed {seed}, {expected} epochs', flush=True)
            try:
                executed = execute_notebook(notebook, ROOT, config=config)
                nbformat.write(executed, destination)
            except BaseException:
                nbformat.write(notebook, output / f'{method}_seed{seed}_interrupted.ipynb')
                raise
            print(f'Completed {method}, seed {seed}', flush=True)


if __name__ == '__main__':
    main()

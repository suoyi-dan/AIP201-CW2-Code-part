"""Execute any notebook with the launching Python; contains no inference logic."""
import argparse
import asyncio
import os
from pathlib import Path
import sys
import warnings

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from traitlets.config import Config


def execute_notebook(notebook, directory, timeout=None, config=None):
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    warnings.filterwarnings('ignore',
        message='Proactor event loop does not implement add_reader.*', category=RuntimeWarning)
    config = config or Config()
    config.KernelManager.transport_encryption = 'auto'
    manager = KernelManager(kernel_name='python3', config=config)
    manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(notebook, timeout=timeout, km=manager, config=config,
                            resources={'metadata': {'path': str(Path(directory).resolve())}})
    try:
        return client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        if client.kc is not None:
            client.kc.stop_channels()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('notebook', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    source = args.notebook.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new executed-notebook output; existing files are preserved.')
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    executed = execute_notebook(notebook, source.parent, timeout=args.timeout)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(executed, output)
    for cell in executed.cells:
        for item in cell.get('outputs', []):
            if item.output_type == 'stream':
                print(item.text, end='', file=sys.stderr if item.name == 'stderr' else sys.stdout)


if __name__ == '__main__':
    main()

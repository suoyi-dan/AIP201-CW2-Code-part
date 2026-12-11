"""Explicit final-test export; never called from model selection or fit."""
import csv
import json
from pathlib import Path

import torch

from .data import make_loader, sha256
from .engine import load_checkpoint


def metrics_from_confusion(matrix):
    matrix = matrix.double()
    true_positive = matrix.diag()
    f1 = 2 * true_positive / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return {'accuracy': float(true_positive.sum() / matrix.sum()),
            'macro_f1': float(f1.mean())}


@torch.no_grad()
def export_test_predictions(checkpoint_path, data_root, output_dir, evaluation_device='cpu'):
    torch.set_num_threads(2)
    model, checkpoint, device = load_checkpoint(checkpoint_path, torch.device(evaluation_device))
    if sha256(Path(data_root) / 'manifest_clean.csv') != checkpoint['data']['manifest_sha256']:
        raise ValueError('Dataset manifest differs from the training manifest')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    loader = make_loader(data_root, 'test', batch_size=32)
    rows, offset = [], 0
    confusion = torch.zeros(37, 37, dtype=torch.long)
    for xb, yb in loader:
        probabilities = model(xb.to(device)).softmax(1).cpu()
        predictions = probabilities.argmax(1)
        for i, (label, prediction) in enumerate(zip(yb.tolist(), predictions.tolist())):
            meta = loader.dataset.samples[offset + i]
            confusion[label, prediction] += 1
            rows.append({
                'name': meta['name'], 'path': meta['path'],
                'group_id': meta['source_photo_group'], 'species': meta['species'],
                'true_label': label, 'true_class': checkpoint['classes'][label]['breed'],
                'pred_label': prediction, 'pred_class': checkpoint['classes'][prediction]['breed'],
                'confidence': float(probabilities[i, prediction]),
                'correct': int(label == prediction),
                **{f'p_{c}': float(probabilities[i, c]) for c in range(37)},
            })
        offset += len(yb)
    with (output_dir / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = metrics_from_confusion(confusion)
    metrics['species_accuracy'] = {
        name: sum(r['correct'] for r in rows if r['species'] == value) /
              sum(r['species'] == value for r in rows)
        for value, name in [('1', 'cat'), ('2', 'dog')]
    }
    metrics['n_test'] = len(rows)
    metrics['checkpoint_sha256'] = sha256(checkpoint_path)
    metrics['method'] = checkpoint['config']['method']
    metrics['seed'] = checkpoint['config']['seed']
    metrics['evaluation_device'] = str(device)
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (output_dir / 'confusion.json').write_text(json.dumps(confusion.tolist()), encoding='utf-8')
    return metrics

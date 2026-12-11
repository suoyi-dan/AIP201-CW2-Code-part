"""Create a deterministic 20-case visual audit from seed-42 frozen-model failures."""
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from cw2.analysis import save_csv
from cw2.data import read_manifest, rgb_image, preprocess_one, PREPROCESS
from cw2.engine import load_checkpoint, class_contribution

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'oxford_versions' / 'keep_11'


def main(data_root=None, output_dir=None):
    data_root = Path(data_root) if data_root is not None else DATA
    output = Path(output_dir) if output_dir is not None else ROOT / 'results' / 'error_review'
    if (output / 'audit_20_cases.csv').exists():
        raise FileExistsError('Existing reviewed annotations are preserved; choose a new --output directory.')
    torch.set_num_threads(2)
    rows = read_manifest(ROOT / 'runs' / 'frozen_seed42' / 'test' / 'predictions.csv')
    selected = []
    for species in ('1', '2'):
        errors = sorted([r for r in rows if r['species'] == species and r['correct'] == '0'],
                        key=lambda r: (float(r['confidence']), r['name']))
        indices = np.linspace(0, len(errors) - 1, min(10, len(errors)), dtype=int)
        selected.extend(errors[int(index)] for index in indices)
    assert len(selected) >= 15
    output.mkdir(parents=True, exist_ok=True)
    model, _, device = load_checkpoint(ROOT / 'runs' / 'frozen_seed42' / 'best.pt', torch.device('cpu'))
    review = []
    mean = torch.tensor(PREPROCESS['mean']).view(3,1,1)
    std = torch.tensor(PREPROCESS['std']).view(3,1,1)
    for start in range(0, len(selected), 5):
        batch = selected[start:start+5]
        fig, axes = plt.subplots(len(batch), 3, figsize=(11, 3.2 * len(batch)), squeeze=False)
        for offset, row in enumerate(batch):
            case_id = start + offset + 1
            source = data_root / row['path']
            with Image.open(source) as image:
                axes[offset, 0].imshow(rgb_image(image))
            xb = preprocess_one(source)
            shown = (xb[0] * std + mean).clamp(0,1).permute(1,2,0).numpy()
            axes[offset,1].imshow(shown)
            maps = class_contribution(model, xb.to(device), torch.tensor([int(row['pred_label'])], device=device))
            heat = torch.nn.functional.interpolate(maps[:,None], size=(224,224), mode='bilinear', align_corners=False)[0,0].cpu().numpy()
            axes[offset,2].imshow(shown)
            axes[offset,2].imshow(heat, cmap='magma', alpha=0.45)
            axes[offset,0].set_title(f"Case {case_id:02d}: {row['name']}\nTrue: {row['true_class']}", fontsize=10)
            axes[offset,1].set_title(f"Model input: center crop\nPred: {row['pred_class']} ({float(row['confidence']):.1%})", fontsize=10)
            axes[offset,2].set_title('Predicted-class contribution (coarse)', fontsize=10)
            for ax in axes[offset]:
                ax.axis('off')
            review.append({'case_id': case_id, 'name': row['name'], 'species': row['species'],
                           'true_class': row['true_class'], 'pred_class': row['pred_class'],
                           'confidence': row['confidence'], 'failure_category': 'pending_visual_review',
                           'visible_evidence': '', 'specific_improvement': ''})
        fig.tight_layout()
        fig.savefig(output / f'review_sheet_{start//5+1:02d}.png', dpi=140)
        plt.close(fig)
    save_csv(output / 'audit_20_cases.csv', review)
    (output / 'selection_protocol.json').write_text(json.dumps({
        'model': 'frozen_seed42', 'n_audited': len(review),
        'protocol': 'Ten cat and ten dog errors sampled at evenly spaced confidence ranks, with name tie-breaking.',
        'scope': 'Qualitative audit deliberately balanced by species; category frequencies describe these cases, not all test errors.',
        'explanation_scope': 'Class maps decompose logits spatially; coarse maps are not causal evidence.'
    }, indent=2), encoding='utf-8')
    print('Prepared', len(review), 'cases for genuine visual review.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'error_review')
    args = parser.parse_args()
    main(args.data_root, args.output)

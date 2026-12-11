"""Paired comparisons, photo-group bootstrap and evidence exports."""
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import torch

from .data import read_manifest, make_loader, preprocess_one
from .engine import load_checkpoint, synchronise_device
from .evaluation import metrics_from_confusion


def save_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confusion_metrics(rows):
    matrix = torch.zeros(37, 37, dtype=torch.long)
    for row in rows:
        matrix[int(row['true_label']), int(row['pred_label'])] += 1
    return metrics_from_confusion(matrix)


def paired_comparison(scratch, frozen, unique_names, bootstrap_repeats=10000):
    assert [r['name'] for r in scratch] == [r['name'] for r in frozen]
    assert [r['true_label'] for r in scratch] == [r['true_label'] for r in frozen]
    selected = [(a, b) for a, b in zip(scratch, frozen) if a['name'] in unique_names]
    assert len(selected) == 3661
    b = sum(int(a['correct']) == 1 and int(c['correct']) == 0 for a, c in selected)
    c = sum(int(a['correct']) == 0 and int(c['correct']) == 1 for a, c in selected)
    pvalue = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    groups = sorted({row['group_id'] for row in scratch})
    index = {group: i for i, group in enumerate(groups)}
    sizes = np.zeros(len(groups), dtype=np.int64)
    differences = np.zeros(len(groups), dtype=np.int64)
    for a, f in zip(scratch, frozen):
        i = index[a['group_id']]
        sizes[i] += 1
        differences[i] += int(f['correct']) - int(a['correct'])
    rng = np.random.default_rng(2026)
    bootstrap = []
    for start in range(0, bootstrap_repeats, 250):
        drawn = rng.integers(0, len(groups), size=(min(250, bootstrap_repeats-start), len(groups)))
        bootstrap.extend((differences[drawn].sum(1) / sizes[drawn].sum(1)).tolist())
    return {
        'primary_seed': 42, 'exact_mcnemar_n_unique': len(selected),
        'scratch_only_correct_unique': b, 'frozen_only_correct_unique': c,
        'exact_mcnemar_two_sided_p': pvalue,
        'full_test_accuracy_gain': float(differences.sum() / sizes.sum()),
        'full_test_gain_cluster_bootstrap_95ci': np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        'photo_groups': len(groups), 'bootstrap_repeats': bootstrap_repeats,
        'bootstrap_seed': 2026,
        'inference_scope': 'Conditional on the fixed split and seed-42 fitted models; photo groups resampled jointly.',
    }


def aggregate_results(project, data_root, runs_root=None, output_root=None):
    project, data_root = Path(project), Path(data_root)
    runs_root = Path(runs_root) if runs_root is not None else project / 'runs'
    output = Path(output_root) if output_root is not None else project / 'results'
    output.mkdir(parents=True, exist_ok=True)
    unique_names = {r['name'] for r in read_manifest(data_root / 'manifest_test_unique_sensitivity.csv')}
    all_rows, summary, class_rows = {}, [], []
    for method in ('scratch', 'frozen'):
        method_metrics = []
        for seed in (42, 43, 44):
            run = runs_root / f'{method}_seed{seed}'
            rows = read_manifest(run / 'test' / 'predictions.csv')
            all_rows[method, seed] = rows
            metrics = json.loads((run / 'test' / 'metrics.json').read_text())
            history = json.loads((run / 'history.json').read_text())
            cfg = json.loads((run / 'config.json').read_text())
            unique_metrics = confusion_metrics([r for r in rows if r['name'] in unique_names])
            record = {
                'method': method, 'seed': seed, 'accuracy': metrics['accuracy'],
                'macro_f1': metrics['macro_f1'], 'unique_accuracy': unique_metrics['accuracy'],
                'unique_macro_f1': unique_metrics['macro_f1'],
                'cat_accuracy': metrics['species_accuracy']['cat'],
                'dog_accuracy': metrics['species_accuracy']['dog'],
                'training_seconds': sum(history['epoch_seconds']),
                'epochs': len(history['val_loss']),
                'best_validation_epoch': int(np.argmin(history['val_loss'])) + 1,
                'best_validation_loss': min(history['val_loss']),
                'best_epoch_validation_accuracy': history['val_acc'][int(np.argmin(history['val_loss']))],
                'total_parameters': cfg['total_parameters'],
                'trainable_parameters': cfg['trainable_parameters'],
                'checkpoint_bytes': (run / 'best.pt').stat().st_size,
            }
            summary.append(record)
            method_metrics.append(record)
            if seed == 42:
                for label in range(37):
                    actual = [r for r in rows if int(r['true_label']) == label]
                    class_rows.append({'method': method, 'label': label, 'breed': actual[0]['true_class'],
                        'species': actual[0]['species'], 'n_test': len(actual),
                        'correct': sum(int(r['correct']) for r in actual),
                        'accuracy': sum(int(r['correct']) for r in actual) / len(actual)})
        aggregate = {'method': method}
        for key in ('accuracy', 'macro_f1', 'unique_accuracy', 'unique_macro_f1',
                    'cat_accuracy', 'dog_accuracy', 'training_seconds'):
            values = [r[key] for r in method_metrics]
            aggregate[key + '_mean'] = float(np.mean(values))
            aggregate[key + '_std'] = float(np.std(values, ddof=1))
        (output / f'{method}_aggregate.json').write_text(json.dumps(aggregate, indent=2), encoding='utf-8')
    save_csv(output / 'run_summary.csv', summary)
    save_csv(output / 'per_class_seed42.csv', class_rows)
    paired = paired_comparison(all_rows['scratch', 42], all_rows['frozen', 42], unique_names)
    (output / 'paired_statistics.json').write_text(json.dumps(paired, indent=2), encoding='utf-8')
    return summary, paired


def export_subgroup_diagnostics(project, runs_root=None, output_root=None):
    project = Path(project)
    runs_root = Path(runs_root) if runs_root is not None else project / 'runs'
    output = Path(output_root) if output_root is not None else project / 'results'
    output.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(runs_root/'frozen_seed42/test/predictions.csv')
    errors = [row for row in rows if row['correct']=='0']
    pairs = Counter((row['true_class'],row['pred_class']) for row in errors)
    bully = {'american_bulldog','american_pit_bull_terrier','staffordshire_bull_terrier'}
    dogs = [row for row in rows if row['species']=='2']
    dog_errors = [row for row in dogs if row['correct']=='0']
    subgroup = [row for row in dogs if row['true_class'] in bully]
    subgroup_errors = [row for row in subgroup if row['correct']=='0']
    result = {'frozen_seed42_total_errors':len(errors),
              'cat_errors':sum(row['species']=='1' for row in errors),
              'dog_errors':len(dog_errors), 'bully_type_n_test':len(subgroup),
              'bully_type_n_errors':len(subgroup_errors),
              'bully_type_error_fraction_of_dog_errors':len(subgroup_errors)/len(dog_errors),
              'most_common_directed_confusions':[{'true_class':a,'pred_class':b,'n':n}
                                                 for (a,b),n in pairs.most_common(10)]}
    (output/'subgroup_diagnostics_seed42.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


@torch.no_grad()
def benchmark_checkpoint(checkpoint_path, sample_path, repeats=100):
    torch.set_num_threads(2)
    model, checkpoint, device = load_checkpoint(checkpoint_path)
    xb = preprocess_one(sample_path).to(device)
    for _ in range(10):
        model(xb)
    times = []
    for _ in range(repeats):
        synchronise_device(device)
        start = time.perf_counter()
        model(xb)
        synchronise_device(device)
        times.append((time.perf_counter() - start) * 1000)
    end_to_end = []
    for _ in range(30):
        synchronise_device(device)
        start = time.perf_counter()
        model(preprocess_one(sample_path).to(device))
        synchronise_device(device)
        end_to_end.append((time.perf_counter() - start) * 1000)
    return {'method': checkpoint['config']['method'], 'device': str(device),
            'batch_size': 1, 'warmup_repeats': 10, 'forward_repeats': repeats,
            'forward_median_ms': float(np.median(times)),
            'forward_mean_ms': float(np.mean(times)),
            'forward_std_ms': float(np.std(times, ddof=1)),
            'image_read_preprocess_and_forward_median_ms': float(np.median(end_to_end)),
            'checkpoint_loading_excluded': True}


@torch.no_grad()
def export_feature_audit(checkpoint_path, data_root, output, evaluation_device='cpu'):
    torch.set_num_threads(2)
    model, checkpoint, device = load_checkpoint(checkpoint_path, torch.device(evaluation_device))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    representations = {}
    for split in ('train', 'test'):
        loader = make_loader(data_root, split, batch_size=32, augment=False)
        # make_loader shuffles training; use sequential order explicitly for metadata alignment.
        loader = torch.utils.data.DataLoader(loader.dataset, batch_size=32, shuffle=False, num_workers=0)
        features, labels = [], []
        for xb, yb in loader:
            maps = model.feature_maps(xb.to(device))
            features.append(model.avgpool(maps).flatten(1).cpu())
            labels.append(yb)
        representations[split] = (torch.cat(features), torch.cat(labels), loader.dataset.samples)
    train_features, train_labels, _ = representations['train']
    prototypes = torch.stack([train_features[train_labels == label].mean(0) for label in range(37)])
    prototypes = torch.nn.functional.normalize(prototypes, dim=1)
    test_features, labels, rows = representations['test']
    similarity = torch.nn.functional.normalize(test_features, dim=1) @ prototypes.T
    predictions = torch.cat([model.fc(chunk.to(device)).argmax(1).cpu()
                             for chunk in test_features.split(32)])
    error_rows = []
    for index, row in enumerate(rows):
        true_label, predicted = int(labels[index]), int(predictions[index])
        if true_label != predicted:
            error_rows.append({'name': row['name'], 'true_label': true_label, 'pred_label': predicted,
                'true_class': row['breed'], 'pred_class': checkpoint['classes'][predicted]['breed'],
                'true_prototype_cosine': float(similarity[index, true_label]),
                'pred_prototype_cosine': float(similarity[index, predicted]),
                'closer_to_predicted_prototype': int(similarity[index, predicted] > similarity[index, true_label])})
    save_csv(output / 'prototype_error_evidence.csv', error_rows)
    pairs = []
    matrix = prototypes @ prototypes.T
    for a in range(37):
        for b in range(a + 1, 37):
            pairs.append({'class_a': checkpoint['classes'][a]['breed'],
                          'class_b': checkpoint['classes'][b]['breed'], 'cosine': float(matrix[a,b])})
    pairs.sort(key=lambda r: r['cosine'], reverse=True)
    save_csv(output / 'training_prototype_similarity.csv', pairs)
    stats = {'n_errors': len(error_rows),
             'fraction_errors_closer_to_predicted_prototype': float(np.mean([r['closer_to_predicted_prototype'] for r in error_rows])),
             'prototypes_built_from': 'training split only; deterministic evaluation preprocessing',
             'mean_true_cosine_errors': float(np.mean([r['true_prototype_cosine'] for r in error_rows])),
             'mean_pred_cosine_errors': float(np.mean([r['pred_prototype_cosine'] for r in error_rows]))}
    for species, name in [(1,'cat'),(2,'dog')]:
        values = [float(matrix[a,b]) for a in range(37) for b in range(a+1,37)
                  if checkpoint['classes'][a]['species']==species and checkpoint['classes'][b]['species']==species]
        stats[f'{name}_within_species_prototype_mean_cosine'] = float(np.mean(values))
    (output / 'prototype_summary.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    return stats

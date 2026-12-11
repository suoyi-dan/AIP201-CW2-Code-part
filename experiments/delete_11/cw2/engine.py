"""Course-style epoch loops, complete checkpoints and single-sample helpers."""
import copy
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
import torchvision

from .data import PREPROCESS, make_loader, preprocess_one, set_seed, sha256, validate_data
from .models import make_model


@dataclass
class TrainConfig:
    method: str
    seed: int = 42
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    cpu_threads: int = 2


def synchronise_device(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; inspect the input and learning rate.')
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            count += len(yb)
    return {'loss': loss_sum / count, 'acc': correct / count}


def fit(config, data_root, output_root, pretrained_path=None):
    if config.method not in ('scratch', 'frozen') or config.epochs < 1:
        raise ValueError('Invalid training configuration')
    if config.method == 'frozen' and pretrained_path is None:
        raise ValueError('Frozen training requires the official ImageNet checkpoint.')
    torch.set_num_threads(config.cpu_threads)
    data_info = validate_data(data_root)
    run_dir = Path(output_root) / f'{config.method}_seed{config.seed}'
    if run_dir.exists():
        raise FileExistsError(f'Keep previous evidence; choose a new output root: {run_dir}')
    set_seed(config.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = make_model(config.method, pretrained_path).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(data_root, 'train', config.batch_size, config.seed)
    val_loader = make_loader(data_root, 'val', config.batch_size, config.seed)
    classes = json.loads((Path(data_root) / 'classes.json').read_text(encoding='utf-8'))
    metadata = {
        'format_version': 1, 'architecture': 'resnet18_basicblock_2_2_2_2',
        'config': asdict(config), 'classes': classes, 'preprocess': copy.deepcopy(PREPROCESS),
        'data_variant': 'delete_11', 'data': data_info, 'split_seed': 42,
        'pretrained_weights': 'ResNet18_Weights.IMAGENET1K_V1' if config.method == 'frozen' else None,
        'pretrained_sha256': sha256(pretrained_path) if config.method == 'frozen' else None,
        'environment': {'python': platform.python_version(), 'torch': str(torch.__version__),
                        'torchvision': str(torchvision.__version__), 'device': str(device),
                        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None},
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'selection': 'minimum validation cross entropy; earliest epoch on ties',
    }
    run_dir.mkdir(parents=True)
    (run_dir / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    history = {key: [] for key in ('train_loss', 'train_acc', 'val_loss', 'val_acc', 'epoch_seconds')}
    best_loss = float('inf')
    for epoch in range(1, config.epochs + 1):
        synchronise_device(device)
        start = time.perf_counter()
        train = run_epoch(model, train_loader, criterion, device, optimizer)
        val = run_epoch(model, val_loader, criterion, device)
        synchronise_device(device)
        history['epoch_seconds'].append(time.perf_counter() - start)
        for prefix, metrics in [('train', train), ('val', val)]:
            for key, value in metrics.items():
                history[f'{prefix}_{key}'].append(value)
        if val['loss'] < best_loss:
            best_loss = val['loss']
            checkpoint = {**metadata, 'epoch': epoch, 'val_metrics': val,
                          'model_state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            torch.save(checkpoint, run_dir / 'best.pt')
        (run_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        print(f"epoch {epoch}/{config.epochs} | train_loss {train['loss']:.4f} | "
              f"val_loss {val['loss']:.4f} | val_acc {val['acc']:.4f}", flush=True)
    return run_dir, history


def load_checkpoint(path, device=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1 or checkpoint.get('preprocess') != PREPROCESS:
        raise ValueError('Unsupported checkpoint format or preprocessing configuration')
    if checkpoint.get('architecture') != 'resnet18_basicblock_2_2_2_2':
        raise ValueError('Unknown architecture')
    assert [r['label'] for r in checkpoint['classes']] == list(range(37))
    model = make_model(checkpoint['config']['method'])
    model.load_state_dict(checkpoint['model_state'], strict=True)
    return model.to(device).eval(), checkpoint, device


@torch.no_grad()
def predict_one(checkpoint_path, image_path):
    model, checkpoint, device = load_checkpoint(checkpoint_path)
    probabilities = model(preprocess_one(image_path).to(device)).softmax(1)[0].cpu()
    label = int(probabilities.argmax())
    result = {'predicted_class': checkpoint['classes'][label]['breed'],
              'label': label, 'confidence': float(probabilities[label]),
              'method': checkpoint['config']['method']}
    print(f"Predicted breed: {result['predicted_class']} | confidence: {result['confidence']:.1%}")
    print('Confidence is the model softmax score, not a calibrated probability of correctness.')
    return result


@torch.no_grad()
def class_contribution(model, xb, labels):
    """Return signed class maps and verify their exact logit decomposition."""
    model.eval()
    features = model.feature_maps(xb)
    maps = torch.einsum('nc,nchw->nhw', model.fc.weight[labels], features)
    logits = model.fc(model.avgpool(features).flatten(1))
    torch.testing.assert_close(maps.mean((1, 2)) + model.fc.bias[labels],
                               logits.gather(1, labels[:, None]).squeeze(1))
    return maps

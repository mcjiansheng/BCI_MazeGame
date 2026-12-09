"""Run Chapter 3's BCIC replication and replay its official test predictions."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bci_maze.models.se_mhaf_conformer_v3 import SEMHAFConformerV3
from bci_maze.training import apply_norm_stats, seed_everything


DATASETS = {'bcic2a': ('A', 22, 4), 'bcic2b': ('B', 3, 2)}
BATCH_SIZE = 72
LEARNING_RATE = .0002
SEGMENTS = 8
SEED = 42
SAMPLE_RATE = 250
DEFAULT_OUTPUT = ROOT / 'outputs/semhaf_20261207/paper_replication'


def preprocess(epochs):
    notch_b, notch_a = iirnotch(50, 30, fs=SAMPLE_RATE)
    bandpass = butter(4, (.5, 100), btype='bandpass', fs=SAMPLE_RATE, output='sos')
    return sosfiltfilt(bandpass, filtfilt(notch_b, notch_a, epochs, axis=-1), axis=-1).astype(np.float32)


def read(dataset, tag, session):
    path = ROOT / 'data/processed' / dataset / f'{tag}{session}.npz'
    with np.load(path) as source:
        raw = source['raw_x']
        assert float(source['sfreq']) == SAMPLE_RATE and raw.shape[-1] == 1000
        return preprocess(raw), source['y'], source['artifact']


def prepared(dataset, tag, seed):
    raw, labels, _ = read(dataset, tag, 'T')
    train, validation = train_test_split(np.arange(len(labels)), test_size=.2, random_state=seed, stratify=labels)
    train_data = raw[train]
    norm = dict(mean=train_data.mean((0, 2), keepdims=True).tolist(),
                std=train_data.std((0, 2), keepdims=True).clip(1e-6).tolist())
    values = apply_norm_stats(raw, norm)[:, None]
    return values, labels, train, validation, norm


def atomic_save(state, path):
    partial = path.with_suffix('.tmp')
    torch.save(state, partial)
    replace_file(partial, path)


def replace_file(source, destination):
    for attempt in range(6):
        try:
            source.replace(destination)
            return
        except PermissionError as error:
            # On Windows the scanner can briefly open a just-written checkpoint.
            if getattr(error, 'winerror', None) not in (5, 32) or attempt == 5:
                raise
            time.sleep(.15 * (attempt + 1))


def save_json(payload, path):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    replace_file(temporary, path)


@torch.inference_mode()
def logits(model, values, device, *, amp):
    model.eval()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        return torch.cat([model(batch.contiguous(memory_format=torch.channels_last)).float()
                          for batch in values.split(BATCH_SIZE)])


def build(dataset, device):
    _, channels, classes = DATASETS[dataset]
    return SEMHAFConformerV3(channels, n_classes=classes, thesis_equations=True).to(
        device=device, memory_format=torch.channels_last)


def evaluate(dataset, tag, best_path, device, amp, expected_epochs):
    checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
    assert checkpoint['epochs_completed'] == expected_epochs
    raw, truth, artifact = read(dataset, tag, 'E')
    values = torch.from_numpy(apply_norm_stats(raw, checkpoint['norm_stats'])[:, None]).to(device)
    model = build(dataset, device)
    model.load_state_dict(checkpoint['model'])
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        prediction = logits(model, values, device, amp=False).argmax(1).cpu().numpy()
    correct = prediction == truth
    return dict(dataset=dataset, subject=tag, test_trials=len(truth), test_nonartifact_trials=int((~artifact).sum()),
                accuracy=float(correct.mean()), accuracy_nonartifact=float(correct[~artifact].mean()),
                kappa=float(cohen_kappa_score(truth, prediction)), macro_f1=float(f1_score(truth, prediction, average='macro')),
                best_epoch=checkpoint['best_epoch'], validation_accuracy=checkpoint['best_accuracy'],
                predictions=prediction.tolist(), test_labels=truth.tolist(), epochs_completed=expected_epochs,
                inference_precision='FP32',
                training_trials=len(checkpoint['train_indices']), validation_trials=len(checkpoint['validation_indices']))


def training_epoch(model, optimizer, train_x, train_y, pools, generator, device, amp):
    model.train()
    real_count = BATCH_SIZE // 2
    segment_length = train_x.shape[-1] // SEGMENTS
    segment_positions = torch.arange(SEGMENTS, device=device)
    for real in torch.randperm(len(train_y), generator=generator, device=device).split(real_count):
        aug_x, aug_y = [], []
        for label, options in enumerate(pools):
            n = real_count // len(pools)
            draws = torch.randint(len(options), (n, SEGMENTS), generator=generator, device=device)
            sliced = train_x[options[draws]].unflatten(-1, (SEGMENTS, segment_length))
            parts = sliced[:, segment_positions, :, :, segment_positions]
            aug_x.append(parts.transpose(0, 1).permute(0, 2, 3, 1, 4).flatten(-2))
            aug_y.append(torch.full((n,), label, dtype=torch.long, device=device))
        x = torch.cat((train_x[real], *aug_x)).contiguous(memory_format=torch.channels_last)
        y = torch.cat((train_y[real], *aug_y))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()


def fit(dataset, tag, folder, epochs, device, amp):
    folder.mkdir(parents=True, exist_ok=True)
    best_path = folder / 'best.pt'
    resume_path = max(folder.glob('resume-*.pt'), default=None)
    if best_path.exists():
        ready = torch.load(best_path, map_location='cpu', weights_only=True)
        if ready['epochs_completed'] == epochs:
            return evaluate(dataset, tag, best_path, device, amp, epochs)

    seed = SEED + int(tag[1:])
    seed_everything(seed)
    # cuDNN may benchmark equivalent kernels for these fixed batch sizes.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    generator = torch.Generator(device=device).manual_seed(seed)
    values, labels, train, validation, norm = prepared(dataset, tag, seed)
    train_x = torch.from_numpy(values[train]).to(device)
    train_y = torch.from_numpy(labels[train]).long().to(device)
    val_x = torch.from_numpy(values[validation]).to(device)
    val_y = torch.from_numpy(labels[validation]).long().to(device)
    pools = [torch.nonzero(train_y == label).flatten() for label in range(DATASETS[dataset][2])]
    model = build(dataset, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=device.type == 'cuda')
    metadata = dict(norm_stats=norm, train_indices=train.tolist(), validation_indices=validation.tolist())
    best = dict(best_accuracy=-1., best_epoch=0)
    start = 1
    if resume_path is not None:
        saved = torch.load(resume_path, map_location='cpu', weights_only=True)
        assert saved['metadata'] == metadata and saved['target_epochs'] == epochs and saved['amp'] == amp
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['shuffle_rng'])
        torch.random.set_rng_state(saved['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        start = saved['epoch'] + 1
        best = saved['best']

    started = time.monotonic()
    for epoch in range(start, epochs + 1):
        training_epoch(model, optimizer, train_x, train_y, pools, generator, device, amp)
        accuracy = float((logits(model, val_x, device, amp=amp).argmax(1) == val_y).float().mean())
        if accuracy > best['best_accuracy']:
            best = dict(best_epoch=epoch, best_accuracy=accuracy,
                        model={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        if epoch == start or epoch % 25 == 0 or epoch == epochs:
            print(tag, f'{epoch}/{epochs}', f'val={accuracy:.4f}', f'best={best["best_accuracy"]:.4f}',
                  f'seconds_per_epoch={(time.monotonic() - started)/(epoch-start+1):.3f}', flush=True)
            new_resume = folder / f'resume-{epoch:06d}.pt'
            atomic_save(dict(epoch=epoch, target_epochs=epochs, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             amp=amp, metadata=metadata, best=best, shuffle_rng=generator.get_state(),
                             cpu_rng=torch.random.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state() if device.type == 'cuda' else None), new_resume)
            if resume_path is not None:
                resume_path.unlink(missing_ok=True)
            resume_path = new_resume
    atomic_save(dict(**best, **metadata, epochs_completed=epochs), best_path)
    return evaluate(dataset, tag, best_path, device, amp, epochs)


def summarize(rows):
    return {name: dict(subjects=len(group), accuracy=float(np.mean([row['accuracy'] for row in group])),
                       accuracy_nonartifact=float(np.mean([row['accuracy_nonartifact'] for row in group])),
                       kappa=float(np.mean([row['kappa'] for row in group])))
            for name in DATASETS if (group := [r for r in rows if r['dataset'] == name])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--dataset', choices=DATASETS, action='append')
    parser.add_argument('--subject', type=int, choices=range(1, 10), action='append')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    results_file = args.output / 'results.json'
    verified_file = args.output / 'verified.json'
    protocol = dict(epochs=args.epochs, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
                    augmentation='8 segments, up to 36 real and 36 generated per step',
                    seed=SEED, validation='stratified 20% of T', normalization='channel statistics from T fitting subset',
                    selection='earliest maximum validation accuracy', include_artifacts=True,
                    precision='bf16 autocast with FP32 Adam' if amp else 'FP32')
    old = json.loads(results_file.read_bytes()) if results_file.exists() else dict(protocol=protocol, subjects=[])
    assert protocol == old['protocol']
    results = {(row['dataset'], row['subject']): row for row in old['subjects']}
    verified = {}
    datasets = args.dataset or ['bcic2b', 'bcic2a']
    indices = args.subject or range(1, 10)
    with threadpool_limits(limits=2):
        for index in indices:
            for dataset in datasets:
                tag = f'{DATASETS[dataset][0]}{index:02d}'
                folder = args.output / dataset / tag
                if args.verify:
                    row = evaluate(dataset, tag, folder / 'best.pt', device, amp, args.epochs)
                    previous = results[dataset, tag]
                    assert row['test_labels'] == previous['test_labels'] and row['best_epoch'] == previous['best_epoch']
                    if previous.get('inference_precision') == 'FP32':
                        assert row == previous
                    else:
                        repeated = evaluate(dataset, tag, folder / 'best.pt', device, amp, args.epochs)
                        assert row == repeated
                        changed = np.count_nonzero(np.asarray(row['predictions']) != previous['predictions'])
                        print(tag, f'FP32 compared with preliminary mixed precision: {changed} changed trials', flush=True)
                    verified[dataset, tag] = row
                else:
                    row = fit(dataset, tag, folder, args.epochs, device, amp)
                    results[dataset, tag] = row
                    ordered = sorted(results.values(), key=lambda entry: entry['subject'])
                    save_json(dict(protocol=protocol, subjects=ordered, summary=summarize(ordered)), results_file)
                print(tag, f'test={row["accuracy"]:.5f}', f'best_epoch={row["best_epoch"]}', flush=True)
    if args.verify and not args.dataset and not args.subject:
        expected = {(dataset, f'{prefix}{index:02d}') for dataset, (prefix, _, _) in DATASETS.items()
                    for index in range(1, 10)}
        assert results.keys() == verified.keys() == expected
        ordered = sorted(verified.values(), key=lambda row: row['subject'])
        save_json(dict(protocol=protocol, summary=summarize(ordered), subjects=ordered), verified_file)
        print('Verified all 18 models and official E predictions.', flush=True)


if __name__ == '__main__':
    main()

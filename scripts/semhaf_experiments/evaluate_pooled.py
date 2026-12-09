"""Reload both branches of the pooled models and verify evaluation predictions."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from bci_maze.models import build_model
from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats

from experiment_paths import ROOT



@torch.inference_mode()
def probabilities(state, model_name, inputs, classes, device):
    model = build_model(model_name, n_channels=inputs.shape[-2], n_classes=classes).to(device)
    model.load_state_dict(state)
    model.eval()
    values = torch.from_numpy(inputs)
    return torch.cat([model(batch.to(device)).softmax(-1).cpu() for batch in values.split(64)]).numpy()


def predict(raw, pooled, individual, classes, device):
    transform = pooled['whitener'].numpy()
    aligned = (transform[None] @ make_filter_bank(raw, zero_phase=True) if transform.ndim == 3
               else make_filter_bank(transform[None] @ raw))
    aligned = (aligned - pooled['mean'].numpy()) / pooled['std'].numpy()
    target = probabilities(pooled['model'], pooled.get('model_name', 'se_mhaf_conformer_final_logvar'),
                           aligned, classes, device)
    unaligned = apply_norm_stats(make_filter_bank(raw), individual['norm_stats'])
    prior = probabilities(individual['model'], individual['model_name'], unaligned, classes, device)
    weight = pooled['weight']
    return weight * target + (1 - weight) * prior


def paired_statistics(challenger, baseline):
    differences = np.array(challenger) - np.array(baseline)
    randomized = np.array(list(product((-1, 1), repeat=len(differences)))) @ differences
    observed = differences.sum()
    return dict(baseline_percent=float(np.mean(baseline) * 100),
                challenger_percent=float(np.mean(challenger) * 100),
                difference_pp=float(differences.mean() * 100),
                p_one_sided=float(np.mean(randomized >= observed - 1e-12)),
                p_two_sided=float(np.mean(np.abs(randomized) >= abs(observed) - 1e-12)),
                improved=int(np.sum(differences > 0)), tied=int(np.sum(differences == 0)),
                lower=int(np.sum(differences < 0)))


def verify(dataset, band_alignment, device, *, surface_laplacian=False, whole_run=False):
    preprocess = '_surface' if surface_laplacian else ('_bands' if band_alignment else '')
    split = '_whole_run' if whole_run else ''
    suffix = preprocess + split
    measured = {}
    result = {}
    classes = 4 if dataset == 'bcic2a' else 2
    with threadpool_limits(limits=2):
        for model, control_suffix in (('semhaf', ''), ('fbcnet', '_fbcnet')):
            rows = json.loads((ROOT / f'{dataset}_pooled_transfer{suffix}{control_suffix}.json').read_bytes())
            if len(rows) != 9:
                raise ValueError(f'Expected nine subjects in {dataset} {model}, found {len(rows)}')
            measured[model] = []
            for row in rows:
                tag = row['subject']
                pooled = torch.load(ROOT / dataset / f'{tag}_pooled_transfer{suffix}{control_suffix}.pt',
                                    map_location='cpu', weights_only=True)
                individual = torch.load(ROOT / dataset / f'{tag}_tuned{split}{control_suffix}.pt',
                                        map_location='cpu', weights_only=True)
                with np.load(Path('data/processed', dataset, f'{tag}E.npz')) as data:
                    keep = ~data['artifact']
                    raw, labels = data['raw_x'][keep], data['y'][keep]
                predictions = predict(raw, pooled, individual, classes, device).argmax(-1)
                np.testing.assert_array_equal(labels, row['labels'], err_msg=f'{model} {tag} labels')
                np.testing.assert_array_equal(predictions, row['predictions'], err_msg=f'{model} {tag} predictions')
                accuracy = float((predictions == labels).mean())
                np.testing.assert_allclose(accuracy, row['combined'])
                measured[model].append(accuracy)
                result.setdefault(tag, {'trials': len(labels)})[model] = accuracy
                print(dataset, model, tag, len(labels), round(accuracy * 100, 2), flush=True)

    archived = json.loads((ROOT / f'{dataset}.json').read_bytes())
    if [row['subject'] for row in archived] != list(result):
        raise ValueError('Archived FBCNet subject order differs from the pooled runs')
    comparisons = dict(
        archived_fbc=paired_statistics(measured['semhaf'], [row['archived_fbc'] for row in archived]),
        pooled_fbc=paired_statistics(measured['semhaf'], measured['fbcnet']),
    )
    output = dict(dataset=dataset, band_alignment=band_alignment, surface_laplacian=surface_laplacian,
                  whole_run_validation=whole_run,
                  subjects=result, comparisons=comparisons)
    (ROOT / f'{dataset}_pooled_verified{suffix}.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bcic2a', 'bcic2b'))
    parser.add_argument('--whole-run', action='store_true')
    preprocessing = parser.add_mutually_exclusive_group()
    preprocessing.add_argument('--band-alignment', action='store_true')
    preprocessing.add_argument('--surface-laplacian', action='store_true')
    args = parser.parse_args()
    if args.surface_laplacian and args.dataset != 'bcic2a':
        parser.error('Surface Laplacian requires the 22 monopolar BCIC 2a electrodes')
    if args.whole_run and args.dataset != 'bcic2a':
        parser.error('--whole-run uses the six training runs in BCIC 2a')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    verify(args.dataset, args.band_alignment, torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
           surface_laplacian=args.surface_laplacian, whole_run=args.whole_run)

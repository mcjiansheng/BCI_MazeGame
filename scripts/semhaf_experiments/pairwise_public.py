"""Fine-tune pairwise classifiers for the four-class BCIC 2a decoder."""

import copy
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from bci_maze.models import build_model
from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats

from experiment_paths import ROOT
from evaluate_pooled import paired_statistics


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASS_PAIRS = np.array(list(combinations(range(4), 2)))
PAIR_INDEX = {tuple(pair): index for index, pair in enumerate(CLASS_PAIRS.tolist())}


def load(tag, session):
    with np.load(Path('data/processed/bcic2a', f'{tag}{session}.npz')) as data:
        keep = ~data['artifact']
        return data['raw_x'][keep], data['y'][keep]


@torch.inference_mode()
def input_features(raw, model, norm):
    x = torch.from_numpy(apply_norm_stats(make_filter_bank(raw), norm))
    features, priors = [], []
    model.eval()
    for batch in x.split(64):
        spatial = model.spatial(batch.to(DEVICE))
        variance = spatial.reshape(len(batch), 9, 32, 4, -1).var(dim=-1)
        logvar = variance.clamp(1e-6, 1e6).log()
        priors.append(model.classifier(logvar.flatten(1)).softmax(-1).cpu().numpy())
        features.append(logvar.permute(0, 1, 3, 2))
    return torch.cat(features), np.concatenate(priors)


class PairwiseHead(nn.Module):
    def __init__(self, source=None, pairs=len(CLASS_PAIRS)):
        super().__init__()
        self.linear = nn.Linear(9 * 4 * 32, pairs)
        self.with_attention = source is not None
        if self.with_attention:
            self.band_se = copy.deepcopy(source.band_se)
            self.embedding = copy.deepcopy(source.embedding)
            self.encoder = copy.deepcopy(source.encoder)
            self.band_position = nn.Parameter(source.band_position.detach().clone())
            self.segment_position = nn.Parameter(source.segment_position.detach().clone())
            self.residual = nn.Sequential(nn.LayerNorm(64), nn.Flatten(), nn.Linear(36 * 64, 96),
                                          nn.ELU(), nn.Dropout(.35), nn.Linear(96, pairs))

    def forward(self, values):
        logits = self.linear(values.flatten(1))
        if not self.with_attention:
            return logits
        tokens = self.embedding(self.band_se(values)) + self.band_position + self.segment_position
        tokens = tokens.flatten(1, 2)
        previous = None
        for block in self.encoder:
            tokens, previous = block(tokens, previous)
        return logits + .45 * self.residual(tokens)


def route(prior, specialist, weight, margin):
    order = np.argsort(prior, axis=1)[:, -2:]
    lead = order[:, 1]
    next_best = order[:, 0]
    trial = np.arange(len(prior))
    selected = prior[trial, lead] - prior[trial, next_best] <= margin
    a, b = np.sort(order, axis=1).T
    pair_id = np.fromiter((PAIR_INDEX[i, j] for i, j in zip(a, b)), dtype=int)
    result = prior.copy()
    total = prior[trial, a] + prior[trial, b]
    right_share = (1 - weight) * prior[trial, b] / total + weight * specialist[trial, pair_id]
    result[trial[selected], a[selected]] = (total * (1 - right_share))[selected]
    result[trial[selected], b[selected]] = (total * right_share)[selected]
    return result


def score(truth, probability):
    return (float(np.mean(probability.argmax(-1) == truth)),
            float(np.log(probability[np.arange(len(truth)), truth].clip(1e-9)).mean()))


@torch.inference_mode()
def pair_probabilities(model, features):
    model.eval()
    return torch.cat([model(batch).sigmoid().cpu() for batch in features.split(96)]).numpy()


def fit_head(kind, source, features, prior, labels, train, val, seed):
    torch.manual_seed(seed)
    head = PairwiseHead(source if kind == 'semhaf' else None).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0012, weight_decay=.04)
    truth = torch.from_numpy(labels).to(DEVICE)
    pairs = torch.from_numpy(CLASS_PAIRS).to(DEVICE)
    target = (truth[:, None] == pairs[:, 1]).float()
    include = (truth[:, None] == pairs[:, 0]) | target.bool()
    best = score(labels[val], prior[val])
    params = (0, 0., 0.)
    saved = copy.deepcopy(head.state_dict())
    for epoch in range(1, 31):
        head.train()
        generator = torch.Generator().manual_seed(seed + epoch)
        for batch in torch.randperm(len(train), generator=generator).split(32):
            indices = train[batch.numpy()]
            values = features[indices]
            perturbed = values + .11 * torch.randn_like(values)
            logits = head(perturbed)
            elements = F.binary_cross_entropy_with_logits(logits, .04 + .92 * target[indices], reduction='none')
            loss = elements[include[indices]].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 3.)
            optimizer.step()
        if epoch in (1, 2, 4, 8, 14, 22, 30):
            specialist = pair_probabilities(head, features[val])
            for weight in (.20, .40, .60, .80, 1.):
                for margin in (.15, .30, .50, 1.):
                    probability = route(prior[val], specialist, weight, margin)
                    rank = score(labels[val], probability)
                    if rank > best:
                        best = rank
                        params = (epoch, weight, margin)
                        saved = copy.deepcopy(head.state_dict())
    head.load_state_dict(saved)
    return head, params, best[0]


def evaluate(index):
    tag = f'A{index:02d}'
    target = ROOT / 'bcic2a'
    raw, labels = load(tag, 'T')
    train, val = train_test_split(np.arange(len(labels)), test_size=.2, random_state=42 + index,
                                  stratify=labels)
    baseline = torch.load(target / f'{tag}_tuned_fbcnet.pt', weights_only=True, map_location='cpu')
    fbcnet = build_model('fbcnet').to(DEVICE)
    fbcnet.load_state_dict(baseline['model'])
    se = torch.load(target / f'{tag}_tuned.pt', weights_only=True, map_location='cpu')
    original = build_model(se['model_name']).to(DEVICE)
    original.load_state_dict(se['model'])
    norm = baseline['norm_stats']
    train_values, train_prior = input_features(raw, fbcnet, norm)
    mean = train_values[train].mean(0)
    scale = train_values[train].std(0).clamp_min(.15)
    fit = (train_values - mean) / scale
    heads = {kind: fit_head(kind, original, fit, train_prior, labels, train, val, 42 + index)
             for kind in ('fbcnet', 'semhaf')}
    raw_test, truth = load(tag, 'E')
    test_values, test_prior = input_features(raw_test, fbcnet, norm)
    test = (test_values - mean) / scale
    row = dict(subject=tag, labels=truth.tolist(), prior=score(truth, test_prior)[0])
    for kind, (head, (epoch, weight, margin), validation_accuracy) in heads.items():
        learned = pair_probabilities(head, test)
        probability = route(test_prior, learned, weight, margin)
        row[kind] = dict(accuracy=score(truth, probability)[0], weight=weight, margin=margin,
                         epoch=epoch, validation_accuracy=validation_accuracy,
                         predictions=probability.argmax(-1).tolist())
        torch.save(dict(model={name: value.cpu() for name, value in head.state_dict().items()},
                        mean=mean.cpu(), scale=scale.cpu(), epoch=epoch, weight=weight, margin=margin,
                        feature_checkpoint=f'{tag}_tuned_fbcnet.pt'), target / f'{tag}_pairwise_{kind}.pt')
    return row


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    with threadpool_limits(limits=2):
        rows = []
        for index in range(1, 10):
            row = evaluate(index)
            rows.append(row)
            print(row['subject'], {kind: (round(row[kind]['accuracy'] * 100, 2), row[kind]['weight'])
                                   for kind in ('semhaf', 'fbcnet')}, flush=True)
    stats = paired_statistics([row['semhaf']['accuracy'] for row in rows],
                              [row['fbcnet']['accuracy'] for row in rows])
    (ROOT / 'bcic2a_pairwise.json').write_text(json.dumps(dict(subjects=rows, stats=stats), indent=2),
                                              encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    main()

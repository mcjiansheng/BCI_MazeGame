"""Fine-tune BCIC 2a decoders using labeled T trials and optional soft E labels."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from bci_maze.models import build_model
from bci_maze.preprocessing import make_filter_bank
from evaluate_pooled import paired_statistics
from multitime_public import covariances, score
from public_ensemble import KINDS, ROOT, blend, fit_covariance, neural, prepare, read
from self_training import infer, predictions
from session_centering import kernels


DATASET = 'bcic2a'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT = ROOT / 'bcic2a_neural_session_tuning.json'
PHASES = ('labeled', 'pseudo')
EPOCHS = (2, 5, 10)
FUSION = (.25, .5, .75, 1.)
PSEUDO_CONFIDENCE = .60
PSEUDO_LOSS = .35


def pooled_inputs(raw, state):
    aligned = make_filter_bank(state['whitener'].numpy()[None] @ raw)
    return torch.from_numpy((aligned - state['mean'].numpy()) / state['std'].numpy())


def model_from(state, channels):
    model = build_model(state['model_name'], n_channels=channels, n_classes=4).to(DEVICE)
    model.load_state_dict(state['model'])
    return model


@torch.inference_mode()
def predict(model, values):
    model.eval()
    return torch.cat([model(batch.to(DEVICE)).softmax(-1).cpu() for batch in values.split(48)]).numpy()


def perturb(batch, generator):
    offset = int(torch.randint(-20, 21, (1,), generator=generator))
    gain = torch.randn((len(batch), batch.shape[1], 1, 1), generator=generator).to(DEVICE)
    return torch.roll(batch, offset, dims=-1) * (1 + .12 * gain).clamp(.7, 1.3)


def train(state, fit, labels, query, teacher, phase, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    pseudo_generator = torch.Generator().manual_seed(seed + 100)
    labels = torch.from_numpy(labels).long()
    model = model_from(state, fit.shape[-2])
    control = teacher.max(axis=1) >= PSEUDO_CONFIDENCE
    examples = torch.from_numpy(np.flatnonzero(control))
    distillation = torch.from_numpy(teacher.astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=.00016, weight_decay=.012)
    for ep in range(1, max(EPOCHS) + 1):
        model.train()
        # Keep the checkpoint's running moments so the loss is the intervention.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        for indices in torch.randperm(len(fit), generator=generator).split(24):
            source_batch = perturb(fit[indices].to(DEVICE), generator)
            source_labels = labels[indices].to(DEVICE)
            if phase == 'pseudo' and len(examples):
                positions = torch.randint(len(examples), (len(indices),), generator=pseudo_generator)
                selected = examples[positions]
                target_batch = perturb(query[selected].to(DEVICE), pseudo_generator)
                # FBCNet constrains its weights in each forward pass.
                source_logits, target_logits = model(torch.cat((source_batch, target_batch))).chunk(2)
                labeled_loss = F.cross_entropy(source_logits, source_labels, label_smoothing=.04)
                pseudo_loss = F.cross_entropy(target_logits, distillation[selected].to(DEVICE))
                loss = (1 - PSEUDO_LOSS) * labeled_loss + PSEUDO_LOSS * pseudo_loss
            else:
                loss = F.cross_entropy(model(source_batch), source_labels, label_smoothing=.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
        if ep in EPOCHS:
            yield ep, model


def centered_prior(prior, gram, labels, option):
    threshold, _ = option
    correction = predictions(gram, labels, prior, threshold)
    return infer(prior, {threshold: correction}, option)[0]


def mix(initial, student, weight):
    return ((1 - weight) * initial + weight * student)


def development(state, fit, labels, query, teacher, validation_truth, phase, seed):
    observed = {}
    for ep, model in train(state, fit, labels, query, teacher, phase, seed):
        proposed = predict(model, query)
        for weight in FUSION:
            observed[ep, weight] = score(validation_truth, mix(teacher, proposed, weight))
    epoch, weight = max(observed, key=observed.__getitem__)
    before = score(validation_truth, teacher)
    best = observed[epoch, weight]
    return dict(epoch=epoch, fusion=weight, validation_before=before[0], validation_after=best[0],
                chose_student=best > before)


def fit_or_reload(path, state, fit, labels, query, teacher, phase, pick, seed, verify):
    if verify:
        saved = torch.load(path, weights_only=True, map_location='cpu')
        assert saved['choice'] == pick
        return model_from(dict(model=saved['model'], model_name=state['model_name']), query.shape[-2])
    for ep, model in train(state, fit, labels, query, teacher, phase, seed):
        if ep == pick['epoch']:
            torch.save(dict(model={name: value.detach().cpu() for name, value in model.state_dict().items()},
                            choice=pick), path)
            return model
    raise ValueError(f"Unsupported epoch {pick['epoch']}")


def run_subject(index, ensemble, centered, settings, previous):
    subj = prepare(DATASET, index, 4)
    tag, val, labels = subj['tag'], subj['val'], subj['labels']
    assert tag == ensemble['subject'] == centered['subject']
    fit = np.setdiff1d(np.arange(len(labels)), val)
    source, source_truth = read(DATASET, tag, 'T')
    query, truth = read(DATASET, tag, 'E')
    np.testing.assert_array_equal(source_truth, labels)
    np.testing.assert_array_equal(truth, centered['labels'])
    target_cov = covariances(query)
    source_cov = subj['cov']
    covariance, _ = fit_covariance(source_cov, labels, target_cov)
    grams = kernels(source_cov, target_cov)
    dev_grams = kernels(source_cov[:, fit], source_cov[:, val]) if previous is None else None
    row = dict(subject=tag, labels=truth.tolist())
    for kind in KINDS:
        checkpoints = subj['checkpoints'][kind]
        pooled = {'model_name': 'se_mhaf_conformer_final_logvar', **checkpoints[1]}
        source_x = pooled_inputs(source, pooled)
        query_x = pooled_inputs(query, pooled)
        center = settings[kind]['centered']
        amount, option = center['amount'], center['option']
        weights = np.array(ensemble[kind]['weights'])
        initial = blend(np.stack((*neural(query, checkpoints, 4), covariance)), weights)
        teacher = centered_prior(initial, grams[amount], labels, option)
        np.testing.assert_array_equal(teacher.argmax(-1), centered[kind]['centered']['predictions'])
        if previous is None:
            pre = blend(subj['validation'][kind], weights)
            dev_teacher = centered_prior(pre, dev_grams[amount], labels[fit], option)
        row[kind] = dict(teacher=dict(accuracy=score(truth, teacher)[0], predictions=teacher.argmax(-1).tolist()),
                         pseudo_trials=int((teacher.max(axis=1) >= PSEUDO_CONFIDENCE).sum()))
        for phase in PHASES:
            seed = 740 + index
            choice = (development(pooled, source_x[fit], labels[fit], source_x[val], dev_teacher,
                                  labels[val], phase, seed) if previous is None else previous[kind][phase]['choice'])
            path = ROOT / DATASET / f'{tag}_neural_session_{kind}_{phase}.pt'
            model = fit_or_reload(path, pooled, source_x, labels, query_x, teacher, phase, choice,
                                  seed, previous is not None)
            p = predict(model, query_x)
            fused = mix(teacher, p, choice['fusion'])
            selected = fused if choice['chose_student'] else teacher
            row[kind][phase] = dict(choice=choice, accuracy=score(truth, fused)[0],
                                    predictions=fused.argmax(-1).tolist(), student_accuracy=score(truth, p)[0],
                                    selected_accuracy=score(truth, selected)[0],
                                    selected_predictions=selected.argmax(-1).tolist())
        print(tag, kind, row[kind]['pseudo_trials'], {phase: tuple(round(row[kind][phase][field]*100,2)
              for field in ('accuracy', 'selected_accuracy')) for phase in PHASES}, flush=True)
    return row


def main(verify):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    centered = json.loads((ROOT / 'bcic2a_session_centering.json').read_bytes())
    ensemble = json.loads((ROOT / 'bcic2a_validation_ensemble.json').read_bytes())['subjects']
    previous = json.loads(OUTPUT.read_bytes()) if verify else None
    rows = []
    with threadpool_limits(limits=2):
        for index, original, reference in zip(range(1, 10), ensemble, centered['subjects'], strict=True):
            saved = previous['subjects'][index - 1] if verify else None
            rows.append(run_subject(index, original, reference, centered['settings'][reference['subject']], saved))
    comparison = {}
    for phase in PHASES:
        for field in ('accuracy', 'selected_accuracy'):
            challenger = [row['semhaf'][phase][field] for row in rows]
            baseline = [row['fbcnet'][phase][field] for row in rows]
            comparison[phase, field] = paired_statistics(challenger, baseline)
    summary = {f'{phase}_{field}': stats for (phase, field), stats in comparison.items()}
    report = dict(pseudo_confidence=PSEUDO_CONFIDENCE, pseudo_loss=PSEUDO_LOSS, comparison=summary, subjects=rows)
    if verify:
        assert report == previous
        print('Reloaded checkpoints reproduced all predictions.')
    else:
        OUTPUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)

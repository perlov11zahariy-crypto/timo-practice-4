"""Verify the saved practice 4 experiment and reproduce the additional diagnostics."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay


def main():
    args = argparse.ArgumentParser()
    args.add_argument('project', type=Path)
    args.add_argument('output', type=Path)
    options = args.parse_args()
    project, output = options.project.resolve(), options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(project))
    import evaluate
    import pipeline
    import service

    results = project / 'results'
    recorded = json.loads((results / 'evaluation.json').read_text('utf-8'))
    protocol = json.loads((results / 'protocol.json').read_text('utf-8'))
    stage3 = project / 'stage3/results'
    model_path = stage3 / 'model_v1.joblib'
    assert service.digest(model_path) == recorded['model_sha256'] == service.digest(project / 'model_v1.joblib')
    model = joblib.load(model_path)
    x = pd.read_csv(stage3 / 'features.csv', index_col=0, parse_dates=True)
    y, valid = pipeline.label(x, pd.Timestamp('2020-06-08 17:58:17'))
    fit = valid & (x.index < '2020-04-30')
    val = valid & (x.index >= '2020-05-01') & (x.index < '2020-05-31')
    selection = clone(model).fit(x.loc[fit], y.loc[fit])
    pv = selection.predict_proba(x.loc[val])[:, 1]
    test = pd.read_csv(stage3 / 'test_locked.csv', index_col=0, parse_dates=True)
    yt = test.pop('target')
    scores = model.predict_proba(test)[:, 1]
    threshold = protocol['threshold']
    candidates = np.unique(np.r_[0, .5, pv, 1+1e-9])
    losses = [evaluate.metrics(y.loc[val], pv, t)['cost'] for t in candidates]
    assert candidates[np.flatnonzero(np.array(losses) == min(losses))[-1]] == threshold
    assert evaluate.metrics(y.loc[val], pv, threshold) == recorded['validation']
    assert evaluate.metrics(yt, scores, threshold) == recorded['test']
    assert evaluate.metrics(yt, scores, .5) == recorded['test05']

    def episodes(target, probability, cutoff):
        frame = pd.DataFrame({'target': target, 'alarm': probability >= cutoff})
        segments = frame.index.to_series().diff().gt(pd.Timedelta(seconds=60)).cumsum()
        alarms = frame.loc[frame.alarm].copy()
        group_start = (alarms.index.to_series().diff().gt(pd.Timedelta(minutes=10))
                       | segments.loc[alarms.index].ne(segments.loc[alarms.index].shift()))
        groups = alarms.groupby(group_start.cumsum())
        false = int(groups.target.max().eq(0).sum())
        assert service.count_episodes(frame.index, frame.alarm) == groups.ngroups
        return dict(total=groups.ngroups, false=false, false_per_day=false * 1440 / len(frame))

    test_rules = {}
    for name, cutoff in [('off', threshold), ('half', .5)]:
        test_rules[name] = episodes(yt, scores, cutoff)
        first = test.index[(scores >= cutoff) & yt.eq(1)]
        test_rules[name]['lead_hours'] = None if first.empty else (
            pd.Timestamp('2020-06-05 10:00') - first[0]).total_seconds() / 3600

    bad = pd.read_csv(results / 'corrupt.csv')
    raw_path = project / 'data/metropt3.csv'
    summary = json.loads((stage3 / 'summary.json').read_text('utf-8'))
    assert service.digest(raw_path) == summary['raw_sha256']
    raw = pd.read_csv(raw_path)
    quality = [service.quality(raw.iloc[910168+i*151695:910168+(i+1)*151695]) for i in range(4)]
    assert all(all(q.values()) for q in quality)
    assert {k for k,v in service.quality(bad).items() if not v} == {'unique', 'finite', 'digital', 'pressure'}
    for row in recorded['batches']:
        batch = pd.read_csv(results / f'batch_{row["batch"]:02d}.csv', index_col=0, parse_dates=True)
        used = batch.loc[batch.mature]
        measured = evaluate.metrics(used.target, used.score.to_numpy(), threshold)
        assert measured == row['metrics']

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1), layout='constrained')
    for ax, cutoff, label in zip(axes, [threshold, .5], ['Тревоги отключены', 'Порог 0,5']):
        ConfusionMatrixDisplay.from_predictions(yt, scores >= cutoff, ax=ax,
            display_labels=['Норма', 'До утечки'], colorbar=False, cmap='Blues')
        ax.set(title=label, xlabel='Прогноз', ylabel='Факт')
    fig.savefig(output / 'matrices.png', dpi=220)
    plt.close(fig)

    rows = recorded['batches']
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.3), layout='constrained')
    metrics = ['ap', 'auc']
    for j, (metric, label, color) in enumerate(zip(metrics, ['AP', 'ROC-AUC'], ['#096583', '#bd4b15'])):
        values = [r['metrics'][metric] if r['metrics'][metric] is not None else np.nan for r in rows]
        ax.plot(np.array([1,2,3,4])+(j-.5)*.12, values, 'o', label=label, color=color)
    for i in [1,3,4]:
        ax.text(i,.10,'один класс',ha='center',fontsize=8,color='#585858')
    ax.set(xlabel='Порция', ylabel='Значение метрики', xticks=[1,2,3,4], ylim=(0, .8))
    ax.legend(frameon=False)
    for feature in rows[0]['psi']:
        bx.plot([1,2,3,4], [r['psi'][feature] for r in rows], 'o-', label=feature)
    bx.axhline(.25, color='#5b5b5b', linestyle='--', label='Критический PSI')
    bx.set(xlabel='Порция', ylabel='PSI', xticks=[1,2,3,4])
    bx.legend(frameon=False, fontsize=8)
    fig.savefig(output / 'drift.png', dpi=220)
    plt.close(fig)
    report = {'test_rules': test_rules,
              'validation_half': evaluate.metrics(y.loc[val], pv, .5),
              'bad_quality': service.quality(bad), 'batch_quality': quality}
    (output / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()

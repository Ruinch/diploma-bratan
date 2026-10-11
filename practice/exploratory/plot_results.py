"""Render audit plots from saved results, without fitting or reading raw requests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = {'strong': 'Boosted trees', 'deterministic': 'Compact MAP', 'bayesian': 'Bayesian Laplace'}
COLORS = {'strong': '#394f90', 'deterministic': '#17816d', 'bayesian': '#b15432'}


def finish(fig, directory: Path, name: str):
    fig.text(.5, .012, 'Exploratory source/oracle labels; 0 independent human reviewers; not a fresh final test',
             ha='center', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(directory / f'{name}.png', dpi=180)
    fig.savefig(directory / f'{name}.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.results.read_text(encoding='utf-8'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed = report['seed_results']['17']  # Prespecified demonstration seed, never best-seed selection.
    contexts = [('Source group holdout', seed['models']),
                ('Four-app stress probe (n=120)', seed['four_app_probe']['models'])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for axis, (title, models) in zip(axes, contexts):
        axis.plot([0, 1], [0, 1], color='#777777', lw=1, label='Ideal calibration')
        for name, metrics in models.items():
            for variant, style in [('raw', '-'), ('calibrated', '--')]:
                bins = metrics[variant]['reliability_bins']
                axis.plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], style,
                          marker='o', markersize=3.5, color=COLORS[name], lw=1.4,
                          label=f'{NAMES[name]} / {variant}')
        axis.set(xlim=(0, 1), ylim=(0, 1), title=title, xlabel='Mean predicted confidence', ylabel='Observed accuracy')
        axis.grid(alpha=.2)
        axis.legend(fontsize=6.8, loc='upper left')
    finish(fig, args.output_dir, 'reliability')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for axis, (title, models) in zip(axes, contexts):
        referral = models['bayesian']['referral']
        for key, color, label in [('mutual_information', '#b15432', 'Bayesian MI'),
                                  ('max_probability_raw', '#394f90', 'Same Bayesian predictions: 1-max p'),
                                  ('max_probability_calibrated', '#17816d', 'Same Bayesian predictions: calibrated 1-max p')]:
            points = referral[key]['risk_coverage']['points']
            axis.plot([p['coverage'] for p in points], [p['expected_accepted_error_rate'] for p in points],
                      marker='o', markersize=3.5, lw=1.5, color=color, label=label)
        upper = max(p['expected_accepted_error_rate'] for value in referral.values()
                    for p in value['risk_coverage']['points'])
        axis.set(xlim=(.1, 1), ylim=(0, min(1, max(.1, upper * 1.2))), title=title,
                 xlabel='Fraction of automatic decisions', ylabel='Error rate among accepted decisions')
        axis.grid(alpha=.2)
        axis.legend(fontsize=7, loc='upper left')
    finish(fig, args.output_dir, 'risk_coverage')
    print(f'Plots saved in {args.output_dir}')


if __name__ == '__main__':
    main()

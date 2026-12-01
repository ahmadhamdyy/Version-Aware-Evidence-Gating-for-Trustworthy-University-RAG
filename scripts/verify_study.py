#!/usr/bin/env python3
"""Compare research results while ignoring run-specific measurements and paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stable_metrics(path):
    metrics = json.loads(path.read_text(encoding='utf-8'))
    run = metrics['run']
    run.pop('compute')
    run.pop('python_executable')
    for item in run['inputs'].values():
        item.pop('path')
    return metrics


def stable_predictions(path):
    predictions = load_jsonl(path)
    for prediction in predictions:
        prediction.pop('latency_ms')
    return predictions


def differences(reference, candidate):
    readers = {
        'metrics.json': stable_metrics,
        'predictions.jsonl': stable_predictions,
        'evaluation_rows.jsonl': load_jsonl,
        'risk_coverage.csv': Path.read_bytes,
    }
    return [file for file, read in readers.items() if read(reference / file) != read(candidate / file)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    if changed := differences(args.reference, args.candidate):
        parser.exit(1, 'Different study outputs: ' + ', '.join(changed) + '\n')
    print('Predictions, evaluation rows, metrics and risk–coverage points reproduce exactly.')


if __name__ == '__main__':
    main()

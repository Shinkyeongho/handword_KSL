"""Audit saved scenario reports and optional per-partition lag snapshots.

Reads local JSON only. It neither queries nor changes Kafka, MongoDB or AWS.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolkit.performance.reports import REPORTS, audit_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for report in REPORTS:
        parser.add_argument(report.option, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    paths = {report.argument: getattr(args, report.argument) for report in REPORTS}
    if not any(paths.values()):
        parser.error('Provide at least one saved report or offset snapshot')
    encoded = json.dumps(audit_all(paths), ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding='utf-8')
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()

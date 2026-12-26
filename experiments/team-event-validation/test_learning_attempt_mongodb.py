"""Verify the local Kafka → Spark → MongoDB path with synthetic attempts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.events.options import build_parser, problems
from ksl.events.requests import CheckStopped
from ksl.events.runner import publish_example, run_check
from ksl.events.topics import check_broker


def main():
    parser = build_parser(__doc__)
    args = parser.parse_args()
    problem = next(problems(args), None)
    if problem:
        parser.error(problem)
    if args.check_broker:
        check_broker(args.broker)
        return
    if args.publish_id:
        sent = publish_example(args.broker, args.publish_id)
        print(f'발행 확인: {sent.topic} / 파티션 {sent.partition} / 오프셋 {sent.offset}', flush=True)
        return
    try:
        run_check(args, Path(__file__).resolve())
    except CheckStopped as reason:
        parser.exit(1, f'{reason}\n')


if __name__ == '__main__':
    main()

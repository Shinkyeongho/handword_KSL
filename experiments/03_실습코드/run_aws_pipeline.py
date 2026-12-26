"""기존 로컬 파이프라인을 SSH 터널의 AWS 시안 DB에 연결해 실행한다."""
import argparse
import getpass
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.jobs.aws_roles import (JOB_DATABASE, PORT, PREFIX, STATS_DATABASE, AwsProject, child_environment,
                                default_project)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('init', 'api', 'worker', 'spark', 'test-jobs', 'test-spark', 'test-words'))
    parser.add_argument('--project', type=Path, default=default_project())
    args = parser.parse_args()
    project = AwsProject(args.project.resolve())
    script, arguments = project.command(args.role)
    if not script.is_file():
        print(f'실행 파일이 없습니다: {script}')
        return 1
    environment = child_environment(args.role, getpass.getpass)
    print(f'실행 역할: {args.role} / API 포트: {PORT}', flush=True)
    print(f'작업 DB: {JOB_DATABASE} / 통계 DB: {STATS_DATABASE}', flush=True)
    print(f'Kafka 접두사: {PREFIX}', flush=True)
    try:
        return subprocess.call([sys.executable, str(script), *arguments], cwd=project.root, env=environment)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())

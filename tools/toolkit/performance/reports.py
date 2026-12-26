"""어떤 보고서를 어떤 계산으로 읽는지 정한 표입니다. 새 보고서는 REPORTS에 한 줄을 더합니다."""
from dataclasses import dataclass
import hashlib
import json
from typing import Callable

from .job import audit_job
from .offsets import audit_snapshot
from .recovery import audit_recovery


@dataclass(frozen=True)
class SavedReport:
    """name은 결과에 쓰는 이름, copied는 보고서에서 그대로 옮겨 적는 항목입니다."""
    name: str
    option: str
    audit: Callable
    copied: tuple = ()

    @property
    def argument(self):
        """명령에서 받은 경로의 이름입니다. --job-report면 job_report입니다."""
        return self.option.lstrip('-').replace('-', '_')

    def read(self, path):
        raw = path.read_bytes()
        data = json.loads(raw.decode('utf-8-sig'))
        return {**self.audit(data), 'source_sha256': hashlib.sha256(raw).hexdigest(),
                **{item: data.get(item) for item in self.copied}}


REPORTS = (
    SavedReport('recovery', '--recovery-report', audit_recovery),
    SavedReport('job', '--job-report', audit_job),
    SavedReport('offset_snapshot', '--offset-snapshot', audit_snapshot, ('scope', 'captured_at')),
)


def audit_all(paths):
    """{argument: 파일 경로}를 REPORTS 순서로 계산합니다. 경로가 없는 보고서는 건너뜁니다."""
    output = {'kind': 'local saved-record audit; no live service measurement'}
    for report in REPORTS:
        if paths.get(report.argument):
            output[report.name] = report.read(paths[report.argument])
    return output

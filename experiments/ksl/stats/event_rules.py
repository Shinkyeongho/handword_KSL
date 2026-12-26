"""통계에 넣을 수 있는 이벤트인지 확인합니다."""
from dataclasses import dataclass
import json

from ..jobs.events import SCHEMA


@dataclass(frozen=True)
class EventRules:
    """영상 통계는 빈 단어 이름과, 후보가 들어 있는 실패 이벤트도 거부합니다."""
    require_names: bool = False
    refuse_failed_candidate: bool = False

    def read(self, topic, value):
        """이벤트 JSON을 검사해 (이벤트, 상태)를 돌려줍니다. 문제가 있으면 ValueError입니다."""
        event = json.loads(value)
        status = 'completed' if topic.endswith('.completed.v1') else 'failed'
        if not isinstance(event, dict) or event.get('schema_version') != SCHEMA \
                or event.get('event_type') != status or event.get('status') != status:
            raise ValueError('이벤트 종류·상태·버전 불일치')
        if any(not isinstance(event.get(name), str) or not event[name] for name in ('event_id', 'sequence_id')):
            raise ValueError('이벤트·작업 ID 누락')
        candidate = event.get('candidate')
        if status == 'completed' and not self._usable(candidate):
            raise ValueError('단어 후보 누락')
        if status == 'failed' and self.refuse_failed_candidate and candidate is not None:
            raise ValueError('실패 이벤트에 단어 후보가 포함됐습니다.')
        return event, status

    def _usable(self, candidate):
        if not isinstance(candidate, dict):
            return False
        names = [candidate.get(name) for name in ('class_id', 'display_name')]
        return all(isinstance(name, str) for name in names) and (all(names) or not self.require_names)


FEATURE_RULES = EventRules()
VIDEO_RULES = EventRules(require_names=True, refuse_failed_candidate=True)

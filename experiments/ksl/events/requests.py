"""모의 API로 보낼 요청을 만들고 보냅니다. 거부되어야 할 요청도 만들어 확인합니다."""
import json
from urllib.error import HTTPError
from uuid import UUID, uuid4

from .attempt import VERSION, validate_attempt
from .probe_api import ATTEMPT_ENDPOINT, TEAM_ENDPOINT, post_to_probe
from .team import to_attempt
from .topics import ATTEMPT_TOPIC, TEAM_TOPIC, producer_client, publish


class CheckStopped(Exception):
    """검사를 더 할 수 없는 이유입니다. 명령은 이 문장만 출력하고 끝냅니다."""


def _encode(value):
    return json.dumps(value, ensure_ascii=False).encode('utf-8')


class AttemptRequest:
    """JSON 파일의 요청을 그대로 모의 API에 보냅니다. receipt는 처음 발행한 위치입니다."""

    team = False
    repeated = restart = False
    endpoint = ATTEMPT_ENDPOINT
    topic = ATTEMPT_TOPIC
    key = 'event_id'
    accepted_message = '모의 API HTTP 201'

    def __init__(self, body, broker):
        self.body = body
        self.broker = broker
        self.receipt = None
        self.published = False

    def _post(self, body):
        """요청을 보내고 발행 위치를 돌려줍니다. 발행을 시도했는지는 published에 남깁니다."""
        self.published = False
        with producer_client(self.broker) as producer:
            def publish_event(event):
                self.published = True
                return publish(producer, self.topic, event, self.key)
            return post_to_probe(body, publish_event, self.endpoint)

    def send(self, body=None):
        try:
            return self._post(self.body if body is None else body)
        except HTTPError as error:
            raise CheckStopped(f'모의 API HTTP {error.code}: {_reason(error)}') from error

    def send_first(self):
        """처음 보낸 뒤, 저장되어 있어야 할 이벤트를 돌려줍니다."""
        self.receipt = self.send()
        print(f"[PASS] {self.accepted_message} / event_id: {self.receipt['event_id']}", flush=True)
        print(f"[PASS] Kafka 발행: {self.topic} / 파티션 {self.receipt['partition']} / 오프셋 {self.receipt['offset']}",
              flush=True)
        return self.expected()

    def expected(self):
        return validate_attempt({**json.loads(self.body), 'schema_version': VERSION,
                                 'event_id': self.receipt['event_id']})


class TeamRequest(AttemptRequest):
    """팀 형식의 묶음을 보냅니다. 여러 번 검사할 수 있게 event_id는 새로 만듭니다."""

    team = True
    endpoint = TEAM_ENDPOINT
    topic = TEAM_TOPIC
    key = 'user_id'
    accepted_message = '모의 POST /v1/events HTTP 202'

    def __init__(self, body, broker, repeated=False, restart=False):
        self.repeated = repeated or restart
        self.restart = restart
        try:
            self.batch = json.loads(body)
            self.event = self.batch['events'][0]
            self.event['event_id'] = str(uuid4())
            super().__init__(_encode(self.batch), broker)
            self.next_event = {**self.event, 'event_id': str(uuid4()), 'seq': self.event['seq'] + 1,
                               'attempt': self.event['attempt'] + 1} if self.repeated else None
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise CheckStopped(f'팀 이벤트 예시 JSON을 확인하세요: {error}') from error

    @property
    def user_id(self):
        return str(UUID(self.event['user_id']))

    @property
    def event_ids(self):
        """이 검사에서 읽을 이벤트입니다. 다시 보내는 검사에서는 새 이벤트도 읽습니다."""
        return [event['event_id'] for event in (self.event, self.next_event) if event]

    def expected(self):
        return to_attempt(self.event)

    def send_next(self):
        return self.send(_encode({**self.batch, 'events': [self.next_event]}))

    def check_refusals(self):
        """잘못된 요청 세 가지가 Kafka에 발행되기 전에 거부되는지 봅니다."""
        without_lesson = {name: value for name, value in self.event.items() if name != 'lesson_id'}
        for label, change in (
                ('이벤트 개수 불일치', {'count': 2}),
                ('잘못된 event_id UUID', {'events': [{**self.event, 'event_id': 'invalid-uuid'}]}),
                ('학습 모드의 lesson_id 누락', {'events': [without_lesson]})):
            self._expect_refused(label, _encode({**self.batch, **change}))

    def _expect_refused(self, label, body):
        try:
            self._post(body)
        except HTTPError as error:
            _reason(error)
            if error.code != self.endpoint.refused or self.published:
                raise AssertionError(f'{label}: HTTP {error.code}, 발행 호출={self.published}') from error
            print(f'[PASS] {label} / HTTP 422 / Kafka 발행 호출 0회', flush=True)
        else:
            raise AssertionError(f'{label}: 거부해야 할 요청이 수락됐습니다.')


def _reason(error):
    with error:
        return json.load(error)['error']

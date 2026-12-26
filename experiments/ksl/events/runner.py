"""옵션에 맞는 요청, 저장소, 읽는 방법, 검사를 골라 실행합니다."""
from getpass import getpass
import tempfile
from uuid import UUID, uuid4

from . import scenarios
from .attempt import example, validate_attempt
from .requests import AttemptRequest, CheckStopped, TeamRequest
from .source import ExactOffsets, RecentMinutes, WholeTopic
from .spark import LOCAL_DRIVER, kafka_package, local_session
from .store import AttemptStore
from .stream import AttemptStream
from .targets import local_target, opened_database, private_link_target, tunnel_target
from .topics import ATTEMPT_TOPIC, prepare_topic, producer_client, publish, topic_exists
from .wire import AttemptWire, LiveTeamWire, TeamWire, select_events


def publish_example(broker, event_id):
    """예시 이벤트 하나를 발행하고 저장된 위치를 돌려줍니다."""
    event = validate_attempt(example(event_id))
    prepare_topic(broker)
    with producer_client(broker) as producer:
        return publish(producer, ATTEMPT_TOPIC, event)


def _make_request(args):
    """파일에서 요청을 읽습니다. 모의 API를 쓰지 않는 검사면 None입니다."""
    path = args.team_api_probe or args.api_probe
    if path is None:
        return None
    try:
        body = path.read_bytes()
    except OSError as error:
        raise CheckStopped(f'요청 JSON을 읽을 수 없습니다: {error}') from error
    if args.team_api_probe:
        return TeamRequest(body, args.broker, args.verify_team_retry, args.verify_team_restart)
    return AttemptRequest(body, args.broker)


def _make_target(args):
    if args.mongo_host:
        return private_link_target(args.mongo_host, args.mongo_ca_file)
    return tunnel_target() if args.aws_tunnel else local_target()


class _Run:
    """검사 한 번에 쓰는 Spark, 저장소, 검사 번호를 묶습니다."""

    def __init__(self, broker, database, prefix, run_id):
        self.broker = broker
        self.run_id = run_id
        self.store = AttemptStore(database, run_id, prefix)
        print(f'검사 ID: {run_id} / MongoDB: {database.name}', flush=True)
        self.spark = local_session('KSL learning attempt MongoDB check', {**LOCAL_DRIVER, **kafka_package()})

    def stream(self, source, wire, checkpoint, event_ids=None):
        events = select_events(source.load(self.spark, self.broker), wire, event_ids, self.run_id)
        return AttemptStream(self.spark, events, wire, self.store, checkpoint)

    def execute(self, check):
        """임시 체크포인트 폴더를 만들어 check(folder)를 실행하고 Spark를 끕니다."""
        try:
            with tempfile.TemporaryDirectory(prefix='ksl-learning-db-', ignore_cleanup_errors=True) as folder:
                check(folder)
        finally:
            self.spark.stop()


def check_live(args):
    """팀 토픽의 이벤트를 읽습니다. 위치를 지정했으면 그 메시지만 확인합니다."""
    event_id = UUID(args.team_receive_id)
    target = _make_target(args)
    if args.team_offsets:
        source = ExactOffsets(args.team_topic, args.team_partition, tuple(args.team_offsets))
        check = scenarios.check_exact_offsets
    else:
        source = RecentMinutes(args.team_topic, args.lookback_minutes)
        check = scenarios.check_live_team
    with opened_database(target, getpass) as database:
        if not topic_exists(args.broker, source.topic):
            raise CheckStopped(f'지정 Kafka 테스트 토픽을 찾지 못했습니다: {source.topic}')
        run = _Run(args.broker, database, target.prefix, event_id.hex)
        run.execute(lambda folder: check(
            run.stream(source, LiveTeamWire(), folder, [str(event_id)]), source, str(event_id)))


def check_requested(args, script):
    """밖에서 발행한 이벤트나 모의 API로 보낸 이벤트를 확인합니다."""
    request, target = _make_request(args), _make_target(args)
    event_id = f'backend-probe-{uuid4().hex}' if args.external_probe else args.receive_id
    expected = None if request else validate_attempt(example(event_id))
    topic = request.topic if request else ATTEMPT_TOPIC
    with opened_database(target, getpass) as database:
        prepare_topic(args.broker, topic)
        if args.verify_team_rejections:
            request.check_refusals()
        expected = expected or request.send_first()
        run = _Run(args.broker, database, target.prefix, uuid4().hex)
        team = request and request.team
        wire = TeamWire(request.user_id, request.receipt, request.repeated) if team else AttemptWire()
        event_ids = request.event_ids if team else [expected['event_id']]

        def check(folder):
            stream = run.stream(WholeTopic(topic), wire, folder, event_ids)
            publish_first = (lambda: scenarios.publish_in_child(script, event_id, args.broker)) \
                if args.external_probe else None
            scenarios.RequestedCheck(stream, topic, expected, request).run(publish_first)
        run.execute(check)


def check_default(args):
    """합성 이벤트로 재전송, 구간 경계, 다시 시작을 확인합니다."""
    target = _make_target(args)
    with opened_database(target, getpass) as database:
        prepare_topic(args.broker)
        run = _Run(args.broker, database, target.prefix, uuid4().hex)
        run.execute(lambda folder: scenarios.check_example(
            run.stream(WholeTopic(ATTEMPT_TOPIC), AttemptWire(), folder), args.broker, run.run_id))
        run.store.verify_example(3)
    print(f'검사 완료: 6개 PASS / 조회용 run_id: {run.run_id}', flush=True)


def run_check(args, script):
    """script는 별도 프로세스에서 이벤트를 발행할 때 실행할 명령 파일입니다."""
    if args.team_receive_id:
        check_live(args)
    elif args.receive_id or args.external_probe or args.api_probe or args.team_api_probe:
        check_requested(args, script)
    else:
        check_default(args)

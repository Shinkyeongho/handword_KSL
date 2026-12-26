"""학습 이벤트 검사 명령의 옵션과, 함께 쓸 수 없는 옵션의 안내입니다."""
import argparse
from pathlib import Path
import re
from uuid import UUID

from ..common.names import LOCAL_BROKER


def _add_modes(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--publish-id', help='지정 ID의 규약 예시 한 건을 Kafka에 발행')
    mode.add_argument('--receive-id', help='지정 ID의 외부 발행 예시 한 건이 MongoDB에 반영되는지 검사')
    mode.add_argument('--external-probe', action='store_true',
                      help='별도 프로세스로 테스트 이벤트 한 건을 발행하고 수신·집계를 검사')
    mode.add_argument('--api-probe', type=Path, metavar='JSON',
                      help='JSON을 로컬 모의 API에 POST하고 Kafka·MongoDB까지 검사')
    mode.add_argument('--team-api-probe', type=Path, metavar='JSON',
                      help='팀 형식의 JSON으로 로컬 모의 /v1/events부터 MongoDB까지 검사')
    mode.add_argument('--team-receive-id', metavar='UUID',
                      help='기존 팀 Kafka 토픽에서 지정한 이벤트를 읽어 MongoDB 저장을 검증')
    mode.add_argument('--check-broker', action='store_true', help='Kafka 접속과 클라이언트에 알려 준 주소 조회')


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    _add_modes(parser)
    parser.add_argument('--broker', default=LOCAL_BROKER, help='테스트 Kafka 접속 주소')
    parser.add_argument('--team-topic', help='팀 수신 검사에 사용할 기존 Kafka 테스트 토픽')
    parser.add_argument('--team-partition', type=int, help='지정 오프셋을 읽을 Kafka 파티션')
    parser.add_argument('--team-offsets', type=int, nargs='+', metavar='OFFSET',
                        help='유한 범위에서 정확히 확인할 Kafka 오프셋')
    parser.add_argument('--lookback-minutes', type=int, default=30,
                        help='팀 수신 검사가 되돌아볼 Kafka 메시지 시간 범위(기본 30분)')
    parser.add_argument('--verify-team-retry', action='store_true',
                        help='팀 API 검사에서 재전송과 같은 사용자의 새 이벤트도 확인')
    parser.add_argument('--verify-team-restart', action='store_true',
                        help='팀 API 재전송 검사를 같은 Spark 체크포인트의 재시작까지 포함해 실행')
    parser.add_argument('--verify-team-rejections', action='store_true',
                        help='팀 API 검사에서 잘못된 요청 세 가지의 HTTP 422와 발행 차단을 확인')
    parser.add_argument('--aws-tunnel', action='store_true',
                        help='기존 SSH 터널(127.0.0.1:27018)과 AWS 통계 DB의 전용 검사 컬렉션 사용')
    parser.add_argument('--mongo-host', help='AWS MongoDB의 PrivateLink DNS 주소')
    parser.add_argument('--mongo-ca-file', type=Path, help='PrivateLink MongoDB 서버를 신뢰할 공개 CA 파일')
    return parser


def _offset_problems(args):
    """특정 위치의 메시지를 읽는 옵션입니다."""
    live, offsets, partition = args.team_receive_id is not None, args.team_offsets, args.team_partition
    if (offsets is None) != (partition is None):
        yield '--team-partition과 --team-offsets를 함께 입력하세요.'
    if offsets is None:
        return
    if not live or partition < 0 or min(offsets) < 0:
        yield '팀 수신 검사에서 0 이상의 파티션과 오프셋을 입력하세요.'
    if len(set(offsets)) != len(offsets):
        yield '같은 Kafka 오프셋을 여러 번 지정할 수 없습니다.'


def _mongo_problems(args):
    """PrivateLink로 접속하는 옵션입니다."""
    live, direct = args.team_receive_id is not None, args.mongo_host is not None
    if direct != (args.mongo_ca_file is not None) or (direct and (args.aws_tunnel or not live)):
        yield '팀 수신 검사에서 --mongo-host와 --mongo-ca-file을 함께 사용하세요.'
    if direct and not args.mongo_ca_file.is_file():
        yield '--mongo-ca-file의 공개 CA 파일을 찾을 수 없습니다.'


def _is_uuid(value):
    try:
        UUID(value)
    except ValueError:
        return False
    return True


def _team_problems(args):
    """팀 토픽에서 받거나 모의 팀 API로 보내는 옵션입니다."""
    if args.team_receive_id is not None:
        if not _is_uuid(args.team_receive_id):
            yield '--team-receive-id에 요청에 사용한 event_id UUID를 입력하세요.'
        if not args.team_topic or not re.fullmatch(r'[A-Za-z0-9_.-]+', args.team_topic):
            yield '--team-topic에 확인한 Kafka 테스트 토픽 하나를 입력하세요.'
        if args.lookback_minutes < 1:
            yield '--lookback-minutes는 1 이상이어야 합니다.'
    elif args.team_topic is not None:
        yield '--team-topic은 --team-receive-id 검사에 사용하세요.'
    extra = args.verify_team_retry or args.verify_team_restart or args.verify_team_rejections
    if extra and args.team_api_probe is None:
        yield '팀 추가 검사에는 --team-api-probe가 필요합니다.'
    if args.team_api_probe is not None and (args.aws_tunnel or args.broker != LOCAL_BROKER):
        yield '--team-api-probe는 로컬 Kafka와 MongoDB에서 실행하세요.'


def problems(args):
    """잘못된 옵션 조합의 안내를 차례로 냅니다. 앞의 문제가 있으면 뒤는 볼 필요가 없습니다."""
    for find in (_offset_problems, _mongo_problems, _team_problems):
        yield from find(args)

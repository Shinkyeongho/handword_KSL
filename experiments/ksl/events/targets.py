"""검사 결과를 저장할 MongoDB를 고르고 접속합니다. 비밀번호는 저장하지 않습니다."""
from contextlib import contextmanager
from dataclasses import dataclass, field

from .requests import CheckStopped

LOCAL_DATABASE = 'ksl_demo_learning_attempt_local_v1'
AWS_DATABASE = 'ksl_demo_video_stream_stats_aws_v1'
AWS_PREFIX = 'learning_attempt_test_'
AWS_USER = 'ksl_pipeline'
WRONG_PASSWORD = 18


@dataclass(frozen=True)
class MongoTarget:
    """접속할 곳과, 접속하지 못했을 때의 안내입니다."""
    database: str
    options: dict = field(repr=False)
    prefix: str = ''
    unreachable: str = None
    login: bool = False


def local_target():
    return MongoTarget(LOCAL_DATABASE, {'host': '127.0.0.1', 'port': 27017})


def tunnel_target():
    """SSH 터널을 거쳐 시안 DB에 접속합니다."""
    return _aws({'host': '127.0.0.1', 'port': 27018},
                'AWS MongoDB에 접속하지 못했습니다. SSH 터널(127.0.0.1:27018)과 EC2의 MongoDB 실행 상태를 확인하세요.')


def private_link_target(host, ca_file):
    """PrivateLink 주소로 접속하며, 서버 인증서를 확인합니다."""
    return _aws({'host': host, 'port': 27017, 'tls': True, 'tlsCAFile': str(ca_file.resolve())},
                'PrivateLink MongoDB에 접속하지 못했습니다. 실행 서버의 DNS·포트·TLS 인증서를 확인하세요.')


def _aws(options, unreachable):
    return MongoTarget(AWS_DATABASE, {**options, 'directConnection': True}, AWS_PREFIX, unreachable, login=True)


@contextmanager
def opened_database(target, ask_password):
    """접속과 로그인을 확인한 DB를 넘기고, 끝나면 연결을 닫습니다."""
    from pymongo import MongoClient
    options = {**target.options, 'serverSelectionTimeoutMS': 5000, 'tz_aware': True}
    if target.login:
        options.update(username=AWS_USER, password=ask_password(f'{AWS_USER} 비밀번호: '), authSource='admin')
    with MongoClient(**options) as client:
        options.pop('password', None)
        _check_connection(client, target)
        yield client[target.database]


def _check_connection(client, target):
    from pymongo.errors import OperationFailure, ServerSelectionTimeoutError
    try:
        client.admin.command('ping')
    except ServerSelectionTimeoutError as error:
        if not target.unreachable:
            raise
        raise CheckStopped(target.unreachable) from error
    except OperationFailure as error:
        if not target.login or error.code != WRONG_PASSWORD:
            raise
        raise CheckStopped('AWS MongoDB 인증 실패(코드 18). ksl_pipeline 계정 비밀번호를 확인하고 다시 실행하세요.') from error
    if target.login:
        users = client.admin.command('connectionStatus')['authInfo']['authenticatedUsers']
        if {'user': AWS_USER, 'db': 'admin'} not in users:
            raise RuntimeError('터널에서 파이프라인 전용 계정 인증을 확인하지 못했습니다.')
        print('AWS MongoDB 인증 확인', flush=True)

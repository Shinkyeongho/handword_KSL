"""워커와 Spark를 일부러 껐다 켜면서, 접수한 작업과 통계를 잃지 않는지 네 단계로 확인합니다.

단계 사이에 사람이 프로세스를 끄고 켜야 하므로, 진행 상황을 세션 파일에 저장해 다음 단계가 이어받습니다.
"""
from datetime import timezone
import time

from ..common.files import read_json, sha256_file, to_json
from ..common.names import topics
from ..jobs.queued_service import JOBS
from .progress import require, until
from .stats import DUPLICATES, resend_completed, wait_read
from .video_api import VideoApi, job_payload
from .video_reference import COFFEE_LAST_FRAME

WATCH_SECONDS = 5
MAX_LEDGER = 10000
TIMEOUT = '확인 시간 초과. API·워커·Spark의 마지막 로그를 확인하세요.'
SCOPE = '대기 작업 복구·Spark 재시작 검사. 처리 도중 강제 종료·운영 고가용성 검증은 아님.'


def wait_for(check):
    return until(check, 180, message=TIMEOUT)


def snapshot(database):
    """원장과 통계를 비교할 수 있는 값으로 읽습니다. 묶음 번호는 다시 처리하면 달라져서 뺍니다."""
    ledger = {row['_id']: {'fingerprint': row['fingerprint'], 'event_time': row['event_time'].isoformat()}
              for row in database.event_ledger.find()}
    require(len(ledger) <= MAX_LEDGER, '소규모 실습의 원장 건수 제한을 넘었습니다.')
    tables = {'words': database.word_totals, 'windows': database.word_windows_1m, 'states': database.status_totals}
    return {'ledger': ledger, **{name: {row['_id']: row['count'] for row in table.find()}
                                 for name, table in tables.items()}}


def matching_snapshot(database):
    """통계가 원장을 직접 센 값과 같으면 스냅숏을, 아직 다르면 None을 돌려줍니다."""
    counted = {'words': {}, 'windows': {}, 'states': {}}

    def add(table, key):
        counted[table][key] = counted[table].get(key, 0) + 1
    for row in database.event_ledger.find():
        add('states', row['status'])
        if row['status'] == 'completed':
            start = row['event_time'].replace(second=0, microsecond=0, tzinfo=timezone.utc)
            add('words', row['class_id'])
            add('windows', f"{start.isoformat()}|{row['class_id']}")
    current = snapshot(database)
    return current if all(current[name] == values for name, values in counted.items()) else None


def checkpoint_state(folder):
    """Spark가 마지막으로 끝낸 묶음 번호와, 그 기록의 해시입니다."""
    binding = folder / 'ksl_binding.json'
    require(binding.is_file(), f'기존 영상용 Spark 체크포인트를 찾을 수 없습니다: {folder}')
    commits = [path for path in (folder / 'commits').glob('*') if path.is_file() and path.name.isdigit()]
    require(bool(commits), '완료된 Spark 배치 커밋이 없습니다. 이전 통계 검사를 먼저 확인하세요.')
    newest = max(commits, key=lambda path: int(path.name))
    return {'path': str(folder.resolve()), 'binding_sha256': sha256_file(binding), 'commit': int(newest.name),
            'commit_sha256': sha256_file(newest)}


class Session:
    """단계 사이에 이어지는 기록입니다. 앞 단계와 다른 설정으로는 이어 갈 수 없습니다."""

    def __init__(self, path, config, first):
        self.path = path
        if first:
            require(not path.exists(), '기존 session.json을 덮어쓰지 않습니다. 재검사는 --session .\\새이름.json을 사용하세요.')
            self.state = {'config': config, 'phase': 'started', 'checks': {}, 'status': 'running', 'scope': SCOPE}
        else:
            require(path.is_file(), '먼저 queue-worker 단계를 실행하세요.')
            self.state = read_json(path)
            require(self.state['config'] == config, '이전 단계와 API·DB·토픽·체크포인트 설정이 다릅니다.')

    def __getitem__(self, name):
        return self.state[name]

    def save(self, **values):
        """임시 파일에 쓴 뒤 이름을 바꿔, 쓰다 만 세션 파일이 남지 않게 합니다."""
        self.state.update(values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.writing')
        temporary.write_text(to_json(self.state), encoding='utf-8')
        temporary.replace(self.path)

    def passed(self, stage, text, **values):
        """통과한 항목을 적습니다. 같은 단계를 다시 실행해도 한 번만 남습니다."""
        names = self.state['checks'].setdefault(stage, [])
        if text not in names:
            names.append(text)
        self.save(**values)
        print('[PASS]', text, flush=True)


class RecoveryCheck:
    """네 단계의 검사입니다. stage 이름마다 메서드 하나가 실행됩니다."""

    def __init__(self, config, checkpoint, reference, recordings, client, session):
        self.config = config
        self.checkpoint = checkpoint
        self.reference = reference
        self.recordings = recordings
        self.session = session
        self.api = VideoApi(config['port'])
        self.jobs = client[config['jobs_database']][JOBS]
        self.stats = client[config['stats_database']]
        self.topic = topics(config['prefix'])['completed']
        self.stage = None

    def run(self, stage):
        """한 단계를 실행합니다. 실패하면 이유를 세션에 남기고 멈춥니다."""
        self.stage = stage
        try:
            STAGES[stage](self)
            self.session.state.pop('last_error', None)
            self.session.save()
        except Exception as error:
            self.session.save(last_error={'stage': stage, 'type': type(error).__name__, 'message': str(error)})
            raise

    def _passed(self, text, **values):
        self.session.passed(self.stage, text, **values)

    def _submit(self, label):
        path = self.recordings / self.reference['video_filename']
        expected = self.reference['video_sha256']
        require(sha256_file(path) == expected, '기준 커피 영상의 해시가 다릅니다.')
        status, uploaded = self.api.upload(path.read_bytes(), filename=path.name)
        require(status == 201 and uploaded['sha256'] == expected, '영상 업로드 실패·해시 불일치')
        payload = job_payload(f'recover-{label}', uploaded['file_id'])
        status, job = self.api.submit(payload)
        require(status == 202, f'작업 접수 실패: {job}')
        return {'payload': payload, 'sequence_id': job['sequence_id'], 'file_id': uploaded['file_id']}

    def _completed(self, job):
        def completed():
            status, value = self.api.job(job['sequence_id'])
            require(status == 200, '작업 조회 실패')
            if value['status'] == 'failed':
                raise RuntimeError(f"인식 작업 실패: {value['error']}")
            return value if value['status'] == 'completed' else None
        return wait_for(completed)['result']

    def _row(self, job):
        return self.jobs.find_one({'_id': job['sequence_id']})

    def _wait_published(self, job, kind):
        def published():
            row = self._row(job)
            return bool(row and row.get('outbox', {}).get(kind, {}).get('published'))
        wait_for(published)

    def _in_ledger(self, job):
        return self.stats.event_ledger.find_one({'sequence_id': job['sequence_id']})

    def queue_worker(self):
        """워커가 꺼진 동안 접수한 작업이 대기 상태로 남는지 봅니다."""
        job = self._submit('worker')
        self.session.save(worker_job=job)
        self._passed('영상 업로드·복구 검사 작업 접수 HTTP 202')
        self._wait_published(job, 'request')
        self._passed('요청 Outbox의 Kafka 발행 확인')
        started = time.monotonic()
        while time.monotonic() - started < WATCH_SECONDS:
            row = self._row(job)
            require(row['status'] == 'queued' and row['attempts'] == 0,
                    '작업이 처리됐습니다. 영상 워커가 모두 종료됐는지 확인하고 검사 기록을 공유하세요.')
            time.sleep(.5)
        self._passed('워커 중단 중 5초간 queued·추론 0회 유지', phase='worker_wait',
                     queued_observation_seconds=time.monotonic() - started)
        print('다음: 터미널 B에서 워커를 다시 실행한 뒤 finish-worker를 실행하세요.')

    def finish_worker(self):
        """워커를 다시 켠 뒤 같은 작업이 한 번만 처리됐는지 봅니다."""
        require(self.session['phase'] == 'worker_wait', 'queue-worker 성공 후 실행하세요.')
        job = self.session['worker_job']
        result = self._completed(job)
        require(result['candidate']['class_id'] == 'coffee'
                and result['video_processing']['frame_interval'] == {'start': 1, 'end': COFFEE_LAST_FRAME},
                '복구 후 후보·구간 불일치')
        self._passed('워커 재실행 후 같은 작업 ID로 커피 처리 완료', worker_result=result)
        self._wait_published(job, 'result')
        row = wait_for(lambda: self._in_ledger(job))
        require(row['event']['candidate'] == result['candidate'], 'API·원장 후보 불일치')
        wait_for(lambda: matching_snapshot(self.stats))
        self._passed('복구 결과의 Kafka 완료 발행·Spark 통계 반영')
        status, reused = self.api.submit(job['payload'])
        require(status == 200 and reused['sequence_id'] == job['sequence_id'], '중복 요청의 작업 ID 불일치')
        time.sleep(2)
        row = self._row(job)
        require(row['attempts'] == 1 and row['result'] == result, '재요청으로 추론 횟수·결과가 달라졌습니다.')
        self._passed('동일 요청 재전송 후 작업 ID·결과·추론 1회 유지', phase='worker_done')
        print('다음: 터미널 D의 Spark만 Ctrl+C로 종료한 뒤 queue-spark를 실행하세요.')

    def queue_spark(self):
        """Spark가 꺼진 동안 인식은 계속되고 통계는 그대로인지 봅니다."""
        require(self.session['phase'] == 'worker_done', 'finish-worker 성공 후 실행하세요.')
        baseline = wait_for(lambda: matching_snapshot(self.stats))
        saved = checkpoint_state(self.checkpoint)
        binding = read_json(self.checkpoint / 'ksl_binding.json')
        require(all(binding[name] == self.config[setting] for name, setting in
                    (('broker', 'broker'), ('prefix', 'prefix'), ('database', 'stats_database'))),
                '영상용 Spark 체크포인트 설정이 다릅니다.')
        self.session.save(baseline=baseline, checkpoint_before=saved)
        self._passed('기존 원장·통계·영상용 체크포인트 기준 저장')
        job = self._submit('spark')
        self.session.save(spark_job=job)
        result = self._completed(job)
        require(result['candidate']['class_id'] == 'coffee', '커피 후보 불일치')
        self._wait_published(job, 'result')
        self._passed('Spark 중단 중에도 API·영상 워커·Kafka 완료 처리 성공', spark_result=result)
        started = time.monotonic()
        while time.monotonic() - started < WATCH_SECONDS:
            require(self._in_ledger(job) is None and snapshot(self.stats) == baseline,
                    '통계가 갱신됐습니다. 영상용 Spark가 종료됐는지 또는 다른 요청이 있었는지 확인하세요.')
            time.sleep(.5)
        self._passed('Spark 중단 중 5초간 기존 통계 유지·새 결과 미집계 확인', phase='spark_wait')
        print('다음: 터미널 D에서 같은 Spark 명령으로 재실행한 뒤 finish-spark를 실행하세요.')

    def finish_spark(self):
        """Spark를 다시 켠 뒤 쌓인 작업 하나만 더해졌는지, 다시 보낸 이벤트는 세지 않는지 봅니다."""
        require(self.session['phase'] == 'spark_wait', 'queue-spark 성공 후 실행하세요.')
        row = wait_for(lambda: self._in_ledger(self.session['spark_job']))
        require(row['event']['candidate'] == self.session['spark_result']['candidate'], 'API·Spark 후보 불일치')
        current = wait_for(lambda: matching_snapshot(self.stats))
        self._only_one_added(current)
        self.session.save(checkpoint_after=wait_for(self._checkpoint_advanced))
        wait_read(self.stats, resend_completed(self.config['broker'], self.config['prefix'], row), 180, TIMEOUT)
        require(wait_for(lambda: matching_snapshot(self.stats)) == current,
                '재시작 후 중복 재전달로 원장·통계가 달라졌습니다.')
        self._passed('같은 체크포인트 진행·중복 3회 재전달 후 통계 유지', phase='done', status='passed',
                     final_snapshot=current, duplicate_events_sent=DUPLICATES)
        print('전체 복구 검사 완료:', sum(len(names) for names in self.session['checks'].values()), '개 PASS')

    def _only_one_added(self, current):
        before = self.session['baseline']
        require(all(current['ledger'].get(key) == value for key, value in before['ledger'].items()),
                '기존 원장이 변경·손실됐습니다.')
        self._passed('Spark 재시작 후 기존 고유 원장·시각 유지')
        added = [len(current['ledger']) - len(before['ledger'])]
        added += [current[table].get(key, 0) - before[table].get(key, 0)
                  for table, key in (('words', 'coffee'), ('states', 'completed'))]
        require(added == [1, 1, 1], '새 작업 외에 다른 작업이 반영됐는지 또는 통계 불일치를 확인하세요.')
        self._passed('중단 중 쌓인 작업 1건만 누적·1분·완료 통계에 반영')

    def _checkpoint_advanced(self):
        """같은 체크포인트에서 이어서 진행했으면 새 상태를 돌려줍니다."""
        before, now = self.session['checkpoint_before'], checkpoint_state(self.checkpoint)
        require(now['path'] == before['path'] and now['binding_sha256'] == before['binding_sha256'], '체크포인트 설정 변경')
        previous = self.checkpoint / 'commits' / str(before['commit'])
        require(previous.is_file() and sha256_file(previous) == before['commit_sha256'],
                '이전 체크포인트 커밋이 없거나 바뀌었습니다.')
        return now if now['commit'] > before['commit'] else None

    def ready(self):
        status, health = self.api.health()
        require(status == 200 and health['database'] == self.config['jobs_database']
                and health['topics']['completed'] == self.topic, '영상 API·DB·토픽 설정을 확인하세요.')


STAGES = {'queue-worker': RecoveryCheck.queue_worker, 'finish-worker': RecoveryCheck.finish_worker,
          'queue-spark': RecoveryCheck.queue_spark, 'finish-spark': RecoveryCheck.finish_spark}

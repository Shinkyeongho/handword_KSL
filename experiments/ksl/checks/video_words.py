"""기준 영상 여러 개를 고정 구간으로 접수해, API부터 Spark 통계까지 단어마다 확인합니다."""
from ..common.files import read_json, sha256_file, write_json
from ..common.folders import new_run_folder
from ..common.mongo import connect
from ..common.names import topics
from ..vocabulary import display_name
from .progress import require, until
from .stats import DUPLICATES, minute_of, resend_completed, wait_read, word_counts
from .video_api import VideoApi, job_payload
from .video_reference import same_shapes

WORDS = ('milk', 'thanks', 'cold')
SECONDS = 180
TIMEOUT = '확인 시간 초과. API·워커·Spark 터미널의 마지막 로그를 확인하세요.'
SCOPE = '기존 고정 영상·수어 구간을 재사용한 회귀 검사. 새 독립 정확도·모바일 호환성 평가가 아님.'


def find_references(words, folder, recordings):
    """요청을 보내기 전에, 고른 기준 영상이 모두 있고 내용이 같은지 확인합니다."""
    references = {}
    for word in words:
        reference = read_json(folder / f'{word}.json')
        path = recordings / reference['video_filename']
        require(path.is_file(), f'기준 영상이 없습니다: {path}')
        require(sha256_file(path) == reference['video_sha256'], f'기준 영상의 내용이 다릅니다: {path}')
        references[word] = (reference, path)
    return references


class WordCheck:
    """단어마다 같은 검사를 하고, 한 항목을 통과할 때마다 요약을 저장합니다."""

    def __init__(self, port, broker, prefix, stats_database, results):
        self.api = VideoApi(port)
        self.broker = broker
        self.prefix = prefix
        self.stats_database = stats_database
        self.topic = topics(prefix)['completed']
        status, self.health = self.api.health()
        require(status == 200 and self.health['topics']['completed'] == self.topic, '영상 API·토픽 설정을 확인하세요.')
        self.output = new_run_folder(results)
        self.summary = {'status': 'running', 'cases': {}, 'passed': 0, 'stats_database': stats_database,
                        'prefix': prefix, 'scope': SCOPE}
        self._save()

    @property
    def summary_path(self):
        return self.output / 'summary.json'

    def _save(self):
        write_json(self.summary_path, self.summary, allow_nan=True)

    def _passed(self, word, text):
        self.summary['cases'][word]['checks'].append(text)
        self.summary['passed'] += 1
        self._save()
        print(f'[PASS] {display_name(word)} / {text}', flush=True)

    def run(self, references):
        """단어를 차례로 검사합니다. 하나라도 실패하면 이유를 요약에 남기고 멈춥니다."""
        try:
            with connect() as client:
                for word, (reference, path) in references.items():
                    self._check(client[self.stats_database], word, reference, path)
            self.summary['status'] = 'passed'
            self._save()
        except Exception as error:
            self.summary.update(status='failed', error={'type': type(error).__name__, 'message': str(error)})
            self._save()
            print('검사 중단. 기록:', self.summary_path, flush=True)
            raise
        return self.summary

    def _check(self, database, word, reference, path):
        interval = reference['frame_interval_1based']
        record = {'status': 'running', 'checks': [], 'reference_sha256': reference['video_sha256'],
                  'reference_frame_interval': interval}
        self.summary['cases'][word] = record
        print('\n검사 시작:', display_name(word), '/ 구간:', interval, flush=True)
        payload = self._submit(word, reference, path, record)
        result = until(lambda: self._completed(record['sequence_id']), SECONDS, message=TIMEOUT)['result']
        self._check_result(word, reference, payload, result)
        record.update(candidate=result['candidate'], processing=result['video_processing'])
        self._passed(word, '워커 후보·처리 구간·30프레임 특징 확인')
        row = self._in_ledger(database, word, reference, record)
        self._counted_once(database, word, row, record)
        write_json(self.output / f'{word}.json', record, allow_nan=True)

    def _submit(self, word, reference, path, record):
        status, uploaded = self.api.upload(path.read_bytes())
        require(status == 201 and uploaded['sha256'] == reference['video_sha256'], f'업로드 상태·해시 불일치: {uploaded}')
        record['file_id'] = uploaded['file_id']
        self._passed(word, '기준 영상 업로드·해시 일치')
        first, last = reference['frame_interval_1based']
        payload = job_payload(f'case-{word}', uploaded['file_id'], frame_interval={'start': first, 'end': last})
        status, job = self.api.submit(payload)
        require(status == 202, f'작업 접수 실패: {job}')
        record['sequence_id'] = job['sequence_id']
        self._passed(word, '고정 구간 작업 접수 HTTP 202')
        return payload

    def _completed(self, sequence_id):
        status, value = self.api.job(sequence_id)
        require(status == 200, f'작업 조회 실패: {value}')
        if value['status'] == 'failed':
            raise RuntimeError(f"영상 작업 실패: {value['error']}")
        return value if value['status'] == 'completed' else None

    def _check_result(self, word, reference, payload, result):
        processing = result['video_processing']
        require(result['candidate']['class_id'] == word, f"후보 불일치. 기대={word}, 실제={result['candidate']}")
        require(processing['video_sha256'] == reference['video_sha256']
                and processing['frame_interval'] == payload['frame_interval'], '처리 영상·구간 불일치')
        require(processing['selected_source_frames_1based'] == reference['selected_source_frames_1based']
                and same_shapes(processing), '선택 프레임·특징 크기 불일치')
        require(processing['pipeline_sha256'] == self.health['pipeline_sha256'], 'API·워커 파이프라인 버전 불일치')

    def _in_ledger(self, database, word, reference, record):
        row = until(lambda: database.event_ledger.find_one({'sequence_id': record['sequence_id']}), SECONDS,
                    message=TIMEOUT)
        require(row['source']['topic'] == self.topic and row['event']['candidate'] == record['candidate']
                and row['event']['model_sha256'] == reference['model_sha256'], 'Spark 원장·API 후보·모델 해시 불일치')
        self._passed(word, 'Kafka 완료 이벤트의 Spark 원장·API 결과 일치')
        return row

    def _counted_once(self, database, word, row, record):
        def counts():
            found = word_counts(database, word, minute_of(row))
            return dict(zip(('word_total', 'word_window_1m', 'completed_total'), found)) if found else None
        before = record['stats_before'] = until(counts, SECONDS, message=TIMEOUT)
        self._passed(word, '단어별 누적·1분·완료 통계와 고유 원장 일치')
        place = resend_completed(self.broker, self.prefix, row)
        wait_read(database, place, SECONDS, TIMEOUT)
        after, ledger = counts(), database.event_ledger
        require(after == before, '재전달 전후 통계가 다릅니다. 다른 요청 동시 실행 여부를 확인하세요.')
        require(ledger.count_documents({'sequence_id': row['sequence_id']}) == 1
                and ledger.find_one({'_id': row['_id']})['event_time'] == row['event_time'], '원장 중복·시각 변경')
        record.update(status='passed', stats_after=after, duplicate_events_sent=DUPLICATES, last_duplicate_offset=place)
        self._passed(word, '완료 이벤트 3회 재전달 후 건수·원장 시각 유지')

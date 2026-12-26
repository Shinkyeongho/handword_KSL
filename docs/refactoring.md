# 리팩토링 기록

수어 칠판 팀 프로젝트(`98de988`)의 Python 코드를 신경호가 다시 정리한 기록입니다. 팀 프로젝트에서 신경호는 데이터·파이프라인 개발과 DB를 맡았고, 이종연은 메인 서버, 김형준은 iOS·Android 앱을 맡았습니다. 이 정리는 `experiments/`의 실습 코드와 `tools/`의 점검 도구를 다룹니다. 앱 소스(`mobile/`)와 서버 배포 보고(`server/`)는 바꾸지 않았습니다.

먼저 계산식, 화면 안내문, 명령 이름과 인자, 저장 형식은 그대로 두고 구조만 바꿨습니다. 그 뒤 원래 코드에서 찾은 [문제 2가지](#고친-문제)를 따로 고쳤습니다. 코드 작성과 시험 실행에는 Claude를 사용했습니다.

| 영역 | 항목 | 이전 (`98de988`) | 이후 |
| --- | --- | --- | --- |
| `experiments/` | 구성 | 폴더마다 필요한 코드를 복사해 둠 | 명령 66개와 함께 쓰는 패키지 `ksl/` |
| | 내용이 똑같은 파일 | 32개 (11종류) | 없음 |
| | 가장 긴 함수 | 542줄 (`test_learning_attempt_mongodb.py`의 `main`) | 38줄 |
| | 40줄이 넘는 함수 | 96개 | 없음 |
| | 120자가 넘는 줄 | 446줄 | 없음 |
| | 파일 | 102개 | 200개 |
| | 줄 수 | 13,282줄 | 13,274줄 |
| `tools/` | 파일과 줄 수 | 3개, 299줄 | 18개, 561줄 |
| `tests/` | 자동 시험 | 18개 | 193개 |

## 정리한 기준

1. 여러 곳에 적힌 값은 한 곳에 이름을 붙여 둔다.
2. 같은 일을 하는 코드는 함수 하나로 모은다.
3. 폴더는 역할로 나눈다.
4. 바뀔 부분은 표나 밖에서 넣어 주는 값으로 빼서, 늘어나거나 바뀌어도 나머지 코드는 고치지 않게 한다.

## 구조

실습 폴더의 파일은 명령을 받는 짧은 파일이고, 실제 일은 [`experiments/ksl/`](../experiments/ksl)이 합니다. 명령은 이전과 같은 폴더에서 같은 이름과 인자로 실행합니다.

```text
experiments/
├── 03_실습코드/            # 녹화·전처리·학습 명령 43개
├── 02_파이프라인/          # 작업 API·Kafka·Spark·검사 명령 21개
├── team-event-validation/  # 학습 이벤트 검사 명령 2개
└── ksl/
    ├── vocabulary.py, landmarks.py   # 단어와 분할 규칙, 관절 번호
    ├── common/       # 파일, 폴더, MongoDB와 Kafka 연결
    ├── vision/       # 영상 읽기, MediaPipe 검출
    ├── hands/        # 왼손·오른손 배정
    ├── features/     # 정규화, 30프레임, 모델 입력
    ├── datasets/     # 원본에서 학습 배열까지의 단계
    ├── models/       # kNN 학습, 평가, 예측
    ├── predictions/  # 새 영상 예측과 모델 비교
    ├── recording/    # 카메라 녹화
    ├── review/       # 좌표를 눈으로 확인하는 창
    ├── uploads/      # 영상 검사와 저장
    ├── jobs/         # 작업 접수, 저장소, Outbox, 워커
    ├── serving/      # HTTP 서버
    ├── stats/        # 이벤트 원장과 Spark 집계
    ├── events/       # 앱 학습 이벤트 검사
    └── checks/       # 실행 중인 서버를 확인하는 검사
```

### 값에 이름 붙이기

- 관절 번호와 배열 안의 위치는 [`landmarks.py`](../experiments/ksl/landmarks.py), 단어 이름과 촬영 코드별 분할은 [`vocabulary.py`](../experiments/ksl/vocabulary.py), 전처리 버전 이름은 [`models/versions.py`](../experiments/ksl/models/versions.py)에 모았습니다.
- 실습 폴더의 위치와 저장된 경로를 찾는 규칙은 [`common/folders.py`](../experiments/ksl/common/folders.py)에 있습니다.
- MongoDB 접속 주소는 [`common/mongo.py`](../experiments/ksl/common/mongo.py)에서만 읽습니다. 이전에는 파일마다 환경 변수를 따로 읽었습니다.

### 같은 코드 모으기

- 작업 API, MongoDB, Kafka, 영상 폴더에 똑같이 들어 있던 32개 파일을 패키지 한 벌로 합쳤습니다. 한 곳을 고치면 모든 단계에 반영됩니다.
- 파일 해시를 구하는 함수 28개는 [`sha256_file`](../experiments/ksl/common/files.py) 하나로, 영상을 여는 코드는 [`vision/video.py`](../experiments/ksl/vision/video.py)로, MediaPipe 검출기를 만드는 코드는 [`vision/detectors.py`](../experiments/ksl/vision/detectors.py)로 모았습니다.
- 정규화, 30프레임 선택, 특징 조립은 실습 폴더와 서버 처리기 폴더에 한 벌씩 있었습니다. 지금은 학습, 예측, 서버가 모두 [`features/`](../experiments/ksl/features)를 씁니다. 한쪽만 고쳐서 전처리가 달라지는 일을 막습니다.

### 바꿔 끼우는 곳

| 바꿀 것 | 고르는 곳 | 방법 |
| --- | --- | --- |
| 작업 저장소 | [`jobs/local_service.py`](../experiments/ksl/jobs/local_service.py) | `LocalJobService`에 [SQLite](../experiments/ksl/jobs/sqlite_store.py)나 [MongoDB](../experiments/ksl/jobs/mongo_store.py) 저장소를 넣음. 접수 규칙은 같음 |
| 입력 종류 | [`jobs/pipelines.py`](../experiments/ksl/jobs/pipelines.py) | 특징과 영상이 같은 접수·발행 코드를 쓰고, 요청을 읽는 부품과 워커만 다르게 조립 |
| 손 배정 규칙 | [`hands/assignment.py`](../experiments/ksl/hands/assignment.py) | `SEEDING` 표에서 v1, v2를 고름 |
| 통계에 넣을 이벤트 조건 | [`stats/event_rules.py`](../experiments/ksl/stats/event_rules.py) | 특징용과 영상용 규칙을 `StatsStream`에 넣음 |
| 업로드 영상 검사 | [`uploads/store.py`](../experiments/ksl/uploads/store.py) | `VideoStore`에 검사 함수와 제한을 넣음 |
| 이벤트 검사의 저장 위치 | [`events/targets.py`](../experiments/ksl/events/targets.py) | 로컬, SSH 터널, PrivateLink 가운데 고름 |
| 점검할 성능 보고서 | [`toolkit/performance/reports.py`](../tools/toolkit/performance/reports.py) | `REPORTS` 표에 한 줄을 더함 |

저장소와 예측기를 밖에서 넣기 때문에, 시험에서는 카메라나 모델 없이 대기열이 가득 찬 상황, 저장 실패, 재시작을 만들 수 있습니다.

### 이전에 만든 모델

모델 파일에는 손 배정과 특징 변환 코드의 해시가 들어 있고, 다르면 실행을 거부합니다. 코드를 옮기면 해시가 달라지므로, 계산이 같다고 확인한 이전 해시와 지금 해시를 [`models/code_identity.py`](../experiments/ksl/models/code_identity.py)에 묶어 적었습니다. 이전에 만든 모델은 그대로 쓸 수 있고, 표에 없는 코드는 이전처럼 거부합니다.

## 같은 결과인지 확인한 방법

원본 영상, 학습한 모델, 팀 서버의 DB는 저장소에 없습니다. 그래서 같은 형식의 **가상 자료**를 만들어 원래 코드의 결과를 먼저 기록하고, 정리한 코드를 같은 순서로 실행해 비교했습니다. 팀의 AWS 서버와 DB에는 접속하지 않았습니다.

| 영역 | 실행한 것 | 결과 |
| --- | --- | --- |
| 실습 명령 (`03_실습코드`) | 녹화, 전처리, 학습, 예측, 검토 창을 정상·잘못된 입력으로 240단계 | 화면 출력, 종료 코드, 창에 그린 화면이 모두 같음. 만든 파일 8,237개 중 138개는 아래에 적은 코드 해시와 경로만 다름 |
| 서버 명령 (`02_파이프라인`, `team-event-validation`) | 작업 API, MongoDB 8, Kafka 4.1.2, Spark 4.0.3을 실제로 켜고 401단계 | 400단계가 같음. 1단계는 일부러 낸 오류의 기록에 찍힌 파일 위치만 다름 |
| 원래 검사 명령으로 새 서버 확인 | 팀 프로젝트의 검사 코드를 고치지 않고 정리한 서버에 실행 | 모두 통과. 상태를 조회한 횟수가 한 번 다른 것 말고는 기록도 같음 |
| 점검 도구 (`tools/`) | 성능 보고서 감사 897가지, 앱 시연 도식 2개 | 출력이 같고, 도식은 줄바꿈 문자를 빼고 파일이 같음 |

- 가상 영상은 공개된 손 사진을 움직여 만들었습니다. 관절 좌표는 대부분 정해 둔 값을 돌려주는 모의 검출기로 넣었고, 실제 MediaPipe 1.2.0으로는 영상 4개의 추출과 배정을 비교했습니다. 인식 정확도를 다시 잰 것은 아닙니다.
- 이전의 431단계 가운데 30단계는 지운 사본 파일의 도움말이라 비교 대상에서 빠졌습니다.
- 비교할 때 실행 시각, 무작위 번호, 걸린 시간은 같은 기호로 바꿨습니다.

숫자와 환경은 [비교 결과](../evidence/refactoring-20261227/results.json)에 있습니다.

### 달라진 것

계산과 화면 안내는 같고, 기록에 적히는 내용이 일부 달라졌습니다.

- 새로 만드는 모델과 결과 파일에는 지금 코드의 해시와 경로가 들어갑니다. 배치 처리의 완료 기록에는 `ksl/` 패키지의 해시가 더해졌습니다. 이 해시로 이전 결과를 다시 써도 되는지 판단하므로, 이전 코드로 만든 배치 결과는 다시 쓰지 않고 새로 만듭니다.
- 다른 폴더의 코드를 복사해 둔 파일은 없어졌습니다. 예를 들어 Kafka 폴더에 있던 `serve_job_api.py`는 원래 폴더인 `job_api_v0.1_20261106`에서 실행합니다.
- 손 배정을 확인하는 창은 같은 프레임을 다시 읽지 않습니다. 보이는 화면은 같습니다.
- SQLite 작업 서비스는 실패를 저장하지 못했을 때도 MongoDB 서비스처럼 로그를 한 줄 남깁니다.
- `test_spark_stats.py`는 단어별 건수와 함께 완료 상태의 건수도 갱신될 때까지 기다립니다.
- 점검 도구 `verify_package.py`는 팀 프로젝트의 마지막 상태(`98de988`)에서 실패하고 있었습니다. README의 줄 번호 링크(`#L12`)를 제목으로 찾았고, 11월 30일에 갱신한 앱 파일 7개가 11월 26일의 원본 목록과 달랐기 때문입니다. 지금은 줄 번호가 실제로 있는지 확인하고, 바뀐 파일은 [변경 목록](../evidence/source-changes.json)에 이유와 함께 적힌 것만 허용합니다. 정리하기 전 파일의 해시는 git 기록에서 다시 확인합니다.

## 자동 시험

코드를 올릴 때마다 [GitHub Actions](../.github/workflows/tests.yml)가 두 가지를 확인합니다.

- **계산과 규칙** (Linux, Windows): 정규화, 손 배정, kNN, 요청 검사, 명령 도움말이 정리하기 전 코드로 [기록해 둔 결과](../tests/golden)와 같은지, 문서 링크와 원본 해시가 맞는지
- **서비스 연결** (Linux): 저장소의 Kafka 구성과 MongoDB, Spark를 실제로 켜고, 이벤트가 한 번씩만 저장·집계되는지

```bash
python -m pip install -r requirements-verification.txt
python -m unittest discover -s tests -v
python tools/verify_package.py
```

Spark, OpenCV, FastAPI가 필요한 시험은 설치되어 있을 때만 실행하고, 없으면 건너뜁니다. MongoDB를 쓰는 시험은 기본으로 메모리에 만든 모의 저장소를 쓰고, 환경 변수 `KSL_TEST_MONGODB_URI`를 주면 실제 MongoDB에서 실행합니다.

시험이 실수를 찾는지도 확인했습니다. 정규화 기준, 중복 요청 처리, 읽은 위치를 확정하는 순서 등 74곳에 일부러 실수를 넣었습니다. 처음에는 18가지를 놓쳐 시험을 보강했고, 지금은 모두 찾습니다. 카메라 녹화, 검토 창, 영상에서 좌표를 뽑는 단계는 대부분 자동 시험에 넣지 않았습니다. 이곳에 넣은 실수 12가지는 위의 전후 비교로 모두 찾았습니다. 이 가운데 1가지는 비교 입력을 더한 뒤에 찾았습니다.

기록해 둔 결과는 [make_golden.py](../evidence/refactoring-20261227/tools/make_golden.py)로 git에 남은 원래 코드에서 다시 만들 수 있습니다.

## 고친 문제

구조를 정리하면서 원래 코드에도 있던 문제 2가지를 찾았습니다. 원래 코드에서 먼저 재현하고, 구조 정리와 섞이지 않게 커밋을 나눠 고쳤습니다. 시험은 고치기 전 코드에서 실패하고 고친 뒤 통과합니다.

| 문제 | 원인 | 고친 방법 | 시험 |
| --- | --- | --- | --- |
| 데이터 폴더를 `04_데이터`로 옮기기 전에 만든 자료를 명령 4개(`prepare_assignment_v2_baseline`, `track_hands_pilot`, `review_model_input`, `review_new_prediction`)가 읽지 못함 | 기록에 적힌 옛 경로를 그대로 열었음 | 다른 명령이 쓰던 [`resolve_saved_path`](../experiments/ksl/common/folders.py)로 지금 위치를 찾음 | [`test_moved_folders.py`](../tests/test_moved_folders.py) |
| SQLite 작업 서버를 같은 포트로 한 번 더 켜면, 먼저 켠 서버가 처리 중인 작업이 끝날 때까지 `SERVER_RESTARTED` 실패로 보임 | 포트를 확보하기 전에 저장소를 열어, 끝나지 않은 작업을 실패로 바꿨음 | [`serve_job_api.py`](../experiments/02_파이프라인/job_api_v0.1_20261106/serve_job_api.py)도 MongoDB 서버처럼 포트를 먼저 확보. Windows에서는 [`JobServer`](../experiments/ksl/serving/job_server.py)가 포트를 함께 쓰지 못하게 함 | [`test_job_service.py`](../tests/test_job_service.py)의 `SecondServer` |

- 옛 경로가 적힌 가상 자료로 다시 만든 v2 학습 배열은, 경로가 바뀌지 않은 자료로 만든 배열과 같습니다.
- 고친 뒤 실습 명령 237단계와 작업 API·MongoDB·Kafka 서버 명령 174단계를 원래 코드와 다시 비교했고, 새로 만든 자료를 쓰는 기존 단계의 결과는 모두 같습니다.

## 확인하지 못한 것

- 실제 촬영 영상과 팀의 학습 데이터로는 실행하지 않았습니다. 원본이 저장소에 없습니다.
- 팀의 AWS 서버, SSH 터널, PrivateLink에는 접속하지 않았습니다. 터널 명령은 시험용 MongoDB로만 확인했습니다.
- Windows에서는 자동 시험의 계산과 규칙 부분만 실행했습니다. 카메라, OpenCV 창, Kafka, Spark를 쓰는 명령은 Linux에서 확인했습니다. Python은 3.12이고, 계산과 규칙 시험은 3.13에서도 실행했습니다.
- 처리 속도는 비교하지 않았습니다.

## 그대로 둔 것

- **앱 소스**: 다른 팀원이 만든 코드이고, 여기서는 앱을 빌드해 확인할 수 없습니다.
- **두 가지 통계 규칙의 차이**: 영상 통계는 빈 단어 이름과 후보가 들어 있는 실패 이벤트를 거부하고, 먼저 만든 특징 통계는 받습니다. 원래 동작이라 이름을 붙여 드러내기만 했습니다.
- **측정 기록**: `evidence/`의 이전 결과 파일은 고치지 않았습니다. [원본 목록](../evidence/source-inventory.json)의 해시는 정리하기 전 파일의 것입니다.

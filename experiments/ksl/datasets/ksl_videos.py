"""`촬영자_분류.mp4` 이름의 KSL 영상 폴더를 찾고, 영상마다 같은 작업을 되풀이하며 결과표를 남깁니다."""
import re

from ..common.files import write_rows
from ..common.folders import KSL_DATA

VIDEO_NAME = re.compile(r'(\d+)_(\d+)\.[mM][pP]4')


def class_videos(class_ids, missing):
    """분류 폴더의 영상을 순서대로 모읍니다. 빈 폴더가 있으면 missing 문구로 알립니다."""
    videos = []
    for class_id in sorted(set(class_ids)):
        folder = KSL_DATA / 'videos' / f'{class_id:02d}'
        members = sorted(p for p in folder.glob('*') if p.is_file() and p.suffix.lower() == '.mp4')
        if not members:
            raise FileNotFoundError(f'{missing}: {folder}')
        videos.extend(members)
    return videos


def signer_and_class(video, error):
    """파일 이름에서 촬영자와 분류를 읽고, 폴더 번호와 같은지 확인합니다."""
    signer, class_text = video.stem.split('_')
    if int(class_text) != int(video.parent.name) or not signer.isdigit():
        raise ValueError(error)
    return signer, int(class_text)


def process_videos(videos, work, report_path, fields, order, describe, error):
    """영상마다 work(video)를 실행합니다. 실패해도 멈추지 않고 이유를 표에 남깁니다.

    영상 하나가 끝날 때마다 표를 다시 저장하므로, 중간에 멈춰도 끝난 결과를 볼 수 있습니다.
    """
    rows = []
    for index, video in enumerate(videos, 1):
        row = {'video': str(video), 'status': 'failed', 'error': ''}
        print(f'\n[{index}/{len(videos)}] {video.parent.name}/{video.name}', flush=True)
        try:
            signer, class_id = signer_and_class(video, error)
            row.update(class_id=class_id, signer_id=signer)
            row.update(work(video, class_id))
            print(describe(row), flush=True)
        except Exception as exc:
            row['error'] = str(exc)
            print(f'실패: {exc}', flush=True)
        rows.append(row)
        write_rows(report_path, sorted(rows, key=lambda r: (r['status'] != 'failed', order(r))), fields)
    failed = sum(row['status'] == 'failed' for row in rows)
    print(f'\n총 {len(rows)}개 / 성공 {len(rows) - failed}개 / 실패 {failed}개')
    return failed

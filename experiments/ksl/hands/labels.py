"""MediaPipe가 손마다 붙인 좌우 이름과 점수를 프레임별로 보여 줍니다."""
from collections import Counter

from ..vision.detectors import hand_detector, to_mediapipe
from ..vision.video import frame_time_ms, opened, read_frames, usable_fps, video_info


def _describe(result):
    names = Counter(categories[0].category_name for categories in result.handedness if categories)
    texts = [f'{categories[0].category_name}({categories[0].score:.3f})' if categories else 'no_category'
             for categories in result.handedness]
    duplicates = [name for name, count in names.items() if count > 1]
    return ', '.join(texts) or 'none', ', '.join(duplicates) or 'none'


def print_labels(video, model, first, last):
    """first~last 프레임(1부터, 끝 포함)의 원시 결과를 출력합니다.

    검출기는 앞 프레임의 결과를 이어받으므로 항상 영상의 처음부터 읽습니다.
    """
    model_bytes = model.read_bytes()
    with opened(video) as capture:
        fps = video_info(capture).fps
        if not usable_fps(fps):
            raise ValueError('영상 FPS를 확인하세요.')
        print('점수는 handedness 분류 점수이며 손 검출 정확도가 아닙니다.')
        print('frame | raw_hands | handedness(score) | duplicate_label')
        count = 0
        with hand_detector(model_bytes) as detector:
            for frame in read_frames(capture):
                result = detector.detect_for_video(to_mediapipe(frame), frame_time_ms(count, fps))
                count += 1
                if count >= first:
                    texts, duplicates = _describe(result)
                    print(f'{count:3} | {len(result.hand_landmarks):9} | {texts} | {duplicates}')
                if count >= last:
                    break
    if count < last:
        print(f'영상 읽기가 {count}프레임에서 끝났습니다. 요청 범위 또는 디코딩 상태를 확인하세요.')
    print('진단 완료. 기존 좌표 파일은 변경하지 않았습니다.')

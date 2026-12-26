"""카메라에 보인 손의 관절을 그리고, 약 1초마다 손목 좌표를 출력합니다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.recording.checks import check_hands


def main():
    check_hands()


if __name__ == '__main__':
    main()

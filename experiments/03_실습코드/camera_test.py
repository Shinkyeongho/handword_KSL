"""노트북 웹캠 화면이 열리는지 확인합니다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.recording.checks import check_camera


def main():
    check_camera()


if __name__ == '__main__':
    main()

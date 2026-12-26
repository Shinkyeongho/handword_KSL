"""Press S to save one hand-landmark snapshot; Q to quit."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.recording.snapshot import collect_snapshots


def main():
    collect_snapshots()


if __name__ == '__main__':
    main()

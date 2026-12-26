from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolkit.diagrams import event_delivery, learning_events

OUT = Path(__file__).resolve().parents[1] / 'assets' / 'diagrams'
DIAGRAMS = {
    'app-learning-events.svg': learning_events.draw,
    'app-event-delivery.svg': event_delivery.draw,
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in DIAGRAMS.items():
        (OUT / name).write_text(draw(), encoding='utf-8')
    print(f'Generated {len(DIAGRAMS)} app SVG diagrams.')


if __name__ == '__main__':
    main()

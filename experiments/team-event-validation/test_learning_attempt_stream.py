"""Run a local Kafka and Spark integration check with synthetic learning attempts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.names import LOCAL_BROKER
from ksl.events.delivery_check import check_delivery


def main():
    check_delivery(LOCAL_BROKER)


if __name__ == '__main__':
    main()

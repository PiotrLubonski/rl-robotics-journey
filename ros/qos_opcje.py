"""Tydzień 12: wspólne opcje QoS z linii poleceń dla moich węzłów."""
import argparse

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

RELIABILITY = {"reliable": ReliabilityPolicy.RELIABLE, "best_effort": ReliabilityPolicy.BEST_EFFORT}
DURABILITY = {"volatile": DurabilityPolicy.VOLATILE, "transient_local": DurabilityPolicy.TRANSIENT_LOCAL}


def qos_z_argumentow() -> QoSProfile:
    """Czyta --reliability, --durability i --depth; bez opcji daje domyślne QoS ROS 2."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--reliability", choices=RELIABILITY, default="reliable")
    parser.add_argument("--durability", choices=DURABILITY, default="volatile")
    parser.add_argument("--depth", type=int, default=10)
    args = parser.parse_args()
    return QoSProfile(depth=args.depth,
                      reliability=RELIABILITY[args.reliability],
                      durability=DURABILITY[args.durability])


def opis(qos: QoSProfile) -> str:
    return f"{qos.reliability.name}, {qos.durability.name}, depth {qos.depth}"

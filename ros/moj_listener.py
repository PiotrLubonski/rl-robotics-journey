"""Tydzień 12: słuchacz /licznik z sumą, QoS z linii poleceń."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Int32

from qos_opcje import opis, qos_z_argumentow


class Sluchacz(Node):
    def __init__(self, qos: QoSProfile) -> None:
        super().__init__("sluchacz")
        self.sub = self.create_subscription(Int32, "licznik", self.odebrano, qos)
        self.suma = 0
        self.get_logger().info(f"QoS słuchacza: {opis(qos)}")

    def odebrano(self, msg: Int32) -> None:
        self.suma += msg.data
        self.get_logger().info(f"dostałem {msg.data}, suma {self.suma}")


def main() -> None:
    qos = qos_z_argumentow()
    rclpy.init()
    wezel = Sluchacz(qos)
    try:
        rclpy.spin(wezel)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        wezel.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

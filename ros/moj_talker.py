"""Tydzień 12: nadawca - co 0,5 s kolejna liczba na /licznik, QoS z linii poleceń."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Int32

from qos_opcje import opis, qos_z_argumentow


class Licznik(Node):
    def __init__(self, qos: QoSProfile) -> None:
        super().__init__("licznik")
        self.pub = self.create_publisher(Int32, "licznik", qos)
        self.n = 0
        self.timer = self.create_timer(0.5, self.tik)
        self.get_logger().info(f"QoS nadawcy: {opis(qos)}")

    def tik(self) -> None:
        self.n += 1
        msg = Int32()
        msg.data = self.n
        self.pub.publish(msg)
        self.get_logger().info(f"wysłałem {msg.data}")


def main() -> None:
    qos = qos_z_argumentow()
    rclpy.init()
    wezel = Licznik(qos)
    try:
        rclpy.spin(wezel)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        wezel.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

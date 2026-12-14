"""Tydzień 12: mój pierwszy słuchacz ROS 2 - odbiera liczby z /licznik i liczy ich sumę."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32


class Sluchacz(Node):
    def __init__(self) -> None:
        super().__init__("sluchacz")
        self.sub = self.create_subscription(Int32, "licznik", self.odebrano, 10)
        self.suma = 0

    def odebrano(self, msg: Int32) -> None:                      # callback: przy każdej wiadomości
        self.suma += msg.data
        self.get_logger().info(f"dostałem {msg.data}, suma {self.suma}")


def main() -> None:
    rclpy.init()
    wezel = Sluchacz()
    try:
        rclpy.spin(wezel)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        wezel.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

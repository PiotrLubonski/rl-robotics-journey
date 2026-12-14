"""Tydzień 12: mój pierwszy węzeł ROS 2 - co 0,5 s nadaje kolejną liczbę na topik /licznik."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32


class Licznik(Node):
    def __init__(self) -> None:
        super().__init__("licznik")                              # nazwa węzła w ROS 2
        self.pub = self.create_publisher(Int32, "licznik", 10)   # topik "licznik", kolejka 10
        self.n = 0
        self.timer = self.create_timer(0.5, self.tik)            # co 0,5 s: wywołaj self.tik

    def tik(self) -> None:                                       # callback budzika
        self.n += 1
        msg = Int32()
        msg.data = self.n
        self.pub.publish(msg)
        self.get_logger().info(f"wysłałem {msg.data}")


def main() -> None:
    rclpy.init()
    wezel = Licznik()
    try:
        rclpy.spin(wezel)                                        # czekaj na zdarzenia i wołaj callbacki
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        wezel.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

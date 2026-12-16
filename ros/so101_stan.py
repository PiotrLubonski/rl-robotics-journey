"""Tydzień 12: symulacja SO-101 (MuJoCo) jako węzeł ROS 2 - stan stawów na /joint_states co 0,05 s."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

from rl_journey.baselines import SO101JacobianController
from rl_journey.envs.so101_reach import ARM_JOINTS, SO101Reach

DT = 0.05   # jedna decyzja środowiska = 0,05 s (10 kroków fizyki po 5 ms)


class SymulacjaSO101(Node):
    def __init__(self) -> None:
        super().__init__("so101_symulacja")
        self.env = SO101Reach()
        self.regulator = SO101JacobianController()
        self.epizod = 0
        self.obs, _ = self.env.reset(seed=self.epizod)
        self.pub = self.create_publisher(JointState, "joint_states", 10)
        self.timer = self.create_timer(DT, self.krok)
        self.get_logger().info(f"start: {len(ARM_JOINTS)} stawów, krok {DT} s")

    def krok(self) -> None:
        action, _ = self.regulator.predict(self.obs)
        self.obs, _, _, truncated, info = self.env.step(action)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(ARM_JOINTS)
        msg.position = [float(q) for q in self.env.data.qpos[self.env.qpos_adr]]
        msg.velocity = [float(v) for v in self.env.data.qvel[self.env.dof_adr]]
        self.pub.publish(msg)

        if truncated:
            wynik = "sukces" if info["is_success"] else "porażka"
            self.get_logger().info(f"epizod {self.epizod}: {100 * info['distance']:.1f} cm od celu, {wynik}")
            self.epizod += 1
            self.obs, _ = self.env.reset(seed=self.epizod)


def main() -> None:
    rclpy.init()
    wezel = SymulacjaSO101()
    try:
        rclpy.spin(wezel)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        wezel.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

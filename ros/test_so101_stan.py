"""Tydzień 12: testy węzła symulacji SO-101 z atrapą nadajnika (bez sieci, bez spin)."""
import pytest
import rclpy

from rl_journey.envs.so101_reach import ARM_JOINTS
from so101_stan import SymulacjaSO101


class AtrapaNadajnika:
    """Zamiast wysyłać do ROS 2, zapisuje wiadomości na listę."""

    def __init__(self) -> None:
        self.wyslane = []

    def publish(self, msg) -> None:
        self.wyslane.append(msg)


@pytest.fixture
def wezel():
    rclpy.init()
    w = SymulacjaSO101()
    w.pub = AtrapaNadajnika()
    yield w
    w.destroy_node()
    rclpy.shutdown()


def test_wiadomosc_ma_5_nazw_stawow(wezel):
    wezel.krok()
    msg = wezel.pub.wyslane[0]
    assert list(msg.name) == ARM_JOINTS
    assert len(msg.effort) == 0


def test_katy_i_predkosci_zgadzaja_sie_z_symulacja(wezel):
    wezel.krok()
    msg = wezel.pub.wyslane[0]
    q = wezel.env.data.qpos[wezel.env.qpos_adr]
    qd = wezel.env.data.qvel[wezel.env.dof_adr]
    assert list(msg.position) == pytest.approx(list(q))
    assert list(msg.velocity) == pytest.approx(list(qd))


def test_po_100_krokach_zaczyna_sie_nowy_epizod(wezel):
    for _ in range(100):
        wezel.krok()
    assert wezel.epizod == 1
    assert len(wezel.pub.wyslane) == 100

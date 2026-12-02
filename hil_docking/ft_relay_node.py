#!/usr/bin/env python3
"""
FT Relay Node — subscribes to the raw WrenchStamped published by the external
ros2_net_ft_driver, applies software tare (bias removal), stale-detection,
and re-publishes the cleaned wrench for the sphere driver.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import WrenchStamped


class FtRelayNode(Node):
    def __init__(self):
        super().__init__('ft_relay_node')

        # ---- parameters ----
        self.declare_parameter('ft_input_topic', '/force_torque_sensor_broadcaster/wrench')
        self.declare_parameter('ft_output_topic', '/hil/ft_tared')
        self.declare_parameter('stale_timeout', 0.10)
        self.declare_parameter('force_scale', 1.0)
        self.declare_parameter('auto_tare', True)
        self.declare_parameter('auto_tare_samples', 300)
        self.declare_parameter('auto_tare_delay', 1.0)

        self.ft_input_topic = self.get_parameter('ft_input_topic').value
        self.ft_output_topic = self.get_parameter('ft_output_topic').value
        self.stale_timeout = self.get_parameter('stale_timeout').value
        self.force_scale = self.get_parameter('force_scale').value
        self.auto_tare = self.get_parameter('auto_tare').value
        self.auto_tare_samples = self.get_parameter('auto_tare_samples').value
        self.auto_tare_delay = self.get_parameter('auto_tare_delay').value

        # ---- state ----
        self.bias = np.zeros(6)
        self.tare_done = False
        self.tare_accumulator = np.zeros(6)
        self.tare_count = 0
        self.tare_started = False
        self.last_rx_time = None
        self.total_packets = 0
        self.startup_time = self.get_clock().now()

        # ---- publisher ----
        self.pub_ft = self.create_publisher(WrenchStamped, self.ft_output_topic, 10)

        # ---- tare service ----
        try:
            from hil_docking.srv import TareSensor
            self.tare_srv = self.create_service(
                TareSensor, '/hil/tare_sensor', self.tare_callback)
            self.get_logger().info('TareSensor service ready')
        except ImportError:
            self.tare_srv = None

        # ---- subscriber ----
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.sub_ft = self.create_subscription(
            WrenchStamped, self.ft_input_topic, self.ft_callback, qos)

        # ---- stale check timer (10 Hz) ----
        self.stale_timer = self.create_timer(0.1, self.check_stale)
        self.stale_warned = False

        self.get_logger().info(
            f'FT Relay: Subscribing to {self.ft_input_topic} -> publishing {self.ft_output_topic} '
            f'(auto_tare={self.auto_tare})')

    def ft_callback(self, msg: WrenchStamped):
        """Process incoming raw FT data from the external ROS2 driver."""
        now = self.get_clock().now()
        self.last_rx_time = now
        self.total_packets += 1
        self.stale_warned = False

        raw = np.array([
            msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z,
            msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z
        ])

        # ---- auto-tare on startup ----
        if self.auto_tare and not self.tare_done:
            elapsed = (now - self.startup_time).nanoseconds * 1e-9
            if elapsed < self.auto_tare_delay:
                return
            if not self.tare_started:
                self.tare_started = True
                self.get_logger().info(
                    f'Auto-tare started: collecting {self.auto_tare_samples} samples from {self.ft_input_topic}...')
            self.tare_accumulator += raw
            self.tare_count += 1
            if self.tare_count >= self.auto_tare_samples:
                self.bias = self.tare_accumulator / self.tare_count
                self.tare_done = True
                self.get_logger().info(
                    f'Auto-tare complete. Bias: '
                    f'F=[{self.bias[0]:.4f}, {self.bias[1]:.4f}, {self.bias[2]:.4f}] '
                    f'T=[{self.bias[3]:.4f}, {self.bias[4]:.4f}, {self.bias[5]:.4f}]')
            return

        # ---- apply bias and scale ----
        tared = (raw - self.bias) * self.force_scale

        # ---- publish ----
        out = WrenchStamped()
        out.header.stamp = now.to_msg()
        out.header.frame_id = msg.header.frame_id
        out.wrench.force.x = float(tared[0])
        out.wrench.force.y = float(tared[1])
        out.wrench.force.z = float(tared[2])
        out.wrench.torque.x = float(tared[3])
        out.wrench.torque.y = float(tared[4])
        out.wrench.torque.z = float(tared[5])
        self.pub_ft.publish(out)

    def check_stale(self):
        """Publish zero wrench if the sensor data is stale (driver died/disconnected)."""
        if self.last_rx_time is None:
            return
        now = self.get_clock().now()
        age = (now - self.last_rx_time).nanoseconds * 1e-9
        if age > self.stale_timeout:
            if not self.stale_warned:
                self.get_logger().warn(
                    f'FT sensor data on {self.ft_input_topic} is STALE ({age:.2f}s since last packet)')
                self.stale_warned = True
            out = WrenchStamped()
            out.header.stamp = now.to_msg()
            out.header.frame_id = 'tool0'
            self.pub_ft.publish(out)

    def tare_callback(self, request, response):
        """Service callback: trigger manual tare."""
        n = request.num_samples if hasattr(request, 'num_samples') and request.num_samples > 0 else 300
        self.tare_accumulator = np.zeros(6)
        self.tare_count = 0
        self.tare_done = False
        self.tare_started = True
        self.auto_tare = True
        self.auto_tare_samples = n
        self.auto_tare_delay = 0.0
        self.startup_time = self.get_clock().now()
        response.success = True
        response.message = f'Tare initiated with {n} samples.'
        if hasattr(response, 'bias'):
            response.bias = list(self.bias)
        self.get_logger().info(response.message)
        return response


def main(args=None):
    rclpy.init(args=args)
    node = FtRelayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(
            f'Shutting down. Total packets processed: {node.total_packets}')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

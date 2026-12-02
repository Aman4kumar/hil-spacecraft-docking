#!/usr/bin/env python3
"""
FT Sensor CSV Recorder & Plotter
Subscribes to /force_torque_sensor_broadcaster/wrench, saves data to CSV,
and generates Force/Torque plots (PNG) on shutdown.

Usage:
  ros2 run hil_docking ft_csv_recorder.py
  ros2 run hil_docking ft_csv_recorder.py --ros-args -p output_dir:=/path/to/dir -p duration:=30.0 -p sample_rate:=100
  ros2 run hil_docking ft_csv_recorder.py --ros-args -p plot:=false    # disable plotting
"""

import os
import csv
import time
import signal
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import WrenchStamped
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for headless plotting
import matplotlib.pyplot as plt


class FTCSVRecorder(Node):
    def __init__(self):
        super().__init__('ft_csv_recorder')

        # Parameters
        self.declare_parameter('output_dir', os.path.expanduser('~/hil_docking_logs/ft_recordings'))
        self.declare_parameter('duration', 0.0)       # 0 = record until Ctrl+C
        self.declare_parameter('sample_rate', 0)       # 0 = record every message (~500 Hz)
        self.declare_parameter('topic', '/force_torque_sensor_broadcaster/wrench')
        self.declare_parameter('plot', True)            # generate plots on shutdown

        self.output_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        self.duration = self.get_parameter('duration').get_parameter_value().double_value
        self.sample_rate = self.get_parameter('sample_rate').get_parameter_value().integer_value
        self.topic = self.get_parameter('topic').get_parameter_value().string_value
        self.do_plot = self.get_parameter('plot').get_parameter_value().bool_value

        # In-memory data for plotting
        self.data_time = []
        self.data_fx = []
        self.data_fy = []
        self.data_fz = []
        self.data_tx = []
        self.data_ty = []
        self.data_tz = []

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.csv_filename = os.path.join(self.output_dir, f'ft_sensor_{timestamp}.csv')

        # Open CSV file
        self.csv_file = open(self.csv_filename, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'timestamp_sec', 'timestamp_nanosec', 'elapsed_sec',
            'force_x', 'force_y', 'force_z',
            'torque_x', 'torque_y', 'torque_z'
        ])

        # State
        self.start_time = time.time()
        self.msg_count = 0
        self.skip_interval = 0
        if self.sample_rate > 0:
            # If sensor publishes at ~500 Hz and user wants 100 Hz, skip 4 out of 5
            self.skip_interval = max(1, int(500.0 / self.sample_rate))
        self.sample_counter = 0

        # QoS compatible with force_torque_sensor_broadcaster
        # Use BEST_EFFORT + VOLATILE for high-rate sensor streaming
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscriber
        self.subscription = self.create_subscription(
            WrenchStamped,
            self.topic,
            self.wrench_callback,
            qos
        )

        # Duration timer
        if self.duration > 0.0:
            self.create_timer(self.duration, self.stop_recording)

        # Status print timer (every 2 seconds)
        self.create_timer(2.0, self.print_status)

        self.get_logger().info(f'Recording FT data to: {self.csv_filename}')
        self.get_logger().info(f'Topic: {self.topic}')
        if self.duration > 0:
            self.get_logger().info(f'Duration: {self.duration:.1f} seconds')
        else:
            self.get_logger().info('Duration: unlimited (press Ctrl+C to stop)')
        if self.sample_rate > 0:
            self.get_logger().info(f'Downsampling to ~{self.sample_rate} Hz (every {self.skip_interval} messages)')
        else:
            self.get_logger().info('Recording every message (~500 Hz)')

    def wrench_callback(self, msg: WrenchStamped):
        # Downsampling
        self.sample_counter += 1
        if self.skip_interval > 0 and (self.sample_counter % self.skip_interval) != 0:
            return

        elapsed = time.time() - self.start_time
        self.csv_writer.writerow([
            msg.header.stamp.sec,
            msg.header.stamp.nanosec,
            f'{elapsed:.6f}',
            f'{msg.wrench.force.x:.6f}',
            f'{msg.wrench.force.y:.6f}',
            f'{msg.wrench.force.z:.6f}',
            f'{msg.wrench.torque.x:.6f}',
            f'{msg.wrench.torque.y:.6f}',
            f'{msg.wrench.torque.z:.6f}',
        ])
        self.msg_count += 1

        # Store for plotting
        if self.do_plot:
            self.data_time.append(elapsed)
            self.data_fx.append(msg.wrench.force.x)
            self.data_fy.append(msg.wrench.force.y)
            self.data_fz.append(msg.wrench.force.z)
            self.data_tx.append(msg.wrench.torque.x)
            self.data_ty.append(msg.wrench.torque.y)
            self.data_tz.append(msg.wrench.torque.z)

    def print_status(self):
        elapsed = time.time() - self.start_time
        self.get_logger().info(
            f'Recording... {self.msg_count} samples | {elapsed:.1f}s elapsed'
        )

    def stop_recording(self):
        self.get_logger().info(f'Duration reached. Stopping recording.')
        self.shutdown()

    def shutdown(self):
        self.csv_file.flush()
        self.csv_file.close()
        elapsed = time.time() - self.start_time
        self.get_logger().info(
            f'Saved {self.msg_count} samples over {elapsed:.1f}s to:\n  {self.csv_filename}'
        )

        # Generate plots
        if self.do_plot and self.msg_count > 0:
            self.generate_plots()

        raise SystemExit

    def generate_plots(self):
        """Generate Force and Torque plots and save as PNG."""
        base = self.csv_filename.replace('.csv', '')

        # --- Force Plot ---
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig.suptitle('Force/Torque Sensor — Forces', fontsize=14, fontweight='bold')

        axes[0].plot(self.data_time, self.data_fx, 'r-', linewidth=0.5)
        axes[0].set_ylabel('Force X (N)')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.data_time, self.data_fy, 'g-', linewidth=0.5)
        axes[1].set_ylabel('Force Y (N)')
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(self.data_time, self.data_fz, 'b-', linewidth=0.5)
        axes[2].set_ylabel('Force Z (N)')
        axes[2].set_xlabel('Time (s)')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        force_png = f'{base}_forces.png'
        fig.savefig(force_png, dpi=150)
        plt.close(fig)
        self.get_logger().info(f'Force plot saved: {force_png}')

        # --- Torque Plot ---
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig.suptitle('Force/Torque Sensor — Torques', fontsize=14, fontweight='bold')

        axes[0].plot(self.data_time, self.data_tx, 'r-', linewidth=0.5)
        axes[0].set_ylabel('Torque X (Nm)')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.data_time, self.data_ty, 'g-', linewidth=0.5)
        axes[1].set_ylabel('Torque Y (Nm)')
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(self.data_time, self.data_tz, 'b-', linewidth=0.5)
        axes[2].set_ylabel('Torque Z (Nm)')
        axes[2].set_xlabel('Time (s)')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        torque_png = f'{base}_torques.png'
        fig.savefig(torque_png, dpi=150)
        plt.close(fig)
        self.get_logger().info(f'Torque plot saved: {torque_png}')

        # --- Combined Overview Plot ---
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        fig.suptitle('Force/Torque Sensor — Overview', fontsize=14, fontweight='bold')

        axes[0].plot(self.data_time, self.data_fx, 'r-', linewidth=0.5, label='Fx')
        axes[0].plot(self.data_time, self.data_fy, 'g-', linewidth=0.5, label='Fy')
        axes[0].plot(self.data_time, self.data_fz, 'b-', linewidth=0.5, label='Fz')
        axes[0].set_ylabel('Force (N)')
        axes[0].legend(loc='upper right')
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.data_time, self.data_tx, 'r-', linewidth=0.5, label='Tx')
        axes[1].plot(self.data_time, self.data_ty, 'g-', linewidth=0.5, label='Ty')
        axes[1].plot(self.data_time, self.data_tz, 'b-', linewidth=0.5, label='Tz')
        axes[1].set_ylabel('Torque (Nm)')
        axes[1].set_xlabel('Time (s)')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        overview_png = f'{base}_overview.png'
        fig.savefig(overview_png, dpi=150)
        plt.close(fig)
        self.get_logger().info(f'Overview plot saved: {overview_png}')


def main(args=None):
    rclpy.init(args=args)
    node = FTCSVRecorder()

    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        node.shutdown()
    signal.signal(signal.SIGINT, signal_handler)

    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

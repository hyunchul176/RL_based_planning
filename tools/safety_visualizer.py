"""
Safety Metrics Visualizer for Experiment Vehicle (EV)
Real-time visualization of safety metrics using matplotlib
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import numpy as np
import math


class SafetyVisualizer:
    """
    Visualizes safety metrics for the Experiment Vehicle in real-time
    """

    def __init__(self, max_history=300, update_interval=100):
        """
        Initialize the safety visualizer

        Args:
            max_history: Maximum number of data points to keep in history
            update_interval: Animation update interval in milliseconds
        """
        self.max_history = max_history
        self.update_interval = update_interval

        # Data storage
        self.time_history = deque(maxlen=max_history)
        self.ttc_history = deque(maxlen=max_history)
        self.distance_history = deque(maxlen=max_history)
        self.relative_speed_history = deque(maxlen=max_history)
        self.lane_position_history = deque(maxlen=max_history)
        self.ev_speed_history = deque(maxlen=max_history)
        self.ev_acceleration_history = deque(maxlen=max_history)

        self.current_time = 0.0

        # Create figure with subplots
        self.fig, self.axes = plt.subplots(3, 2, figsize=(14, 10))
        self.fig.suptitle('Experiment Vehicle - Safety Metrics Dashboard', fontsize=16, fontweight='bold')

        # Configure subplots
        self._setup_plots()

        # Initialize lines
        self.lines = {}
        self._initialize_lines()

        # Show the plot
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        plt.ion()  # Interactive mode
        plt.show(block=False)

    def _setup_plots(self):
        """Setup all subplot configurations"""

        # Plot 1: TTC (Time To Collision)
        ax = self.axes[0, 0]
        ax.set_title('Time To Collision (TTC)', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('TTC (s)')
        ax.set_ylim(0, 10)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=2.0, color='r', linestyle='--', label='Critical (2s)', alpha=0.7)
        ax.axhline(y=4.0, color='orange', linestyle='--', label='Warning (4s)', alpha=0.7)
        ax.legend(loc='upper right', fontsize=8)

        # Plot 2: Distance to Nearest Vehicle
        ax = self.axes[0, 1]
        ax.set_title('Distance to Nearest Vehicle', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Distance (m)')
        ax.set_ylim(0, 50)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=5.0, color='r', linestyle='--', label='Critical (5m)', alpha=0.7)
        ax.axhline(y=10.0, color='orange', linestyle='--', label='Warning (10m)', alpha=0.7)
        ax.legend(loc='upper right', fontsize=8)

        # Plot 3: Relative Speed
        ax = self.axes[1, 0]
        ax.set_title('Relative Speed (EV - Nearest Vehicle)', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Relative Speed (m/s)')
        ax.set_ylim(-15, 15)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)

        # Plot 4: Lane Position (d value)
        ax = self.axes[1, 1]
        ax.set_title('Lane Position (Lateral Offset)', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('d (m)')
        ax.set_ylim(-7, 7)
        ax.grid(True, alpha=0.3)
        # Lane markers
        for lane_d in [-3.5, 0, 3.5]:
            ax.axhline(y=lane_d, color='gray', linestyle='--', alpha=0.5)

        # Plot 5: EV Speed
        ax = self.axes[2, 0]
        ax.set_title('Experiment Vehicle Speed', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Speed (m/s)')
        ax.set_ylim(0, 20)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=13.89, color='green', linestyle='--', label='Target (13.89 m/s)', alpha=0.7)
        ax.legend(loc='upper right', fontsize=8)

        # Plot 6: EV Acceleration
        ax = self.axes[2, 1]
        ax.set_title('Experiment Vehicle Acceleration', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Acceleration (m/s²)')
        ax.set_ylim(-5, 5)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)

    def _initialize_lines(self):
        """Initialize plot lines"""
        self.lines['ttc'], = self.axes[0, 0].plot([], [], 'b-', linewidth=2, label='TTC')
        self.lines['distance'], = self.axes[0, 1].plot([], [], 'g-', linewidth=2, label='Distance')
        self.lines['rel_speed'], = self.axes[1, 0].plot([], [], 'purple', linewidth=2, label='Rel. Speed')
        self.lines['lane_pos'], = self.axes[1, 1].plot([], [], 'orange', linewidth=2, label='Lane Position')
        self.lines['ev_speed'], = self.axes[2, 0].plot([], [], 'darkblue', linewidth=2, label='EV Speed')
        self.lines['ev_accel'], = self.axes[2, 1].plot([], [], 'red', linewidth=2, label='Acceleration')

    def calculate_ttc(self, ev_speed, ev_location, nearest_vehicle):
        """
        Calculate Time To Collision with nearest vehicle

        Args:
            ev_speed: EV speed (m/s)
            ev_location: EV CARLA location
            nearest_vehicle: Nearest vehicle actor or None

        Returns:
            TTC in seconds, or None if no collision imminent
        """
        if nearest_vehicle is None:
            return None

        # Get relative position
        nv_location = nearest_vehicle.get_location()
        distance = ev_location.distance(nv_location)

        # Get relative velocity
        nv_speed = math.sqrt(
            nearest_vehicle.get_velocity().x ** 2 +
            nearest_vehicle.get_velocity().y ** 2 +
            nearest_vehicle.get_velocity().z ** 2
        )

        relative_speed = ev_speed - nv_speed

        # TTC calculation: only if approaching (relative_speed > 0)
        if relative_speed > 0.1:  # Threshold to avoid division by very small numbers
            ttc = distance / relative_speed
            return min(ttc, 10.0)  # Cap at 10 seconds
        else:
            return 10.0  # Not approaching or moving away

    def update(self, current_time, ev_actor, ev_speed, ev_accel, ev_d, nearest_vehicle=None):
        """
        Update all metrics with new data

        Args:
            current_time: Current simulation time (s)
            ev_actor: Experiment Vehicle CARLA actor
            ev_speed: EV speed (m/s)
            ev_accel: EV acceleration (m/s²)
            ev_d: EV lateral position (m)
            nearest_vehicle: Nearest vehicle actor or None
        """
        self.current_time = current_time
        self.time_history.append(current_time)

        # Calculate metrics
        ev_location = ev_actor.get_location()

        # TTC
        ttc = self.calculate_ttc(ev_speed, ev_location, nearest_vehicle)
        self.ttc_history.append(ttc if ttc is not None else 10.0)

        # Distance to nearest vehicle
        if nearest_vehicle is not None:
            distance = ev_location.distance(nearest_vehicle.get_location())
            self.distance_history.append(min(distance, 50.0))

            # Relative speed
            nv_speed = math.sqrt(
                nearest_vehicle.get_velocity().x ** 2 +
                nearest_vehicle.get_velocity().y ** 2 +
                nearest_vehicle.get_velocity().z ** 2
            )
            rel_speed = ev_speed - nv_speed
            self.relative_speed_history.append(rel_speed)
        else:
            self.distance_history.append(50.0)
            self.relative_speed_history.append(0.0)

        # EV metrics
        self.lane_position_history.append(ev_d)
        self.ev_speed_history.append(ev_speed)
        self.ev_acceleration_history.append(ev_accel)

        # Update plots
        self._update_plots()

    def _update_plots(self):
        """Update all plot lines with current data"""
        time_array = np.array(self.time_history)

        # Update TTC
        self.lines['ttc'].set_data(time_array, np.array(self.ttc_history))
        self.axes[0, 0].set_xlim(max(0, self.current_time - 30), self.current_time + 1)

        # Update Distance
        self.lines['distance'].set_data(time_array, np.array(self.distance_history))
        self.axes[0, 1].set_xlim(max(0, self.current_time - 30), self.current_time + 1)

        # Update Relative Speed
        self.lines['rel_speed'].set_data(time_array, np.array(self.relative_speed_history))
        self.axes[1, 0].set_xlim(max(0, self.current_time - 30), self.current_time + 1)

        # Update Lane Position
        self.lines['lane_pos'].set_data(time_array, np.array(self.lane_position_history))
        self.axes[1, 1].set_xlim(max(0, self.current_time - 30), self.current_time + 1)

        # Update EV Speed
        self.lines['ev_speed'].set_data(time_array, np.array(self.ev_speed_history))
        self.axes[2, 0].set_xlim(max(0, self.current_time - 30), self.current_time + 1)

        # Update EV Acceleration
        self.lines['ev_accel'].set_data(time_array, np.array(self.ev_acceleration_history))
        self.axes[2, 1].set_xlim(max(0, self.current_time - 30), self.current_time + 1)

        # Refresh display
        plt.pause(0.001)

    def close(self):
        """Close the visualizer"""
        plt.close(self.fig)

    def save_figure(self, filename='safety_metrics.png'):
        """Save current figure to file"""
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Safety metrics saved to {filename}")

    def reset(self):
        """Reset all data"""
        self.time_history.clear()
        self.ttc_history.clear()
        self.distance_history.clear()
        self.relative_speed_history.clear()
        self.lane_position_history.clear()
        self.ev_speed_history.clear()
        self.ev_acceleration_history.clear()
        self.current_time = 0.0

#!/usr/bin/env bash
set -euo pipefail

# Build and source the Catkin ROS workspace on Ubuntu (ROS Noetic)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${ROS_DISTRO:-noetic}"

if [ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
  # shellcheck disable=SC1090
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
else
  echo "ROS /opt/ros/${ROS_DISTRO}/setup.bash not found. Use standalone simulator: python3 scripts/run_standalone_sim.py"
  exit 1
fi

cd "${SCRIPT_DIR}/ros_ws"
catkin_make
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/ros_ws/devel/setup.bash"
echo "Built and sourced medical_assistant_robot Catkin workspace."

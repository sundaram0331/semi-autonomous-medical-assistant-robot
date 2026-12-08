cmake_minimum_required(VERSION 3.0.2)
project(medical_assistant_robot)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  message_generation
)

catkin_python_setup()

add_message_files(
  FILES
  DeliveryTask.msg
  PatientIdentity.msg
  VitalsReading.msg
  StaffAlert.msg
)

add_service_files(
  FILES
  DispenseMedicine.srv
  VerifyPatient.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs nav_msgs sensor_msgs message_runtime
)

catkin_install_python(PROGRAMS
  src/medical_assistant_robot/nodes/master_coordinator_node.py
  src/medical_assistant_robot/nodes/navigation_node.py
  src/medical_assistant_robot/nodes/motor_driver_node.py
  src/medical_assistant_robot/nodes/face_recognition_node.py
  src/medical_assistant_robot/nodes/vitals_monitor_node.py
  src/medical_assistant_robot/nodes/medicine_dispenser_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config urdf world
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

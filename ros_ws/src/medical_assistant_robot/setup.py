from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

d = generate_distutils_setup(
    packages=[
        "medical_assistant_robot",
        "medical_assistant_robot.core",
        "medical_assistant_robot.nodes",
    ],
    package_dir={"": "src"},
)

setup(**d)

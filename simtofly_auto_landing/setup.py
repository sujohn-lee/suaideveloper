from glob import glob
from setuptools import setup
package_name = 'simtofly_auto_landing'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/urdf', glob('urdf/*.urdf')),
        ('share/' + package_name + '/models', glob('models/*.pt')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='ROS User', maintainer_email='user@example.com',
    description='ROS 2 TIC AUTO LANDING', license='MIT',
    
    entry_points={
        'console_scripts': [
            'aruco_detector = simtofly_auto_landing.aruco_detector:main',
            'joint_state_merger = simtofly_auto_landing.joint_state_merger:main',
            'landing_target_transformer = simtofly_auto_landing.landing_target_transformer:main',
            'ground_truth_vision_validator = simtofly_auto_landing.ground_truth_vision_validator:main',

        ],
    },
)

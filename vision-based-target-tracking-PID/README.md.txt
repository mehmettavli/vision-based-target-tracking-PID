# Vision-Based Target Tracking with PID Control

This project demonstrates a vision-based target tracking system using OpenCV and a PID controller.
The system detects a red target in real-time and calculates control commands to keep the target centered.

## Features
- Real-time camera processing
- HSV-based red color detection
- Noise reduction with morphological operations
- Largest contour selection
- PI/PID control logic for yaw correction
- Designed for UAV and robotics applications

## Control Logic
The control output represents the command magnitude that would be sent to a UAV yaw controller.

## Technologies
- Python
- OpenCV
- NumPy

## Demo
LinkedIn video demonstration:
https://www.linkedin.com/in/mehmet-tavli-436b79185/

## Future Improvements
- Kalman Filter integration
- MAVLink & Gazebo simulation
- Full PID tuning and anti-windup

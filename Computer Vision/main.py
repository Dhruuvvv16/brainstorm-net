import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Unable to access webcam.")
    exit()

print("VisionLab started successfully!")
print("Press Q to exit.")

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Error: Unable to read camera.")
            break

        frame = cv2.flip(frame, 1)

finally:

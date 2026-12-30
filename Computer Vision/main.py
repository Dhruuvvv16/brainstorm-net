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

        grayscale = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            grayscale,
            (7, 7),
            0
        )

        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        cv2.imshow(
            "01 - Original Camera",
            frame
        )

        cv2.imshow(
            "02 - Grayscale",
            grayscale
        )

        cv2.imshow(
            "03 - Gaussian Blur",
            blurred
        )

        cv2.imshow(
            "04 - Edge Detection",
            edges
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    camera.release()
    cv2.destroyAllWindows()

    print("VisionLab closed successfully.")

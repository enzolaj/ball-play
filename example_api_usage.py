import cv2
from ball_finder import BallParams, BallTracker

# Instantiate a tracker with defined paramaters
# Also, wrapping now works on hue_range
bp = BallParams(hue_range=(350,15), min_sat=0.2, min_chroma=0.3, open_size=5,
                r_range=(12,100), edge_thresh=0.3, min_coverage=0.4)
tracker = BallTracker(bp, scale=2)

# Initialize the default webcam (use 1 or 2 for external cameras)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # If frame is read correctly, ret is True
    if not ret:
        print("Error: Can't receive frame. Exiting...")
        break
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # video I/O only
    res = tracker.find_ball(frame)
    if res:
            x, y, r, conf = res
            x = int(x)
            y = int(y)
            # Display the resulting frame
            cv2.circle(frame, (x, y), r, (0, 255, 0), 3)
    
    cv2.imshow('Webcam Feed', frame)

    # Break the loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture object and close windows
cap.release()
cv2.destroyAllWindows()
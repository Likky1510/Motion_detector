import cv2

# Initialize video capture from the default camera
cap = cv2.VideoCapture(0)

# Read the first frame and convert to grayscale
ret, frame1 = cap.read()
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
gray1 = cv2.GaussianBlur(gray1, (21, 21), 0)

while True:
    # Read the next frame
    ret, frame2 = cap.read()
    if not ret:
        break
    
    # Convert frame to grayscale and blur
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.GaussianBlur(gray2, (21, 21), 0)
    
    # Compute the absolute difference between the first frame and current frame
    delta_frame = cv2.absdiff(gray1, gray2)
    
    # Threshold the delta image to get the motion areas
    thresh = cv2.threshold(delta_frame, 25, 255, cv2.THRESH_BINARY)[1]
    
    # Dilate the threshold image to fill in holes
    thresh = cv2.dilate(thresh, None, iterations=2)
    
    # Find contours of the moving objects
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        if cv2.contourArea(contour) < 500:  # Ignore small movements
            continue
        
        # Draw a rectangle around the moving object
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Show the frame with motion detection rectangles
    cv2.imshow("Motion Detector", frame2)
    
    key = cv2.waitKey(30)
    if key == 27:  # Esc key to exit
        break
    
    # Update the frame for comparison
    gray1 = gray2.copy()

cap.release()
cv2.destroyAllWindows()

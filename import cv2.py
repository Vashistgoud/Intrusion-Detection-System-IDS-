
import os
import time
import cv2

from collections import deque
from datetime import datetime
from dotenv import load_dotenv
from cvzone.PoseModule import PoseDetector
from twilio.rest import Client


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

DETECTION_THRESHOLD = 50
COOLDOWN_SECONDS = 60

# Number of consecutive empty frames before
# the detection session is reset.
RESET_FRAMES = 30

ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_PHONE_NUMBER")
ALERT_TO = os.getenv("ALERT_PHONE_NUMBER")


# ==================================================
# 2. INITIALIZE POSE DETECTOR
# ==================================================

detector = PoseDetector(
    staticMode=False,
    modelComplexity=1,
    smoothLandmarks=True,
    enableSegmentation=False,
    smoothSegmentation=True,
    detectionCon=0.5,
    trackCon=0.5
)


# ==================================================
# 3. TWILIO CONFIGURATION
# ==================================================

client = None

if all([ACCOUNT_SID, AUTH_TOKEN, TWILIO_FROM, ALERT_TO]):

    try:
        client = Client(ACCOUNT_SID, AUTH_TOKEN)

    except Exception as error:
        print("Twilio initialization failed:", error)

else:
    print("Warning: Twilio credentials are incomplete.")
    print("SMS notifications are disabled.")


# ==================================================
# 4. SMS NOTIFICATION FUNCTION
# ==================================================

def send_sms():

    if client is None:
        print("SMS skipped: Twilio is not configured.")
        return False

    try:

        message = client.messages.create(
            to=ALERT_TO,
            from_=TWILIO_FROM,
            body=(
                "SECURITY ALERT!\n"
                "A human has been detected by your "
                "Intrusion Detection System.\n"
                f"Detection Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )
        )

        print("SMS notification sent successfully.")
        print("Message SID:", message.sid)

        return True

    except Exception as error:

        print("SMS notification failed:", error)

        return False


# ==================================================
# 5. CAMERA INITIALIZATION
# ==================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():

    print("Error: Unable to access webcam.")
    raise SystemExit(1)


# ==================================================
# 6. DETECTION VARIABLES
# ==================================================

detection_count = 0

empty_frames = 0

alert_active = False

last_alert_time = 0

person_detected = False

fps_history = deque(maxlen=30)

previous_time = time.time()


# ==================================================
# 7. MAIN DETECTION LOOP
# ==================================================

print("\n===================================")
print(" INTRUSION DETECTION SYSTEM STARTED")
print("===================================")
print("Press Q to quit.\n")


try:

    while True:

        success, img = cap.read()

        if not success:

            print("Error: Failed to capture webcam frame.")
            break

        # ------------------------------------------
        # POSE DETECTION
        # ------------------------------------------

        img = detector.findPose(img)

        landmarks, bbox = detector.findPosition(img)

        person_detected = len(landmarks) > 0

        current_time = time.time()

        # ------------------------------------------
        # HUMAN DETECTION
        # ------------------------------------------

        if person_detected:

            empty_frames = 0

            detection_count += 1

            status = "HUMAN DETECTED"

            status_color = (0, 0, 255)

            print(
                f"\rHuman detected | Frames: {detection_count}",
                end=""
            )

        else:

            empty_frames += 1

            status = "AREA CLEAR"

            status_color = (0, 255, 0)

            if empty_frames >= RESET_FRAMES:

                detection_count = 0

                alert_active = False

        # ------------------------------------------
        # SMS ALERT CONDITION
        # ------------------------------------------

        cooldown_complete = (
            current_time - last_alert_time
            >= COOLDOWN_SECONDS
        )

        if (
            person_detected
            and detection_count >= DETECTION_THRESHOLD
            and cooldown_complete
        ):

            print("\n\nSECURITY ALERT: Detection threshold reached!")

            success_sms = send_sms()

            last_alert_time = current_time

            alert_active = True

            if success_sms:
                print("Alert notification completed.")

        # ------------------------------------------
        # FPS CALCULATION
        # ------------------------------------------

        elapsed = current_time - previous_time

        previous_time = current_time

        if elapsed > 0:

            fps_history.append(1 / elapsed)

        fps = (
            sum(fps_history) / len(fps_history)
            if fps_history
            else 0
        )

        # ------------------------------------------
        # DASHBOARD OVERLAY
        # ------------------------------------------

        cv2.rectangle(
            img,
            (0, 0),
            (FRAME_WIDTH, 120),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            img,
            "INTRUSION DETECTION SYSTEM",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            img,
            f"STATUS: {status}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            status_color,
            2
        )

        cv2.putText(
            img,
            f"Detection Frames: {detection_count}",
            (15, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            img,
            f"FPS: {fps:.1f}",
            (FRAME_WIDTH - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # ------------------------------------------
        # ALERT STATUS
        # ------------------------------------------

        if alert_active:

            cv2.putText(
                img,
                "ALERT TRIGGERED",
                (FRAME_WIDTH - 220, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2
            )

        # ------------------------------------------
        # DISPLAY VIDEO
        # ------------------------------------------

        cv2.imshow(
            "Smart Intrusion Detection System",
            img
        )

        # Exit using Q

        if cv2.waitKey(1) & 0xFF == ord("q"):

            print("\nExiting Intrusion Detection System...")
            break


# ==================================================
# 8. ERROR HANDLING AND CLEANUP
# ==================================================

except KeyboardInterrupt:

    print("\nSystem interrupted by user.")

except Exception as error:

    print("\nUnexpected system error:", error)

finally:

    cap.release()

    cv2.destroyAllWindows()

    print("Camera released successfully.")
    print("Intrusion Detection System stopped.")

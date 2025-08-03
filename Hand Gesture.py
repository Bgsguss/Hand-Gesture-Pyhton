import cv2
import mediapipe as mp 

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_drawing = mp.solutions.drawing_utils

def recognize_gesture(hand_landmarks):
    try:
        ujung_jempol = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
        ujung_telunjuk = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        jari_tengah = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        jari_manis = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
        jari_kelingking = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    except (AttributeError, IndexError):
        return "Ujung jari tidak diketahui"

    # logic
    if (ujung_jempol.y < ujung_telunjuk.y and
        ujung_jempol.y < jari_tengah.y and
        ujung_jempol.y < jari_manis.y and
        ujung_jempol.y < jari_kelingking.y):
        return "Jempol ke atas"
    return "Tidak diketahui"

# detect hands in a video feed
def detect_hands(image, hands):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    gesture = ""
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = recognize_gesture(hand_landmarks)
    if gesture:
        cv2.putText(image, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    return image


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video.")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    frame = detect_hands(frame, hands)
    cv2.imshow("Video Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
cap.release()
cv2.destroyAllWindows()

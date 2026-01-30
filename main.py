import cv2
from ultralytics import YOLO
import smtplib
from email.message import EmailMessage
import time

model = YOLO('best.pt')

def send_email_alert():
    try:
        msg = EmailMessage()
        msg['Subject'] = '⚠️ PPE Violation Detected!'
        msg['From'] = 'lakshan.lr2001@gmail.com'
        msg['To'] = 'lakshan.lr2016@gmail.com'
        msg.set_content('A worker was detected without a helmet at the construction site.')

        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login('lakshan.lr2001@gmail.com', 'houl icrr snys bzqe')
            smtp.send_message(msg)
        print("Email Sent Successfully!")
    except Exception as e:
        print(f"Error sending email: {e}")

cap = cv2.VideoCapture(0)
last_alert_time = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    results = model(frame)
    
    helmet_detected = False
    person_detected = False

    for r in results:
        for box in r.boxes:
            label = model.names[int(box.cls[0])]
            if label == "helmet": 
                helmet_detected = True

    if helmet_detected:
        status_text = "STATUS: SAFE"
        color = (0, 255, 0) # Green
    else:
        status_text = "STATUS: VIOLATION (NO HELMET)"
        color = (0, 0, 255) # Red
        
        if (time.time() - last_alert_time > 300):
            send_email_alert()
            last_alert_time = time.time()

    cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    
    annotated_frame = results[0].plot()
    
    cv2.imshow("Smart PPE Monitoring System", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
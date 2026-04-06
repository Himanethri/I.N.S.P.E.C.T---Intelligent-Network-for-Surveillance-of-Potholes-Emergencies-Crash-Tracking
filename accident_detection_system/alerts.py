import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from config import SENDER_EMAIL, SENDER_APP_PASSWORD, RECEIVER_EMAIL, ENABLE_EMAIL_ALERTS
except ImportError:
    ENABLE_EMAIL_ALERTS = False

def trigger_alert(screenshot_path=None):
    print("\n🚨 [ALERT] ACCIDENT DETECTED! 🚨")
    if not ENABLE_EMAIL_ALERTS:
        print("📧 (Actual email sending is currently disabled in config.py!)")
        return
        
    try:
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL
        msg['Subject'] = "🚨 Road Safety Alert: Traffic Accident Detected 🚨"
        
        body = MIMEText("A potential traffic accident has been detected! See the attached screenshot for details.", 'plain')
        msg.attach(body)
        
        if screenshot_path and os.path.exists(screenshot_path):
            with open(screenshot_path, 'rb') as f:
                img_data = f.read()
            image = MIMEImage(img_data, name=os.path.basename(screenshot_path))
            msg.attach(image)

        # Connect to Gmail SMTP (change if using Outlook/Yahoo)
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"✅ Successfully sent accident alert email to {RECEIVER_EMAIL}!")
        
    except Exception as e:
        print(f"❌ Failed to send accident alert email: {str(e)}")
        print("Make sure you generated a Gmail App Password and enabled it in config!")

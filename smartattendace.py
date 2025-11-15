

import cv2
import os
import csv
import pandas as pd
import tkinter as tk
from tkinter import messagebox
from tkinter import simpledialog
from tkinter import filedialog
from datetime import datetime


# GLOBAL SETUP

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
DATASET_DIR = "faces"  # folder to save registered faces
CSV_FILE = "attendance.csv"

os.makedirs(DATASET_DIR, exist_ok=True)
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])  # header


# Helper: Save Attendance

def save_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, date, time])
    messagebox.showinfo("Attendance", f"Attendance marked for {name}")


# STEP 1: Register Face

def register_face():
    name = simpledialog.askstring("Register", "Enter Name:")
    if not name:
        return

    cam = cv2.VideoCapture(0)
    messagebox.showinfo("Info", "Capturing face. Press 'q' to save.")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            face_roi = gray[y:y + h, x:x + w]

        cv2.imshow("Register Face", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            if len(faces) > 0:
                path = os.path.join(DATASET_DIR, f"{name}.jpg")
                cv2.imwrite(path, face_roi)
                messagebox.showinfo("Saved", f"Face registered for {name}")
            break

    cam.release()
    cv2.destroyAllWindows()


# STEP 2: Recognize Face

def recognize_face():
    if len(os.listdir(DATASET_DIR)) == 0:
        messagebox.showerror("Error", "No registered faces found!")
        return

    cam = cv2.VideoCapture(0)
    messagebox.showinfo("Info", "Recognizing... Press 'q' to stop.")

    registered_faces = {}
    for file in os.listdir(DATASET_DIR):
        path = os.path.join(DATASET_DIR, file)
        img = cv2.imread(path, 0)
        registered_faces[file.replace('.jpg', '')] = img

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]

            # simple matching using correlation
            best_match = None
            best_score = 0

            for name, reg_img in registered_faces.items():
                reg_img_resized = cv2.resize(reg_img, (w, h))
                score = cv2.matchTemplate(face_roi, reg_img_resized, cv2.TM_CCOEFF_NORMED)
                score_val = score[0][0]

                if score_val > best_score:
                    best_score = score_val
                    best_match = name

            if best_score > 0.5:  # threshold
                cv2.putText(frame, best_match, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                save_attendance(best_match)
            else:
                cv2.putText(frame, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.imshow("Recognizing Faces", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


# STEP 3: View Attendance

def view_attendance():
    if not os.path.exists(CSV_FILE):
        messagebox.showerror("Error", "No attendance record found.")
        return

    df = pd.read_csv(CSV_FILE)
    top = tk.Toplevel(root)
    top.title("Attendance Records")

    text_box = tk.Text(top, width=60, height=20)
    text_box.pack()

    text_box.insert(tk.END, df.to_string(index=False))


# TKINTER UI

root = tk.Tk()
root.title("Smart Attendance System")
root.geometry("320x300")

label = tk.Label(root, text="SMART ATTENDANCE SYSTEM", font=("Arial", 14, "bold"))
label.pack(pady=15)

btn1 = tk.Button(root, text="Register Face", width=20, command=register_face)
btn1.pack(pady=10)

btn2 = tk.Button(root, text="Take Attendance", width=20, command=recognize_face)
btn2.pack(pady=10)

btn3 = tk.Button(root, text="View Records", width=20, command=view_attendance)
btn3.pack(pady=10)

root.mainloop()
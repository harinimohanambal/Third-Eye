import cv2
import sqlite3
import os
import numpy as np
import speech_recognition as sr
import pyttsx3

# Initialize the text-to-speech engine
engine = pyttsx3.init()

def speak(text):
    """Speak the given text."""
    engine.say(text)
    engine.runAndWait()

def listen():
    """Listen to the user's speech and convert it to text."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        try:
            audio = recognizer.listen(source)
            text = recognizer.recognize_google(audio)
            print(f"You said: {text}")
            return text
        except sr.UnknownValueError:
            speak("Sorry, I did not understand that. Please repeat.")
            return None
        except sr.RequestError:
            speak("Sorry, my speech service is down.")
            return None

# Database setup
conn = sqlite3.connect("face_database.db")
cursor = conn.cursor()

# Create a table to store face information if it doesn't exist
cursor.execute('''CREATE TABLE IF NOT EXISTS faces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
conn.commit()

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize LBPH face recognizer
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load faces from the `saved_faces` folder
def load_faces_from_folder(folder):
    faces = []
    labels = []
    label_map = {}
    label_id = 0

    for filename in os.listdir(folder):
        if filename.endswith(".jpg"):
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                resized_img = cv2.resize(img, (100, 100))  # Resize face images to a consistent size
                faces.append(resized_img)
                labels.append(label_id)
                label_map[label_id] = filename.split(".")[0]  # Store the name
                label_id += 1
    return np.array(faces), np.array(labels), label_map

# Load stored faces
stored_faces_folder = "saved_faces"
if not os.path.exists(stored_faces_folder):
    os.makedirs(stored_faces_folder)

stored_faces, stored_labels, label_map = load_faces_from_folder(stored_faces_folder)

# Train the recognizer if stored faces exist
if len(stored_faces) > 0:
    face_recognizer.train(stored_faces, stored_labels)

speak("Hai , I am here to assist you. The Face recognition system is ready.")

# Webcam initialization
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    speak("Error: Could not access the webcam.")
    exit()

# Initialize a counter for recognized faces
recognition_count = 0
max_recognition_count = 2  # Set the maximum number of recognitions

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Failed to capture frame. Exiting...")
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            # Extract the face region
            face_img = gray[y:y+h, x:x+w]
            resized_face = cv2.resize(face_img, (100, 100))  # Resize face images to match training size

            if len(stored_faces) > 0:
                # Recognize the face
                label, confidence = face_recognizer.predict(resized_face)
               # print(f"Predicted Label: {label}, Confidence: {confidence}")
                if confidence < 100:  # Adjusted confidence threshold
                    name = label_map.get(label, "Unknown")
                    speak(f"{name} is infront of u.")
                    cv2.putText(frame, f"Recognized: {name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    # Increment recognition count
                    recognition_count += 1
                    
                    # Check if recognition limit is reached
                    if recognition_count >= max_recognition_count:
                        #speak("You have been recognized.")
                        break

                else:
                    speak("Face not recognized. What is your name?")
                    name = listen()
                    if name:
                        # Save the face to the database and folder
                        face_filename = os.path.join(stored_faces_folder, f"{name}.jpg")
                        cv2.imwrite(face_filename, resized_face)
                        cursor.execute("INSERT INTO faces (name, filename) VALUES (?, ?)", (name, face_filename))
                        conn.commit()
                        speak(f"Thank you, {name}. Your face has been saved.")
                        stored_faces, stored_labels, label_map = load_faces_from_folder(stored_faces_folder)
                        face_recognizer.train(stored_faces, stored_labels)
            else:
                # If database is empty, ask for the user's name and save the face
                speak("No faces stored in the database. What is your name?")
                name = listen()
                if name:
                    face_filename = os.path.join(stored_faces_folder, f"{name}.jpg")
                    cv2.imwrite(face_filename, resized_face)
                    cursor.execute("INSERT INTO faces (name, filename) VALUES (?, ?)", (name, face_filename))
                    conn.commit()
                    speak(f"Thank you, {name}. Your face has been saved.")
                    stored_faces, stored_labels, label_map = load_faces_from_folder(stored_faces_folder)
                    face_recognizer.train(stored_faces, stored_labels)

            # Draw rectangle around detected face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Show video feed when a face is detected
        cv2.imshow('Face Recognition', frame)

        # Break out of loop after recognizing twice
        if recognition_count >= max_recognition_count:
            break

    else:
        # Show the video feed even if no face is detected
        cv2.imshow('Face Recognition', frame)

    # Exit loop on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release video capture and close OpenCV windows
video_capture.release()
cv2.destroyAllWindows()

# Close database connection
conn.close()

speak("Goodbye!")

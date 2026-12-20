# AI Face Recognition Attendance System

A desktop attendance application that uses a webcam to detect and recognize student faces, then records attendance in CSV files. The project has a dark-themed Tkinter/CustomTkinter interface and supports registering students, capturing face samples, training a local face-recognition model, live recognition, and viewing attendance logs.

## What It Does

- Registers students with an alphanumeric Student ID and name.
- Captures up to 50 grayscale face images per student from the webcam.
- Stores student details and face samples locally.
- Trains an OpenCV LBPH (Local Binary Patterns Histograms) recognition model.
- Detects multiple faces in the live webcam feed.
- Recognizes registered students and marks each student once during the current camera session.
- Saves attendance with Student ID, name, date, and time.
- Displays, searches, and refreshes attendance records from one master CSV file.
- Allows student records and their face samples to be deleted.

## How It Works

### 1. Registration

In the **Register Student** tab, enter:

- An alphanumeric Student ID, such as `STU101` or `CS2023`
- The student's full name

The application opens the webcam and detects a face in each frame. It saves 50 grayscale cropped face images in `TrainingImage/`. Student ID and name details are saved in:

```text
StudentDetails/StudentDetails.csv
```

Sample filenames use this format:

```text
<Name>.<StudentID>.<SampleNumber>.jpg
```

### 2. Model Training

Open the **Model Training** tab and click **Start Model Training Now**.

The AI engine:

1. Reads image files from `TrainingImage/`.
2. Extracts the Student ID from each filename.
3. Maps each alphanumeric ID to a numeric label for LBPH.
4. Trains the LBPH recognizer on the grayscale face images.
5. Saves the model as `Trainner.yml`.
6. Saves the ID mapping in `StudentDetails/id_mapping.json`.

Training is required after adding new students or deleting existing student samples.

### 3. Live Recognition

When **Start Camera Scanner** is selected:

1. OpenCV captures frames from the first available webcam.
2. Haar Cascade detection locates faces in each grayscale frame.
3. The LBPH model predicts the identity of each detected face.
4. Predictions below the confidence threshold are shown as known students.
5. Unrecognized faces are labelled **Unknown Face**.
6. A green box represents a recognized student and a red/orange box represents an unknown person.

The default recognition confidence threshold is `85`. Lower confidence values indicate a closer match. The application currently marks a student once per live camera session by tracking recognized Student IDs in memory.

### 4. Attendance Export

When **Export Session Attendance** is clicked, the records are appended to:

```text
Attendance/Attendance.csv
```

Each record contains:

| Column | Description |
|---|---|
| `id` | Alphanumeric student ID |
| `name` | Registered student name |
| `date` | Attendance date in `YYYY-MM-DD` format |
| `time` | Attendance time in `HH:MM:SS` format |

## Project Structure

```text
attendance_system/
├── attendance.py                    # Application entry point
├── app_gui.py                       # Tkinter/CustomTkinter desktop interface
├── ai_engine.py                     # Face detection, LBPH training, and prediction
├── data_manager.py                  # CSV, JSON, model, and directory operations
├── haarcascade_frontalface_default.xml
├── Trainner.yml                     # Generated LBPH recognition model
├── Attendance/
│   └── Attendance.csv               # Master attendance history
├── StudentDetails/
│   ├── StudentDetails.csv           # Student ID and name records
│   ├── id_mapping.json              # LBPH numeric ID mapping
│   └── Attendance/                  # Legacy/old attendance location
└── TrainingImage/                   # Captured grayscale face samples
```

## Requirements

- Windows with an available webcam
- Python 3.10 or newer
- Packages:
  - `opencv-contrib-python`
  - `numpy`
  - `Pillow`
  - `pandas`
  - `customtkinter` (optional for the modern themed interface)

Tkinter is included with standard Python installations on Windows.

## Installation

Open a terminal in the project folder:

```powershell
cd "E:\data science project\attendance_system"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install opencv-contrib-python numpy Pillow pandas customtkinter
```

> `opencv-contrib-python` is required because the LBPH recognizer is not available in the basic `opencv-python` package.

## Running the Application

From the project directory:

```powershell
python attendance.py
```

You can also run:

```powershell
python app_gui.py
```

## Typical Usage

1. Start the application.
2. Open **Register Student**.
3. Enter a Student ID and name.
4. Click **Capture Face Samples** and look directly at the camera.
5. Move slightly and keep different face angles if possible.
6. Open **Model Training** and train the model.
7. Open **Live Recognition** and start the camera.
8. When students are recognized, click **Export Session Attendance**.
9. Open **Attendance Logs** to search and review attendance records.

## Tips for Better Recognition

- Use good and even lighting.
- Keep the face close to the camera and avoid strong backlighting.
- Capture samples with slight variations in head angle and expression.
- Train again after capturing or deleting student samples.
- Avoid using the system as a replacement for authorized secure identity verification; face recognition has false-positive and false-negative risks.

## Privacy and Data

The project stores biometric face images and attendance records locally on the computer. Anyone using this system should obtain appropriate consent and follow organizational, privacy, and data-retention policies. Face images and attendance data should not be shared or uploaded without authorization.

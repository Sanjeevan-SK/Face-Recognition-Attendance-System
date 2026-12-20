import os
import cv2
import numpy as np
from PIL import Image

class AIEngine:
    def __init__(self, data_manager):
        self.dm = data_manager
        
        # Haar Cascade Path setup
        if os.path.exists(self.dm.haar_path):
            self.haar_path = self.dm.haar_path
        else:
            self.haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            
        self.detector = cv2.CascadeClassifier(self.haar_path)
        self.recognizer = None
        self.is_model_loaded = False
        self.int_to_str = {}
        self.str_to_int = {}
        
        self._init_recognizer()

    def _init_recognizer(self):
        """Initializes face recognizer, loads ID mapping, and attempts to load existing model."""
        try:
            self.int_to_str, self.str_to_int = self.dm.load_id_mapping()
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            if os.path.exists(self.dm.model_path):
                self.recognizer.read(self.dm.model_path)
                self.is_model_loaded = True
        except Exception as e:
            print(f"Error initializing face recognizer: {e}")
            self.is_model_loaded = False

    def detect_faces(self, gray_frame, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        """Detects faces in a grayscale frame and returns bounding boxes (x, y, w, h)."""
        if self.detector.empty():
            return []
        return self.detector.detectMultiScale(
            gray_frame,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )

    def save_sample_image(self, gray_face, name, student_id, sample_num):
        """Saves a cropped grayscale face sample for training."""
        filename = f"{name}.{student_id}.{sample_num}.jpg"
        filepath = os.path.join(self.dm.train_img_path, filename)
        cv2.imwrite(filepath, gray_face)
        return filepath

    def train_model(self):
        """
        Scans TrainingImage directory, extracts face samples and student IDs (alphanumeric supported),
        maps alphanumeric IDs to integer labels for LBPH, trains recognizer, and saves model & mapping.
        Returns (success: bool, message: str, count: int)
        """
        path = self.dm.train_img_path
        if not os.path.exists(path) or len(os.listdir(path)) == 0:
            return False, "No training images found in TrainingImage directory.", 0

        image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not image_paths:
            return False, "No valid image files found.", 0

        faces = []
        ids = []
        parsed_count = 0

        int_to_str, str_to_int = self.dm.load_id_mapping()

        for img_path in image_paths:
            try:
                filename = os.path.basename(img_path)
                # Format: Name.StudentID.SampleNum.jpg
                parts = filename.rsplit(".", 3)
                if len(parts) >= 3:
                    sid_str = parts[-3].strip()
                else:
                    continue

                if not sid_str:
                    continue

                # Map alphanumeric string ID to an integer label for LBPH
                if sid_str not in str_to_int:
                    next_id = len(str_to_int) + 1
                    str_to_int[sid_str] = next_id
                    int_to_str[next_id] = sid_str

                numeric_id = str_to_int[sid_str]

                pil_img = Image.open(img_path).convert('L')
                img_np = np.array(pil_img, 'uint8')

                faces.append(img_np)
                ids.append(numeric_id)
                parsed_count += 1
            except Exception as e:
                print(f"Skipping file {img_path} due to error: {e}")
                continue

        if not faces or not ids:
            return False, "Could not parse valid face samples from image filenames.", 0

        try:
            # Save mapping and update memory cache
            self.dm.save_id_mapping(int_to_str, str_to_int)
            self.int_to_str = int_to_str
            self.str_to_int = str_to_int

            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.train(faces, np.array(ids, dtype=np.int32))
            self.recognizer.save(self.dm.model_path)
            self.is_model_loaded = True
            return True, f"Model trained successfully with {parsed_count} face samples!", parsed_count
        except Exception as e:
            return False, f"Model training failed: {str(e)}", 0

    def predict_face(self, gray_face_crop, threshold=85):
        """
        Predicts identity of a grayscale cropped face.
        Returns (student_id_str, confidence, is_known)
        """
        if not self.is_model_loaded or self.recognizer is None:
            return "Unknown", 100.0, False

        try:
            predicted_id, conf = self.recognizer.predict(gray_face_crop)
            if conf < threshold:
                # Map integer label back to alphanumeric string student ID
                sid_str = self.int_to_str.get(predicted_id, str(predicted_id))
                return sid_str, conf, True
            else:
                return "Unknown", conf, False
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Unknown", 100.0, False

    @staticmethod
    def get_available_camera():
        """Attempts to find a working camera stream across common device indices."""
        for index in [0, 1, 2]:
            # Try DirectShow first on Windows
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    return cap, index
                cap.release()

            # Fallback to default API
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    return cap, index
                cap.release()

        return None, -1

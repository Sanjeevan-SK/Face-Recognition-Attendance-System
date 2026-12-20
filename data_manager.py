import os
import csv
import json
import datetime
import pandas as pd

class DataManager:
    def __init__(self, base_dir=None):
        if base_dir is None:
            self.base_dir = os.path.dirname(os.path.abspath(__file__))
        else:
            self.base_dir = base_dir

        self.train_img_path = os.path.join(self.base_dir, "TrainingImage")
        self.student_path = os.path.join(self.base_dir, "StudentDetails")
        self.attendance_path = os.path.join(self.base_dir, "Attendance")
        self.model_path = os.path.join(self.base_dir, "Trainner.yml")
        self.haar_path = os.path.join(self.base_dir, "haarcascade_frontalface_default.xml")
        self.csv_path = os.path.join(self.student_path, "StudentDetails.csv")
        self.master_attendance_path = os.path.join(self.attendance_path, "Attendance.csv")
        self.id_mapping_path = os.path.join(self.student_path, "id_mapping.json")

        self.ensure_directories()
        self.migrate_existing_attendance()

    def ensure_directories(self):
        """Ensure all required directories and master files exist."""
        for path in [self.train_img_path, self.student_path, self.attendance_path]:
            os.makedirs(path, exist_ok=True)

        # Student Details CSV
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "name"])

        # Master Attendance CSV
        if not os.path.exists(self.master_attendance_path) or os.path.getsize(self.master_attendance_path) == 0:
            with open(self.master_attendance_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "name", "date", "time"])

    def load_id_mapping(self):
        """Loads integer label <-> student_id string mapping."""
        if os.path.exists(self.id_mapping_path):
            try:
                with open(self.id_mapping_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    int_to_str = {int(k): str(v) for k, v in data.get("int_to_str", {}).items()}
                    str_to_int = {str(k): int(v) for k, v in data.get("str_to_int", {}).items()}
                    return int_to_str, str_to_int
            except Exception as e:
                print(f"Error loading id_mapping.json: {e}")
        return {}, {}

    def save_id_mapping(self, int_to_str, str_to_int):
        """Saves integer label <-> student_id string mapping."""
        try:
            data = {
                "int_to_str": {str(k): str(v) for k, v in int_to_str.items()},
                "str_to_int": {str(k): int(v) for k, v in str_to_int.items()}
            }
            with open(self.id_mapping_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving id_mapping.json: {e}")

    def get_students(self):
        """Returns student records as a dictionary mapping str(id) -> name."""
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            self.ensure_directories()
            return {}

        students = {}
        try:
            df = pd.read_csv(self.csv_path, dtype=str)
            df.columns = df.columns.str.strip().str.lower()
            if "id" in df.columns and "name" in df.columns:
                for _, row in df.iterrows():
                    sid = str(row["id"]).strip()
                    name = str(row["name"]).strip()
                    if sid and sid != "nan":
                        students[sid] = name
        except Exception as e:
            print(f"Error reading StudentDetails.csv: {e}")

        return students

    def add_student(self, student_id: str, name: str):
        """Adds or updates a student record in StudentDetails.csv."""
        student_id = str(student_id).strip()
        name = str(name).strip()
        if not student_id or not name:
            return False

        students = self.get_students()
        students[student_id] = name

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name"])
            for sid, sname in students.items():
                writer.writerow([sid, sname])

        return True

    def delete_student(self, student_id: str):
        """
        Deletes student record from StudentDetails.csv, removes training images,
        and cleans id_mapping.json.
        Returns (success: bool, deleted_samples_count: int)
        """
        student_id = str(student_id).strip()
        if not student_id:
            return False, 0

        students = self.get_students()
        if student_id not in students:
            return False, 0

        del students[student_id]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name"])
            for sid, sname in students.items():
                writer.writerow([sid, sname])

        # Delete training image face samples
        deleted_samples = 0
        if os.path.exists(self.train_img_path):
            for filename in os.listdir(self.train_img_path):
                parts = filename.rsplit(".", 3)
                if len(parts) >= 3 and parts[-3].strip() == student_id:
                    file_path = os.path.join(self.train_img_path, filename)
                    try:
                        os.remove(file_path)
                        deleted_samples += 1
                    except Exception as e:
                        print(f"Error deleting sample file {filename}: {e}")

        # Clean ID mapping entry
        int_to_str, str_to_int = self.load_id_mapping()
        if student_id in str_to_int:
            int_id = str_to_int[student_id]
            del str_to_int[student_id]
            int_to_str.pop(int_id, None)
            self.save_id_mapping(int_to_str, str_to_int)

        return True, deleted_samples

    def save_attendance(self, attendance_records: list):
        """
        Appends attendance records list of [id, name, date, time] into single master Attendance.csv
        Returns generated filename or None if empty.
        """
        if not attendance_records:
            return None

        try:
            new_df = pd.DataFrame(attendance_records, columns=["id", "name", "date", "time"])
            
            if os.path.exists(self.master_attendance_path) and os.path.getsize(self.master_attendance_path) > 0:
                existing_df = pd.read_csv(self.master_attendance_path, dtype=str)
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            else:
                combined_df = new_df

            # Clean and drop duplicate attendance records for same student, date, time
            combined_df = combined_df.drop_duplicates(subset=["id", "date", "time"], keep="first")
            combined_df.to_csv(self.master_attendance_path, index=False)
            return self.master_attendance_path
        except Exception as e:
            print(f"Error saving attendance CSV: {e}")
            return None

    def migrate_existing_attendance(self):
        """Consolidates old separate attendance CSV files into single Attendance.csv."""
        if not os.path.exists(self.attendance_path):
            return

        legacy_files = [
            os.path.join(self.attendance_path, f)
            for f in os.listdir(self.attendance_path)
            if f.endswith(".csv") and f.lower() != "attendance.csv"
        ]

        if not legacy_files:
            return

        all_records = []

        if os.path.exists(self.master_attendance_path) and os.path.getsize(self.master_attendance_path) > 0:
            try:
                m_df = pd.read_csv(self.master_attendance_path, dtype=str)
                all_records.append(m_df)
            except Exception:
                pass

        for lf in legacy_files:
            try:
                df = pd.read_csv(lf, dtype=str)
                df.columns = df.columns.str.strip().str.lower()
                if not df.empty and "id" in df.columns:
                    all_records.append(df)
            except Exception as e:
                print(f"Error reading legacy attendance file {lf}: {e}")

        if all_records:
            combined = pd.concat(all_records, ignore_index=True)
            combined = combined.drop_duplicates(subset=["id", "date", "time"], keep="first")
            combined.to_csv(self.master_attendance_path, index=False)

        for lf in legacy_files:
            try:
                os.remove(lf)
            except Exception as e:
                print(f"Could not remove legacy CSV {lf}: {e}")

    def get_master_attendance(self):
        """Loads master Attendance.csv into a pandas DataFrame."""
        if os.path.exists(self.master_attendance_path) and os.path.getsize(self.master_attendance_path) > 0:
            try:
                return pd.read_csv(self.master_attendance_path, dtype=str)
            except Exception as e:
                print(f"Error loading master Attendance.csv: {e}")
        return pd.DataFrame(columns=["id", "name", "date", "time"])

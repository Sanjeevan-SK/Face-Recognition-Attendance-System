import os
import sys
import time
import datetime
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import pandas as pd
from PIL import Image, ImageTk

try:
    import customtkinter as ctk
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("blue")
    USE_CTK = True
except ImportError:
    USE_CTK = False

from data_manager import DataManager
from ai_engine import AIEngine


class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Face Recognition Attendance System v2.0")
        self.root.geometry("1280x800")
        self.root.minsize(1050, 680)

        # Core Engines
        self.dm = DataManager()
        self.ai = AIEngine(self.dm)

        # Video State
        self.cap = None
        self.is_camera_running = False
        self.current_tab = "live"
        self.captured_samples = 0
        self.max_samples = 50

        # Session Attendance Cache
        self.session_attendance = []  # [[id, name, date, time]]
        self.seen_ids = set()

        # UI Setup
        self._build_ui()
        self.update_system_status()

    def _build_ui(self):
        """Build main responsive layout with left sidebar and right content panel."""
        if USE_CTK:
            self.main_container = ctk.CTkFrame(self.root, corner_radius=0)
            self.main_container.pack(fill="both", expand=True)

            # Left Sidebar
            self.sidebar = ctk.CTkFrame(self.main_container, width=240, corner_radius=0)
            self.sidebar.pack(side="left", fill="y", padx=0, pady=0)
            self.sidebar.pack_propagate(False)

            # Right Content View
            self.content_area = ctk.CTkFrame(self.main_container, corner_radius=10, fg_color="#1a1c23")
            self.content_area.pack(side="right", fill="both", expand=True, padx=15, pady=15)
        else:
            self.main_container = tk.Frame(self.root, bg="#1a1c23")
            self.main_container.pack(fill="both", expand=True)

            self.sidebar = tk.Frame(self.main_container, bg="#111318", width=240)
            self.sidebar.pack(side="left", fill="y", padx=0, pady=0)
            self.sidebar.pack_propagate(False)

            self.content_area = tk.Frame(self.main_container, bg="#1a1c23")
            self.content_area.pack(side="right", fill="both", expand=True, padx=15, pady=15)

        self._build_sidebar()
        self._build_content_tabs()

    def _build_sidebar(self):
        """Construct sidebar logo, navigation items, and live metrics."""
        if USE_CTK:
            logo_label = ctk.CTkLabel(
                self.sidebar, text="🤖 AI Attendance",
                font=ctk.CTkFont(size=22, weight="bold"),
                text_color="#3B82F6"
            )
            logo_label.pack(pady=(25, 5), padx=20, anchor="w")

            sub_label = ctk.CTkLabel(
                self.sidebar, text="Biometric Recognition v2.0",
                font=ctk.CTkFont(size=12), text_color="#9CA3AF"
            )
            sub_label.pack(pady=(0, 25), padx=20, anchor="w")

            # Nav Buttons
            self.btn_nav_live = ctk.CTkButton(
                self.sidebar, text="📸 Live Recognition", anchor="w",
                font=ctk.CTkFont(size=14, weight="bold"),
                fg_color="#2563EB", hover_color="#1D4ED8",
                command=lambda: self.switch_tab("live")
            )
            self.btn_nav_live.pack(pady=8, padx=15, fill="x")

            self.btn_nav_reg = ctk.CTkButton(
                self.sidebar, text="👤 Register Student", anchor="w",
                font=ctk.CTkFont(size=14),
                fg_color="transparent", hover_color="#374151", text_color="#D1D5DB",
                command=lambda: self.switch_tab("register")
            )
            self.btn_nav_reg.pack(pady=8, padx=15, fill="x")

            self.btn_nav_train = ctk.CTkButton(
                self.sidebar, text="🧠 Model Training", anchor="w",
                font=ctk.CTkFont(size=14),
                fg_color="transparent", hover_color="#374151", text_color="#D1D5DB",
                command=lambda: self.switch_tab("train")
            )
            self.btn_nav_train.pack(pady=8, padx=15, fill="x")

            self.btn_nav_logs = ctk.CTkButton(
                self.sidebar, text="📊 Attendance Logs", anchor="w",
                font=ctk.CTkFont(size=14),
                fg_color="transparent", hover_color="#374151", text_color="#D1D5DB",
                command=lambda: self.switch_tab("logs")
            )
            self.btn_nav_logs.pack(pady=8, padx=15, fill="x")

            # System Status Info Card at bottom
            self.status_card = ctk.CTkFrame(self.sidebar, fg_color="#1F2937", corner_radius=8)
            self.status_card.pack(side="bottom", fill="x", padx=15, pady=20)

            ctk.CTkLabel(self.status_card, text="SYSTEM STATUS", font=ctk.CTkFont(size=11, weight="bold"), text_color="#9CA3AF").pack(anchor="w", padx=12, pady=(10, 4))
            
            self.lbl_status_model = ctk.CTkLabel(self.status_card, text="Model: Checking...", font=ctk.CTkFont(size=12), text_color="#10B981")
            self.lbl_status_model.pack(anchor="w", padx=12, pady=2)

            self.lbl_status_students = ctk.CTkLabel(self.status_card, text="Students: 0", font=ctk.CTkFont(size=12), text_color="#E5E7EB")
            self.lbl_status_students.pack(anchor="w", padx=12, pady=2)

            self.lbl_status_cam = ctk.CTkLabel(self.status_card, text="Camera: Idle ⚪", font=ctk.CTkFont(size=12), text_color="#9CA3AF")
            self.lbl_status_cam.pack(anchor="w", padx=12, pady=(2, 10))
        else:
            # Fallback Tkinter implementation
            tk.Label(self.sidebar, text="🤖 AI Attendance", font=("Arial", 18, "bold"), bg="#111318", fg="#3B82F6").pack(pady=(20, 5), padx=15, anchor="w")
            self.btn_nav_live = tk.Button(self.sidebar, text="📸 Live Recognition", bg="#2563EB", fg="white", font=("Arial", 11, "bold"), command=lambda: self.switch_tab("live"))
            self.btn_nav_live.pack(pady=5, padx=10, fill="x")

            self.btn_nav_reg = tk.Button(self.sidebar, text="👤 Register Student", bg="#1F2937", fg="white", font=("Arial", 11), command=lambda: self.switch_tab("register"))
            self.btn_nav_reg.pack(pady=5, padx=10, fill="x")

            self.btn_nav_train = tk.Button(self.sidebar, text="🧠 Model Training", bg="#1F2937", fg="white", font=("Arial", 11), command=lambda: self.switch_tab("train"))
            self.btn_nav_train.pack(pady=5, padx=10, fill="x")

            self.btn_nav_logs = tk.Button(self.sidebar, text="📊 Attendance Logs", bg="#1F2937", fg="white", font=("Arial", 11), command=lambda: self.switch_tab("logs"))
            self.btn_nav_logs.pack(pady=5, padx=10, fill="x")

    def _build_content_tabs(self):
        """Construct content containers for all 4 main views."""
        if USE_CTK:
            self.view_live = ctk.CTkFrame(self.content_area, fg_color="transparent")
            self.view_register = ctk.CTkFrame(self.content_area, fg_color="transparent")
            self.view_train = ctk.CTkFrame(self.content_area, fg_color="transparent")
            self.view_logs = ctk.CTkFrame(self.content_area, fg_color="transparent")
        else:
            self.view_live = tk.Frame(self.content_area, bg="#1a1c23")
            self.view_register = tk.Frame(self.content_area, bg="#1a1c23")
            self.view_train = tk.Frame(self.content_area, bg="#1a1c23")
            self.view_logs = tk.Frame(self.content_area, bg="#1a1c23")

        self._build_live_tab()
        self._build_register_tab()
        self._build_train_tab()
        self._build_logs_tab()

        # Default display tab
        self.switch_tab("live")

    def switch_tab(self, tab_name):
        """Controls switching between view panels."""
        self.current_tab = tab_name
        for v in [self.view_live, self.view_register, self.view_train, self.view_logs]:
            v.pack_forget()

        # Reset nav button styling if CTK
        if USE_CTK:
            for btn, name in [(self.btn_nav_live, "live"), (self.btn_nav_reg, "register"),
                              (self.btn_nav_train, "train"), (self.btn_nav_logs, "logs")]:
                if name == tab_name:
                    btn.configure(fg_color="#2563EB", text_color="white", font=ctk.CTkFont(size=14, weight="bold"))
                else:
                    btn.configure(fg_color="transparent", text_color="#D1D5DB", font=ctk.CTkFont(size=14))

        if tab_name == "live":
            self.view_live.pack(fill="both", expand=True)
        elif tab_name == "register":
            self.view_register.pack(fill="both", expand=True)
            self.refresh_student_table()
        elif tab_name == "train":
            self.view_train.pack(fill="both", expand=True)
            self.update_train_stats()
        elif tab_name == "logs":
            self.view_logs.pack(fill="both", expand=True)
            self.refresh_logs_view()

    # ----------------------------------------------------
    # TAB 1: LIVE RECOGNITION & ATTENDANCE MARKING
    # ----------------------------------------------------
    def _build_live_tab(self):
        if USE_CTK:
            # Header
            header_frame = ctk.CTkFrame(self.view_live, fg_color="transparent")
            header_frame.pack(fill="x", pady=(0, 10))
            ctk.CTkLabel(header_frame, text="Multi-Student Real-Time Face Recognition", font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")
            
            self.btn_cam_toggle = ctk.CTkButton(
                header_frame, text="▶ Start Camera Scanner",
                font=ctk.CTkFont(size=14, weight="bold"),
                fg_color="#10B981", hover_color="#059669",
                command=self.toggle_camera
            )
            self.btn_cam_toggle.pack(side="right")

            # Main Body: Split video stream canvas & session attendance feed
            body_frame = ctk.CTkFrame(self.view_live, fg_color="transparent")
            body_frame.pack(fill="both", expand=True)

            # Left Video Frame Canvas
            video_box = ctk.CTkFrame(body_frame, fg_color="#111827", corner_radius=10)
            video_box.pack(side="left", fill="both", expand=True, padx=(0, 10))

            self.video_label = ctk.CTkLabel(video_box, text="[ Camera Offline ]\nClick 'Start Camera Scanner' to begin multi-student recognition", font=ctk.CTkFont(size=16), text_color="#6B7280")
            self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

            # Right Live Session Log Table
            right_panel = ctk.CTkFrame(body_frame, width=380, fg_color="#1F2937", corner_radius=10)
            right_panel.pack(side="right", fill="both", padx=(0, 0))
            right_panel.pack_propagate(False)

            ctk.CTkLabel(right_panel, text="Session Attendance Log", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=15, pady=(15, 5))
            
            self.lbl_session_count = ctk.CTkLabel(right_panel, text="0 Students Marked Today", font=ctk.CTkFont(size=12), text_color="#10B981")
            self.lbl_session_count.pack(anchor="w", padx=15, pady=(0, 10))

            # Scrollable session log frame
            self.session_scroll = ctk.CTkScrollableFrame(right_panel, fg_color="#111827", corner_radius=6)
            self.session_scroll.pack(fill="both", expand=True, padx=15, pady=(0, 15))

            # Save attendance button
            self.btn_save_attendance = ctk.CTkButton(
                right_panel, text="💾 Export Session Attendance",
                font=ctk.CTkFont(size=13, weight="bold"),
                fg_color="#3B82F6", hover_color="#2563EB",
                command=self.save_session_attendance
            )
            self.btn_save_attendance.pack(fill="x", padx=15, pady=(0, 15))
        else:
            tk.Label(self.view_live, text="Multi-Student Real-Time Face Recognition", font=("Arial", 18, "bold"), fg="white", bg="#1a1c23").pack(anchor="w", pady=10)

    def toggle_camera(self):
        """Starts or stops the live webcam feed."""
        if not self.is_camera_running:
            cap, idx = AIEngine.get_available_camera()
            if cap is None:
                messagebox.showerror("Camera Error", "No available webcam detected. Please connect a camera and try again.")
                return

            self.cap = cap
            self.is_camera_running = True
            if USE_CTK:
                self.btn_cam_toggle.configure(text="⏹ Stop Camera Scanner", fg_color="#EF4444", hover_color="#DC2626")
                self.lbl_status_cam.configure(text=f"Camera: Online (Dev #{idx}) 🟢", text_color="#10B981")
            
            # Start camera feed update thread/loop
            threading.Thread(target=self._process_video_stream, daemon=True).start()
        else:
            self.is_camera_running = False
            if self.cap:
                self.cap.release()
                self.cap = None

            if USE_CTK:
                self.btn_cam_toggle.configure(text="▶ Start Camera Scanner", fg_color="#10B981", hover_color="#059669")
                self.lbl_status_cam.configure(text="Camera: Idle ⚪", text_color="#9CA3AF")
                self.video_label.configure(image=None, text="[ Camera Offline ]\nClick 'Start Camera Scanner' to begin recognition")

    def _process_video_stream(self):
        """Continuous video loop reading frames, running detection for all faces, and updating GUI."""
        student_dict = self.dm.get_students()

        while self.is_camera_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                break

            # Mirror frame for intuitive user feedback
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.ai.detect_faces(gray)

            # Process all detected student faces in the frame
            for (x, y, w, h) in faces:
                gray_crop = gray[y:y+h, x:x+w]
                sid_str, conf, is_known = self.ai.predict_face(gray_crop)

                if is_known and sid_str in student_dict:
                    name = student_dict[sid_str]
                    label = f"ID: {sid_str} | {name}"
                    color = (0, 255, 100) # Bright green

                    # Record attendance if not already seen in session
                    if sid_str not in self.seen_ids:
                        self.seen_ids.add(sid_str)
                        ts = time.time()
                        dt = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
                        tm = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                        self.session_attendance.append([sid_str, name, dt, tm])
                        self.root.after(0, lambda s=sid_str, n=name, t=tm: self._add_session_card(s, n, t))
                else:
                    label = "Unknown Face"
                    color = (0, 100, 255) # Red/Orange

                # HUD Overlay drawing for multiple faces
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Dynamic banner width calculation for complete text display
                (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                top_y = max(y - 30, 0)
                cv2.rectangle(frame, (x, top_y), (x + label_w + 12, top_y + label_h + 12), color, -1)
                cv2.putText(frame, label, (x + 6, top_y + label_h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Convert BGR OpenCV image to RGB PIL image for Tkinter display
            cv2_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(cv2_img)
            
            # Resize image dynamically to fit UI box (e.g. 640x480)
            pil_img = pil_img.resize((640, 480), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(image=pil_img)

            # Thread-safe GUI update
            self.root.after(0, lambda img=img_tk: self._update_canvas(img))

            time.sleep(0.03)

        if self.cap:
            self.cap.release()
            self.cap = None

    def _update_canvas(self, img_tk):
        if USE_CTK:
            self.video_label.configure(image=img_tk, text="")
            self.video_label.image = img_tk

    def _add_session_card(self, sid, name, time_str):
        """Adds a student card entry to the live session feed on right panel."""
        if USE_CTK:
            card = ctk.CTkFrame(self.session_scroll, fg_color="#1F2937", corner_radius=6)
            card.pack(fill="x", pady=4, padx=2)

            ctk.CTkLabel(card, text=f"✅ {name}", font=ctk.CTkFont(size=13, weight="bold"), text_color="#10B981").pack(anchor="w", padx=10, pady=(6, 0))
            ctk.CTkLabel(card, text=f"ID: {sid}  •  Time: {time_str}", font=ctk.CTkFont(size=11), text_color="#9CA3AF").pack(anchor="w", padx=10, pady=(0, 6))

            self.lbl_session_count.configure(text=f"{len(self.session_attendance)} Student(s) Marked Today")

    def save_session_attendance(self):
        """Saves session attendance into the single master CSV file (Attendance.csv)."""
        if not self.session_attendance:
            messagebox.showinfo("Export Attendance", "No attendance marked yet in this session.")
            return

        filepath = self.dm.save_attendance(self.session_attendance)
        if filepath:
            messagebox.showinfo("Success ✅", f"Session attendance saved into master file:\n{filepath}")
            self.refresh_logs_view()
        else:
            messagebox.showerror("Error", "Failed to save attendance file.")

    # ----------------------------------------------------
    # TAB 2: STUDENT REGISTRATION
    # ----------------------------------------------------
    def _build_register_tab(self):
        if USE_CTK:
            header_frame = ctk.CTkFrame(self.view_register, fg_color="transparent")
            header_frame.pack(fill="x", pady=(0, 15))
            ctk.CTkLabel(header_frame, text="Register New Student", font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")

            body_frame = ctk.CTkFrame(self.view_register, fg_color="transparent")
            body_frame.pack(fill="both", expand=True)

            # Left Form Panel
            form_panel = ctk.CTkFrame(body_frame, width=420, fg_color="#1F2937", corner_radius=10)
            form_panel.pack(side="left", fill="y", padx=(0, 15), pady=0)
            form_panel.pack_propagate(False)

            ctk.CTkLabel(form_panel, text="Student Details", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=20, pady=(20, 15))

            ctk.CTkLabel(form_panel, text="College / Student ID (Alphanumeric)", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=20, pady=(5, 2))
            self.entry_reg_id = ctk.CTkEntry(form_panel, placeholder_text="e.g. STU101 or 2023CS01", height=38)
            self.entry_reg_id.pack(fill="x", padx=20, pady=(0, 15))

            ctk.CTkLabel(form_panel, text="Candidate Full Name", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=20, pady=(5, 2))
            self.entry_reg_name = ctk.CTkEntry(form_panel, placeholder_text="e.g. Alex Johnson", height=38)
            self.entry_reg_name.pack(fill="x", padx=20, pady=(0, 20))

            # Progress Bar & Counter
            self.lbl_reg_progress = ctk.CTkLabel(form_panel, text="Sample Capture: 0 / 50", font=ctk.CTkFont(size=12), text_color="#9CA3AF")
            self.lbl_reg_progress.pack(anchor="w", padx=20, pady=(0, 5))

            self.reg_progress_bar = ctk.CTkProgressBar(form_panel, height=10)
            self.reg_progress_bar.pack(fill="x", padx=20, pady=(0, 25))
            self.reg_progress_bar.set(0.0)

            # Capture Samples Action Button
            self.btn_start_capture = ctk.CTkButton(
                form_panel, text="📸 Capture Face Samples",
                font=ctk.CTkFont(size=14, weight="bold"),
                height=42, fg_color="#2563EB", hover_color="#1D4ED8",
                command=self.start_sample_capture
            )
            self.btn_start_capture.pack(fill="x", padx=20, pady=(0, 10))

            # Right Student Table Panel
            right_panel = ctk.CTkFrame(body_frame, fg_color="#1F2937", corner_radius=10)
            right_panel.pack(side="right", fill="both", expand=True)

            ctk.CTkLabel(right_panel, text="Registered Students Directory", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=20, pady=(20, 10))

            self.student_scroll = ctk.CTkScrollableFrame(right_panel, fg_color="#111827", corner_radius=6)
            self.student_scroll.pack(fill="both", expand=True, padx=20, pady=(0, 20))

    def start_sample_capture(self):
        """Validates input fields (accepting alphanumeric student IDs) and captures 50 face images."""
        sid = self.entry_reg_id.get().strip()
        name = self.entry_reg_name.get().strip()

        if not sid or not name:
            messagebox.showwarning("Validation Error", "Please enter both Student ID and Name.")
            return

        if not sid.isalnum():
            messagebox.showwarning("Validation Error", "Student ID must be alphanumeric (contain letters and/or numbers, e.g. STU101, CS2023).")
            return

        # Disable camera scanner if active
        if self.is_camera_running:
            self.toggle_camera()

        cap, idx = AIEngine.get_available_camera()
        if cap is None:
            messagebox.showerror("Camera Error", "Could not access webcam for image capture.")
            return

        threading.Thread(target=self._run_capture_loop, args=(cap, sid, name), daemon=True).start()

    def _run_capture_loop(self, cap, sid, name):
        """Worker thread for capturing face images."""
        sample_num = 0
        self.dm.add_student(sid, name)

        cv2.namedWindow("Face Capture Window - Look at Camera", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Face Capture Window - Look at Camera", 640, 480)

        while sample_num < self.max_samples and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.ai.detect_faces(gray)

            for (x, y, w, h) in faces:
                sample_num += 1
                gray_crop = gray[y:y+h, x:x+w]
                self.ai.save_sample_image(gray_crop, name, sid, sample_num)

                # Draw green face bounding box & sample counter
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Sample {sample_num}/50", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Update progress bar in GUI
                progress = sample_num / float(self.max_samples)
                self.root.after(0, lambda p=progress, c=sample_num: self._update_reg_progress(p, c))
                break  # Process 1 face per frame during sample capture

            cv2.imshow("Face Capture Window - Look at Camera", frame)
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q') or cv2.getWindowProperty("Face Capture Window - Look at Camera", cv2.WND_PROP_VISIBLE) < 1:
                break

        cap.release()
        cv2.destroyAllWindows()

        self.root.after(0, lambda: self._on_capture_complete(sid, name, sample_num))

    def _update_reg_progress(self, progress, count):
        if USE_CTK:
            self.reg_progress_bar.set(progress)
            self.lbl_reg_progress.configure(text=f"Sample Capture: {count} / 50")

    def _on_capture_complete(self, sid, name, count):
        messagebox.showinfo("Capture Complete ✅", f"Successfully captured {count} face samples for:\n{name} (ID: {sid})")
        self.refresh_student_table()
        self.update_system_status()

    def refresh_student_table(self):
        """Refreshes the student directory listing on Student Registration tab."""
        if USE_CTK:
            for widget in self.student_scroll.winfo_children():
                widget.destroy()

            students = self.dm.get_students()
            if not students:
                ctk.CTkLabel(self.student_scroll, text="No students registered yet.", text_color="#9CA3AF").pack(pady=20)
                return

            for sid, name in students.items():
                card = ctk.CTkFrame(self.student_scroll, fg_color="#1F2937", corner_radius=6)
                card.pack(fill="x", pady=4, padx=5)

                ctk.CTkLabel(card, text=f"👤 {name}", font=ctk.CTkFont(size=13, weight="bold"), text_color="#E5E7EB").pack(side="left", padx=12, pady=8)
                
                # Delete Action Button
                btn_del = ctk.CTkButton(
                    card, text="🗑 Delete", width=80, height=28,
                    fg_color="#EF4444", hover_color="#DC2626", text_color="white",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    command=lambda s=sid, n=name: self.delete_student_prompt(s, n)
                )
                btn_del.pack(side="right", padx=10, pady=8)

                ctk.CTkLabel(card, text=f"ID: {sid}", font=ctk.CTkFont(size=12), text_color="#9CA3AF").pack(side="right", padx=10, pady=8)

    def delete_student_prompt(self, sid, name):
        """Prompts for confirmation before deleting student details and training samples."""
        confirm = messagebox.askyesno(
            "Confirm Delete Student",
            f"Are you sure you want to delete student details for:\n\n👤 Name: {name}\n🆔 Student ID: {sid}\n\nThis action will also remove all face training samples stored for this student."
        )
        if confirm:
            success, count = self.dm.delete_student(sid)
            if success:
                messagebox.showinfo(
                    "Student Deleted ✅",
                    f"Successfully deleted student record for {name} (ID: {sid}) along with {count} face samples.\n\nNote: Please re-run Model Training to update the recognition model."
                )
                self.refresh_student_table()
                self.update_system_status()
                if hasattr(self, 'update_train_stats'):
                    self.update_train_stats()
            else:
                messagebox.showerror("Delete Error", f"Could not delete student record for ID: {sid}")

    # ----------------------------------------------------
    # TAB 3: MODEL TRAINING
    # ----------------------------------------------------
    def _build_train_tab(self):
        if USE_CTK:
            header_frame = ctk.CTkFrame(self.view_train, fg_color="transparent")
            header_frame.pack(fill="x", pady=(0, 15))
            ctk.CTkLabel(header_frame, text="AI Model Training Center", font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")

            card = ctk.CTkFrame(self.view_train, fg_color="#1F2937", corner_radius=10)
            card.pack(fill="both", expand=True, padx=0, pady=0)

            ctk.CTkLabel(card, text="LBPH Face Recognizer Trainer", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=25, pady=(25, 10))
            
            self.lbl_train_stats = ctk.CTkLabel(card, text="Total Face Samples in Dataset: Loading...", font=ctk.CTkFont(size=14), text_color="#9CA3AF")
            self.lbl_train_stats.pack(anchor="w", padx=25, pady=(0, 20))

            self.btn_train_now = ctk.CTkButton(
                card, text="🧠 Start Model Training Now",
                font=ctk.CTkFont(size=15, weight="bold"),
                height=46, width=280,
                fg_color="#10B981", hover_color="#059669",
                command=self.run_model_training
            )
            self.btn_train_now.pack(anchor="w", padx=25, pady=(0, 25))

            ctk.CTkLabel(card, text="Training Logs:", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=25, pady=(0, 5))
            
            self.txt_train_log = ctk.CTkTextbox(card, fg_color="#111827", text_color="#10B981", font=ctk.CTkFont(family="Consolas", size=12))
            self.txt_train_log.pack(fill="both", expand=True, padx=25, pady=(0, 25))

    def update_train_stats(self):
        """Updates sample count stats on training tab."""
        path = self.dm.train_img_path
        count = len(os.listdir(path)) if os.path.exists(path) else 0
        if USE_CTK:
            self.lbl_train_stats.configure(text=f"Total Face Samples in Dataset: {count} images")

    def run_model_training(self):
        """Executes model training in a background thread."""
        self.btn_train_now.configure(state="disabled", text="⏳ Training Model...")
        self.txt_train_log.delete("1.0", "end")
        self.txt_train_log.insert("end", "[+] Initiating LBPH Model Training...\n")

        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        success, msg, count = self.ai.train_model()
        self.root.after(0, lambda: self._on_train_complete(success, msg, count))

    def _on_train_complete(self, success, msg, count):
        if USE_CTK:
            self.btn_train_now.configure(state="normal", text="🧠 Start Model Training Now")
            self.txt_train_log.insert("end", f"[{'SUCCESS' if success else 'ERROR'}] {msg}\n")

        if success:
            messagebox.showinfo("Training Success 🎉", msg)
        else:
            messagebox.showerror("Training Error", msg)

        self.update_system_status()

    # ----------------------------------------------------
    # TAB 4: MASTER ATTENDANCE HISTORY LOGS
    # ----------------------------------------------------
    def _build_logs_tab(self):
        if USE_CTK:
            header_frame = ctk.CTkFrame(self.view_logs, fg_color="transparent")
            header_frame.pack(fill="x", pady=(0, 15))
            ctk.CTkLabel(header_frame, text="Master Attendance Log (Attendance.csv)", font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")

            top_bar = ctk.CTkFrame(self.view_logs, fg_color="#1F2937", corner_radius=10)
            top_bar.pack(fill="x", pady=(0, 15))

            ctk.CTkLabel(top_bar, text="Search Records:", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=(15, 10), pady=12)

            self.entry_log_search = ctk.CTkEntry(top_bar, width=280, placeholder_text="Search ID, Name, or Date...")
            self.entry_log_search.pack(side="left", padx=10, pady=12)
            self.entry_log_search.bind("<KeyRelease>", lambda e: self.filter_logs_view())

            self.btn_refresh_logs = ctk.CTkButton(
                top_bar, text="🔄 Refresh Logs", width=120,
                fg_color="#374151", hover_color="#4B5563",
                command=self.refresh_logs_view
            )
            self.btn_refresh_logs.pack(side="left", padx=10, pady=12)

            self.lbl_log_count = ctk.CTkLabel(top_bar, text="Total Records: 0", font=ctk.CTkFont(size=12), text_color="#10B981")
            self.lbl_log_count.pack(side="right", padx=15, pady=12)

            # Table Container
            table_container = ctk.CTkFrame(self.view_logs, fg_color="#1F2937", corner_radius=10)
            table_container.pack(fill="both", expand=True)

            # Treeview Styling for Dark Theme
            style = ttk.Style()
            style.theme_use("default")
            style.configure("Treeview",
                            background="#111827",
                            foreground="#E5E7EB",
                            fieldbackground="#111827",
                            rowheight=28,
                            font=("Segoe UI", 10))
            style.configure("Treeview.Heading",
                            background="#1F2937",
                            foreground="#3B82F6",
                            font=("Segoe UI", 11, "bold"))
            style.map("Treeview", background=[("selected", "#2563EB")])

            self.tree = ttk.Treeview(table_container, columns=("id", "name", "date", "time"), show="headings")
            self.tree.heading("id", text="Student ID")
            self.tree.heading("name", text="Full Name")
            self.tree.heading("date", text="Date Recorded")
            self.tree.heading("time", text="Time Recorded")

            self.tree.column("id", width=140, anchor="center")
            self.tree.column("name", width=250, anchor="w")
            self.tree.column("date", width=150, anchor="center")
            self.tree.column("time", width=150, anchor="center")

            scrollbar = ttk.Scrollbar(table_container, orient="vertical", command=self.tree.yview)
            self.tree.configure(yscroll=scrollbar.set)

            self.tree.pack(side="left", fill="both", expand=True, padx=15, pady=15)
            scrollbar.pack(side="right", fill="y", pady=15, padx=(0, 15))

    def refresh_logs_view(self):
        """Loads master Attendance.csv into Treeview table."""
        df = self.dm.get_master_attendance()
        self._populate_logs_tree(df)

    def filter_logs_view(self):
        """Filters the displayed records based on search bar query."""
        df = self.dm.get_master_attendance()
        query = self.entry_log_search.get().strip().lower() if USE_CTK else ""
        if query and not df.empty:
            df = df[
                df["id"].str.lower().str.contains(query, na=False) |
                df["name"].str.lower().str.contains(query, na=False) |
                df["date"].str.lower().str.contains(query, na=False)
            ]
        self._populate_logs_tree(df)

    def _populate_logs_tree(self, df):
        """Populates Treeview with dataframe records."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        if not df.empty and "id" in df.columns:
            for _, row in df.iterrows():
                self.tree.insert("", "end", values=(
                    str(row.get("id", "")),
                    str(row.get("name", "")),
                    str(row.get("date", "")),
                    str(row.get("time", ""))
                ))
            if USE_CTK:
                self.lbl_log_count.configure(text=f"Total Records: {len(df)}")
        else:
            if USE_CTK:
                self.lbl_log_count.configure(text="Total Records: 0")

    # ----------------------------------------------------
    # SYSTEM STATUS & UTILS
    # ----------------------------------------------------
    def update_system_status(self):
        """Refreshes sidebar indicator labels."""
        students = self.dm.get_students()
        num_students = len(students)
        has_model = self.ai.is_model_loaded

        if USE_CTK:
            self.lbl_status_students.configure(text=f"Students: {num_students}")
            if has_model:
                self.lbl_status_model.configure(text="Model: Trained ✅", text_color="#10B981")
            else:
                self.lbl_status_model.configure(text="Model: Not Trained ⚠️", text_color="#F59E0B")


def main():
    if USE_CTK:
        root = ctk.CTk()
    else:
        root = tk.Tk()

    app = AttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

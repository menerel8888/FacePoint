import cv2
import mediapipe as mp
import sys
import time
from enum import Enum
from PyQt5.QtWidgets import (QApplication, QLabel, QVBoxLayout, QWidget, 
                            QScrollArea, QHBoxLayout, QStackedWidget, 
                            QPushButton, QMainWindow, QMessageBox, QSplashScreen)
from PyQt5.QtGui import QImage, QPixmap, QGuiApplication
from PyQt5.QtCore import QTimer, Qt, pyqtSignal
import pyautogui
import os
import platform

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

class States(Enum):
    SCROLL = 1        # Eyebrows/mouth controls
    POINTER = 2       # Nose controls cursor
    COOLDOWN = 3      # Lock cursor, reset face
    CALIBRATING = 4   # Initial calibration state

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Facial Gesture Control System")
        self.setFixedSize(1200, 800)
        
        # Create stacked widget for multi-window navigation
        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)
        
        # Create pages
        self.greeting_page = GreetingPage(self)
        self.main_page = MainPage(self)
        self.settings_page = SettingsPage(self)
        self.help_page = HelpPage(self)
        
        # Add pages to stacked widget
        self.stacked_widget.addWidget(self.greeting_page)
        self.stacked_widget.addWidget(self.main_page)
        self.stacked_widget.addWidget(self.settings_page)
        self.stacked_widget.addWidget(self.help_page)
        
        # Start with greeting page (but don't show yet)
        self.stacked_widget.setCurrentIndex(0)
        
        # Navigation control variables
        self.current_page_index = 0
        self.total_pages = 4  # Greeting, Main, Settings, Help

    def show_ui(self):
        #Show the UI only after camera permissions are confirmed
        self.show()
        self.greeting_page.enable_continue_button()
        
    def navigate(self, direction):
        #Navigate between pages using eyebrow gestures
        if direction == "left":
            self.current_page_index = max(0, self.current_page_index - 1)
        elif direction == "right":
            self.current_page_index = min(self.total_pages - 1, self.current_page_index + 1)
        
        self.stacked_widget.setCurrentIndex(self.current_page_index)

    def start_main_page(self):
        #Initialize the main page components when called
        self.main_page.init_camera()
        self.stacked_widget.setCurrentIndex(1)  # Switch to main page

class GreetingPage(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent_window = parent
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignCenter)
        
        # Greeting message
        greeting = QLabel("Hi, the program will read your face now")
        greeting.setStyleSheet("font-size: 40px; font-weight: bold; margin-bottom: 40px;")
        greeting.setAlignment(Qt.AlignCenter)
        
        # Instructions
        instructions = QLabel(
            "Please set up your camera and head positioning\n"
            "This application allows you to control your computer using facial gestures.\n\n"
            "After clicking 'Continue', the program will:\n"
            "1. Analyze your neutral facial expression (takes about 10 seconds)\n"
            "2. Show 'Ready for functions!' when calibration is complete\n"
            "3. Then respond to your facial movements"
        )
        instructions.setStyleSheet("font-size: 16px; margin-bottom: 40px;")
        instructions.setAlignment(Qt.AlignCenter)
        instructions.setWordWrap(True)
        
        # Continue button
        self.continue_btn = QPushButton("Continue")
        self.continue_btn.setStyleSheet("font-size: 18px; padding: 10px 20px;")
        self.continue_btn.clicked.connect(self.go_to_main)
        self.continue_btn.setEnabled(False)  # Disabled by default
        
        layout.addWidget(greeting)
        layout.addWidget(instructions)
        layout.addWidget(self.continue_btn, alignment=Qt.AlignCenter)
        
        self.setLayout(layout)
    
    def enable_continue_button(self):
        #Enable the continue button when permissions are granted
        self.continue_btn.setEnabled(True)
        self.continue_btn.setStyleSheet(""""
            font-size: 18px; 
            padding: 10px 20px;
            background-color: #4CAF50;
            color: white;
                                        """
        )
    
    def go_to_main(self):
        #Signal the main window to initialize and start the main page
        self.parent_window.start_main_page()

class MainPage(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent_window = parent
        self.cap = None
        self.face_mesh = None
        self.timer = None
        
        # State management
        self.current_state = States.CALIBRATING
        self.last_mode_switch_time = 0
        self.cooldown_end_time = 0
        self.face_lost_time = None
        self.max_face_loss_time = 2.0
        
        # Blink detection
        self.eye_closed = False
        self.last_blink_time = 0
        self.blink_count = 0
        self.blink_start_time = 0
        self.eye_aspect_ratio_threshold = 0.2
        self.rapid_blink_threshold = 0.5
        self.blink_count_threshold = 2
        
        # Landmark indices
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.LEFT_BROW = [70, 63, 105, 66, 107]
        self.RIGHT_BROW = [300, 293, 334, 296, 336]
        self.MOUTH = [61, 291, 0, 17]  # Left/right corners, top/bottom
        
        # Tracking variables
        self.prev_nose_x, self.prev_nose_y = None, None
        self.default_eyebrow_pos = None
        self.default_mouth_pos = None
        self.init_readings = []
        self.num_calibration_frames = 300
        
        self.setup_ui()

    def setup_ui(self):
        self.layout = QHBoxLayout()
        
        # Video display
        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setScaledContents(True)
        self.video_label.setFixedSize(800, 800)
        self.layout.addWidget(self.video_label)
        
        # Info panel
        self.info_panel = QVBoxLayout()
        
        self.state_label = QLabel("CALIBRATING...")
        self.state_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        
        self.status_label = QLabel("Please maintain a neutral face...")
        self.status_label.setStyleSheet("font-size: 16px;")
        
        # Mode indicators
        self.scroll_indicator = QLabel("🟢 SCROLL MODE")
        self.scroll_indicator.setStyleSheet("font-size: 16px; color: gray;")
        
        self.pointer_indicator = QLabel("🔴 POINTER MODE")
        self.pointer_indicator.setStyleSheet("font-size: 16px; color: gray;")
        
        self.cooldown_indicator = QLabel("🟡 COOLDOWN")
        self.cooldown_indicator.setStyleSheet("font-size: 16px; color: gray;")
        
        # Add to layout
        self.info_panel.addWidget(self.state_label)
        self.info_panel.addWidget(self.status_label)
        self.info_panel.addStretch()
        self.info_panel.addWidget(self.scroll_indicator)
        self.info_panel.addWidget(self.pointer_indicator)
        self.info_panel.addWidget(self.cooldown_indicator)
        self.info_panel.addStretch()
        
        self.layout.addLayout(self.info_panel)
        self.setLayout(self.layout)
        
        self.update_ui_indicators()

    def update_ui_indicators(self):
        #Update the mode indicators based on current state
        if self.current_state == States.CALIBRATING:
            self.scroll_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.pointer_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.cooldown_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.state_label.setText("CALIBRATING...")
        elif self.current_state == States.SCROLL:
            self.scroll_indicator.setStyleSheet("font-size: 16px; color: green;")
            self.pointer_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.cooldown_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.state_label.setText("SCROLL MODE")
        elif self.current_state == States.POINTER:
            self.scroll_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.pointer_indicator.setStyleSheet("font-size: 16px; color: red;")
            self.cooldown_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.state_label.setText("POINTER MODE")
        elif self.current_state == States.COOLDOWN:
            remaining = max(0, self.cooldown_end_time - time.time())
            self.scroll_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.pointer_indicator.setStyleSheet("font-size: 16px; color: gray;")
            self.cooldown_indicator.setStyleSheet("font-size: 16px; color: yellow;")
            self.state_label.setText(f"COOLDOWN ({remaining:.1f}s)")

    def init_camera(self):
        #Initialize camera and face mesh (only called after Continue is clicked)
        self.cap = cv2.VideoCapture(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(20)

        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def update_frame(self):
        if not self.cap or not self.face_mesh:
            return

        success, frame = self.cap.read()
        if not success:
            self.status_label.setText("Camera error")
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            self.handle_face_loss()
            self.display_frame(frame)
            return
            
        self.handle_face_detected()
        face_landmarks = results.multi_face_landmarks[0]
        
        # Draw landmarks based on mode
        if self.current_state != States.COOLDOWN:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
        
        # Process based on current state
        if self.current_state == States.CALIBRATING:
            self.process_calibration(face_landmarks)
        elif self.current_state == States.SCROLL:
            self.process_scroll_mode(face_landmarks)
        elif self.current_state == States.POINTER:
            self.process_pointer_mode(face_landmarks, frame)
        elif self.current_state == States.COOLDOWN:
            self.process_cooldown()
            
        self.display_frame(frame)

    def process_calibration(self, landmarks):
        #Handle initial calibration phase
        # Get landmarks
        left_brow = landmarks.landmark[70].y
        right_brow = landmarks.landmark[300].y
        mouth_left = landmarks.landmark[61]
        mouth_right = landmarks.landmark[291]
        mouth_width = abs(mouth_right.x - mouth_left.x)
        
        # Collect calibration data
        self.init_readings.append((left_brow, right_brow, mouth_width))
        progress = len(self.init_readings)
        
        self.status_label.setText(f"Calibrating... {progress}/{self.num_calibration_frames}")
        
        # Check if calibration is complete
        if progress >= self.num_calibration_frames:
            # Calculate averages
            avg_left, avg_right, avg_mouth = zip(*self.init_readings)
            self.default_eyebrow_pos = (sum(avg_left)/self.num_calibration_frames, 
                                       sum(avg_right)/self.num_calibration_frames)
            self.default_mouth_pos = sum(avg_mouth)/self.num_calibration_frames
            
            # Transition to scroll mode
            self.transition_to(States.SCROLL)
            self.status_label.setText("Ready! Use facial gestures to control")

    def process_scroll_mode(self, landmarks):
        #Handle scroll mode with eyebrow and mouth detection
        # Get landmarks
        left_brow = landmarks.landmark[70].y
        right_brow = landmarks.landmark[300].y
        mouth_left = landmarks.landmark[61]
        mouth_right = landmarks.landmark[291]
        mouth_width = abs(mouth_right.x - mouth_left.x)
        
        # Calculate differences from default positions
        left_diff = left_brow - self.default_eyebrow_pos[0]
        right_diff = right_brow - self.default_eyebrow_pos[1]
        mouth_diff = mouth_width - self.default_mouth_pos

        # Scroll up/down with eyebrows
        print("LEFT", left_diff)
        print("RIGHT", right_diff)
        if left_diff < -0.01:  # Left eyebrow raised
            pyautogui.scroll(1)
            self.status_label.setText("Scrolling Up")
        elif right_diff < -0.01:  # Right eyebrow raised
            pyautogui.scroll(-1)
            self.status_label.setText("Scrolling Down")
            
        # Click with mouth
       # print("HEERE IS THE FRATEOHTWOTET", mouth_diff)


    
        if mouth_diff > 0.02:  # Mouth open wide
            pyautogui.click()
            self.status_label.setText("Left Click")
        elif mouth_diff < -0.01:  # Mouth pucker
            pyautogui.rightClick()
            self.status_label.setText("Right Click")
            
        # Check for rapid blinking to switch to pointer mode
        self.check_blink_gesture(landmarks)

    def process_pointer_mode(self, landmarks, frame):
        #Handle pointer mode with nose tracking
        # Get nose coordinates
        nose_tip = landmarks.landmark[1]
        nose_x, nose_y = nose_tip.x, nose_tip.y
        
        # Calculate mouse movement
        if self.prev_nose_x is not None and self.prev_nose_y is not None:
            dx = nose_x - self.prev_nose_x
            dy = nose_y - self.prev_nose_y
            
            # Scale to screen size
            screen_width, screen_height = pyautogui.size()
            dx_pixels = int(dx * screen_width * 2)  # Sensitivity multiplier
            dy_pixels = int(dy * screen_height * 2)
            
            pyautogui.moveRel(dx_pixels, dy_pixels)
            self.status_label.setText(f"Moving cursor ({dx_pixels}, {dy_pixels})")
        
        self.prev_nose_x, self.prev_nose_y = nose_x, nose_y
        
        # Check for rapid blinking to return to scroll mode
        if self.check_blink_gesture(landmarks):
            self.transition_to(States.COOLDOWN)

    def process_cooldown(self):
        #Handle cooldown period between modes
        remaining = max(0, self.cooldown_end_time - time.time())
        self.status_label.setText(f"Resetting... ({remaining:.1f}s)")
        
        if time.time() >= self.cooldown_end_time:
            self.transition_to(States.SCROLL)

    def check_blink_gesture(self, landmarks):
        #Check for rapid blinking pattern and handle mode transitions
        left_ear = self.calculate_eye_aspect_ratio(landmarks.landmark, self.LEFT_EYE)
        right_ear = self.calculate_eye_aspect_ratio(landmarks.landmark, self.RIGHT_EYE)
        ear = (left_ear + right_ear) / 2.0
        
        if ear < self.eye_aspect_ratio_threshold:
            if not self.eye_closed:
                self.eye_closed = True
                current_time = time.time()
                
                if current_time - self.last_blink_time > self.rapid_blink_threshold:
                    self.blink_count = 1
                    self.blink_start_time = current_time
                else:
                    self.blink_count += 1
                    
                self.last_blink_time = current_time
                
                # Handle mode transitions based on blink count
                if self.blink_count >= self.blink_count_threshold:
                    if current_time - self.blink_start_time < 1.5:
                        if self.current_state == States.SCROLL:
                            self.transition_to(States.POINTER)
                        elif self.current_state == States.POINTER:
                            self.transition_to(States.COOLDOWN)
                        return True
        else:
            self.eye_closed = False
        
        return False

    def calculate_eye_aspect_ratio(self, landmarks, eye_indices):
        #Calculate eye aspect ratio for blink detection
        p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]
        d1 = ((p2.x - p6.x)**2 + (p2.y - p6.y)**2)**0.5
        d2 = ((p3.x - p5.x)**2 + (p3.y - p5.y)**2)**0.5
        d3 = ((p1.x - p4.x)**2 + (p1.y - p4.y)**2)**0.5
        return (d1 + d2) / (2.0 * d3)

    def handle_face_loss(self):
        #Handle when face is not detected
        if self.current_state == States.POINTER:
            if not self.face_lost_time:
                self.face_lost_time = time.time()
            elif time.time() - self.face_lost_time > self.max_face_loss_time:
                self.transition_to(States.SCROLL)
        self.status_label.setText("Face not detected")

    def handle_face_detected(self):
        #Reset face tracking variables when face is detected
        self.face_lost_time = None

    def transition_to(self, new_state):
        #Handle state transitions
        if self.current_state == States.CALIBRATING and new_state == States.SCROLL:
            self.status_label.setText("Ready! Use facial gestures to control")
        elif self.current_state == States.POINTER and new_state == States.COOLDOWN:
            self.cooldown_end_time = time.time() + 1.5  # 1.5 second cooldown
            self.prev_nose_x = self.prev_nose_y = None  # Reset nose tracking
            
        self.current_state = new_state
        self.update_ui_indicators()
        self.blink_count = 0  # Reset blink counter after mode switch

    def display_frame(self, frame):
        #Display the processed frame
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_BGR888)
        self.video_label.setPixmap(QPixmap.fromImage(q_img))

    def closeEvent(self, event):
        #Cleanup resources on close
        if self.cap:
            self.cap.release()
        if self.face_mesh:
            self.face_mesh.close()
        if self.timer:
            self.timer.stop()
        event.accept()

class SettingsPage(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent_window = parent
        layout = QVBoxLayout()
        title = QLabel("Settings")
        title.setStyleSheet("font-size: 24px; font-weight: bold;")
        layout.addWidget(title)
        
        layout.addWidget(QLabel("Adjust sensitivity and other settings here"))
        
        self.setLayout(layout)

class HelpPage(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent_window = parent
        layout = QVBoxLayout()
        title = QLabel("Help")
        title.setStyleSheet("font-size: 24px; font-weight: bold;")
        layout.addWidget(title)
        
        help_text = QLabel(
            "Help Guide:\n\n"
            "SCROLL MODE:\n"
            "- Raise LEFT eyebrow: Scroll up\n"
            "- Raise RIGHT eyebrow: Scroll down\n"
            "- Open mouth wide: Left click\n"
            "- Pucker lips: Right click\n"
            "- Rapid blink twice: Switch to POINTER mode\n\n"
            "POINTER MODE:\n"
            "- Move head to control cursor\n"
            "- Rapid blink twice: Return to SCROLL mode\n\n"
            "General Tips:\n"
            "- Maintain good lighting\n"
            "- Keep face centered in frame\n"
            "- Make deliberate movements"
        )
        help_text.setStyleSheet("font-size: 16px;")
        layout.addWidget(help_text)
        
        self.setLayout(layout)

def check_camera_permission():
    #Check camera permission before showing UI
    # Try to open camera
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        cap.release()
        return True
    else:
        # On macOS, we might need to reset permissions
        if platform.system() == 'Darwin':
            os.system('tccutil reset Camera')
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                cap.release()
                return True
        return False

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Show splash screen while checking permissions
    splash_pix = QPixmap(400, 300)
    splash_pix.fill(Qt.white)
    splash = QSplashScreen(splash_pix)
    splash.show()
    splash.showMessage("Checking camera permissions...", Qt.AlignBottom | Qt.AlignCenter, Qt.black)
    app.processEvents()
    
    # Check camera permission
    if not check_camera_permission():
        splash.close()
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Critical)
        msg.setText("Camera Permission Required")
        msg.setInformativeText("Please grant camera permissions in System Settings to use this application.")
        msg.setWindowTitle("Permission Error")
        msg.exec_()
        sys.exit(1)
    
    # If we get here, permissions are good - show main UI
    splash.close()
    window = MainWindow()
    window.show_ui()
    sys.exit(app.exec_())
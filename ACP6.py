import cv2
import mediapipe as mp
import numpy as np
import time
from datetime import datetime
import os

class GesturePhotoApp:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Filter settings
        self.current_filter = "none"
        self.filters = ["none", "grayscale", "sepia", "negative", "blur"]
        self.filter_names = ["No Filter", "Grayscale", "Sepia", "Negative", "Blur"]
        self.filter_index = 0
        
        # Photo capture settings
        self.capture_count = 0
        self.last_capture_time = 0
        self.capture_cooldown = 2  # seconds
        
        # Gesture tracking
        self.gesture_cooldown = 0
        self.cooldown_frames = 10
        self.last_gesture = None
        
        # Create photos directory
        self.photos_dir = "captured_photos"
        os.makedirs(self.photos_dir, exist_ok=True)
        
        # UI Settings
        self.window_name = "Gesture Photo App"
        
    def detect_hand_landmarks(self, frame):
        """Detect hand landmarks using MediaPipe"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        return results
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)
    
    def is_thumb_touching_finger(self, landmarks, finger_tip_idx):
        """Check if thumb tip is touching a specific finger tip"""
        thumb_tip = landmarks.landmark[4]  # Thumb tip
        finger_tip = landmarks.landmark[finger_tip_idx]
        
        distance = self.calculate_distance(thumb_tip, finger_tip)
        return distance < 0.05  # Threshold for touch detection
    
    def get_finger_gesture(self, landmarks):
        """
        Determine gesture based on thumb-finger touch
        Returns: (gesture_name, finger_index)
        """
        # Finger tip indices
        finger_mapping = {
            "index": 8,
            "middle": 12,
            "ring": 16,
            "pinky": 20
        }
        
        # Check for thumb touching each finger
        for finger_name, tip_idx in finger_mapping.items():
            if self.is_thumb_touching_finger(landmarks, tip_idx):
                return finger_name, tip_idx
        
        return None, None
    
    def get_finger_status(self, landmarks):
        """Get status of all fingers (extended/bent)"""
        fingers = []
        
        # Thumb (check horizontal distance)
        thumb_tip = landmarks.landmark[4]
        thumb_mcp = landmarks.landmark[2]
        thumb_extended = abs(thumb_tip.x - thumb_mcp.x) > 0.05
        fingers.append(thumb_extended)
        
        # Other fingers (check vertical position)
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        
        for tip, pip in zip(finger_tips, finger_pips):
            if landmarks.landmark[tip].y < landmarks.landmark[pip].y:
                fingers.append(True)  # Extended
            else:
                fingers.append(False)  # Bent
        
        return fingers
    
    def apply_filter(self, frame):
        """Apply selected filter to the frame"""
        if self.current_filter == "none":
            return frame
        elif self.current_filter == "grayscale":
            return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        elif self.current_filter == "sepia":
            return self.apply_sepia(frame)
        elif self.current_filter == "negative":
            return cv2.bitwise_not(frame)
        elif self.current_filter == "blur":
            return cv2.GaussianBlur(frame, (21, 21), 0)
        return frame
    
    def apply_sepia(self, frame):
        """Apply sepia filter"""
        sepia_filter = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ])
        sepia_frame = cv2.transform(frame, sepia_filter)
        return np.clip(sepia_frame, 0, 255).astype(np.uint8)
    
    def capture_photo(self, frame):
        """Capture and save the current frame with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.photos_dir}/photo_{timestamp}_filter_{self.current_filter}.jpg"
        cv2.imwrite(filename, frame)
        self.capture_count += 1
        print(f"📸 Photo captured: {filename}")
        return filename
    
    def switch_filter(self, direction="next"):
        """Switch to next or previous filter"""
        if direction == "next":
            self.filter_index = (self.filter_index + 1) % len(self.filters)
        elif direction == "previous":
            self.filter_index = (self.filter_index - 1) % len(self.filters)
        
        self.current_filter = self.filters[self.filter_index]
        print(f"🎨 Filter changed to: {self.filter_names[self.filter_index]}")
    
    def draw_hand_landmarks(self, frame, landmarks):
        """Draw hand landmarks on the frame"""
        self.mp_draw.draw_landmarks(
            frame, 
            landmarks, 
            self.mp_hands.HAND_CONNECTIONS
        )
    
    def draw_ui(self, frame):
        """Draw user interface elements"""
        h, w = frame.shape[:2]
        
        # Top bar with filter info
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        
        # Filter name
        filter_text = f"Filter: {self.filter_names[self.filter_index]}"
        cv2.putText(frame, filter_text, (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Photo count
        photo_text = f"Photos: {self.capture_count}"
        cv2.putText(frame, photo_text, (w - 150, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Gesture instructions
        instructions = [
            "🤏 Thumb + Index = Capture Photo",
            "🤏 Thumb + Middle = Next Filter",
            "🤏 Thumb + Ring = Previous Filter"
        ]
        
        y_pos = h - 100
        for instruction in instructions:
            cv2.rectangle(frame, (0, y_pos - 25), (w, y_pos + 5), (0, 0, 0), -1)
            cv2.putText(frame, instruction, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 30
        
        # Current gesture indicator
        if self.last_gesture:
            cv2.putText(frame, f"Gesture: {self.last_gesture}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    def handle_gesture(self, gesture_name, landmarks, frame):
        """Handle detected gesture"""
        current_time = time.time()
        
        if gesture_name == "index":
            # Capture photo with cooldown
            if current_time - self.last_capture_time > self.capture_cooldown:
                filtered_frame = self.apply_filter(frame)
                self.capture_photo(filtered_frame)
                self.last_capture_time = current_time
                self.last_gesture = "📸 Capture"
                cv2.putText(frame, "📸 PHOTO CAPTURED!", (50, 130),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                return True
            else:
                cv2.putText(frame, "⏳ Cooldown...", (50, 130),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                
        elif gesture_name == "middle":
            # Next filter
            self.switch_filter("next")
            self.last_gesture = "➡️ Next Filter"
            cv2.putText(frame, "➡️ NEXT FILTER", (50, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
            return True
            
        elif gesture_name == "ring":
            # Previous filter
            self.switch_filter("previous")
            self.last_gesture = "⬅️ Previous Filter"
            cv2.putText(frame, "⬅️ PREVIOUS FILTER", (50, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
            return True
            
        elif gesture_name == "pinky":
            # Reset to no filter
            self.filter_index = 0
            self.current_filter = "none"
            self.last_gesture = "🔄 Reset"
            cv2.putText(frame, "🔄 FILTER RESET", (50, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
            return True
        
        return False
    
    def run(self):
        """Main loop for gesture photo app"""
        print("=" * 50)
        print("📸 GESTURE PHOTO APP")
        print("=" * 50)
        print("Gestures:")
        print("  🤏 Thumb + Index = Capture Photo")
        print("  🤏 Thumb + Middle = Next Filter")
        print("  🤏 Thumb + Ring = Previous Filter")
        print("  🤏 Thumb + Pinky = Reset Filter")
        print("Press 'q' to quit")
        print("=" * 50)
        
        try:
            while True:
                success, frame = self.cap.read()
                if not success:
                    print("Failed to capture frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                original_frame = frame.copy()
                
                # Detect hand landmarks
                results = self.detect_hand_landmarks(frame)
                
                # Process if hand detected
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks
                        self.draw_hand_landmarks(frame, hand_landmarks)
                        
                        # Get thumb-finger gesture
                        gesture_name, finger_tip = self.get_finger_gesture(hand_landmarks)
                        
                        if gesture_name and self.gesture_cooldown == 0:
                            # Handle the gesture
                            self.handle_gesture(gesture_name, hand_landmarks, frame)
                            self.gesture_cooldown = self.cooldown_frames
                        elif self.gesture_cooldown > 0:
                            self.gesture_cooldown -= 1
                        else:
                            self.last_gesture = "No Gesture"
                
                # Apply filter to the frame
                filtered_frame = self.apply_filter(frame)
                
                # Draw UI
                self.draw_ui(filtered_frame)
                
                # Show FPS
                cv2.putText(filtered_frame, "Press 'q' to quit", (10, filtered_frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display the frame
                cv2.imshow(self.window_name, filtered_frame)
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):  # Manual capture
                    self.capture_photo(filtered_frame)
                    
        except KeyboardInterrupt:
            print("\nProgram interrupted by user")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        print(f"📸 Total photos captured: {self.capture_count}")
        print("Application closed")

def main():
    # Create and run the app
    app = GesturePhotoApp()
    app.run()

if __name__ == "__main__":
    main()
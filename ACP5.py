import cv2
import mediapipe as mp
import pyautogui
import numpy as np

class GestureScrollController:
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
        
        # Scroll settings
        self.scroll_speed = 30
        self.last_gesture = None
        self.gesture_cooldown = 0
        self.cooldown_frames = 5
        
        # Finger landmarks
        self.TIP = 8
        self.PIP = 6
        self.MCP = 5
        
        # UI Settings
        self.window_name = "Gesture Scroll Control"
        
    def detect_hand_landmarks(self, frame):
        """Detect hand landmarks using MediaPipe"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        return results
    
    def is_open_palm(self, landmarks):
        """Check if hand is in open palm position"""
        # Get finger tips and bases
        fingers = [
            (8, 6),   # Index finger
            (12, 10), # Middle finger
            (16, 14), # Ring finger
            (20, 18)  # Pinky finger
        ]
        
        # Check if all fingers are extended
        extended_fingers = 0
        for tip, pip in fingers:
            if landmarks.landmark[tip].y < landmarks.landmark[pip].y:
                extended_fingers += 1
        
        # Also check thumb (extended if tip is far from base)
        thumb_tip = landmarks.landmark[4]
        thumb_mcp = landmarks.landmark[2]
        thumb_extended = abs(thumb_tip.x - thumb_mcp.x) > 0.1
        
        # Open palm if 4 fingers extended and thumb extended
        return extended_fingers >= 3 and thumb_extended
    
    def is_closed_fist(self, landmarks):
        """Check if hand is in closed fist position"""
        # Get finger tips and PIP joints
        fingers = [
            (8, 6),   # Index finger
            (12, 10), # Middle finger
            (16, 14), # Ring finger
            (20, 18)  # Pinky finger
        ]
        
        # Check if all fingers are bent
        bent_fingers = 0
        for tip, pip in fingers:
            if landmarks.landmark[tip].y > landmarks.landmark[pip].y:
                bent_fingers += 1
        
        # Also check thumb (bent if tip is close to base)
        thumb_tip = landmarks.landmark[4]
        thumb_mcp = landmarks.landmark[2]
        thumb_bent = abs(thumb_tip.x - thumb_mcp.x) < 0.08
        
        # Fist if 3+ fingers bent and thumb bent
        return bent_fingers >= 3 and thumb_bent
    
    def get_gesture(self, landmarks):
        """Determine the current gesture"""
        if self.is_open_palm(landmarks):
            return "scroll_up"
        elif self.is_closed_fist(landmarks):
            return "scroll_down"
        return None
    
    def perform_scroll(self, gesture, frame):
        """Perform scrolling based on gesture"""
        if gesture == "scroll_up":
            pyautogui.scroll(self.scroll_speed)
            cv2.putText(frame, "SCROLLING UP", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            return True
        elif gesture == "scroll_down":
            pyautogui.scroll(-self.scroll_speed)
            cv2.putText(frame, "SCROLLING DOWN", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return True
        return False
    
    def draw_hand_landmarks(self, frame, landmarks):
        """Draw hand landmarks on the frame"""
        self.mp_draw.draw_landmarks(
            frame, 
            landmarks, 
            self.mp_hands.HAND_CONNECTIONS
        )
    
    def draw_gesture_instructions(self, frame):
        """Display gesture instructions on the frame"""
        instructions = [
            "GESTURE CONTROLS:",
            "Open Palm = Scroll Up",
            "Closed Fist = Scroll Down"
        ]
        y_pos = frame.shape[0] - 80
        for instruction in instructions:
            cv2.putText(frame, instruction, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 25
    
    def run(self):
        """Main loop for gesture control"""
        print("Gesture Scroll Controller Starting...")
        print("Controls:")
        print("  - Open Palm: Scroll Up")
        print("  - Closed Fist: Scroll Down")
        print("Press 'q' to quit")
        
        try:
            while True:
                success, frame = self.cap.read()
                if not success:
                    print("Failed to capture frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect hand landmarks
                results = self.detect_hand_landmarks(frame)
                
                # Process if hand detected
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks
                        self.draw_hand_landmarks(frame, hand_landmarks)
                        
                        # Get gesture
                        gesture = self.get_gesture(hand_landmarks)
                        
                        # Perform scrolling with cooldown
                        if self.gesture_cooldown == 0:
                            if gesture == "scroll_up":
                                self.perform_scroll("scroll_up", frame)
                                self.gesture_cooldown = self.cooldown_frames
                            elif gesture == "scroll_down":
                                self.perform_scroll("scroll_down", frame)
                                self.gesture_cooldown = self.cooldown_frames
                            elif gesture is None:
                                cv2.putText(frame, "NEUTRAL", (50, 50),
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                        else:
                            self.gesture_cooldown -= 1
                else:
                    cv2.putText(frame, "NO HAND DETECTED", (50, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Draw instructions
                self.draw_gesture_instructions(frame)
                
                # Show FPS
                cv2.putText(frame, "Press 'q' to quit", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display the frame
                cv2.imshow(self.window_name, frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nProgram interrupted by user")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        print("Application closed")

def main():
    # Reduce pyautogui fail-safe (optional)
    pyautogui.FAILSAFE = False
    
    # Create and run the controller
    controller = GestureScrollController()
    controller.run()

if __name__ == "__main__":
    main()
    
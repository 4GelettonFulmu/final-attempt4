#!/usr/bin/env python3
"""
Interactive Webcam Ripple Effect
Detects hand movements and creates directional ripple effects that distort the camera feed.
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque


class RippleEffect:
    """Manages ripple physics simulation and rendering"""

    def __init__(self, width, height, damping=0.98, propagation=0.5):
        """
        Initialize ripple effect simulation

        Args:
            width: Width of the simulation grid
            height: Height of the simulation grid
            damping: Damping factor for wave decay (0-1)
            propagation: Wave propagation speed (0-1)
        """
        self.width = width
        self.height = height
        self.damping = damping
        self.propagation = propagation

        # Two buffers for wave simulation (current and previous state)
        self.current = np.zeros((height, width), dtype=np.float32)
        self.previous = np.zeros((height, width), dtype=np.float32)

    def add_ripple(self, x, y, intensity=1.0, direction=None):
        """
        Add a ripple at the specified position

        Args:
            x, y: Position of the ripple center
            intensity: Strength of the ripple
            direction: Optional (dx, dy) tuple for directional ripples
        """
        x, y = int(x), int(y)

        if direction is not None:
            # Create directional ripple
            dx, dy = direction
            # Normalize direction
            mag = np.sqrt(dx*dx + dy*dy)
            if mag > 0:
                dx, dy = dx/mag, dy/mag

            # Create elliptical ripple pattern based on direction
            for i in range(-20, 21):
                for j in range(-20, 21):
                    nx, ny = x + i, y + j
                    if 0 <= nx < self.width and 0 <= ny < self.height:
                        # Calculate distance along and perpendicular to direction
                        dist_parallel = i * dx + j * dy
                        dist_perp = abs(i * dy - j * dx)

                        # Elliptical shape (elongated in movement direction)
                        dist = np.sqrt((dist_parallel/2)**2 + dist_perp**2)

                        if dist < 20:
                            wave = intensity * np.cos(dist * 0.3) * np.exp(-dist * 0.1)
                            self.current[ny, nx] += wave
        else:
            # Create circular ripple
            for i in range(-20, 21):
                for j in range(-20, 21):
                    nx, ny = x + i, y + j
                    if 0 <= nx < self.width and 0 <= ny < self.height:
                        dist = np.sqrt(i*i + j*j)
                        if dist < 20:
                            wave = intensity * np.cos(dist * 0.3) * np.exp(-dist * 0.1)
                            self.current[ny, nx] += wave

    def update(self):
        """Update ripple simulation using wave equation"""
        # Wave equation: new = 2*current - previous + laplacian(current) * propagation
        # Laplacian approximation using convolution
        kernel = np.array([[0, 1, 0],
                          [1, -4, 1],
                          [0, 1, 0]], dtype=np.float32)

        laplacian = cv2.filter2D(self.current, -1, kernel)

        new_state = (2 * self.current - self.previous +
                     laplacian * self.propagation) * self.damping

        self.previous = self.current.copy()
        self.current = new_state

        # Clamp values to prevent overflow
        self.current = np.clip(self.current, -5, 5)

    def get_displacement_map(self):
        """
        Get displacement map for image distortion

        Returns:
            Tuple of (dx, dy) displacement arrays
        """
        # Calculate gradients for displacement
        gradient_x = cv2.Sobel(self.current, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(self.current, cv2.CV_32F, 0, 1, ksize=3)

        # Scale displacement based on wave amplitude
        scale = 15.0
        dx = gradient_x * scale
        dy = gradient_y * scale

        return dx, dy


class HandTracker:
    """Tracks hand positions and movements using MediaPipe"""

    def __init__(self, max_hands=2, detection_confidence=0.7, tracking_confidence=0.5):
        """
        Initialize hand tracker

        Args:
            max_hands: Maximum number of hands to track
            detection_confidence: Minimum confidence for hand detection
            tracking_confidence: Minimum confidence for hand tracking
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        # Store hand positions for movement tracking
        self.hand_history = {}
        self.history_length = 5

    def process(self, image):
        """
        Process image and detect hands

        Args:
            image: BGR image from webcam

        Returns:
            List of hand data dictionaries
        """
        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)

        hands_data = []

        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get palm center (average of wrist and middle finger base)
                wrist = hand_landmarks.landmark[0]
                middle_base = hand_landmarks.landmark[9]

                palm_x = (wrist.x + middle_base.x) / 2
                palm_y = (wrist.y + middle_base.y) / 2

                # Store position history
                if hand_idx not in self.hand_history:
                    self.hand_history[hand_idx] = deque(maxlen=self.history_length)

                self.hand_history[hand_idx].append((palm_x, palm_y))

                # Calculate movement vector
                movement = (0, 0)
                if len(self.hand_history[hand_idx]) >= 2:
                    current_pos = self.hand_history[hand_idx][-1]
                    prev_pos = self.hand_history[hand_idx][-2]
                    movement = (
                        current_pos[0] - prev_pos[0],
                        current_pos[1] - prev_pos[1]
                    )

                hands_data.append({
                    'palm_x': palm_x,
                    'palm_y': palm_y,
                    'movement': movement,
                    'landmarks': hand_landmarks
                })

        return hands_data


class WebcamRippleApp:
    """Main application class"""

    def __init__(self):
        """Initialize the webcam ripple application"""
        self.cap = cv2.VideoCapture(0)

        # Get webcam resolution
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Webcam resolution: {self.width}x{self.height}")

        # Initialize ripple effect (use smaller resolution for performance)
        self.ripple_width = self.width // 2
        self.ripple_height = self.height // 2
        self.ripple = RippleEffect(self.ripple_width, self.ripple_height)

        # Initialize hand tracker
        self.hand_tracker = HandTracker(max_hands=2)

        # Movement threshold for ripple generation
        self.movement_threshold = 0.01

    def apply_distortion(self, image, dx, dy):
        """
        Apply displacement-based distortion to image

        Args:
            image: Input image
            dx, dy: Displacement maps

        Returns:
            Distorted image
        """
        h, w = image.shape[:2]

        # Resize displacement maps to match image size
        dx_full = cv2.resize(dx, (w, h), interpolation=cv2.INTER_LINEAR)
        dy_full = cv2.resize(dy, (w, h), interpolation=cv2.INTER_LINEAR)

        # Create coordinate maps
        x, y = np.meshgrid(np.arange(w), np.arange(h))

        # Apply displacement
        map_x = (x + dx_full).astype(np.float32)
        map_y = (y + dy_full).astype(np.float32)

        # Remap image
        distorted = cv2.remap(image, map_x, map_y,
                             cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)

        return distorted

    def run(self):
        """Main application loop"""
        print("\n=== Webcam Ripple Effect ===")
        print("Move your hands in front of the camera to create ripples!")
        print("- Horizontal movements create horizontal ripples")
        print("- Vertical movements create vertical ripples")
        print("- Diagonal movements create directional ripples")
        print("Press 'q' to quit\n")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Detect hands
            hands_data = self.hand_tracker.process(frame)

            # Generate ripples based on hand movements
            for hand in hands_data:
                palm_x = int(hand['palm_x'] * self.ripple_width)
                palm_y = int(hand['palm_y'] * self.ripple_height)

                movement = hand['movement']
                movement_magnitude = np.sqrt(movement[0]**2 + movement[1]**2)

                # Only create ripples if there's significant movement
                if movement_magnitude > self.movement_threshold:
                    # Scale movement to ripple coordinates
                    direction = (
                        movement[0] * self.ripple_width,
                        movement[1] * self.ripple_height
                    )

                    intensity = min(movement_magnitude * 50, 2.0)
                    self.ripple.add_ripple(palm_x, palm_y,
                                          intensity=intensity,
                                          direction=direction)

                    # Draw hand position indicator
                    display_x = int(hand['palm_x'] * self.width)
                    display_y = int(hand['palm_y'] * self.height)
                    cv2.circle(frame, (display_x, display_y), 10,
                              (0, 255, 255), 2)

                    # Draw movement vector
                    vec_end_x = int(display_x + movement[0] * 500)
                    vec_end_y = int(display_y + movement[1] * 500)
                    cv2.arrowedLine(frame, (display_x, display_y),
                                   (vec_end_x, vec_end_y),
                                   (0, 255, 0), 2)

            # Update ripple simulation
            self.ripple.update()

            # Get displacement map
            dx, dy = self.ripple.get_displacement_map()

            # Apply distortion to frame
            distorted_frame = self.apply_distortion(frame, dx, dy)

            # Visualize ripple strength (optional overlay)
            ripple_vis = np.abs(self.ripple.current)
            ripple_vis = (ripple_vis / ripple_vis.max() * 255).astype(np.uint8) if ripple_vis.max() > 0 else ripple_vis.astype(np.uint8)
            ripple_vis = cv2.applyColorMap(ripple_vis, cv2.COLORMAP_JET)
            ripple_vis = cv2.resize(ripple_vis, (self.width, self.height))

            # Blend ripple visualization with distorted frame
            alpha = 0.3
            overlay = cv2.addWeighted(distorted_frame, 1-alpha, ripple_vis, alpha, 0)

            # Add instructions text
            cv2.putText(overlay, "Move hands to create ripples (Press 'q' to quit)",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Display result
            cv2.imshow('Webcam Ripple Effect', overlay)

            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        print("Application closed.")


def main():
    """Main entry point"""
    try:
        app = WebcamRippleApp()
        app.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

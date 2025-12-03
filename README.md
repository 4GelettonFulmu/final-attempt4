# Webcam Ripple Effect

An interactive Python application that creates beautiful ripple effects on your webcam feed based on hand movements. The program uses computer vision to track your hands and generates realistic water-like ripples that distort the camera image in real-time.

## Features

- **Real-time Hand Tracking**: Uses MediaPipe to detect and track up to 2 hands simultaneously
- **Physics-Based Ripple Simulation**: Implements wave equation for realistic ripple propagation
- **Image Distortion**: Applies displacement mapping to distort the webcam feed based on ripples
- **Directional Ripples**: Movement direction affects ripple patterns:
  - Horizontal movements create horizontal ripples
  - Vertical movements create vertical ripples
  - Diagonal movements create directional wave patterns
- **Visual Feedback**: Shows hand positions and movement vectors with overlay visualization

## Requirements

- Python 3.7 or higher
- Webcam/Camera device
- Dependencies listed in `requirements.txt`:
  - OpenCV (opencv-python)
  - MediaPipe
  - NumPy

## Installation

1. Clone this repository or download the files

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the program:
```bash
python webcam_ripple.py
```

Or make it executable and run directly:
```bash
chmod +x webcam_ripple.py
./webcam_ripple.py
```

## Controls

- **Move your hands** in front of the camera to create ripples
- **Different movement directions** create different ripple patterns:
  - Move horizontally for horizontal waves
  - Move vertically for vertical waves
  - Move diagonally for directional ripples
- **Press 'q'** to quit the application

## How It Works

### Hand Tracking
The application uses Google's MediaPipe Hands library to detect and track hand landmarks in real-time. It calculates the palm center position and tracks movement over time.

### Ripple Physics
Ripples are simulated using the 2D wave equation:
- Each hand movement creates a disturbance in a 2D wave field
- The wave propagates outward with realistic damping
- Movement direction influences the ripple shape (elliptical vs circular)

### Image Distortion
The ripple simulation generates displacement maps that are applied to the webcam feed:
- Gradient calculations create displacement vectors
- The image is remapped using these vectors to create the distortion effect
- The result is a transparent, water-like ripple that reflects and distorts the surrounding image

## Technical Details

### Classes

- **RippleEffect**: Manages the wave simulation and displacement map generation
  - Uses double-buffering for wave state
  - Implements directional ripple generation
  - Applies damping and propagation factors

- **HandTracker**: Handles hand detection and movement tracking
  - Maintains position history for each detected hand
  - Calculates movement vectors for ripple direction
  - Uses MediaPipe Hands with configurable confidence thresholds

- **WebcamRippleApp**: Main application controller
  - Manages webcam capture
  - Coordinates hand tracking and ripple generation
  - Applies distortion effects and renders the final output

## Performance Notes

- The ripple simulation runs at half the webcam resolution for better performance
- Displacement maps are scaled to match the full video resolution
- Typical performance: 30+ FPS on modern hardware with a 720p webcam

## Troubleshooting

**Camera not detected:**
- Ensure your webcam is properly connected
- Check camera permissions on your system
- Try changing the camera index in the code: `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

**Low FPS/Performance issues:**
- Reduce webcam resolution in your camera settings
- Adjust the `ripple_width` and `ripple_height` scaling factors (line 273-274)
- Close other applications using the camera

**Hand detection not working:**
- Ensure good lighting conditions
- Keep hands clearly visible against the background
- Adjust `detection_confidence` and `tracking_confidence` parameters if needed

## Customization

You can customize various parameters in the code:

- **Ripple damping** (line 268): Controls how quickly ripples fade (0-1)
- **Ripple propagation** (line 268): Controls wave speed (0-1)
- **Displacement scale** (line 123): Controls distortion intensity
- **Movement threshold** (line 282): Minimum movement to trigger ripples
- **Max hands** (line 276): Number of hands to track (1-2)

## License

This project is open source and available under the MIT License.

## Acknowledgments

- MediaPipe by Google for hand tracking
- OpenCV for computer vision and image processing

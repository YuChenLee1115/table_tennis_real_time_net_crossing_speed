# AGENTS.md

This file provides project guidance to Codex when working with code in this repository.

## Project Overview

This Python application reads webcam or video frames, detects and tracks a table-tennis ball, estimates speed, and writes statistics and charts. `main.py` is the command-line entry point and constructs `TableTennisTracker` from `src/core/tracker.py`.

### Implemented Capabilities

- **Ball Detection**: Three-frame differencing and contour scoring
- **Speed Calculation**: Perspective correction, windowed estimates, and a valid-range check
- **Trajectory Management**: Prediction, interpolation, and continuity tracking
- **Concurrency**: A background frame-reader thread and a worker pool used by selected image operations

## Core Architecture

The system follows a modular architecture with clear separation of concerns:

### TableTennisTracker (src/core/tracker.py)
The main orchestrator that coordinates all components:
- Manages the main processing loop and state
- Integrates frame reading, detection, tracking, and visualization
- Handles session management and output generation
- Collects and manages speed data across net crossings

### Configuration System (src/core/config.py + config/default.json)
Dataclass-based configuration with JSON loading:
- `CameraConfig`: Camera/video input parameters
- `DetectionConfig`: Ball detection and FMO (Fast Moving Object) parameters
- `TrackingConfig`: Speed calculation and net crossing detection
- `VisualizationConfig`: Display colors and rendering options
- `IOConfig`: Data export and file handling

### Detection Pipeline
Two-stage ball detection:
1. **FMODetector** (src/detection/fmo_detector.py): Creates motion masks from the intersection of the last two frame differences, followed by morphological operations
2. **BallDetector** (src/detection/ball_detector.py): Extracts ball candidates from motion masks, scores them based on area/circularity/trajectory consistency

### Tracking & Speed Calculation
- **PerspectiveCorrector** (src/utils/perspective.py): Handles perspective transformation for accurate distance measurements
- **SpeedCalculator** (src/tracking/speed_calculator.py): Calculates ball speeds using perspective-corrected positions and timestamps
- **CrossingDetector** (src/tracking/crossing_detector.py): Detects when balls cross the net centerline

### Event System (src/core/events.py)
Dataclass-based event handling with structured data:
- `BallPosition`: Position data with timestamps
- `BallDetectionEvent`: Ball detection with metadata
- `CrossingEvent`: Net crossing events with speed data
- `EventManager`: Circular buffer for event history

### Data Export (src/io/data_exporter.py)
Asynchronous data export system:
- Generates matplotlib charts of speed data
- Exports CSV and TXT files with speed statistics
- Handles both real-time and video file output paths

## Common Commands

### Setup and Dependencies
```bash
pip install -r requirements.txt
```

### Running the Application
```bash
# Real-time with webcam
python main.py

# Process video file
# Replace this placeholder with an existing readable video file.
python main.py --video path/to/video.mp4

# Debug mode with verbose output
python main.py --debug

# Custom camera/detection parameters
python main.py --fps 60 --width 1280 --height 720 --count 20 --timeout 0.2
```

### Standalone Diagnostics

`test_improvements.py` is an executable diagnostic script with its own `main()` function. It is not an automated test suite. Run it only after the dependencies from `requirements.txt` are installed in the active environment.

```bash
python test_improvements.py
```

### Automated Tests

`tests/` holds a pytest suite that feeds synthetic frames through the pipeline. It needs no camera, display, or recorded clip. `pytest` is not listed in `requirements.txt`; install it separately and run the suite from this directory:

```bash
python -m pytest tests
```

### Code Quality (if tools are installed)
```bash
# Code style checking
flake8 src/ --max-line-length=100

# Type checking
mypy src/
```

## Key Implementation Details

### ROI (Region of Interest) System
The system uses configurable ROI ratios to focus detection on the table area:
- `roi_start_ratio`/`roi_end_ratio`: Horizontal boundaries (default: 40%-60% of frame width)
- `roi_bottom_ratio`: Vertical boundary (default: 85% of frame height)

### Speed Calculation Process
1. Ball positions are tracked in global frame coordinates and carry the time of their frame: the capture time for a camera, the position in the file for a video
2. PerspectiveCorrector gives the centimetres per pixel for a row of the frame, from the configured near and far widths
3. SpeedCalculator computes velocities between consecutive positions
4. Net crossing events trigger speed recording when balls cross the center zone

### Session Management
The tracker maintains session state:
- `is_counting_active`: Whether the system is collecting speed data
- `count_session_id`: Current session identifier
- `collected_net_speeds`/`collected_relative_times`: Speed data for current session
- `output_generated_for_session`: Prevents duplicate output generation

### Configuration Customization
- `config/default.json` exists, while `main.py` obtains a configuration object through `create_default_config()` and then applies command-line values.
- Use `python main.py --help` as the source of truth for supported command-line overrides.
- Do not claim a local configuration file is supported unless the loading code is added and verified.

## Generated Output Files

Successful runs can generate output in two modes; these paths are runtime output, not required source files:
- **Real-time mode**: Creates timestamped directories in `real_time_output/`
- **Video file mode**: Saves output alongside the source video file, with the prefix `<video name>_session<id>_<timestamp>`

Output includes:
- `*_chart.png`: Line chart of speed over relative time
- `*_data.csv`: Speed data in CSV format
- `*_data.txt`: Human-readable speed statistics

## Development Notes

### Performance Optimizations
- **OpenCV settings**: `PerformanceOptimizer` calls `cv2.setUseOptimized(True)` and attempts to set the OpenCV thread count with `cv2.setNumThreads(...)`.
- **Worker pool**: `PerformanceOptimizer` creates a `ThreadPoolExecutor` and uses it for selected chunked image operations.
- **Frame reader**: `FrameReader` reads frames on a background daemon thread and records the time of each frame. It requests the AVFoundation capture API on macOS and lets OpenCV choose elsewhere.
- **Hardware boundary**: The source does not actively select a hardware acceleration backend. Do not infer hardware execution from platform-detection flags or comments.

### Detection Pipeline
- **Multi-Frame Analysis**: Intersects the two differences of the last three frames, so only the ball position in the middle frame remains
- **Adaptive Thresholding**: Dynamically adjusts detection sensitivity based on lighting conditions
- **Multi-Criteria Scoring**: Ball candidates evaluated on area, circularity, solidity, trajectory consistency
- **Quality Assessment**: Real-time detection quality scoring based on multiple factors

### Trajectory Management
- **Trajectory Prediction**: Short-term trajectory prediction to handle temporary detection loss; an empty motion mask never yields a detection
- **Outlier Detection**: Statistical outlier filtering of trajectory points by speed
- **Interpolation**: Interpolation for missing trajectory segments
- **Smoothing**: A weighted moving average, used only to draw the trajectory; speed and prediction use the measured points
- **Continuity Management**: Automatic trajectory recovery after interruptions, and a reset once the detection timeout has passed

### Speed Calculation
- **Multi-Window Analysis**: Speed calculation using multiple trajectory window sizes
- **Perspective Integration**: Perspective correction using segmented path integration
- **Confidence Scoring**: Speed estimates include confidence ratings based on multiple factors
- **Adaptive Filtering**: Dynamic smoothing factors based on speed variability
- **Range Check**: Speeds outside 0.5 to 200 km/h are discarded

### Debugging and Monitoring
- **Runtime Statistics**: Performance metrics exposed by components
- **Real-time Quality Metrics**: Live assessment of detection quality and system performance
- **Debug Mode**: Verbose logging with trajectory prediction and quality information
- **Performance Profiling**: Built-in performance analysis tools for optimization verification

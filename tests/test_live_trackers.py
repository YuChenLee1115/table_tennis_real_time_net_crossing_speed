"""Tests for the three live trackers with synthetic frames: no camera, no display."""
import importlib.util
import os
import queue
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1280, 720, 60.0
BALL_Y = 300


def load_module(name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


v16 = load_module("real_time_v16")
optimized = load_module("optimized_tracker")
gui_app = load_module("pingpong_gui_app")

CLI_TRACKERS = [
    pytest.param(v16, v16.PingPongSpeedTracker, id="v16"),
    pytest.param(optimized, optimized.OptimizedPingPongSpeedTracker, id="optimized"),
]
ALL_TRACKERS = CLI_TRACKERS + [pytest.param(gui_app, gui_app.Core_PingPongSpeedTracker, id="gui")]


class FakeCapture:
    """In-memory replacement for cv2.VideoCapture."""
    frames = []
    fps = FPS
    on_read = staticmethod(lambda index: None)

    def __init__(self, source, backend=None):
        self.backend = backend
        self.index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_WIDTH: WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT: HEIGHT}[prop]

    def set(self, prop, value):
        return True

    def read(self):
        self.on_read(self.index)
        if self.index >= len(self.frames):
            return False, None
        self.index += 1
        return True, self.frames[self.index - 1].copy()

    def release(self):
        pass


class FakeClock:
    """Stands in for the time module of a tracker module."""
    def __init__(self):
        self.now = 1000.0

    def as_module(self):
        return SimpleNamespace(monotonic=lambda: self.now, time=lambda: self.now,
                               perf_counter=time.perf_counter, sleep=time.sleep)


@pytest.fixture
def capture(monkeypatch):
    """A FakeCapture subclass that is private to one test."""
    fake = type("Capture", (FakeCapture,), {})
    monkeypatch.setattr(cv2, "VideoCapture", fake)
    return fake


@pytest.fixture
def window(monkeypatch):
    """Replace the window functions that headless OpenCV lacks; no key is pressed."""
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: -1)


def blank():
    return np.full((HEIGHT, WIDTH, 3), 40, np.uint8)


def rally_clip(step, passes, start_x=860, hide_at_net=False):
    """Balls flying right to left. The blank lead-in outlasts the cooldown at time 0."""
    frames = [blank()] * 30
    for _ in range(passes):
        x = previous_x = start_x
        while x > 420:
            frame = blank()
            if not (hide_at_net and previous_x >= WIDTH // 2 > x):
                cv2.circle(frame, (x, BALL_Y), 10, (255, 255, 255), -1)
            frames.append(frame)
            previous_x, x = x, x - step
        frames += [blank()] * 30
    return frames


def start_counting(tracker, folder="unused"):
    if isinstance(tracker, gui_app.Core_PingPongSpeedTracker):
        tracker.start_counting("", "", folder)
    else:
        tracker.toggle_counting()


def capture_all(tracker):
    """Run the reader loop to the end of the source in this thread."""
    tracker.reader.frame_queue = queue.Queue()
    tracker.reader.running = True
    tracker.reader._read_frames()


def process_all(tracker, before_frame=lambda index: None):
    index = 0
    while True:
        ok, *frame_and_time = tracker.reader.read()
        if not ok:
            return
        before_frame(index)
        tracker.process_single_frame(*frame_and_time)
        index += 1


def play_video(tracker_class, before_frame=lambda index: None):
    tracker = tracker_class(video_source="clip.avi", use_video_file=True)
    start_counting(tracker)
    capture_all(tracker)
    process_all(tracker, before_frame)
    return tracker


@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_every_rally_is_recorded(module, tracker_class, capture):
    capture.frames = rally_clip(step=40, passes=3)
    assert len(play_video(tracker_class).collected_net_speeds) == 3


@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_crossing_survives_one_frame_without_detection_at_the_net(module, tracker_class, capture):
    capture.frames = rally_clip(step=40, passes=3, hide_at_net=True)
    assert len(play_video(tracker_class).collected_net_speeds) == 3


@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_fast_ball_that_jumps_over_the_center_zone_is_recorded(module, tracker_class, capture):
    # The ball is seen at 705 and then at 565: right of the center zone, then already left of it.
    capture.frames = rally_clip(step=140, passes=3, start_x=985)
    assert len(play_video(tracker_class).collected_net_speeds) == 3


@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_video_results_do_not_depend_on_processing_speed(module, tracker_class, capture, monkeypatch):
    capture.frames = rally_clip(step=20, passes=3)

    def play_with_frame_duration(seconds):
        clock = FakeClock()
        monkeypatch.setattr(module, "time", clock.as_module())
        tracker = play_video(tracker_class, lambda index: setattr(clock, "now", clock.now + seconds))
        return tracker.collected_net_speeds, tracker.collected_relative_times

    fast_machine = play_with_frame_duration(0.002)
    slow_machine = play_with_frame_duration(0.030)
    assert len(fast_machine[0]) == 3
    assert fast_machine == slow_machine


@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_camera_speeds_ignore_a_processing_stall(module, tracker_class, capture, monkeypatch):
    capture.frames = rally_clip(step=45, passes=3)

    def play_with_stall(stall_seconds):
        clock = FakeClock()
        monkeypatch.setattr(module, "time", clock.as_module())
        tracker = tracker_class(video_source=0, use_video_file=False)
        start_counting(tracker)

        def advance_capture_clock(index):
            clock.now = 1000.0 + index / FPS

        capture.on_read = staticmethod(advance_capture_clock)
        capture_all(tracker)

        # Processing keeps up with the camera, except for one stall while the ball is in the ROI.
        # Afterwards it drains the queue at 5 ms per frame.
        clock.now = 1000.0

        def advance_processing_clock(index):
            clock.now = max(clock.now + 0.005, 1000.0 + index / FPS)
            if index == 34:
                clock.now += stall_seconds

        process_all(tracker, advance_processing_clock)
        return tracker.collected_net_speeds

    steady = play_with_stall(0.0)
    assert len(steady) == 3
    assert play_with_stall(0.06) == steady


@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_candidate_next_to_the_last_position_wins(module, tracker_class, capture):
    tracker = tracker_class(video_source="clip.avi", use_video_file=True)
    tracker.trajectory.append((700, 100, 1.0))
    near = {"position_roi": (690 - tracker.roi_start_x, 100), "circularity": 0.80, "area": 300}
    far = {"position_roi": (700 - tracker.roi_start_x, 369), "circularity": 0.82, "area": 300}
    assert tracker._select_best_ball_candidate([far, near]) is near


@pytest.mark.parametrize("frame_counter", [1, 2])
@pytest.mark.parametrize("module, tracker_class", ALL_TRACKERS)
def test_ball_contour_is_visible_on_every_frame(module, tracker_class, capture, frame_counter):
    tracker = tracker_class(video_source="clip.avi", use_video_file=True)
    frame = blank()
    roi = frame[tracker.roi_top_y:tracker.roi_bottom_y, tracker.roi_start_x:tracker.roi_end_x]
    data_class = getattr(module, "OptimizedFrameData", None) or module.FrameData
    contour = np.array([[[80, 280]], [[120, 280]], [[120, 320]], [[80, 320]]], np.int32)
    frame_data = data_class(frame=frame, roi_sub_frame=roi, ball_position_in_roi=(100, 300),
                            ball_contour_in_roi=contour, frame_counter=frame_counter)
    if module is gui_app:
        gui = gui_app.PingPongGUI.__new__(gui_app.PingPongGUI)
        gui.tracker = tracker
        gui.current_player_id = gui.current_test_mode = ""
        gui.settings_vars = {"max_net_speeds": SimpleNamespace(get=lambda: 30)}
        shown = gui._draw_visualizations(frame, frame_data)
    else:
        shown = tracker._draw_visualizations(frame, frame_data)
    assert tuple(shown[300, tracker.roi_start_x + 80]) == module.CONTOUR_COLOR_BGR


@pytest.mark.parametrize("module, tracker_class", CLI_TRACKERS)
def test_short_camera_stall_does_not_end_the_session(module, tracker_class, capture, window):
    capture.frames = [blank()] * 20

    def stall_longer_than_the_read_timeout(index):
        if index == 10:
            time.sleep(1.3)

    capture.on_read = staticmethod(stall_longer_than_the_read_timeout)
    tracker = tracker_class(video_source=0)
    tracker.run()
    assert tracker.frame_counter == 20


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("module, tracker_class", CLI_TRACKERS)
def test_session_ends_when_the_reader_thread_dies(module, tracker_class, capture, window, monkeypatch, capsys):
    capture.frames = [blank()] * 20

    def fail(index):
        if index == 3:
            raise RuntimeError("camera driver failed")

    capture.on_read = staticmethod(fail)
    keys = iter([-1] * 6)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys, ord("q")))
    tracker_class(video_source=0).run()
    assert "Camera error or stream ended." in capsys.readouterr().out


@pytest.mark.parametrize("module, tracker_class", CLI_TRACKERS)
def test_video_without_frame_rate_is_rejected(module, tracker_class, capture):
    capture.fps = 0.0
    with pytest.raises(IOError, match="clip.avi"):
        tracker_class(video_source="clip.avi", use_video_file=True)


@pytest.mark.parametrize("platform, backend", [("darwin", cv2.CAP_AVFOUNDATION), ("linux", cv2.CAP_ANY)])
@pytest.mark.parametrize("module, tracker_class", CLI_TRACKERS)
def test_capture_backend_follows_the_platform(module, tracker_class, capture, monkeypatch, platform, backend):
    monkeypatch.setattr(sys, "platform", platform)
    assert tracker_class(video_source=0).reader.cap.backend == backend


@pytest.mark.parametrize("module, tracker_class", CLI_TRACKERS)
def test_failed_output_is_reported(module, tracker_class, capture, monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.touch()
    monkeypatch.setattr(module, "OUTPUT_DATA_FOLDER", str(blocker / "output"))
    tracker = tracker_class(video_source=0)
    start_counting(tracker)
    tracker.collected_net_speeds = [10.0, 12.0]
    tracker.collected_relative_times = [0.0, 1.0]
    tracker.toggle_counting()
    tracker.file_writer_executor.shutdown(wait=True)

    error_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("ERROR")]
    assert len(error_lines) == 1
    assert "session 1" in error_lines[0]
    assert str(blocker / "output") in error_lines[0]


def test_v16_keeps_the_results_of_every_session_on_a_video(capture, tmp_path):
    video = tmp_path / "0515_20250515_162006.mp4"
    tracker = v16.PingPongSpeedTracker(video_source=str(video), use_video_file=True, video_file_path=str(video))
    for speed in (10.0, 20.0):
        start_counting(tracker)
        tracker.collected_net_speeds = [speed]
        tracker.collected_relative_times = [0.0]
        tracker.toggle_counting()
    tracker.file_writer_executor.shutdown(wait=True)

    names = sorted(os.listdir(tmp_path))
    assert len([name for name in names if name.endswith("_data.csv")]) == 2
    assert all(name.startswith("0515_20250515_162006_session") for name in names)

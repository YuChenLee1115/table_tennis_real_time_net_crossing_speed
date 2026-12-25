"""
追蹤流程測試：以合成影像幀驗證偵測、軌跡、速度與穿越記錄
"""

import time

import cv2
import numpy as np
import pytest

from src.core.config import create_default_config
from src.core.events import FrameData
from src.core.tracker import TableTennisTracker
from src.detection.ball_detector import BallDetector
from src.detection.fmo_detector import FMODetector
from src.tracking.speed_calculator import SpeedCalculator
from src.tracking.trajectory_manager import TrajectoryManager
from src.utils.perspective import PerspectiveCorrector
from src.visualization.renderer import Renderer

FPS = 60.0
WIDTH, HEIGHT = 1280, 720
BALL_Y = 300
ROI_START_X, ROI_END_X, ROI_BOTTOM_Y = 512, 768, 612


class FakeCapture:
    """以記憶體中的幀取代 cv2.VideoCapture"""

    frames = []
    stall_before_frame = None

    def __init__(self, *args):
        self.index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: FPS,
            cv2.CAP_PROP_FRAME_WIDTH: WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT: HEIGHT,
        }[prop]

    def set(self, prop, value):
        return True

    def read(self):
        if self.index == self.stall_before_frame:
            time.sleep(1.3)
        if self.index >= len(self.frames):
            return False, None
        self.index += 1
        return True, self.frames[self.index - 1]

    def release(self):
        pass


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(cv2, 'VideoCapture', FakeCapture)
    monkeypatch.setattr(FakeCapture, 'frames', [])
    monkeypatch.setattr(FakeCapture, 'stall_before_frame', None)
    return FakeCapture


@pytest.fixture
def pressed_keys(monkeypatch):
    """取代視窗函式；回傳待按下的按鍵佇列"""
    keys = []
    monkeypatch.setattr(cv2, 'namedWindow', lambda *args: None)
    monkeypatch.setattr(cv2, 'imshow', lambda *args: None)
    monkeypatch.setattr(cv2, 'destroyAllWindows', lambda: None)
    monkeypatch.setattr(cv2, 'waitKey', lambda delay: ord(keys.pop(0)) if keys else -1)
    return keys


def make_frame(ball_x=None):
    frame = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)
    if ball_x is not None:
        cv2.circle(frame, (ball_x, BALL_Y), 9, (255, 255, 255), -1)
    return frame


def make_rallies(step, rallies=5, hide_at_net=False):
    """球由右向左飛越畫面數次，每次之間有 30 個空白幀"""
    frames = [make_frame()] * 30
    for _ in range(rallies):
        previous_x = 860
        for x in range(860, 420, -step):
            hidden = hide_at_net and previous_x >= WIDTH // 2 > x
            frames.append(make_frame(None if hidden else x))
            previous_x = x
        frames += [make_frame()] * 30
    return frames


def make_tracker(use_video_file=True):
    tracker = TableTennisTracker(create_default_config(), 'fake', use_video_file)
    tracker.toggle_counting()
    return tracker


def true_speed_kmh(tracker, step):
    return step * FPS * tracker.perspective_corrector.get_pixel_to_cm_ratio(BALL_Y) * 0.036


def make_mask(*circles):
    mask = np.zeros((ROI_BOTTOM_Y, ROI_END_X - ROI_START_X), np.uint8)
    for x, y, radius in circles:
        cv2.circle(mask, (x, y), radius, 255, -1)
    return mask


def make_ball_detector():
    return BallDetector(create_default_config().detection, ROI_START_X, 0, WIDTH)


def make_speed_calculator():
    config = create_default_config().tracking
    corrector = PerspectiveCorrector(
        config, ROI_BOTTOM_Y, ROI_BOTTOM_Y, ROI_START_X, ROI_END_X, WIDTH
    )
    return SpeedCalculator(config, corrector)


@pytest.mark.parametrize('hide_at_net', [False, True])
@pytest.mark.parametrize('step', [20, 30, 45, 60, 90])
def test_every_rally_is_recorded_with_its_speed(capture, step, hide_at_net):
    tracker = make_tracker()
    for index, frame in enumerate(make_rallies(step, hide_at_net=hide_at_net)):
        tracker.process_frame(frame, (index + 1) / FPS)

    expected = [true_speed_kmh(tracker, step)] * 5
    assert tracker.collected_net_speeds == pytest.approx(expected, rel=0.15)


def test_camera_speed_uses_the_given_frame_time(capture):
    # 處理時間遠短於拍攝間隔，速度仍須由拍攝時間決定
    tracker = make_tracker(use_video_file=False)
    start = time.monotonic()
    for index, frame in enumerate(make_rallies(20, rallies=2)):
        tracker.process_frame(frame, start + index / FPS)

    expected = [true_speed_kmh(tracker, 20)] * 2
    assert tracker.collected_net_speeds == pytest.approx(expected, rel=0.15)


def test_state_is_reset_after_the_ball_disappears(capture):
    tracker = make_tracker()
    for index, frame in enumerate(make_rallies(30, rallies=1)):
        frame_data = tracker.process_frame(frame, (index + 1) / FPS)

    assert tracker.collected_net_speeds
    assert frame_data.current_ball_speed_kmh == 0.0
    assert tracker.trajectory_manager.get_recent_positions() == []


def test_trajectory_is_available_for_drawing(capture):
    tracker = make_tracker()
    drawn = [
        tracker.process_frame(frame, (index + 1) / FPS).trajectory_points_global
        for index, frame in enumerate(make_rallies(20, rallies=1))
    ]
    assert max(len(points) for points in drawn) >= 8


def test_old_trajectory_points_are_filtered_by_frame_time():
    manager = TrajectoryManager()
    for index in range(8):
        manager.add_detection(760 - 20 * index, BALL_Y, 1 + index)
    points = manager.get_trajectory_points(current_timestamp=8.0, max_age_s=2.0)
    assert [point.timestamp for point in points] == [6, 7, 8]


def test_motion_mask_has_no_trail():
    detector = FMODetector(create_default_config().detection)
    for ball_x in range(700, 500, -20):
        detector.preprocess_frame(make_frame(ball_x))
    left, _, width, _ = cv2.boundingRect(detector.detect_motion())
    # 倒數第二幀的球心在 x=540，直徑 19
    assert left + width / 2 == pytest.approx(540, abs=5)
    assert width < 40


def test_no_ball_is_reported_for_empty_masks():
    detector = make_ball_detector()
    for index, x in enumerate((200, 180, 160)):
        assert detector.detect_from_motion_mask(make_mask((x, 300, 12)), index / FPS)
    for index in range(3, 7):
        assert detector.detect_from_motion_mask(make_mask(), index / FPS) is None


def test_motion_blurred_ball_is_detected():
    mask = make_mask()
    cv2.ellipse(mask, (120, 300), (24, 8), 0, 0, 360, 255, -1)
    event = make_ball_detector().detect_from_motion_mask(mask, 0.0)
    assert event is not None
    assert event.position.x_global == ROI_START_X + 120


def test_ball_is_preferred_over_smaller_noise():
    detector = make_ball_detector()
    for index, x in enumerate((180, 160, 140)):
        detector.detect_from_motion_mask(make_mask((x, 300, 12)), index / FPS)
    event = detector.detect_from_motion_mask(make_mask((120, 300, 12), (40, 500, 6)), 3 / FPS)
    assert (event.position.x_roi, event.position.y_roi) == (120, 300)


@pytest.mark.parametrize('decoy_y', [100, 500])
def test_ball_on_its_path_is_preferred_over_an_equal_blob(decoy_y):
    detector = make_ball_detector()
    for index, x in enumerate((180, 160, 140)):
        detector.detect_from_motion_mask(make_mask((x, 300, 12)), index / FPS)
    event = detector.detect_from_motion_mask(
        make_mask((120, 300, 12), (40, decoy_y, 12)), 3 / FPS
    )
    assert (event.position.x_roi, event.position.y_roi) == (120, 300)


def test_recent_positions_keep_the_measured_points():
    manager = TrajectoryManager()
    measured = [760 - 20 * index for index in range(8)]
    for index, x in enumerate(measured):
        manager.add_detection(x, BALL_Y, 1 + index / FPS)
    assert [x for x, _, _ in manager.get_recent_positions(20)] == measured


def test_jitter_is_accepted_and_a_glitch_is_rejected():
    manager = TrajectoryManager()
    x = 800
    for index, step in enumerate([20, 20, 20, 20, 21, 21, 22, 22, 23, 23]):
        x -= step
        assert manager.add_detection(x, BALL_Y, 1 + index / FPS)
    assert not manager.add_detection(x - 400, BALL_Y, 1 + 10 / FPS)


def test_speed_follows_a_real_acceleration():
    calculator = make_speed_calculator()
    ratio = calculator.perspective_corrector.get_pixel_to_cm_ratio(BALL_Y)
    trajectory = []
    x = 0
    for index in range(30):
        x += 20 if index < 8 else 60
        trajectory.append((x, BALL_Y, index / FPS))
        speed = calculator.calculate_speed(trajectory[-20:])
    assert speed == pytest.approx(60 * FPS * ratio * 0.036, rel=0.05)


def test_speed_never_decays_below_zero():
    calculator = make_speed_calculator()
    # 先以變動劇烈的速度把自適應平滑係數推高
    trajectory = []
    x = 0
    for index in range(12):
        x += 20 if index % 6 < 3 else 200
        trajectory.append((x, BALL_Y, index / FPS))
        speed = calculator.calculate_speed(trajectory)
    assert speed > 0

    stationary = [(x, BALL_Y, index / FPS) for index in range(5)]
    for _ in range(4):
        previous, speed = speed, calculator.calculate_speed(stationary)
        assert 0 <= speed < previous


def test_segment_length_does_not_depend_on_earlier_segments():
    short_segment = [(709, BALL_Y, 0.0), (720, BALL_Y, 1 / FPS)]
    expected = make_speed_calculator().calculate_speed(short_segment)

    calculator = make_speed_calculator()
    calculator.calculate_speed([(700, BALL_Y, 0.0), (729, BALL_Y, 1 / FPS)])
    calculator.calculate_speed([])
    assert calculator.calculate_speed(short_segment) == expected


def test_ball_contour_is_drawn_on_the_displayed_frame():
    config = create_default_config().visualization
    renderer = Renderer(config, WIDTH, HEIGHT, ROI_START_X, ROI_END_X, 0, ROI_BOTTOM_Y)
    contour = np.array([[[80, 280]], [[120, 280]], [[120, 320]], [[80, 320]]])
    source = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    shown = renderer.render_frame(
        FrameData(frame=source, ball_position_in_roi=(100, 300),
                  ball_contour_in_roi=contour, frame_counter=1),
        max_net_speeds=30
    )
    assert tuple(shown[280, ROI_START_X + 100]) == config.contour_color_bgr
    assert not source.any()


def test_camera_stall_does_not_end_the_session(capture, pressed_keys):
    capture.frames = [make_frame()] * 20
    capture.stall_before_frame = 10
    tracker = TableTennisTracker(create_default_config(), 0)
    tracker.run()
    assert tracker.frame_counter == 20


def test_quit_key_works_while_the_camera_stalls(capture, pressed_keys):
    capture.frames = [make_frame()] * 20
    capture.stall_before_frame = 0
    pressed_keys.append('q')
    tracker = TableTennisTracker(create_default_config(), 0)
    tracker.run()
    assert tracker.frame_counter == 0
    assert pressed_keys == []


@pytest.mark.filterwarnings('ignore::pytest.PytestUnhandledThreadExceptionWarning')
def test_session_ends_when_the_reader_thread_dies(capture, pressed_keys, monkeypatch, capsys):
    def fail(self):
        raise RuntimeError('camera driver failed')

    monkeypatch.setattr(capture, 'read', fail)
    # 若迴圈未自行結束，第四次讀取逾時後以 q 鍵離開
    keys = iter([-1] * 3)
    monkeypatch.setattr(cv2, 'waitKey', lambda delay: next(keys, ord('q')))
    TableTennisTracker(create_default_config(), 0).run()
    assert 'Camera error or stream ended.' in capsys.readouterr().out


@pytest.mark.parametrize('ending', ['end_of_stream', 'quit', 'interrupt'])
def test_pending_speeds_are_exported_once_at_the_end(capture, pressed_keys, monkeypatch, ending):
    capture.frames = [make_frame()] * 5
    tracker = make_tracker()
    tracker.collected_net_speeds.append(12.0)
    tracker.collected_relative_times.append(0.0)
    exported = []
    monkeypatch.setattr(
        tracker.data_exporter, 'export_async', lambda speeds, *args: exported.append(list(speeds))
    )
    if ending == 'quit':
        pressed_keys.append('q')
    elif ending == 'interrupt':
        def interrupt(delay):
            raise KeyboardInterrupt
        monkeypatch.setattr(cv2, 'waitKey', interrupt)
    tracker.run()
    assert exported == [[12.0]]

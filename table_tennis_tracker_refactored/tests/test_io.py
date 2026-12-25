"""
輸入輸出測試：影像讀取的時間戳與後端、數據輸出的檔名與錯誤回報
"""

import csv
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.config import CameraConfig, IOConfig
from src.io import frame_reader
from src.io.data_exporter import DataExporter
from src.io.frame_reader import FrameReader


class FakeCapture:
    """每次讀取花費 1/50 秒（假時鐘）的影像來源"""

    fps = 50.0
    now = 100.0
    opened_with = None

    def __init__(self, *args):
        FakeCapture.opened_with = args
        self.remaining = 5

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
        }[prop]

    def set(self, prop, value):
        return True

    def read(self):
        if self.remaining == 0:
            return False, None
        self.remaining -= 1
        FakeCapture.now += 1 / 50
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(cv2, 'VideoCapture', FakeCapture)
    monkeypatch.setattr(FakeCapture, 'now', 100.0)
    monkeypatch.setattr(
        frame_reader, 'time',
        SimpleNamespace(monotonic=lambda: FakeCapture.now, sleep=time.sleep)
    )
    return FakeCapture


def read_frame_times(use_video_file):
    reader = FrameReader('fake', CameraConfig(), IOConfig(), use_video_file)
    reader.start()
    # 所有幀都先進入隊列，之後才被讀取
    reader.thread.join(timeout=5)
    results = [reader.read() for _ in range(6)]
    reader.stop()
    assert [ok for ok, _, _ in results] == [True] * 5 + [False]
    return [frame_time for ok, _, frame_time in results if ok]


def test_camera_frames_carry_their_capture_time(capture):
    expected = [100.02, 100.04, 100.06, 100.08, 100.10]
    assert read_frame_times(use_video_file=False) == pytest.approx(expected)


def test_video_frames_carry_their_position_in_the_file(capture):
    expected = [0.02, 0.04, 0.06, 0.08, 0.10]
    assert read_frame_times(use_video_file=True) == pytest.approx(expected)


@pytest.mark.parametrize('platform, backend', [
    ('darwin', cv2.CAP_AVFOUNDATION),
    ('linux', cv2.CAP_ANY),
    ('win32', cv2.CAP_ANY),
])
def test_capture_backend_depends_on_the_platform(capture, monkeypatch, platform, backend):
    monkeypatch.setattr('sys.platform', platform)
    FrameReader('fake', CameraConfig(), IOConfig(), True)
    assert capture.opened_with == ('fake', backend)


def test_video_file_can_be_opened(tmp_path):
    path = str(tmp_path / 'clip.avi')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 30.0, (64, 48))
    writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    reader = FrameReader(path, CameraConfig(), IOConfig(), True)
    assert reader.get_properties() == (30.0, 64, 48)
    reader.stop()


def test_video_file_without_fps_is_rejected(capture, monkeypatch):
    monkeypatch.setattr(capture, 'fps', 0.0)
    with pytest.raises(ValueError, match=r'0\.0.*broken\.mp4'):
        FrameReader('broken.mp4', CameraConfig(), IOConfig(), True)


def test_camera_without_fps_uses_the_target_fps(capture, monkeypatch):
    monkeypatch.setattr(capture, 'fps', 0.0)
    reader = FrameReader(0, CameraConfig(target_fps=120), IOConfig())
    assert reader.get_properties()[0] == 120


def export(video_path, session_id=1, speeds=(10.0, 20.0), times=(0.0, 1.5)):
    exporter = DataExporter(IOConfig())
    exporter.export_async(speeds, times, session_id, True, str(video_path))
    exporter.shutdown()


def test_export_failure_is_reported(tmp_path, capsys):
    video_path = tmp_path / 'missing' / 'clip.mp4'
    export(video_path, session_id=7)
    output = capsys.readouterr().out
    assert 'session 7' in output
    assert str(video_path) in output
    assert 'FileNotFoundError' in output


def test_each_video_and_session_keeps_its_own_files(tmp_path):
    export(tmp_path / '0515_20250515_162552.mp4', session_id=1)
    export(tmp_path / '0515_20250515_162552.mp4', session_id=2)
    export(tmp_path / '0515_20250515_170001.mp4', session_id=1)
    for suffix in ('_chart.png', '_data.txt', '_data.csv'):
        assert len(list(tmp_path.glob(f'*{suffix}'))) == 3


def test_csv_contains_speeds_and_statistics(tmp_path):
    export(tmp_path / 'clip.mp4', session_id=3)
    csv_path, = tmp_path.glob('clip_session3_*_data.csv')
    prefix = csv_path.name.removesuffix('_data.csv')
    with open(csv_path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    assert rows[1:3] == [['3', prefix, '1', '0.00', '10.0'], ['3', prefix, '2', '1.50', '20.0']]
    assert rows[5:] == [
        ['Total Points', '2'],
        ['Average Speed (km/h)', '15.0'],
        ['Maximum Speed (km/h)', '20.0'],
        ['Minimum Speed (km/h)', '10.0'],
    ]

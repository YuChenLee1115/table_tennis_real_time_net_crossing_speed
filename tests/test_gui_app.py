"""Tests for the GUI application with fake Tk widgets: no display."""
import csv
import time
import tkinter
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import pytest

from test_live_trackers import blank, capture, gui_app  # noqa: F401


class FakeVar:
    """A Tk variable: number variables raise TclError while the field holds no number."""
    def __init__(self, value=None):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        if self.value == "":
            raise tkinter.TclError("expected number but got \"\"")
        return self.value


class FakeIntVar(FakeVar):
    pass


class FakeDoubleVar(FakeVar):
    pass


class FakeEntry:
    def __init__(self, text=""):
        self.text = text

    def get(self):
        return self.text

    def config(self, **options):
        pass


@pytest.fixture
def gui(monkeypatch, capture, tmp_path):  # noqa: F811
    fake_tk = MagicMock(StringVar=FakeVar, IntVar=FakeIntVar, DoubleVar=FakeDoubleVar, BooleanVar=FakeVar,
                        TclError=tkinter.TclError)
    for name, fake in (("tk", fake_tk), ("ttk", MagicMock()), ("messagebox", MagicMock()),
                       ("FigureCanvasTkAgg", MagicMock()), ("ImageTk", MagicMock())):
        monkeypatch.setattr(gui_app, name, fake)
    capture.frames = [blank()] * 200
    app = gui_app.PingPongGUI()
    app.video_label = MagicMock()
    app.video_label.winfo_height.return_value = app.video_label.winfo_width.return_value = 1
    app.settings_feedback_label = MagicMock()
    app.player_entry, app.mode_entry = FakeEntry(), FakeEntry()
    app.settings_vars["output_folder"].set(str(tmp_path / "output"))
    app.video_source_var.set("file")
    app.video_file_path = "clip.avi"
    yield app
    if app.tracker:
        app.tracker.cleanup()


def count_two_speeds(gui):
    """Start video and counting and record two speeds."""
    gui._start_video()
    gui._start_counting()
    gui.tracker.collected_net_speeds = [10.0, 12.5]
    gui.tracker.collected_relative_times = [0.0, 1.5]


def feedback_texts(gui):
    return [call.kwargs["text"] for call in gui.settings_feedback_label.config.call_args_list]


def wait_for_exports(gui):
    for _, _, future in gui.tracker.export_jobs:
        future.exception(timeout=30)


def test_output_files_need_no_display(monkeypatch, capture, tmp_path):  # noqa: F811
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(tkinter, "Tk", MagicMock(side_effect=AssertionError("opened a Tk window")))
    tracker = gui_app.Core_PingPongSpeedTracker(video_source="clip.avi", use_video_file=True)
    folder = Path(tracker._create_output_files([10.0, 12.5], [0.0, 1.5], 1, "A", "FH", str(tmp_path)))
    assert folder.parent == tmp_path
    assert sorted(path.suffix for path in folder.iterdir()) == [".csv", ".png", ".txt"]
    assert cv2.imread(str(next(folder.glob("*.png")))).shape == (1050, 1800, 3)


def test_data_files_survive_a_chart_failure(monkeypatch, capture, tmp_path):  # noqa: F811
    monkeypatch.setattr(gui_app.Figure, "savefig", MagicMock(side_effect=OSError("disk full")))
    tracker = gui_app.Core_PingPongSpeedTracker(video_source="clip.avi", use_video_file=True)
    with pytest.raises(OSError, match="disk full"):
        tracker._create_output_files([10.0, 12.5], [0.0, 1.5], 1, "A", "FH", str(tmp_path))
    with open(next(tmp_path.glob("*/*.csv")), newline="") as f:
        rows = list(csv.reader(f))
    assert [row[-1] for row in rows[1:3]] == ["10.0", "12.5"]
    assert list(tmp_path.glob("*/*.txt"))


@pytest.mark.parametrize("field", ["target_fps", "max_net_speeds"])
def test_update_loop_survives_an_empty_settings_field(gui, field):
    gui._start_video()
    gui.settings_vars[field].set("")
    gui.root.after.reset_mock()
    deadline = time.monotonic() + 30
    ticks = 0
    while gui.tracker.frame_counter < 3:
        assert time.monotonic() < deadline
        gui._update_display()
        ticks += 1
    assert gui.root.after.call_count == ticks


def test_reader_does_not_block_the_ui_thread(capture):  # noqa: F811
    tracker = gui_app.Core_PingPongSpeedTracker(video_source=0)
    started = time.monotonic()
    ok, *_ = tracker.reader.read()
    assert not ok
    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize("changes", [
    {"roi_start_ratio": 0.6, "roi_end_ratio": 0.4},
    {"roi_end_ratio": 1.2},
    {"roi_bottom_ratio": 0.0},
    {"target_fps": 0},
    {"max_net_speeds": 0},
    {"detection_timeout": 0.0},
    {"table_length_cm": 0.0},
    {"near_width_cm": 0.0, "far_width_cm": 0.0},
    {"frame_width_hint": -1},
    {"min_ball_area": 500, "max_ball_area": 100},
    {"min_ball_circularity": 1.5},
    {"min_ball_circularity": ""},
])
def test_impossible_settings_are_rejected(gui, changes):
    for name, value in changes.items():
        gui.settings_vars[name].set(value)

    gui._apply_settings()
    assert gui_app.messagebox.showerror.call_count == 1
    assert not gui.settings_feedback_label.config.called

    gui._start_video()
    assert gui_app.messagebox.showerror.call_count == 2
    assert gui.tracker is None


def test_default_settings_are_accepted(gui):
    gui._apply_settings()
    gui._start_video()
    assert not gui_app.messagebox.showerror.called
    assert gui.is_running


def test_roi_smaller_than_one_pixel_is_an_error(gui):
    gui.settings_vars["roi_start_ratio"].set(0.4)
    gui.settings_vars["roi_end_ratio"].set(0.4001)
    gui._start_video()
    assert "ROI is empty" in gui_app.messagebox.showerror.call_args.args[1]
    assert not gui.is_running


def test_finished_export_shows_the_real_folder(gui, tmp_path):
    count_two_speeds(gui)
    gui._export_data()
    assert not gui_app.messagebox.showinfo.called

    wait_for_exports(gui)
    gui._update_display()
    folder, = (tmp_path / "output").iterdir()
    assert str(folder) in feedback_texts(gui)[-1]
    assert not gui_app.messagebox.showerror.called


def test_failed_export_shows_an_error_and_no_success(gui, tmp_path):
    count_two_speeds(gui)
    # The folder disappears after counting has started, and a file takes its place.
    (tmp_path / "output").rmdir()
    (tmp_path / "output").touch()
    gui._stop_counting()
    wait_for_exports(gui)
    gui.root.after.reset_mock()
    gui_app.messagebox.showerror.side_effect = lambda *args: calls_before_dialog.append(gui.root.after.call_count)
    calls_before_dialog = []
    gui._update_display()
    gui._update_display()

    assert gui_app.messagebox.showerror.call_count == 1
    assert str(tmp_path / "output") in gui_app.messagebox.showerror.call_args.args[1]
    assert calls_before_dialog == [1]  # The next tick is scheduled before the dialog blocks
    assert not any("已匯出" in text for text in feedback_texts(gui))


def test_export_failure_is_reported_when_the_video_stops(gui, tmp_path):
    count_two_speeds(gui)
    (tmp_path / "output").rmdir()
    (tmp_path / "output").touch()
    gui._stop_video()
    assert gui_app.messagebox.showerror.call_count == 1
    assert gui.tracker is None


@pytest.mark.parametrize("player, mode", [("A/B", "FH"), ("A", "FH\\BH")])
def test_path_separators_in_names_are_rejected(gui, player, mode):
    count_two_speeds(gui)
    gui._stop_counting()
    gui.player_entry.text, gui.mode_entry.text = player, mode

    gui._start_counting()
    assert gui_app.messagebox.showerror.call_count == 1
    assert not gui.tracker.is_counting_active

    exports_before = len(gui.tracker.export_jobs)
    gui._export_data()
    assert gui_app.messagebox.showerror.call_count == 2
    assert len(gui.tracker.export_jobs) == exports_before


def test_stopping_the_video_clears_the_picture(gui):
    gui._start_video()
    gui.crossing_speed_history.append(10.0)
    gui.crossing_time_history.append(0.0)
    gui._stop_video()
    # Tk ignores image=None and keeps the name of the deleted picture
    assert gui.video_label.configure.call_args.kwargs["image"] == ""
    assert not gui.crossing_speed_history

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import TestCase

_MISSING = object()


def _make_module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _build_gui_stubs(captured: dict[str, str | None]) -> dict[str, types.ModuleType]:
    def _input_text(*args: Any, **kwargs: Any) -> None:
        if kwargs.get("key") == "model_path":
            captured["model_path"] = kwargs.get("default_text")
        return None

    class _FakeElement:
        def update(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _FakeWindow:
        @staticmethod
        def get_screen_size() -> tuple[int, int]:
            return (1920, 1080)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._reads = 0

        def element_list(self) -> list[Any]:
            return []

        def __getitem__(self, key: Any) -> _FakeElement:
            return _FakeElement()

        def read(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
            self._reads += 1
            if self._reads == 1:
                return (
                    "__TIMEOUT__",
                    {
                        "config_path": "",
                        "input_device": "",
                        "output_device": "",
                        "auto_predict_f0": False,
                        "input_path": "",
                        "output_path": "",
                    },
                )
            return ("__CLOSED__", {})

        def close(self) -> None:
            pass

    class _FakePool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    def _noop(*args: Any, **kwargs: Any) -> None:
        return None

    sg = _make_module(
        "PySimpleGUI",
        WIN_CLOSED="__CLOSED__",
        EVENT_TIMEOUT="__TIMEOUT__",
        theme_add_new=_noop,
        theme=_noop,
        Text=_noop,
        Push=_noop,
        Stretch=_noop,
        InputText=_input_text,
        FileBrowse=_noop,
        FileSaveAs=_noop,
        FolderBrowse=_noop,
        Combo=_noop,
        Slider=_noop,
        Checkbox=_noop,
        Button=_noop,
        Frame=lambda *args, **kwargs: types.SimpleNamespace(expand_x=False),
        Column=_noop,
        Window=_FakeWindow,
    )
    sd = _make_module(
        "sounddevice",
        _terminate=_noop,
        _initialize=_noop,
        query_devices=lambda: [
            {"name": "mic", "max_input_channels": 1, "max_output_channels": 0, "index": 0},
            {"name": "spk", "max_input_channels": 0, "max_output_channels": 1, "index": 1},
        ],
        query_hostapis=lambda: [{"name": "api", "devices": [0, 1]}],
        default=types.SimpleNamespace(device=(0, 1)),
    )
    sf = _make_module("soundfile", available_formats=lambda: {"WAV": "WAV"})
    torch = _make_module("torch", device=lambda s: s)
    pebble = _make_module("pebble", ProcessFuture=object, ProcessPool=_FakePool)
    utils = _make_module("so_vits_svc_fork.utils", get_optimal_device=lambda: "cpu")

    return {
        "PySimpleGUI": sg,
        "sounddevice": sd,
        "soundfile": sf,
        "torch": torch,
        "pebble": pebble,
        "so_vits_svc_fork.utils": utils,
    }


@contextmanager
def _stubbed_gui():
    captured: dict[str, str | None] = {}
    stubs = _build_gui_stubs(captured)
    pkg = sys.modules.get("so_vits_svc_fork")
    saved_logger_present = "so_vits_svc_fork.logger" in sys.modules
    saved_gui = sys.modules.pop("so_vits_svc_fork.gui", None)
    saved_pkg_attrs = {attr: pkg.__dict__.get(attr, _MISSING) for attr in ("gui", "utils")} if pkg is not None else {}
    saved_stubs: dict[str, types.ModuleType] = {name: sys.modules[name] for name in stubs if name in sys.modules}
    absent_stubs = [name for name in stubs if name not in sys.modules]
    sys.modules.update(stubs)
    if pkg is not None:
        pkg.__dict__["utils"] = stubs["so_vits_svc_fork.utils"]
    try:
        gui = importlib.import_module("so_vits_svc_fork.gui")

        def run(filenames: list[str], create_dir: bool = True) -> tuple[str | None, Path]:
            captured.clear()
            orig_cwd = os.getcwd()
            orig_presets_path = gui.GUI_PRESETS_PATH
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp).resolve()
                logs_dir = tmp_path / "logs" / "44k"
                if create_dir:
                    logs_dir.mkdir(parents=True)
                    for name in filenames:
                        (logs_dir / name).touch()
                try:
                    gui.GUI_PRESETS_PATH = tmp_path / "user_gui_presets.json"
                    os.chdir(tmp_path)
                    gui.main()
                finally:
                    os.chdir(orig_cwd)
                    gui.GUI_PRESETS_PATH = orig_presets_path
                return captured.get("model_path"), logs_dir

        yield run
    finally:
        for name in absent_stubs:
            sys.modules.pop(name, None)
        for name, mod in saved_stubs.items():
            sys.modules[name] = mod
        if saved_gui is None:
            sys.modules.pop("so_vits_svc_fork.gui", None)
        else:
            sys.modules["so_vits_svc_fork.gui"] = saved_gui
        active_pkg = sys.modules.get("so_vits_svc_fork")
        if pkg is None:
            sys.modules.pop("so_vits_svc_fork", None)
            if not saved_logger_present:
                sys.modules.pop("so_vits_svc_fork.logger", None)
        elif active_pkg is not None:
            for attr, val in saved_pkg_attrs.items():
                if val is _MISSING:
                    active_pkg.__dict__.pop(attr, None)
                else:
                    active_pkg.__dict__[attr] = val


class TestGuiDefaultModel(TestCase):
    def test_selects_highest_numeric_checkpoint(self):
        cases = [
            (["G_99.pth", "G_100.pth"], "G_100.pth"),
            (["G_0.pth", "G_2.pth", "G_10.pth", "G_9600.pth", "G_10400.pth"], "G_10400.pth"),
            (["G_99.pth", "G_100.pth", "G_custom.pth", "G_100_backup.pth"], "G_100.pth"),
            (["G_custom.pth"], "G_custom.pth"),
            (["G_bar.pth", "G_foo.pth"], "G_foo.pth"),
        ]
        with _stubbed_gui() as run_gui:
            for filenames, expected_name in cases:
                with self.subTest(filenames=filenames):
                    actual, logs_dir = run_gui(filenames)
                    expected = (logs_dir / expected_name).absolute().as_posix()
                    self.assertEqual(actual, expected)

    def test_empty_and_missing_logs_dir(self):
        with _stubbed_gui() as run_gui:
            for create_dir in (True, False):
                with self.subTest(create_dir=create_dir):
                    actual, _ = run_gui([], create_dir=create_dir)
                    self.assertEqual(actual, "")

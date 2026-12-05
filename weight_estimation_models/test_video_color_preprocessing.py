from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from weight_estimation_models.video_color_preprocessing import (
    VideoGeometry,
    _validate_conversion,
    inspect_video_color,
)


def fake_mp4(
    codec: bytes,
    primaries: int,
    transfer: int,
    matrix: int,
    atom_type: bytes = b"nclx",
) -> bytes:
    if atom_type == b"nclx":
        color_box = struct.pack(
            ">I4s4sHHHB", 19, b"colr", atom_type, primaries, transfer, matrix, 0
        )
    elif atom_type == b"nclc":
        color_box = struct.pack(
            ">I4s4sHHH", 18, b"colr", atom_type, primaries, transfer, matrix
        )
    else:
        raise ValueError(atom_type)
    return b"\x00\x00\x00\x18ftypisom" + codec + b"test" + color_box


class VideoColorPreprocessingTests(unittest.TestCase):
    def inspect_fixture(self, payload: bytes):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "fixture.mp4"
            path.write_bytes(payload)
            return inspect_video_color(path)

    def test_detects_bt2020_hlg_hevc(self) -> None:
        info = self.inspect_fixture(fake_mp4(b"hvc1", 9, 18, 9))
        self.assertEqual(info.codec, "hvc1")
        self.assertTrue(info.is_hlg)
        self.assertFalse(info.is_rec709_sdr)

    def test_detects_rec709_sdr_h264(self) -> None:
        info = self.inspect_fixture(fake_mp4(b"avc1", 1, 1, 1))
        self.assertEqual(info.codec, "avc1")
        self.assertFalse(info.is_hlg)
        self.assertTrue(info.is_rec709_sdr)

    def test_detects_bt2020_hlg_in_legacy_nclc_atom(self) -> None:
        info = self.inspect_fixture(fake_mp4(b"hvc1", 9, 18, 9, b"nclc"))
        self.assertEqual(info.color_atom_type, "nclc")
        self.assertIsNone(info.full_range)
        self.assertTrue(info.is_hlg)
        self.assertFalse(info.is_rec709_sdr)

    def test_geometry_validation_rejects_frame_count_change(self) -> None:
        source = VideoGeometry(30.0, 1920, 1080, 300, 10.0)
        output = VideoGeometry(30.0, 1920, 1080, 299, 299 / 30.0)
        with self.assertRaisesRegex(RuntimeError, "frame count"):
            _validate_conversion(source, output)


if __name__ == "__main__":
    unittest.main()

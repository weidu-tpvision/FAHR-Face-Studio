"""Offline checks for the boundary between FAHR and the optional worker."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile

import gnm_api


class OptionalGNM(unittest.TestCase):
    @patch("gnm_api.status", return_value={"head": True, "landmarks": True})
    @patch("gnm_api.subprocess.run")
    def test_side_upload_limits(self, run, status):
        for mode, count in (("head", 3), ("landmarks", 1)):
            with self.assertRaises(HTTPException) as error:
                gnm_api.infer(mode, UploadFile(BytesIO(b"a")), 0, 0, 20, 20,
                              [UploadFile(BytesIO(b"b")) for _ in range(count)])
            self.assertEqual(error.exception.status_code, 422)
        with patch("gnm_api.MAX_UPLOAD_BYTES", 1), self.assertRaises(HTTPException) as error:
            gnm_api.infer("head", UploadFile(BytesIO(b"a")), 0, 0, 20, 20,
                          [UploadFile(BytesIO(b"bb"))])
        self.assertEqual(error.exception.status_code, 413)
        run.assert_not_called()

    @patch("gnm_api.status", return_value={"head": True})
    @patch("gnm_api.subprocess.run")
    def test_side_files_and_rejection_cleanup(self, run, status):
        def worker(args, **kwargs):
            self.assertEqual(kwargs["env"]["GNM_QUALITY"], "high")
            self.assertEqual([Path(p).read_bytes() for p in [args[3], *args[6:]]],
                             [b"front", b"left", b"right"])
            Path(args[4]).write_text("Photo 2 needs one visible face.")
            return subprocess.CompletedProcess(args, 2)

        run.side_effect = worker
        with self.assertRaises(HTTPException) as error:
            gnm_api.infer("head", UploadFile(BytesIO(b"front")), 0, 0, 20, 20,
                          [UploadFile(BytesIO(b"left")), UploadFile(BytesIO(b"right"))], quality="high")
        self.assertEqual(error.exception.status_code, 422)
        self.assertIn("Photo 2", error.exception.detail)
        self.assertFalse(Path(run.call_args.args[0][3]).parent.exists())
        self.assertFalse(gnm_api.busy.locked())

    @patch("gnm_api.status", return_value={"head": True})
    def test_local_viewer_assets(self, status):
        for name in ("OBJExporter.js", "GLTFExporter.js"):
            self.assertEqual(gnm_api.viewer(name).path,
                             gnm_api.THREE / "examples/jsm/exporters" / name)
        self.assertEqual(gnm_api.viewer("three.module.min.js").path,
                         gnm_api.THREE / "build/three.module.min.js")

    def request(self, width=30):
        return gnm_api.infer("landmarks", UploadFile(BytesIO(b"portrait")), 10, 20, width, 40)

    @patch.dict("os.environ", FAHR_DISABLE_GNM="1")
    @patch("gnm_api.subprocess.run")
    def test_disabled(self, run):
        self.assertFalse(any(gnm_api.status().values()))
        with self.assertRaises(HTTPException) as error:
            self.request()
        self.assertEqual(error.exception.status_code, 503)
        run.assert_not_called()

    @patch("gnm_api.status", return_value={"landmarks": True})
    @patch("gnm_api.subprocess.run")
    def test_invalid_box(self, run, status):
        with self.assertRaises(HTTPException) as error:
            self.request(0)
        self.assertEqual(error.exception.status_code, 422)
        run.assert_not_called()

    @patch("gnm_api.status", return_value={"landmarks": True})
    @patch("gnm_api.subprocess.run")
    def test_cleanup_and_retry(self, run, status):
        def worker(args, **kwargs):
            self.assertEqual(args[2], "landmarks")
            self.assertEqual(kwargs["env"]["GNM_QUALITY"], "fast")
            self.assertEqual(Path(args[3]).read_bytes(), b"portrait")
            self.assertEqual(json.loads(args[5]), [10, 20, 30, 40])
            Path(args[4]).write_bytes(b'{"points":[]}')
            return subprocess.CompletedProcess(args, 0)

        run.side_effect = subprocess.TimeoutExpired("worker", 1800)
        with self.assertRaises(HTTPException) as error:
            self.request()
        self.assertEqual(error.exception.status_code, 504)
        run.side_effect = worker
        self.assertEqual(json.loads(self.request().body), {"points": []})
        for call in run.call_args_list:
            self.assertFalse(Path(call.args[0][3]).parent.exists())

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

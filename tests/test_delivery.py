"""Offline regression checks against the distributed graph, data and HTTP service."""

import base64
import io
import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from retina.common import CODES, ROOT
from retina.inference import Predictor, prepare


class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Predictor()

    def test_all_example_outputs(self):
        for name in CODES:
            data = (ROOT / "docs/examples" / (name.lower() + ".png")).read_bytes()
            result = self.model.predict(data)
            self.assertEqual(list(result["scores"]), list(CODES))
            self.assertAlmostEqual(sum(result["scores"].values()), 1.0)
            self.assertEqual(
                result["prediction"], max(result["scores"], key=result["scores"].get)
            )
            for field in ("input_preview", "activation_overlay"):
                img = Image.open(
                    io.BytesIO(base64.b64decode(result[field].split(",")[1]))
                )
                self.assertEqual(img.size, (64, 64))

    def test_reject_flat_image(self):
        buf = io.BytesIO()
        Image.new("L", (64, 64), 110).save(buf, format="PNG")
        with self.assertRaises(ValueError):
            prepare(buf.getvalue())

    def test_graph_and_static_model_identical(self):
        for name in ("retinal.onnx", "inference.json"):
            self.assertEqual(
                (ROOT / "docs" / name).read_bytes(),
                (ROOT / "artifacts" / name).read_bytes(),
            )
        self.assertEqual(
            (ROOT / "docs/metrics.json").read_bytes(),
            (ROOT / "results/metrics.json").read_bytes(),
        )

    def test_saved_predictions_and_confusion(self):
        import csv

        with (ROOT / "results/test_predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        m = json.loads((ROOT / "results/metrics.json").read_text())
        matrix = np.zeros((4, 4), dtype=int)
        for r in rows:
            pred = max(CODES, key=lambda label: float(r["p_" + label]))
            self.assertEqual(pred, r["prediction"])
            matrix[CODES.index(r["reference"]), CODES.index(pred)] += 1
        self.assertEqual(len(rows), 1000)
        self.assertEqual(matrix.tolist(), m["test"]["confusion"])
        self.assertEqual(matrix.trace() / len(rows), m["test"]["accuracy"])


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cls.url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=ROOT,
        )

        def stop():
            proc.terminate()
            proc.wait(timeout=10)

        cls.addClassCleanup(stop)
        for _ in range(120):
            try:
                with urllib.request.urlopen(cls.url + "/health", timeout=1) as resp:
                    if resp.status == 200:
                        return
            except OSError:
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
        raise RuntimeError("API did not start")

    def post(self, data, mime):
        req = urllib.request.Request(
            self.url + "/api/predict", data=data, headers={"Content-Type": mime}
        )
        return urllib.request.urlopen(req, timeout=10)

    def test_prediction(self):
        with self.post((ROOT / "docs/examples/cnv.png").read_bytes(), "image/png") as r:
            self.assertIn(json.load(r)["prediction"], CODES)
            self.assertEqual(r.headers["Cache-Control"], "no-store")

    def test_reject_bad_inputs(self):
        for mime, expected in (("image/png", 422), ("text/plain", 415)):
            with self.assertRaises(urllib.error.HTTPError) as err:
                self.post(b"example", mime)
            self.assertEqual(err.exception.code, expected)

    def test_open_ui_and_benchmark(self):
        for path in ("/", "/api/benchmark", "/docs", "/retinal.onnx"):
            with urllib.request.urlopen(self.url + path) as r:
                self.assertEqual(r.status, 200)


if __name__ == "__main__":
    unittest.main()

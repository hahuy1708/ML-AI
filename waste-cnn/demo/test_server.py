"""Self-checks for preprocessing, API errors, and one real ONNX prediction."""
import io
import json
import threading
import unittest
from http.client import HTTPConnection

import numpy as np
from PIL import Image

import server


def image_bytes(mode="RGB", fmt="PNG", exif_orientation=None):
    image = Image.new(mode, (24, 16), color=128 if mode == "L" else (80, 120, 160))
    buffer = io.BytesIO()
    kwargs = {}
    if exif_orientation:
        exif = Image.Exif()
        exif[274] = exif_orientation
        kwargs["exif"] = exif
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.DemoHandler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def request(self, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=30)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        result = response.status, response.read(), response.getheader("Content-Type")
        connection.close()
        return result

    def test_preprocess_image_modes_and_exif(self):
        samples = [image_bytes("RGB"), image_bytes("RGBA"), image_bytes("P"),
                   image_bytes("RGB", "JPEG", exif_orientation=6)]
        for raw in samples:
            with self.subTest(size=len(raw)):
                tensor = server.preprocess(raw)
                self.assertEqual(tensor.shape, (1, 3, 224, 224))
                self.assertEqual(tensor.dtype, np.float32)
                self.assertTrue(np.isfinite(tensor).all())

    def test_softmax_large_logits_is_stable(self):
        probabilities = server.softmax(np.array([1000.0, 999.0]))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)

    def test_health_and_static(self):
        status, body, content_type = self.request("GET", "/api/health")
        health = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn("model_ready", health)
        self.assertIn("classes", health)
        self.assertIn("application/json", content_type)
        self.assertEqual(self.request("GET", "/")[0], 200)

    def test_path_traversal_is_not_served(self):
        for path in ("/../server.py", "/%2e%2e/server.py"):
            with self.subTest(path=path):
                self.assertIn(self.request("GET", path)[0], (403, 404))

    def test_bad_and_oversized_posts(self):
        status, body, _ = self.request("POST", "/api/predict", b"not-an-image",
                                       {"Content-Length": "12"})
        self.assertIn(status, (400, 503))
        if status == 400:
            self.assertIn("ảnh", json.loads(body)["error"].lower())
        status, _, _ = self.request("POST", "/api/predict", b"", {
            "Content-Length": str(server.MAX_BYTES + 1)
        })
        self.assertEqual(status, 413)

    def test_real_onnx_prediction_when_present(self):
        if server.SESSION is None:
            self.skipTest("demo/model/model.onnx chưa có")
        status, body, _ = self.request("POST", "/api/predict", image_bytes(),
                                       {"Content-Length": str(len(image_bytes()))})
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn(result["label"], server.CLASSES)
        self.assertAlmostEqual(sum(result["probs"].values()), 1.0, places=5)
        self.assertGreaterEqual(result["latency_ms"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

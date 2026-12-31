"""Small exporter contract tests; no model download required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from onnx import TensorProto, helper
from export_checkpoint import export, verify_output
from graph_receipt import canonicalize, graph_sha256


class ExportTests(unittest.TestCase):
    def test_output_inventory_and_digest_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "sample"
            p.write_bytes(b"model")
            release = {"assets": [{"file": "sample", "bytes": 5,
                                    "sha256": hashlib.sha256(b"model").hexdigest()}]}
            verify_output(root, release)
            p.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                verify_output(root, release)
            p.write_bytes(b"model")
            (root / "extra").touch()
            with self.assertRaisesRegex(ValueError, "inventory differs"):
                verify_output(root, release)

    def test_invalid_official_input_and_existing_output_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "wrong.tflite"
            source.write_bytes(b"wrong")
            target = root / "output"
            with self.assertRaisesRegex(ValueError, "Official model SHA-256 mismatch"):
                export({"glr-edge": source}, target, root)
            self.assertFalse(target.exists())
            target.mkdir()
            with self.assertRaises(FileExistsError):
                export({"glr-edge": source}, target, root)

    def test_converter_labels_are_canonicalized_but_tensor_changes_are_rejected(self):
        def graph(name, value):
            return helper.make_graph(
                [helper.make_node("Add", ["image", name], ["result"], name="add")],
                "test", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1])],
                [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1])],
                [helper.make_tensor(name, TensorProto.FLOAT, [1], [value])],
            )

        qualified = graph("qualified", 1.0)
        with tempfile.TemporaryDirectory() as temp:
            receipt = Path(temp) / "receipt.json"
            receipt.write_text(json.dumps({"initializer_slots": [[0, 1, "qualified"]],
                                           "graph_sha256": graph_sha256(qualified)}))
            fresh = graph("generated", 1.0)
            canonicalize(fresh, receipt)
            self.assertEqual(graph_sha256(fresh), graph_sha256(qualified))
            with self.assertRaisesRegex(ValueError, "graph or weights differ"):
                canonicalize(graph("generated", 2.0), receipt)


if __name__ == "__main__":
    unittest.main()

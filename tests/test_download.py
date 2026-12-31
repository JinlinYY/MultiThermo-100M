"""Check the public data inventories and exercise the downloader without internet access."""

import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from data import download


class DatasetTests(unittest.TestCase):
    def test_published_counts(self):
        inventory = download.selection((1, 2, 3, 4), download.TEMPERATURES)
        self.assertEqual(len(inventory), 176)
        self.assertEqual(sum(int(a["states"]) for a, _ in inventory), 107_647_125)
        paths = set()
        for archive, files in inventory:
            self.assertEqual(len(files), int(archive["files"]))
            self.assertRegex(archive["sha256"], r"^[0-9a-f]{64}$")
            for row in files:
                self.assertNotIn(row["member"], paths)
                paths.add(row["member"])
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(len(paths), 20_555)

    def test_temperature_subset(self):
        choice = download.selection([3], [298.15])
        self.assertEqual([int(a["part"]) for a, _ in choice], [1, 2, 3])
        self.assertEqual(sum(int(a["states"]) for a, _ in choice), 2_136_400)
        for _, files in choice:
            self.assertTrue(all("/T298.15K/order=3/" in item["member"] for item in files))
        binary = download.selection([2], [298.15])
        self.assertEqual(len(binary), 1)
        self.assertEqual(len(binary[0][1]), 24)

    def test_interrupted_archive(self):
        data = b"abcdefg"
        record = {"filename": "test.zip", "sha256": hashlib.sha256(data).hexdigest(), "bytes": 7}
        for status in (200, 206):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                partial = Path(folder) / "test.zip.partial"
                partial.write_bytes(data[:3])
                reply = io.BytesIO(data[3:] if status == 206 else data)
                reply.status = status
                reply.headers = {"Content-Range": "bytes 3-6/7"}
                with patch.object(download, "urlopen", return_value=reply) as request:
                    result = download.fetch(record, Path(folder))
                self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=3-")
                self.assertEqual(result.read_bytes(), data)

    def test_table_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "tables.zip"
            path = Path(folder) / "part.parquet"
            data = b"sample"
            row = {"member": "part.parquet", "bytes": len(data), "sha256": "0" * 64}
            with zipfile.ZipFile(archive, "w") as tables:
                tables.writestr(row["member"], data)
            with self.assertRaises(ValueError):
                download.extract(archive, [(path, row)])
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(folder).glob("*.partial")), [])
            row["sha256"] = hashlib.sha256(data).hexdigest()
            download.extract(archive, [(path, row)])
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(b"other")
            with self.assertRaises(FileExistsError):
                download.extract(archive, [(path, row)])
            self.assertEqual(path.read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()

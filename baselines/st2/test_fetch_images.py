import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FETCH_SCRIPT = REPOSITORY_ROOT / "scripts" / "fetch_images.py"
FETCH_SPEC = importlib.util.spec_from_file_location("fetch_images", FETCH_SCRIPT)
if FETCH_SPEC is None or FETCH_SPEC.loader is None:
    raise RuntimeError("Could not load scripts/fetch_images.py for testing")
FETCH_MODULE = importlib.util.module_from_spec(FETCH_SPEC)
FETCH_SPEC.loader.exec_module(FETCH_MODULE)
expected_image_paths = FETCH_MODULE.expected_image_paths
missing_image_paths = FETCH_MODULE.missing_image_paths


class FetchImagesTests(unittest.TestCase):
    def test_reads_unique_safe_annotation_image_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "annotations.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_name"])
                writer.writeheader()
                writer.writerows(
                    [
                        {"image_name": "Style/painting.jpg"},
                        {"image_name": "Style/painting.jpg"},
                        {"image_name": " Other/another.jpg "},
                    ]
                )

            paths = expected_image_paths(csv_path)

        self.assertEqual(
            paths,
            {Path("Style/painting.jpg"), Path("Other/another.jpg")},
        )

    def test_rejects_paths_that_escape_the_images_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "annotations.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_name"])
                writer.writeheader()
                writer.writerow({"image_name": "../outside.jpg"})

            with self.assertRaisesRegex(ValueError, "Invalid image_name"):
                expected_image_paths(csv_path)

    def test_rejects_windows_absolute_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "annotations.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_name"])
                writer.writeheader()
                writer.writerow({"image_name": "C:\\outside.jpg"})

            with self.assertRaisesRegex(ValueError, "Invalid image_name"):
                expected_image_paths(csv_path)

    def test_reports_only_missing_referenced_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            existing = Path("Style/painting.jpg")
            (root / existing).parent.mkdir(parents=True)
            (root / existing).write_bytes(b"image")

            missing = missing_image_paths(
                root, {existing, Path("Style/missing.jpg")}
            )

        self.assertEqual(missing, {Path("Style/missing.jpg")})


if __name__ == "__main__":
    unittest.main()

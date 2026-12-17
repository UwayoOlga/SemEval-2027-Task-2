"""Fetch task artwork locally from the official benchmark repository.

The artwork is third-party material, so this script does not add it to the
ST2 collaboration repository.
"""

import argparse
import csv
import filecmp
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_PATH = (
    REPOSITORY_ROOT / "annotations" / "artelingo28_train_val.csv"
)
IMAGES_PATH = REPOSITORY_ROOT / "images"
UPSTREAM_URL = "https://github.com/artemotion-28/artemotion-28.git"


def expected_image_paths(annotations_path: Path) -> set[Path]:
    """Return safe relative paths for every image referenced by annotations."""
    with annotations_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "image_name" not in reader.fieldnames:
            raise ValueError("Annotation CSV must contain an image_name column")
        paths = set()
        for row_number, row in enumerate(reader, start=2):
            image_name = (row.get("image_name") or "").strip().replace("\\", "/")
            relative = PurePosixPath(image_name)
            windows_path = PureWindowsPath(image_name)
            if (
                not image_name
                or relative.is_absolute()
                or windows_path.drive
                or windows_path.root
                or ".." in relative.parts
                or not relative.parts
            ):
                raise ValueError(
                    "Invalid image_name at annotation CSV row {}".format(row_number)
                )
            paths.add(Path(*relative.parts))
    return paths


def missing_image_paths(images_root: Path, expected: set[Path]) -> set[Path]:
    return {
        relative_path
        for relative_path in expected
        if not (images_root / relative_path).is_file()
    }


def fetch_images() -> int:
    expected = expected_image_paths(ANNOTATIONS_PATH)
    missing = missing_image_paths(IMAGES_PATH, expected)
    if not missing:
        print(
            "All {} annotation-referenced images are already available at {}."
            .format(len(expected), IMAGES_PATH)
        )
        return 0

    with tempfile.TemporaryDirectory(prefix="artemotion28-images-") as temp_dir:
        upstream_root = Path(temp_dir) / "upstream"
        try:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    UPSTREAM_URL,
                    str(upstream_root),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(upstream_root),
                    "sparse-checkout",
                    "set",
                    "images",
                ],
                check=True,
            )
        except FileNotFoundError as error:
            raise RuntimeError(
                "Git is required to fetch artwork; install Git and retry"
            ) from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                "Could not retrieve artwork from the official upstream repository"
            ) from error

        upstream_images = upstream_root / "images"
        missing_upstream = missing_image_paths(upstream_images, expected)
        if missing_upstream:
            examples = ", ".join(
                sorted(path.as_posix() for path in missing_upstream)[:5]
            )
            raise RuntimeError(
                "Upstream is missing {} referenced image(s), including: {}"
                .format(len(missing_upstream), examples)
            )

        for relative_path in sorted(expected):
            source = upstream_images / relative_path
            destination = IMAGES_PATH / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if not filecmp.cmp(source, destination, shallow=False):
                    raise FileExistsError(
                        "Existing image differs from upstream: {}".format(
                            destination
                        )
                    )
                continue
            shutil.copy2(source, destination)

    remaining = missing_image_paths(IMAGES_PATH, expected)
    if remaining:
        raise RuntimeError(
            "Image fetch did not complete; {} referenced image(s) remain missing"
            .format(len(remaining))
        )
    print(
        "Fetched {} annotation-referenced images to {}. The images are ignored "
        "by Git and were not uploaded to the team repository."
        .format(len(missing), IMAGES_PATH)
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch ST2 artwork from the official benchmark into a local, "
            "Git-ignored images/ folder."
        )
    )
    parser.parse_args()
    try:
        fetch_images()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, "Error: {}\n".format(error))


if __name__ == "__main__":
    main()

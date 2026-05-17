"""tests for tools/dataprep/crop.py and image_io.py"""

from pathlib import Path

import pytest
from PIL import Image

from dataprep.crop import ProcessingResult, crop_center, process_images
from dataprep.image_io import IMAGE_EXTENSIONS, count_images_by_class, discover_images


class TestImageIO:
    def test_image_extensions_frozen(self):
        assert isinstance(IMAGE_EXTENSIONS, frozenset)
        assert ".jpg" in IMAGE_EXTENSIONS
        assert ".jpeg" in IMAGE_EXTENSIONS
        assert ".png" in IMAGE_EXTENSIONS

    def test_discover_images_flat(self, tmp_path):
        img = Image.new("RGB", (10, 10))
        img.save(tmp_path / "a.jpg")
        img.save(tmp_path / "b.png")
        (tmp_path / "c.txt").write_text("not an image")
        result = discover_images(tmp_path)
        assert len(result) == 2
        names = [p.name for p in result]
        assert "a.jpg" in names
        assert "b.png" in names

    def test_discover_images_case_insensitive(self, tmp_path):
        img = Image.new("RGB", (10, 10))
        img.save(tmp_path / "a.JPG")
        img.save(tmp_path / "b.JPEG")
        img.save(tmp_path / "c.PNG")
        result = discover_images(tmp_path)
        assert len(result) == 3

    def test_discover_images_recursive(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        img = Image.new("RGB", (10, 10))
        img.save(tmp_path / "root.jpg")
        img.save(sub / "nested.jpg")

        flat = discover_images(tmp_path, recursive=False)
        assert len(flat) == 1

        recursive = discover_images(tmp_path, recursive=True)
        assert len(recursive) == 2

    def test_discover_images_sorted(self, tmp_path):
        img = Image.new("RGB", (10, 10))
        img.save(tmp_path / "c.jpg")
        img.save(tmp_path / "a.jpg")
        img.save(tmp_path / "b.jpg")
        result = discover_images(tmp_path)
        names = [p.name for p in result]
        assert names == ["a.jpg", "b.jpg", "c.jpg"]

    def test_discover_images_empty_dir(self, tmp_path):
        assert discover_images(tmp_path) == []

    def test_count_images_by_class(self, make_pillow_channel_dir):
        channel = make_pillow_channel_dir("train", {"cat": 3, "dog": 2})
        counts = count_images_by_class(channel)
        assert counts == {"cat": 3, "dog": 2}

    def test_count_images_nonexistent(self, tmp_path):
        counts = count_images_by_class(tmp_path / "nonexistent")
        assert counts == {}


class TestCropCenter:
    def test_basic_crop(self):
        img = Image.new("RGB", (200, 200), color=(255, 0, 0))
        cropped = crop_center(img, 100)
        assert cropped.size == (100, 100)

    def test_crop_position(self):
        img = Image.new("RGB", (200, 200), color=(0, 0, 0))
        # Place a distinctive pixel at center
        img.putpixel((100, 100), (255, 255, 255))
        cropped = crop_center(img, 100)
        # Center of 200x200 is (100,100), with crop_size=100 half_size=50
        # crop box: (50, 50, 150, 150), so (100,100) maps to (50,50) in cropped
        assert cropped.getpixel((50, 50)) == (255, 255, 255)

    def test_crop_exact_size(self):
        img = Image.new("RGB", (100, 100))
        cropped = crop_center(img, 100)
        assert cropped.size == (100, 100)

    def test_crop_too_small(self):
        img = Image.new("RGB", (50, 100))
        with pytest.raises(ValueError, match="smaller than crop size"):
            crop_center(img, 100)

    def test_crop_too_small_height(self):
        img = Image.new("RGB", (100, 50))
        with pytest.raises(ValueError, match="smaller than crop size"):
            crop_center(img, 100)


class TestProcessImages:
    def test_process_full_pipeline(self, make_pillow_channel_dir, tmp_path):
        input_dir = tmp_path / "original"
        input_dir.mkdir()
        # Create train channel with images larger than crop size
        train_dir = input_dir / "train" / "classA"
        train_dir.mkdir(parents=True)
        for i in range(3):
            img = Image.new("RGB", (200, 200), color=(i * 50, 100, 100))
            img.save(train_dir / f"img_{i:04d}.jpg")

        output_dir = tmp_path / "preprocessed"
        result = process_images(input_dir, output_dir, crop_size=100)

        assert result.success_count == 3
        assert result.skip_count == 0
        assert result.error_count == 0
        assert result.errors == []

        # Check output files exist
        for i in range(3):
            out_file = output_dir / "train" / "classA" / f"img_{i:04d}.jpg"
            assert out_file.exists()
            with Image.open(out_file) as img:
                assert img.size == (100, 100)

    def test_process_skips_small_images(self, tmp_path):
        input_dir = tmp_path / "original"
        train_dir = input_dir / "train" / "classA"
        train_dir.mkdir(parents=True)
        img = Image.new("RGB", (50, 50))
        img.save(train_dir / "small.jpg")

        output_dir = tmp_path / "preprocessed"
        result = process_images(input_dir, output_dir, crop_size=100)

        assert result.success_count == 0
        assert result.skip_count == 1
        assert len(result.errors) == 1

    def test_process_missing_input(self, tmp_path):
        result = process_images(tmp_path / "nonexistent", tmp_path / "out")
        assert result.errors == [f"Input directory not found: {tmp_path / 'nonexistent'}"]

    def test_process_skips_missing_channels(self, tmp_path):
        input_dir = tmp_path / "original"
        input_dir.mkdir()
        output_dir = tmp_path / "preprocessed"
        result = process_images(input_dir, output_dir)
        assert result == ProcessingResult()

    def test_process_multiple_channels(self, tmp_path):
        input_dir = tmp_path / "original"
        for channel in ("train", "val"):
            class_dir = input_dir / channel / "classA"
            class_dir.mkdir(parents=True)
            img = Image.new("RGB", (200, 200))
            img.save(class_dir / "img.jpg")

        output_dir = tmp_path / "preprocessed"
        result = process_images(input_dir, output_dir, crop_size=100)
        assert result.success_count == 2

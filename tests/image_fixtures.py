import io
from datetime import datetime, timezone
from typing import Tuple

import piexif
from PIL import Image


def _decimal_to_dms_rational(decimal_val: float) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Converts decimal degrees to piexif rational tuple representation."""
    abs_val = abs(decimal_val)
    degrees = int(abs_val)
    remainder = (abs_val - degrees) * 60.0
    minutes = int(remainder)
    seconds = int(round((remainder - minutes) * 60.0 * 100))
    return ((degrees, 1), (minutes, 1), (seconds, 100))


def build_exif_bytes(
    lat: float = 12.2850,
    lng: float = 76.6350,
    captured_at: datetime = None,
    make: str = "Google",
    model: str = "Pixel 8",
    software: str = "Camera v1.0",
) -> bytes:
    """Constructs binary EXIF segment using piexif."""
    if captured_at is None:
        captured_at = datetime.now(timezone.utc)

    dt_str = captured_at.strftime("%Y:%m:%d %H:%M:%S")
    offset = captured_at.utcoffset()
    offset_str = "+05:30"
    if offset is not None:
        total_min = int(offset.total_seconds() // 60)
        sign = "+" if total_min >= 0 else "-"
        hh, mm = divmod(abs(total_min), 60)
        offset_str = f"{sign}{hh:02d}:{mm:02d}"

    lat_rational = _decimal_to_dms_rational(lat)
    lng_rational = _decimal_to_dms_rational(lng)

    zeroth_ifd = {
        piexif.ImageIFD.Make: make.encode("utf-8"),
        piexif.ImageIFD.Model: model.encode("utf-8"),
        piexif.ImageIFD.Software: software.encode("utf-8"),
    }
    exif_ifd = {
        piexif.ExifIFD.DateTimeOriginal: dt_str.encode("utf-8"),
        piexif.ExifIFD.OffsetTimeOriginal: offset_str.encode("utf-8"),
    }
    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: "N" if lat >= 0 else "S",
        piexif.GPSIFD.GPSLatitude: lat_rational,
        piexif.GPSIFD.GPSLongitudeRef: "E" if lng >= 0 else "W",
        piexif.GPSIFD.GPSLongitude: lng_rational,
    }

    exif_dict = {
        "0th": zeroth_ifd,
        "Exif": exif_ifd,
        "GPS": gps_ifd,
        "1st": {},
        "thumbnail": None,
    }
    return piexif.dump(exif_dict)


def make_mysuru_jpeg(width: int = 800, height: int = 600, color: str = "blue") -> bytes:
    """Normal JPEG with full valid EXIF inside Mysuru and current UTC timestamp."""
    img = Image.new("RGB", (width, height), color=color)
    exif_bytes = build_exif_bytes(lat=12.2850, lng=76.6350)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    return buf.getvalue()


def make_no_exif_jpeg(width: int = 800, height: int = 600) -> bytes:
    """Standard JPEG with zero EXIF metadata."""
    img = Image.new("RGB", (width, height), color="green")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def make_outside_mysuru_jpeg() -> bytes:
    """JPEG with EXIF GPS pointing to Bengaluru."""
    img = Image.new("RGB", (800, 600), color="orange")
    exif_bytes = build_exif_bytes(lat=12.9716, lng=77.5946)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    return buf.getvalue()


def make_stale_timestamp_jpeg() -> bytes:
    """JPEG with DateTimeOriginal older than 24 hours."""
    from datetime import timedelta

    stale_time = datetime.now(timezone.utc) - timedelta(days=5)
    img = Image.new("RGB", (800, 600), color="purple")
    exif_bytes = build_exif_bytes(lat=12.2850, lng=76.6350, captured_at=stale_time)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    return buf.getvalue()


def make_edited_software_jpeg() -> bytes:
    """JPEG with Image Software tag set to Adobe Photoshop."""
    img = Image.new("RGB", (800, 600), color="red")
    exif_bytes = build_exif_bytes(lat=12.2850, lng=76.6350, software="Adobe Photoshop 2024")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    return buf.getvalue()


def make_screenshot_png(width: int = 1080, height: int = 2400) -> bytes:
    """PNG formatted like a mobile screenshot."""
    img = Image.new("RGB", (width, height), color="yellow")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_corrupt_file() -> bytes:
    """Invalid byte payload."""
    return b"\xff\xd8\xff\xe0" + b"CORRUPT_BYTES_XYZ" * 50


def make_renamed_txt_file() -> bytes:
    """Plain ASCII text file pretending to be an image."""
    return b"This is a plain text file that someone renamed to complaint.jpg for test purposes."


def make_oversized_file() -> bytes:
    """Payload exceeding 10MB."""
    return b"0" * (11 * 1024 * 1024)


def make_near_duplicate_jpeg(original_bytes: bytes) -> bytes:
    """Near identical visual duplicate with tiny pixel modification (Hamming distance <= 4)."""
    with Image.open(io.BytesIO(original_bytes)) as img:
        # Slight modification to one pixel
        dup = img.copy()
        dup.putpixel((10, 10), (254, 254, 254))
        buf = io.BytesIO()
        dup.save(buf, format="JPEG")
        return buf.getvalue()

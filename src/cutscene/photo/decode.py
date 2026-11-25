"""Open photos upright and in sRGB: JPEG, PNG, TIFF and WebP through Pillow, HEIC through pillow-heif, raw through rawpy.

Every picture the photo pipeline reads comes through :func:`open_image`, so a
crop written in display orientation (after the EXIF orientation is applied)
always lands on the pixels it names. A photo with an embedded ICC profile
other than sRGB (Display P3 from a phone, Adobe RGB from a camera) is
converted to sRGB with relative colorimetric intent and black point
compensation before anything else touches it, because every slide is written
as sRGB.

HEIC and HEIF files need pillow-heif (``pip install 'cutscene[photo]'``) and
raw files need rawpy (``pip install rawpy``). Without them :func:`open_image`
raises :class:`cutscene.errors.Unavailable` with feature ``heif`` or ``raw``
and the install command as its fix.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutscene.errors import InvalidInput, NotFound, Unavailable

if TYPE_CHECKING:
    from PIL import Image

__all__ = [
    "HEIF_SUFFIXES",
    "RAW_SUFFIXES",
    "file_sha256",
    "image_size",
    "open_image",
    "srgb_icc",
]

HEIF_SUFFIXES: frozenset[str] = frozenset({".heic", ".heif", ".hif", ".avif"})
"""File endings read through pillow-heif."""

RAW_SUFFIXES: frozenset[str] = frozenset(
    {
        ".3fr",
        ".arw",
        ".cr2",
        ".cr3",
        ".dng",
        ".erf",
        ".iiq",
        ".kdc",
        ".mos",
        ".nef",
        ".nrw",
        ".orf",
        ".pef",
        ".raf",
        ".rw2",
        ".rwl",
        ".sr2",
        ".srf",
        ".srw",
        ".x3f",
    }
)
"""File endings read through rawpy."""

HEIF_FIX = "pip install 'cutscene[photo]' (it installs pillow-heif)"
RAW_FIX = "pip install rawpy"

# ICC header date (bytes 24 to 36): LittleCMS writes the current time, which
# would make every slide's bytes differ from run to run. A fixed date keeps
# renders byte-identical.
_ICC_DATE = bytes([0x07, 0xEA, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
_SRGB_ICC: bytes | None = None


def srgb_icc() -> bytes:
    """The sRGB ICC profile every slide embeds: LittleCMS's built-in sRGB, with a fixed header date."""
    global _SRGB_ICC
    if _SRGB_ICC is None:
        from PIL import ImageCms

        raw = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        raw[24:36] = _ICC_DATE
        _SRGB_ICC = bytes(raw)
    return _SRGB_ICC


def file_sha256(path: Path) -> str:
    """sha256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _register_heif() -> None:
    try:
        heif: Any = importlib.import_module("pillow_heif")
    except ImportError:
        raise Unavailable(
            "reading HEIC and HEIF photos needs pillow-heif, which is not installed",
            feature="heif",
            fix=HEIF_FIX,
        ) from None
    heif.register_heif_opener()


def _open_raw(path: Path) -> Image.Image:
    from PIL import Image as PILImage

    try:
        rawpy: Any = importlib.import_module("rawpy")
    except ImportError:
        raise Unavailable(
            f"reading the raw photo {path.name} needs rawpy, which is not installed",
            feature="raw",
            fix=RAW_FIX,
        ) from None
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=False)
    except Exception as exc:  # noqa: BLE001 - rawpy raises its own LibRaw error types
        raise InvalidInput(
            f"{path.name} is not a raw photo rawpy can read: {exc}",
            code="not_media",
            fix="use a JPEG, PNG, TIFF, HEIC or a raw file from a supported camera",
        ) from None
    # LibRaw applies the camera's orientation flag during postprocess, so the
    # array is already upright and in sRGB (rawpy's default output space).
    return PILImage.fromarray(rgb, "RGB")


def _pillow_open(path: Path) -> Image.Image:
    from PIL import Image as PILImage
    from PIL import UnidentifiedImageError

    suffix = path.suffix.lower()
    if suffix in HEIF_SUFFIXES:
        _register_heif()
    try:
        image = PILImage.open(path)
        image.load()
    except FileNotFoundError:
        raise NotFound(f"the photo {path} does not exist", details={"path": str(path)}) from None
    except PILImage.DecompressionBombError as exc:
        raise _too_large(path, exc) from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        if suffix not in HEIF_SUFFIXES and _looks_like_heif(path):
            _register_heif()
            return _pillow_open_again(path)
        raise InvalidInput(
            f"{path.name} is not an image Pillow can read: {exc}",
            code="not_media",
            fix="use a JPEG, PNG, TIFF, WebP or HEIC photo",
        ) from None
    return image


def _too_large(path: Path, exc: Exception) -> InvalidInput:
    """Pillow's decompression-bomb limit (about 179 MP) as a ``not_media`` problem with a fix."""
    from PIL import Image as PILImage

    limit = PILImage.MAX_IMAGE_PIXELS or 0
    found = re.search(r"\((\d+) pixels\)", str(exc))
    size = f" at {int(found.group(1)) / 1e6:.0f} MP" if found else ""
    return InvalidInput(
        f"{path.name}{size} is larger than the {2 * limit / 1e6:.0f} MP Pillow opens safely",
        code="not_media",
        fix="export the photo at a smaller size, such as 8000 px on the long side",
    )


def _pillow_open_again(path: Path) -> Image.Image:
    from PIL import Image as PILImage

    try:
        image = PILImage.open(path)
        image.load()
    except PILImage.DecompressionBombError as exc:
        raise _too_large(path, exc) from None
    except Exception as exc:  # noqa: BLE001 - any decoder failure means the same thing here
        raise InvalidInput(
            f"{path.name} is not an image cutscene can read: {exc}",
            code="not_media",
            fix="use a JPEG, PNG, TIFF, WebP or HEIC photo",
        ) from None
    return image


def _looks_like_heif(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(16)
    except OSError:
        return False
    return head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"heim")


def _to_rgb(image: Image.Image) -> Image.Image:
    """Any Pillow mode as 8-bit RGB. Alpha is composited over white; 16-bit gray is scaled, not clipped."""
    from PIL import Image as PILImage

    mode = image.mode
    if mode == "RGB":
        return image
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        import numpy as np

        values = np.asarray(image, dtype=np.float64)
        top = (
            65535.0
            if mode.startswith("I;16") or (float(np.max(values)) if values.size else 0.0) > 255.0
            else 255.0
        )
        gray = np.clip(np.rint(values * (255.0 / top)), 0, 255).astype(np.uint8)
        return PILImage.fromarray(gray, "L").convert("RGB")
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        ground = PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
        return PILImage.alpha_composite(ground, rgba).convert("RGB")
    return image.convert("RGB")


def _icc_is_srgb(icc: bytes) -> bool:
    from PIL import ImageCms

    try:
        description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc)))
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
        return True
    text = (description or "").strip().lower()
    return "srgb" in text or "iec61966-2" in text or "iec 61966-2" in text


def _to_srgb(image: Image.Image, icc: bytes | None) -> Image.Image:
    """Convert from the embedded profile to sRGB. A missing, broken or sRGB profile leaves the pixels as they are."""
    from PIL import ImageCms

    if not icc or _icc_is_srgb(icc):
        return _to_rgb(image)
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        target = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        base = image if image.mode in ("RGB", "CMYK", "L") else _to_rgb(image)
        converted = ImageCms.profileToProfile(
            base,
            source,
            target,
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            outputMode="RGB",
            flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
        )
    except (ImageCms.PyCMSError, OSError, ValueError):
        return _to_rgb(image)
    assert converted is not None
    return converted


def open_image(path: Path, *, to_srgb: bool = True) -> Image.Image:
    """Open a photo upright, as 8-bit RGB in sRGB.

    The EXIF orientation is applied, so ``image.size`` is the display size
    crops are written in. HEIC goes through pillow-heif and raw files through
    rawpy (both imported here, only when needed). With ``to_srgb`` (the
    default) an embedded profile other than sRGB is converted to sRGB.

    Raises :class:`NotFound` for a missing file, :class:`InvalidInput` with
    code ``not_media`` for a file that is not a readable image, and
    :class:`Unavailable` (feature ``heif`` or ``raw``) when the decoder for the
    format is not installed.
    """
    from PIL import ImageOps

    path = Path(path)
    if not path.is_file():
        raise NotFound(f"the photo {path} does not exist", details={"path": str(path)})
    if path.suffix.lower() in RAW_SUFFIXES:
        return _open_raw(path)
    image = _pillow_open(path)
    icc = image.info.get("icc_profile")
    upright = ImageOps.exif_transpose(image)
    if to_srgb:
        return _to_srgb(upright, icc if isinstance(icc, bytes) else None)
    return _to_rgb(upright)


_ROTATED_ORIENTATIONS = {5, 6, 7, 8}


def image_size(path: Path) -> tuple[int, int]:
    """The display size of a photo (width, height after the EXIF orientation), read without decoding the pixels.

    Raw files are developed by rawpy to learn their output size, since
    LibRaw's output size depends on its demosaic and orientation settings.
    Raises the same errors as :func:`open_image`.
    """
    from PIL import Image as PILImage
    from PIL import UnidentifiedImageError

    path = Path(path)
    if not path.is_file():
        raise NotFound(f"the photo {path} does not exist", details={"path": str(path)})
    if path.suffix.lower() in RAW_SUFFIXES:
        width, height = _open_raw(path).size
        return width, height
    if path.suffix.lower() in HEIF_SUFFIXES or _looks_like_heif(path):
        _register_heif()
    try:
        with PILImage.open(path) as image:
            width, height = image.size
            try:
                orientation = int(image.getexif().get(0x0112, 1) or 1)
            except (TypeError, ValueError):
                orientation = 1
    except PILImage.DecompressionBombError as exc:
        raise _too_large(path, exc) from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidInput(
            f"{path.name} is not an image Pillow can read: {exc}",
            code="not_media",
            fix="use a JPEG, PNG, TIFF, WebP or HEIC photo",
        ) from None
    if orientation in _ROTATED_ORIENTATIONS:
        return height, width
    return width, height

"""Store tool images as bounded, content-addressed attempt attachments."""

from __future__ import annotations

import base64
import binascii
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote


DIRECTORY = "attachments"
WIRE_PREFIX = "CAPX_TOOL_ATTACHMENT\t"
MAX_BYTES = 8 * 1024 * 1024
MAX_ENCODED = 4 * ((MAX_BYTES + 2) // 3)
_NAME = re.compile(r"[a-f0-9]{64}\.(jpg|png)")
_DATA_URI = re.compile(r"^data:image/(?:jpeg|png);base64,")


def attachment_name(reference, *, attempt_id=None):
    if not isinstance(reference, str):
        return None
    if attempt_id is not None:
        prefix = f"/media/{quote(attempt_id, safe='')}/{DIRECTORY}/"
        if reference.startswith(prefix):
            reference = reference.removeprefix(prefix)
            return reference if _NAME.fullmatch(reference) else None
    prefix = f"{DIRECTORY}/"
    if reference.startswith(prefix):
        name = reference.removeprefix(prefix)
        return name if _NAME.fullmatch(name) else None
    return None


def attachment_url(attempt_id, name):
    return f"/media/{quote(attempt_id, safe='')}/{DIRECTORY}/{name}"


def attachment_asset(root: Path, name: str) -> Path | None:
    if not _NAME.fullmatch(name):
        return None
    directory = root.resolve() / DIRECTORY
    path = directory / name
    try:
        return path if path.resolve() == path and path.is_file() else None
    except (OSError, RuntimeError):
        return None


def _format(data):
    if data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"):
        return "jpg"
    if (data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")
            and data.endswith(b"IEND\xaeB\x60\x82")):
        return "png"
    return None


def _decode(encoded):
    if not isinstance(encoded, str) or not 0 < len(encoded) <= MAX_ENCODED:
        return None
    try:
        return base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return None


def _store(root, data, expected=None):
    if not data or len(data) > MAX_BYTES or (extension := _format(data)) is None:
        return None
    name = f"{sha256(data).hexdigest()}.{extension}"
    if expected is not None and name != expected:
        return None
    root = root.resolve()
    directory = root / DIRECTORY
    try:
        directory.mkdir(exist_ok=True)
        if directory.resolve() != directory:
            return None
        target = directory / name
        if attachment_asset(root, name) is not None and target.stat().st_size == len(data):
            return name
        with NamedTemporaryFile("wb", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    except (OSError, RuntimeError):
        return None
    return name


def store_snapshot(root, data):
    """Save a camera frame and return its immutable relative asset."""
    name = _store(root, data)
    return f"{DIRECTORY}/{name}" if name is not None else None


def store_tool_images(root, images, *, attempt_id=None, keep_missing=False):
    """Resolve existing references or save producer data URIs and base64 images."""
    if not isinstance(images, (list, tuple)):
        return []
    names = []
    for image in images:
        if not isinstance(image, str):
            continue
        name = attachment_name(image, attempt_id=attempt_id)
        if name is not None:
            if not keep_missing and attachment_asset(root, name) is None:
                continue
        else:
            encoded = _DATA_URI.sub("", image, count=1)
            name = _store(root, _decode(encoded))
        if name is not None:
            names.append(name)
    return list(dict.fromkeys(names))


def read_attachment(root, name):
    path = attachment_asset(root, name)
    if path is None:
        return None
    try:
        with path.open("rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) <= MAX_BYTES and f"{sha256(data).hexdigest()}.{_format(data)}" == name:
            return data
    except OSError:
        pass
    return None


def attachment_line(root, name):
    data = read_attachment(root, name)
    if data is not None:
        return WIRE_PREFIX + name + "\t" + base64.b64encode(data).decode("ascii")


def receive_attachment(root, line):
    """Decode the separate SSH attachment frame and verify its declared digest."""
    if not line.startswith(WIRE_PREFIX):
        return False
    name, _, payload = line.removeprefix(WIRE_PREFIX).rstrip("\r\n").partition("\t")
    if not _NAME.fullmatch(name):
        return False
    return _store(root, _decode(payload), expected=name) is not None


def recover_attachments(source, target):
    """Recover sidecar files from a saved supervisor output."""
    directory = source / DIRECTORY
    if not directory.is_dir() or directory.is_symlink():
        return
    try:
        for file in directory.iterdir():
            if _NAME.fullmatch(file.name) and (data := read_attachment(source, file.name)) is not None:
                _store(target, data, expected=file.name)
    except OSError:
        pass

"""Guard: no emoji in the interface, the code, the tests or the documentation.

Scans ``app/``, ``src/``, ``tests/``, ``scripts/``, ``web/``, ``README.md``, ``README.fr.md``,
``CONTRIBUTING.md`` and ``reports/*.md`` (``notebooks/`` is out of scope). Files that are not valid
UTF-8 (images, compiled files) are skipped, as are ``__pycache__`` folders. ``web/tests/fixtures.json``
is excluded: its parity test cases hold emoji on purpose, as input text. The ranges are written with
escapes so this file holds no emoji itself.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED_DIRS = ("app", "src", "tests", "scripts", "web")
SCANNED_FILES = ("README.md", "README.fr.md", "CONTRIBUTING.md")
# Parity fixtures: the edge cases include emoji as input text, on purpose.
EXCLUDED_FILES = ("web/tests/fixtures.json",)
# Ranges built from code points: U+1F300-U+1FAFF, U+2300-U+23FF (technical symbols such as U+23F8),
# U+2600-U+27BF, U+2B00-U+2BFF, U+FE0F.
RANGES = ((0x1F300, 0x1FAFF), (0x2300, 0x23FF), (0x2600, 0x27BF), (0x2B00, 0x2BFF), (0xFE0F, 0xFE0F))
EMOJI = re.compile("[" + "".join(f"{chr(low)}-{chr(high)}" for low, high in RANGES) + "]")


def scanned_files(root: Path = ROOT) -> list[Path]:
    files = [path for name in SCANNED_FILES if (path := root / name).is_file()]
    files += sorted((root / "reports").glob("*.md"))
    for name in SCANNED_DIRS:
        files += sorted(path for path in (root / name).rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    excluded = {(root / name).resolve() for name in EXCLUDED_FILES}
    return [path for path in files if path.resolve() not in excluded]


def find_emoji(path: Path) -> list[str]:
    """``file:line: U+XXXX`` for each emoji character of a UTF-8 text file; [] for a non-text file."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    return [
        f"{path}:{number}: U+{ord(match.group()):04X}"
        for number, line in enumerate(text.splitlines(), start=1)
        for match in EMOJI.finditer(line)
    ]


def test_no_emoji_in_project_files():
    files = scanned_files()
    assert files, "No file to scan."
    found = [hit for path in files for hit in find_emoji(path)]
    assert not found, "Emoji found:\n" + "\n".join(found)


def test_detection_reports_file_and_line(tmp_path):
    sample = tmp_path / "sample.md"
    lines = [
        "plain line",
        f"warning {chr(0x26A0)}{chr(0xFE0F)} here",
        f"rocket {chr(0x1F680)}",
        f"pause {chr(0x23F8)}",
    ]
    sample.write_text(chr(10).join(lines), encoding="utf-8")
    assert find_emoji(sample) == [
        f"{sample}:2: U+26A0",
        f"{sample}:2: U+FE0F",
        f"{sample}:3: U+1F680",
        f"{sample}:4: U+23F8",
    ]
    binary = tmp_path / "image.png"
    binary.write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    assert find_emoji(binary) == []

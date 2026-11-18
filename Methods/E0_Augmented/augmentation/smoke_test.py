"""Four tiny synthetic GenImage-style examples; no downloads or persistent outputs."""

import hashlib
from pathlib import Path
import tempfile

from PIL import Image

from .pipeline import Corruption, Source, iter_processed


def main():
    with tempfile.TemporaryDirectory(prefix="genimage-smoke-") as directory:
        root = Path(directory)
        for label in ("ai", "nature"):
            (root / label).mkdir()
            for index, mode in enumerate(("RGB", "L")):
                with Image.new("RGB", (64, 48)) as image:
                    image.putdata([((x * 17) % 256, (y * 23) % 256, ((x + y) * 31) % 256)
                                   for y in range(48) for x in range(64)])
                    with image.convert(mode) as example:
                        example.save(root / label / f"example-{index}.png")
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*.png")}
        source = Source("synthetic", "smoke", root)
        clean_ids = None
        for corruption in (Corruption(), Corruption("resolution", size=(16, 12)),
                           Corruption("jpeg", quality=30), Corruption("blur", sigma=2)):
            ids = []
            for result in iter_processed([source], corruption, limit=4):
                try:
                    assert result.status == "ok", result.error
                    assert result.image.size == (64, 48)
                    assert result.image.mode == "RGB"
                    ids.append(result.sample.image_id)
                finally:
                    if result.image is not None:
                        result.image.close()
            assert len(ids) == 4
            if clean_ids is None:
                clean_ids = ids
            assert ids == clean_ids
            print(f"{corruption.name}: 4/4 OK, parameters={corruption.parameters()}")
        assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
        print("Smoke test passed: paired IDs, labels, RGB output and unchanged source hashes.")
    print("Temporary examples removed; no augmented dataset was retained.")


if __name__ == "__main__":
    main()

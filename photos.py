import filecmp
from pathlib import Path
import shutil

WORK = Path("work")
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def prepare(source, work, mask_source=None):
    source = source.resolve()
    if work.is_relative_to(source):
        raise ValueError("Keep the working directory outside the photo directory.")
    photos = find_photos(source)
    images = work / "images"
    masks = work / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    names = {p.relative_to(source) for p in photos}
    existing = {p.relative_to(images) for p in images.rglob("*") if p.is_file()}
    if existing - names:
        raise ValueError("The working directory contains other images. Use a fresh --work path.")

    def copy_once(original, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(original, target)
        elif not filecmp.cmp(original, target, shallow=False):
            raise ValueError(f"Different file already exists: {target}")

    if mask_source is not None:
        for name in sorted(names):
            source_mask = mask_source / f"{name.as_posix()}.png"
            if not source_mask.is_file():
                raise FileNotFoundError(f"Mask missing: {source_mask}")
    for photo in photos:
        name = photo.relative_to(source)
        copy_once(photo, images / name)
        if mask_source is not None:
            mask_name = f"{name.as_posix()}.png"
            copy_once(mask_source / mask_name, masks / mask_name)
    print(f"Prepared {len(photos)} photos: {images}", flush=True)
    print(f"Foreground masks: {masks}", flush=True)


def photo_files(work):
    return find_photos(work / "images")


def find_photos(root):
    if not root.is_dir():
        raise FileNotFoundError(f"Photo directory does not exist: {root}")
    photos = sorted(p for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in PHOTO_EXTENSIONS)
    if len(photos) < 3:
        raise ValueError(f"Too few photos in {root}. Run prepare first.")
    return photos


def read_image(path, flags):
    import cv2 as cv
    import numpy as np

    img = cv.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    return img


def write_png(path, image):
    import cv2 as cv

    ok, data = cv.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode mask: {path}")
    data.tofile(path)


def mark_masks(work):
    """Trace a polygon around each foreground; existing masks are kept."""
    import cv2 as cv
    import numpy as np

    mask_root = work / "masks"
    mask_root.mkdir(exist_ok=True)
    title = "Figurine mask"
    try:
        for photo in photo_files(work):
            name = photo.relative_to(work / "images").as_posix()
            output = mask_root / f"{name}.png"
            if output.exists():
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            image = read_image(photo, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
            h, w = image.shape[:2]
            scale = min(1.0, 900 / h, 1200 / w)
            preview = cv.resize(image, (round(w * scale), round(h * scale)))
            ph, pw = preview.shape[:2]
            vertices = []

            def mouse(event, x, y, flags, userdata):
                if event == cv.EVENT_LBUTTONDOWN:
                    vertices.append((x, y))
                elif event == cv.EVENT_RBUTTONDOWN and vertices:
                    vertices.pop()

            cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
            cv.setMouseCallback(title, mouse)
            print(f"{photo.name}: left click vertices, right click undo, R reset, "
                  "Enter save, Esc quit", flush=True)
            while True:
                canvas = preview.copy()
                if len(vertices) >= 2:
                    cv.polylines(canvas, [np.asarray(vertices, dtype=np.int32)], True,
                                 (40, 255, 40), 2, cv.LINE_AA)
                for vertex in vertices:
                    cv.circle(canvas, vertex, 3, (40, 40, 255), -1)
                cv.imshow(title, canvas)
                key = cv.waitKey(40) & 255
                if key == 27 or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                    return
                if key in (ord("r"), ord("R")):
                    vertices.clear()
                if key in (10, 13) and len(vertices) >= 3:
                    polygon = np.rint(np.asarray(vertices) * [w / pw, h / ph]).astype(np.int32)
                    if cv.contourArea(polygon) < 100:
                        continue
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv.fillPoly(mask, [polygon], 255)
                    write_png(output, mask)
                    break
    finally:
        cv.destroyAllWindows()

"""
Draw the sample clip used by scripts/demo.sh: samples/drawn_person.mp4.

Nobody was filmed. The head is a computer drawing of MediaPipe's open average
face shape (canonical_face_model.obj, Apache 2.0). It follows SCRIPT below, so
we know what the detector should say at every second.

    python samples/make_sample_clip.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W, H, FPS = 640, 480, 30

# (seconds, what the person does, pitch, yaw) in degrees; pitch None = left the desk.
SCRIPT: list[tuple[float, str, float | None, float]] = [
    (12.0, "looks at the screen", 0.0, 0.0),
    (2.0, "glances to the side", 0.0, 38.0),
    (6.0, "looks at the screen", 0.0, 0.0),
    (8.0, "looks down at a phone", -38.0, 0.0),
    (6.0, "looks at the screen", 0.0, 0.0),
    (5.0, "leaves the desk", None, 0.0),
    (6.0, "looks at the screen", 0.0, 0.0),
]

LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
MOUTH_LINE = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
NOSTRILS = [97, 326]


def _load_mesh() -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = [], []
    for line in (HERE / "canonical_face_model.obj").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "v":
            vertices.append([float(p) for p in parts[1:4]])
        elif parts and parts[0] == "f":
            faces.append([int(p.split("/")[0]) - 1 for p in parts[1:4]])
    return np.array(vertices), np.array(faces)


VERTICES, FACES = _load_mesh()  # x right, y up, z towards the camera, in cm


def rotation(pitch: float, yaw: float) -> np.ndarray:
    """Positive pitch looks up, positive yaw turns towards the right of the picture."""
    p, y = np.radians([-pitch, yaw])
    about_x = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    about_y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    return about_y @ about_x


def _project(points: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pivot = np.array([0.0, -2.0, -6.0])  # roughly the top of the neck
    moved = (points - pivot) @ rot.T + pivot
    depth = 52.0 - moved[:, 2]
    xy = np.stack([W / 2 + W * moved[:, 0] / depth, H / 2 - W * moved[:, 1] / depth], axis=1)
    return xy, moved


def draw(pitch: float | None, yaw: float, pupil: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """
    One picture (BGR). pitch=None draws the empty chair.
    pupil moves both pupils (right, down) inside the eyes: 0 is the middle, 1 is
    where the coloured ring touches the corner of the eye, or its centre the lid.
    """
    img = np.full((H, W, 3), (196, 190, 180), np.uint8)
    cv2.rectangle(img, (40, 30), (190, 210), (222, 214, 200), -1)  # a window
    if pitch is None:
        return img

    cv2.ellipse(img, (W // 2, H + 70), (230, 150), 0, 0, 360, (110, 80, 60), -1)  # shoulders
    cv2.rectangle(img, (W // 2 - 48, H // 2 + 60), (W // 2 + 48, H - 40), (120, 150, 200), -1)

    rot = rotation(pitch, yaw)
    ball = np.random.default_rng(0).normal(size=(600, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    hair, _ = _project(ball * [8.6, 10.5, 8.5] + [0, 2.6, -5.0], rot)
    cv2.fillConvexPoly(img, cv2.convexHull(hair.astype(np.int32)), (35, 45, 60), cv2.LINE_AA)

    xy, moved = _project(VERTICES, rot)
    tri = moved[FACES]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    light = np.array([0.25, 0.45, 0.86])
    shade = 0.45 + 0.6 * np.clip(normal @ light, 0, 1)
    skin = np.zeros_like(img)
    mask = np.zeros((H, W), np.uint8)
    for i in np.argsort(tri[:, :, 2].mean(axis=1)):
        if normal[i, 2] <= 0:
            continue
        points = np.round(xy[FACES[i]]).astype(np.int32)
        cv2.fillConvexPoly(skin, points, tuple(float(c * shade[i]) for c in (140, 175, 228)))
        cv2.fillConvexPoly(mask, points, 255)
    skin = np.where(mask[..., None] > 0, cv2.GaussianBlur(skin, (0, 0), 2.5), skin)
    img = np.where(mask[..., None] > 0, skin, img)

    def poly(ids: list[int], colour: tuple[int, int, int]) -> None:
        cv2.fillPoly(img, [np.round(xy[ids]).astype(np.int32)], colour, cv2.LINE_AA)

    poly(LEFT_BROW, (35, 45, 60))
    poly(RIGHT_BROW, (35, 45, 60))
    poly(LIPS, (105, 100, 190))
    cv2.polylines(img, [np.round(xy[MOUTH_LINE]).astype(np.int32)], False, (60, 50, 110), 2, cv2.LINE_AA)
    for n in NOSTRILS:
        cv2.circle(img, tuple(int(v) for v in xy[n]), 3, (70, 85, 130), -1, cv2.LINE_AA)
    for eye in (LEFT_EYE, RIGHT_EYE):
        opening = np.zeros((H, W), np.uint8)
        outline = np.round(xy[eye]).astype(np.int32)
        cv2.fillPoly(opening, [outline], 255)
        ball_img = np.full_like(img, (238, 240, 242))
        size = np.linalg.norm(xy[eye[0]] - xy[eye[8]])
        height = np.linalg.norm(xy[eye[4]] - xy[eye[12]])
        shift = np.array([pupil[0] * size * 0.29, pupil[1] * height * 0.5])
        centre = tuple(int(v) for v in xy[eye].mean(axis=0) + shift)
        cv2.circle(ball_img, centre, max(2, int(size * 0.21)), (60, 85, 110), -1, cv2.LINE_AA)
        cv2.circle(ball_img, centre, max(1, int(size * 0.10)), (15, 15, 15), -1, cv2.LINE_AA)
        img = np.where(opening[..., None] > 0, ball_img, img)
        cv2.polylines(img, [outline], True, (45, 55, 80), 2, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def pose_at(t: float) -> tuple[str, float | None, float]:
    """What the drawn person does at second t: (action, pitch, yaw)."""
    start = 0.0
    prev: tuple[float | None, float] = (0.0, 0.0)
    for seconds, action, pitch, yaw in SCRIPT:
        if t < start + seconds:
            ease = min(1.0, (t - start) / 0.4)  # a head turn takes 0.4 s
            if pitch is None:
                return action, None, 0.0
            from_pitch, from_yaw = prev if prev[0] is not None else (pitch, yaw)
            sway_p, sway_y = 1.5 * np.sin(1.3 * t), 2.0 * np.sin(0.9 * t)
            return (
                action,
                from_pitch + (pitch - from_pitch) * ease + sway_p,
                from_yaw + (yaw - from_yaw) * ease + sway_y,
            )
        start += seconds
        prev = (pitch, yaw)
    raise ValueError(f"{t} is past the end of the clip")


def main() -> None:
    total = sum(step[0] for step in SCRIPT)
    out = HERE / "drawn_person.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for n in range(int(total * FPS)):
        _, pitch, yaw = pose_at(n / FPS)
        writer.write(draw(pitch, yaw))
    writer.release()
    print(f"{out.name}: {total:.0f} seconds, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

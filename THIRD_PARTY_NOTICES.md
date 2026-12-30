# Third party files

Two files in this repository come from Google's MediaPipe project. Both are unchanged copies. Both are licensed under the Apache License, Version 2.0. The licence text is in [third_party/mediapipe/LICENSE](third_party/mediapipe/LICENSE). That licence covers these two files only, not the rest of this repository.

| File | What it is | Where it comes from | SHA-256 |
|---|---|---|---|
| `attention_drift_detector/tracking/face_landmarker.task` | MediaPipe Face Landmarker model bundle, float16, version 1, dated 2023-05-03. It holds a face detector, a face landmark model, a blendshape model and face geometry data. | <https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task> | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `samples/canonical_face_model.obj` | MediaPipe canonical face model | <https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj> | `8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618` |

Copyright: The MediaPipe Authors.

## Where the licence is stated

Read on 2026-12-29.

- The model cards of the three models in the bundle each name the licence as "Apache License, Version 2.0": [BlazeFace Short Range](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf), [FaceMesh V2](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) and [Blendshape V2](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf).
- The face shape, and the text file from which the face geometry data in the bundle is built, are files of the [MediaPipe repository](https://github.com/google-ai-edge/mediapipe). Its LICENSE file is the Apache License 2.0.
- Google publishes no separate licence statement for the bundle as one file.

## Made from the face shape

`samples/drawn_person.mp4`, the six pictures `docs/showcase/1-learning.jpg` to `docs/showcase/6-back.jpg`, and the six reference points in `attention_drift_detector/tracking/head_pose_estimator.py` were made from `canonical_face_model.obj`.

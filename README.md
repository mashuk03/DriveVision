# DriveVision

On-device driving perception for the **Google Pixel 9 Pro XL**. A single Android app runs two
neural networks on every camera frame, entirely on the phone's **GPU**, and draws the results live
over the camera preview.

- **Object detection** — YOLO26 nano, reporting five road-user classes: `person`, `bicycle`, `car`, `bus`, `truck`.
- **Drivable area + lane markings** — TwinLiteNet, a two-head segmentation model (drivable area in green, lane lines in red).

Both models run on the LiteRT OpenCL GPU delegate (`LITERT_CL`), with an automatic CPU fallback if
GPU compilation fails.

---

## Features

- Real-time camera inference with CameraX (back camera, 1280x720).
- Both models execute **fully on the GPU** — verified on device (414/414 and 270/270 nodes delegated).
- Live overlay: colored boxes with confidence scores + translucent drivable-area and lane masks.
- Performance HUD: per-model latency, FPS, drivable/lane coverage, per-class counts. HUD turns **red**
  if either model falls back to CPU.
- Single dedicated inference thread owning model lifecycle (a LiteRT requirement).
- Built-in debug self-test to compare on-device output against a desktop reference.

---

## Demo / HUD

```
YOLO26n detect : GPU  31 ms
Road/lane seg  : GPU  53 ms
FPS 10.1   frame 1280x720
Drivable 7% lane 0.5%
person:0  bicycle:0  car:2  bus:0  truck:1
```

> Point the camera at a street scene to see detections and the drivable-area / lane overlay.

---

## Requirements

- **Device:** Google Pixel 9 Pro XL (or any `arm64-v8a` Android device, `minSdk 26`). GPU path uses OpenCL.
- **Host:** macOS / Linux with:
  - JDK 17
  - Android SDK (platform-tools incl. `adb`, `build-tools;35.0.0`, `platforms;android-35`)
  - Gradle 8.11.1 (a wrapper is included)

---

## Build and run

```bash
# Point Gradle at JDK 17 (adjust path for your install)
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home

# Build the debug APK
./gradlew assembleDebug          # -> app/build/outputs/apk/debug/app-debug.apk

# Install on a connected device over adb
./gradlew installDebug

# (optional) confirm GPU execution in logcat
adb logcat -s DriveVision tflite litert
```

On first launch, grant the camera permission when prompted.

---

## Project structure

```
androidapp/
├── app/
│   ├── src/main/
│   │   ├── java/com/drivevision/
│   │   │   ├── MainActivity.kt     # CameraX, inference thread, HUD, self-test
│   │   │   ├── LiteRtModel.kt      # LiteRT CompiledModel wrapper (GPU-first, CPU fallback)
│   │   │   ├── YoloDetector.kt     # YOLO26n pre/post-processing (letterbox, NMS, 5 classes)
│   │   │   ├── RoadSegmenter.kt    # TwinLiteNet pre/post-processing (argmax, mask overlay)
│   │   │   └── OverlayView.kt      # Draws mask + boxes in preview coordinates
│   │   ├── assets/
│   │   │   ├── yolo26n.tflite      # object detection model (~2.9 MB)
│   │   │   └── twinlite.tflite     # drivable area + lane model (~3.1 MB)
│   │   └── res/ , AndroidManifest.xml
│   └── build.gradle.kts
├── tools/                          # Python model-verification utilities (not shipped in the app)
│   ├── inspect_models.py           # prints each model's input/output tensor contract
│   └── reference_check.py          # desktop reference for comparing model output
├── PROJECT_DOCUMENTATION.md        # detailed workflow, architecture, model + dependency reference
└── README.md
```

---

## Models

| Task | Model | Input | Output | Source |
|------|-------|-------|--------|--------|
| Object detection | YOLO26 nano (COCO) | `[1,3,640,640]` RGB/255 NCHW | `[1,84,8400]` | Ultralytics official LiteRT asset |
| Drivable area + lane | TwinLiteNet (BDD100K) | `[1,3,360,640]` RGB/255 NCHW | 2× `[1,2,360,640]` logits | `litert-community/TwinLiteNet-LiteRT` |

The detection model is the standard 80-class COCO model; the app filters to the five requested
classes during post-processing (it was not retrained on only those classes). YOLO26 has no
lane-marking model, so TwinLiteNet handles drivable area and lane lines.

Measured on the Pixel 9 Pro XL: detection ~31 ms/frame, segmentation ~53 ms/frame, ~10 FPS combined
(models run sequentially).

---

## Tech stack

- **Kotlin** app, **Android Gradle Plugin 8.7.3**, **Kotlin 2.3.21**, **Gradle 8.11.1**, **JDK 17**
- **LiteRT** `com.google.ai.edge.litert:litert:2.3.0` + `litert-gpu:2.3.0` (TensorFlow Lite successor)
- **CameraX** `1.4.1`
- Verification tooling: Python 3.11 + `ultralytics`, `ai-edge-litert`, `torch`, `numpy`, `pillow`

See [`PROJECT_DOCUMENTATION.md`](PROJECT_DOCUMENTATION.md) for the full workflow, architecture
diagrams, tensor contracts, exact dependency versions, and environment details.

---

## License

The application code in this repository is available under the MIT License (see below).

**Model licenses differ and apply independently:**

- **YOLO26 / Ultralytics** assets are **AGPL-3.0**.
- **TwinLiteNet** is **MIT** (trained on the BDD100K dataset).

Review these licenses carefully before any production or commercial use or redistribution.

```
MIT License

Copyright (c) 2026 DriveVision contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Acknowledgements

- [Ultralytics YOLO26](https://docs.ultralytics.com/) for the detection model and LiteRT export.
- [TwinLiteNet](https://huggingface.co/litert-community/TwinLiteNet-LiteRT) for drivable-area and lane-line segmentation.
- [Google LiteRT](https://ai.google.dev/edge/litert) for the on-device GPU inference runtime.

# DriveVision — Project Documentation

On-device driving perception for the **Google Pixel 9 Pro XL**. A single Android app runs two
neural networks on every camera frame, entirely on the phone's GPU:

1. **Object detection** — YOLO26 nano, reporting five road-user classes: person, bicycle, car, bus, truck.
2. **Drivable area + lane marking segmentation** — TwinLiteNet, two segmentation masks per frame.

Results are drawn live over the camera preview with a performance HUD.

---

## 1. Workflow

### 1.1 Build-and-deploy workflow (what was done to create the app)

```
macOS host
  │
  ├─ 1. Toolchain install (Homebrew)
  │      openjdk@17, android-commandlinetools, android-platform-tools, python@3.11
  │      Android SDK: platform-tools, platforms;android-35, build-tools;35.0.0
  │      Gradle 8.11.1 (distribution downloaded, wrapper generated)
  │
  ├─ 2. Model acquisition
  │      yolo26n.tflite   <- Ultralytics official LiteRT asset (yolo-flutter-app v0.7.0)
  │      twinlite.tflite  <- litert-community/TwinLiteNet-LiteRT (Hugging Face)
  │
  ├─ 3. Contract verification (Python venv: ultralytics, ai-edge-litert, numpy, pillow)
  │      tools/inspect_models.py   -> confirm input/output tensor shapes, dtype, signatures
  │      tools/reference_check.py  -> desktop pre/post-processing reference (golden output)
  │
  ├─ 4. Android implementation (Kotlin)
  │      LiteRtModel, YoloDetector, RoadSegmenter, OverlayView, MainActivity
  │
  ├─ 5. Build:   ./gradlew assembleDebug  -> app-debug.apk
  │
  └─ 6. Deploy:  ./gradlew installDebug   -> Pixel 9 Pro XL over adb
         Verify: adb logcat (GPU delegate confirmation) + on-device self-test
```

### 1.2 Runtime workflow (what happens on every frame)

```
CameraX (back camera, 1280x720, 16:9)
  │  ImageAnalysis, RGBA_8888, STRATEGY_KEEP_ONLY_LATEST
  ▼
Inference thread (single-thread executor — owns both models)
  │
  ├─ ImageProxy -> Bitmap -> rotate to upright
  │
  ├─ YoloDetector.detect(frame)
  │     letterbox to 640x640 (pad 114) -> NCHW RGB/255 FloatArray
  │     LiteRT GPU run  -> [1,84,8400]
  │     argmax class per anchor -> keep 5 classes -> threshold -> NMS
  │     -> List<Detection> (boxes mapped back to frame coordinates)
  │
  ├─ RoadSegmenter.segment(frame)
  │     resize to 640x360 -> NCHW RGB/255 FloatArray
  │     LiteRT GPU run  -> 2x [1,2,360,640] logits
  │     per-pixel argmax -> green (drivable) / red (lane) ARGB mask bitmap
  │     -> Bitmap overlay + drivable% / lane% coverage
  │
  └─ postToUiThread
        OverlayView.update(mask, detections, frameW, frameH)
        HUD text: accelerator, per-model latency, FPS, coverage, per-class counts
        HUD turns RED if either model fell back to CPU
```

Key properties:
- **One dedicated inference thread** owns LiteRT model creation, inference and close (a LiteRT
  requirement). The camera analyzer runs directly on that thread.
- **Back-pressure** (`STRATEGY_KEEP_ONLY_LATEST`) drops stale frames so the UI never queues up.
- Models run **sequentially** (detection then segmentation) per frame.

---

## 2. Architecture

### 2.1 Component diagram

```
┌──────────────────────────── MainActivity ─────────────────────────────┐
│  - CameraX binding (Preview + ImageAnalysis)                           │
│  - Single-thread inference executor                                    │
│  - Permission handling, HUD, UI-thread result dispatch                 │
│  - Debug self-test entry point (adb --es selftest <file>)              │
└───────────┬───────────────────────────────────────────┬───────────────┘
            │                                             │
            ▼                                             ▼
   ┌──────────────────┐                        ┌────────────────────┐
   │   YoloDetector   │                        │   RoadSegmenter    │
   │  letterbox+NCHW  │                        │  resize+NCHW       │
   │  decode [84,8400]│                        │  argmax 2 masks    │
   │  NMS, 5 classes  │                        │  ARGB overlay      │
   └────────┬─────────┘                        └─────────┬──────────┘
            │          both wrap                         │
            └──────────────┐           ┌─────────────────┘
                           ▼           ▼
                     ┌────────────────────────┐
                     │      LiteRtModel       │  (shared helper)
                     │  CompiledModel + buffers│
                     │  GPU-first, CPU fallback│
                     │  warm-up, lifecycle     │
                     └───────────┬────────────┘
                                 ▼
                 LiteRT runtime (com.google.ai.edge.litert)
                 GPU accelerator -> OpenCL (LITERT_CL) on Adreno/Mali
                                 │
                                 ▼
                   ┌──────────── OverlayView ────────────┐
                   │ fit-center mapping of mask + boxes  │
                   │ per-class colors, labels, scores    │
                   └─────────────────────────────────────┘
```

### 2.2 Source files

| File | Responsibility |
|------|----------------|
| `app/src/main/java/com/drivevision/MainActivity.kt` | Camera setup, inference thread, result routing, HUD, self-test |
| `app/src/main/java/com/drivevision/LiteRtModel.kt`  | LiteRT `CompiledModel` wrapper: GPU-first load, CPU fallback, reused `TensorBuffer`s, warm-up, close |
| `app/src/main/java/com/drivevision/YoloDetector.kt` | YOLO26n pre/post-processing: letterbox, NCHW, argmax, class filter, NMS |
| `app/src/main/java/com/drivevision/RoadSegmenter.kt`| TwinLiteNet pre/post-processing: resize, NCHW, per-pixel argmax, ARGB mask, coverage |
| `app/src/main/java/com/drivevision/OverlayView.kt`  | Custom `View` drawing the mask + detection boxes in preview coordinates |
| `app/src/main/res/layout/activity_main.xml`         | `PreviewView` (fit-center) + `OverlayView` + HUD `TextView` |
| `app/src/main/AndroidManifest.xml`                  | Camera permission/feature, OpenCL `uses-native-library`, landscape activity |
| `tools/inspect_models.py`                           | Prints each model's I/O tensor contract |
| `tools/reference_check.py`                          | Desktop reference implementation for output comparison |

### 2.3 GPU execution design

- Each model requests `Accelerator.GPU` **alone** (no CPU accelerator in the same options). This
  means if the model reports GPU, the **whole graph** runs on the GPU — there is no silent
  per-operator CPU fallback inside the graph.
- If GPU **compilation** fails, `LiteRtModel` retries the model on CPU and records that, so the HUD
  can flag it in red. This is an app-level fallback, not an in-graph one.
- Verified on device via logcat:
  - `yolo26n.tflite`: `Replacing 414 out of 414 node(s) with delegate (LITERT_CL)`
  - `twinlite.tflite`: `Replacing 270 out of 270 node(s) with delegate (LITERT_CL)`
  - `LITERT_CL` = LiteRT OpenCL GPU delegate.
- FP16: the FP32 `.tflite` runs in half precision automatically under the GPU delegate (the
  official LiteRT approach to FP16 on-device).

---

## 3. Model details

### 3.1 Object detection — YOLO26 nano

| Property | Value |
|----------|-------|
| File | `app/src/main/assets/yolo26n.tflite` (~2.9 MB) |
| Source | Ultralytics official LiteRT asset, `yolo-flutter-app` release v0.7.0 (`yolo26n_w8a32.tflite`) |
| Quantization | w8a32 (int8 weights, FP32 activations) |
| Input | `[1, 3, 640, 640]` float32, RGB, scaled `/255`, NCHW |
| Output | `[1, 84, 8400]` — rows 0–3 `cx,cy,w,h` normalized to the 640 input; rows 4–83 = 80 COCO class scores (already sigmoid) |
| Training data | COCO (80 classes) |
| Classes reported | COCO ids 0 person, 1 bicycle, 2 car, 5 bus, 7 truck |
| Preprocessing | Letterbox to 640x640 with gray pad (114), keep aspect ratio |
| Postprocessing | Per-anchor argmax over 80 classes, keep the 5, confidence threshold 0.40, class-wise NMS at IoU 0.5, max 100 detections, boxes de-letterboxed back to frame |

Note: this is the standard 80-class COCO model; the app filters to the five requested classes at
post-processing. It was not retrained on only those classes.

### 3.2 Drivable area + lane markings — TwinLiteNet

| Property | Value |
|----------|-------|
| File | `app/src/main/assets/twinlite.tflite` (~3.1 MB) |
| Source | `litert-community/TwinLiteNet-LiteRT` (Hugging Face) |
| Base weights | `chequanghuy/TwinLiteNet`, trained on BDD100K |
| Architecture | ESPNet-C encoder + two segmentation decoders (pure CNN) |
| Input | `[1, 3, 360, 640]` float32, RGB, scaled `/255`, NCHW |
| Outputs | Two `[1, 2, 360, 640]` logit maps — output 0 = drivable area, output 1 = lane line |
| Decode | Per pixel: class = `argmax` over the 2 channels (positive when `logit[1] > logit[0]`) |
| Rendering | Drivable area = translucent green; lane markings = red |

Why a second model: YOLO26 has no lane-marking model. TwinLiteNet is a small, fully
GPU-compatible network purpose-built for drivable area + lane lines, and its published LiteRT
build is designed for the CompiledModel GPU delegate.

### 3.3 On-device measured performance (Pixel 9 Pro XL)

| Model | Latency (GPU) |
|-------|---------------|
| YOLO26n detection | ~31 ms/frame |
| TwinLiteNet segmentation | ~53 ms/frame |
| Combined pipeline | ~10 FPS at 1280x720 (models run sequentially) |

### 3.4 Output verification

The same two test images were run through the on-device app and the desktop reference
(`tools/reference_check.py`):

| Check | Device | Desktop reference |
|-------|--------|-------------------|
| Street photo | bus + 4 persons, boxes within a few px | bus + 4 persons |
| Dashcam frame — drivable | 6.6% | 6.7% |
| Dashcam frame — lane | 0.54% | 0.60% |

Small gaps come from GPU FP16 precision vs. desktop FP32.

---

## 4. Dependencies

### 4.1 Android app (Gradle)

| Dependency | Version | Purpose |
|------------|---------|---------|
| `com.google.ai.edge.litert:litert` | 2.3.0 | LiteRT runtime (CompiledModel API) |
| `com.google.ai.edge.litert:litert-gpu` | 2.3.0 | GPU accelerator (separate artifact since 2.3.0) |
| `androidx.camera:camera-core` | 1.4.1 | CameraX core |
| `androidx.camera:camera-camera2` | 1.4.1 | Camera2 backend |
| `androidx.camera:camera-lifecycle` | 1.4.1 | Lifecycle binding |
| `androidx.camera:camera-view` | 1.4.1 | `PreviewView` |
| `androidx.core:core-ktx` | 1.15.0 | Kotlin extensions |
| `androidx.appcompat:appcompat` | 1.7.0 | `AppCompatActivity`, theming |

### 4.2 Build plugins / toolchain versions

| Tool | Version |
|------|---------|
| Android Gradle Plugin (AGP) | 8.7.3 |
| Kotlin Gradle Plugin | 2.3.21 |
| Gradle | 8.11.1 |
| JDK | OpenJDK 17 (17.0.21, Homebrew) |
| `compileSdk` / `targetSdk` | 35 |
| `minSdk` | 26 |
| ABI | `arm64-v8a` only |
| Java/Kotlin bytecode target | 17 |

### 4.3 Python tooling (model inspection / reference)

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.11.18 (venv at `tools/.venv`) | Model inspection/reference runtime |
| `ultralytics` | 8.4.203 | YOLO reference / export tooling |
| `ai-edge-litert` | 2.3.0 | Run `.tflite` on desktop to verify contracts |
| `torch` | 2.15.0 | Ultralytics backend |
| `torchvision` | 0.29.2 | Ultralytics backend |
| `numpy` | 2.4.6 | Array math in reference |
| `pillow` | 13.0.0 | Image I/O in reference |

---

## 5. Environment

### 5.1 Development host

| Item | Value |
|------|-------|
| OS | macOS 27.0 (build 26A428) |
| Architecture | arm64 (Apple Silicon) |
| Package manager | Homebrew |
| JDK | `/opt/homebrew/opt/openjdk@17` |
| Android SDK | `~/Library/Android/sdk` (platform-tools, platforms;android-35, build-tools;35.0.0) |
| Gradle | `~/tools/gradle-8.11.1` (wrapper pinned to 8.11.1) |
| `local.properties` | `sdk.dir=/Users/mislam/Library/Android/sdk` |

### 5.2 Target device

| Item | Value |
|------|-------|
| Device | Google Pixel 9 Pro XL (codename `komodo`) |
| GPU | Mali (Tensor G4), driven via OpenCL (`libOpenCL.so` / `libOpenCL-pixel.so`) |
| Connection | USB + adb (USB debugging authorized) |
| Install | `./gradlew installDebug` |

### 5.3 Required permissions / native libraries

- `android.permission.CAMERA` (feature `android.hardware.camera.any`)
- `uses-native-library` (not required): `libOpenCL.so`, `libOpenCL-pixel.so` — used by the LiteRT
  GPU accelerator.

---

## 6. Libraries and tools used (summary)

**Runtime libraries**
- LiteRT (`com.google.ai.edge.litert`) 2.3.0 + `litert-gpu` 2.3.0 — on-device inference with OpenCL GPU delegate
- AndroidX CameraX 1.4.1 — camera capture and analysis
- AndroidX core-ktx 1.15.0, appcompat 1.7.0

**Models**
- YOLO26 nano (Ultralytics, COCO) — object detection
- TwinLiteNet (BDD100K, MIT) — drivable area + lane line segmentation

**Build / dev tools**
- Gradle 8.11.1, AGP 8.7.3, Kotlin 2.3.21, OpenJDK 17
- Android SDK (platform-tools incl. adb, build-tools 35.0.0, platform android-35)
- Homebrew (host package manager)

**Verification tooling (Python 3.11 venv)**
- ultralytics 8.4.203, ai-edge-litert 2.3.0, torch 2.15.0, torchvision 0.29.2, numpy 2.4.6, pillow 13.0.0
- `tools/inspect_models.py` (tensor contracts), `tools/reference_check.py` (golden output)
- adb logcat — GPU delegate confirmation; on-device self-test via `--es selftest <file>`

---

## 7. How to build and run

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home

cd /Users/mislam/mashuk/androidapp

# Build the APK
./gradlew assembleDebug        # -> app/build/outputs/apk/debug/app-debug.apk

# Install on the connected Pixel 9 Pro XL
./gradlew installDebug

# (optional) confirm GPU execution
adb logcat -s DriveVision tflite litert
```

Verify model tensor contracts or regenerate the desktop reference:

```bash
cd /Users/mislam/mashuk/androidapp/tools
.venv/bin/python inspect_models.py
.venv/bin/python reference_check.py
```

### Licensing note
YOLO (Ultralytics) assets are AGPL-3.0; TwinLiteNet is MIT (trained on BDD100K). Review these
licenses before any production or commercial distribution.

### Attribution
Model details were drawn from the Ultralytics LiteRT documentation and the
`litert-community/TwinLiteNet-LiteRT` model card. Content was rephrased for compliance with
licensing restrictions.

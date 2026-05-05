# Skinsential — Full Project Documentation

A fully offline, AI-powered skin disease classifier that runs on macOS and Raspberry Pi. It classifies skin images into four categories — **melanoma**, **normal**, **psoriasis**, and **ringworm** — and can visually explain its predictions using Grad-CAM saliency overlays.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [File-by-File Breakdown](#2-file-by-file-breakdown)
   - [config.py](#configpy)
   - [utils.py](#utilspy)
   - [inference.py](#inferencepy)
   - [gradcam.py](#gradcampy)
   - [app.py](#apppy)
   - [diagnose.py](#diagnosepy)
3. [End-to-End App Workflow](#3-end-to-end-app-workflow)
4. [Model — Training Notebook (skinsential.ipynb)](#4-model--training-notebook-skinsentialipynb)
   - [Architecture](#architecture)
   - [Dataset Assembly](#dataset-assembly)
   - [Data Cleaning](#data-cleaning)
   - [Train / Val / Test Split](#train--val--test-split)
   - [Data Pipeline & Augmentation](#data-pipeline--augmentation)
   - [Class Weights](#class-weights)
   - [Phase 1 — Head Training](#phase-1--head-training)
   - [Phase 2 — Fine-Tuning](#phase-2--fine-tuning)
   - [Evaluation & Grad-CAM in Notebook](#evaluation--grad-cam-in-notebook)
   - [Model Export](#model-export)
5. [Grad-CAM — How It Works](#5-grad-cam--how-it-works)
6. [Key Design Decisions](#6-key-design-decisions)

---

## 1. Project Overview

```
proj/
├── app.py          # Tkinter desktop UI — entry point
├── config.py       # All tunable settings in one place
├── inference.py    # TFLite classifier wrapper
├── gradcam.py      # Grad-CAM explainability engine
├── utils.py        # Image preprocessing & display utilities
├── diagnose.py     # Standalone tool to verify preprocessing
├── model_fp16.tflite       # Quantized edge model (fast inference)
└── skinsential_model.keras # Full Keras model (used by Grad-CAM)
```

The app uses **two separate model files**:
- `model_fp16.tflite` — a float16-quantized TFLite model for fast, lightweight inference (used every time you click Predict).
- `skinsential_model.keras` — the full Keras SavedModel, loaded lazily only when Grad-CAM is first requested (heavier, needs TensorFlow).

---

## 2. File-by-File Breakdown

---

### `config.py`

Central configuration file. All tunable settings live here so you never need to touch any other file for basic changes.

| Variable | Default | Purpose |
|---|---|---|
| `NORM_MODE` | `"raw"` | How pixel values are scaled before feeding the model. `"raw"` means float32 [0, 255] — the model has built-in rescaling layers. |
| `DEFAULT_CAMERA_INDEX` | `0` | Local camera device index used as the default. |
| `DEFAULT_STREAM_URL` | `http://10.42.0.20:8081/video` | IP/WiFi stream URL shown in the camera settings dialog. |
| `IP_STREAM_WARMUP_FRAMES` | `5` | Number of frames to discard from an IP stream before capturing, to let auto-exposure settle. |
| `TFLITE_MODEL_FILE` | `model_fp16.tflite` | Filename of the TFLite model, relative to `app.py`. |
| `TF_SAVEDMODEL_FILE` | `skinsential_model.keras` | Filename of the full Keras model, relative to `app.py`. |
| `CLASSES` | `["melanoma", "normal", "psoriasis", "ringworm"]` | Class label list. Order must match the model's output nodes and the alphabetical folder order used during training. |
| `WINDOW_WIDTH/HEIGHT` | `520 × 700` | Default window size in pixels. |
| `MIN_WIDTH/HEIGHT` | `420 × 560` | Minimum window size (important for Raspberry Pi's smaller touch screen). |

---

### `utils.py`

Image utilities shared by the app, inference, and Grad-CAM.

#### `preprocess_image(source, target_size=(224, 224))`

Prepares an image for model inference.

1. **Input handling** — accepts a file path (`str`), raw NumPy array, or PIL Image.
2. **Convert to RGB** — strips any alpha channel or palette mode.
3. **Resize** — uses Lanczos resampling to resize to `(224, 224)` (the model's expected input size).
4. **Normalize** — scales pixel values according to `NORM_MODE` from `config.py`:
   - `"raw"` → keeps float32 [0, 255] unchanged (the model has its own internal rescaling).
   - `"simple"` → divides by 255, giving [0, 1].
   - `"tf"` → divides by 127.5 and subtracts 1, giving [−1, 1] (legacy EfficientNet mode).
   - `"imagenet"` → divides by 255 then subtracts ImageNet per-channel mean and divides by std (PyTorch-style).
5. **Batch dimension** — wraps the array in `np.expand_dims(..., axis=0)` to produce shape `(1, 224, 224, 3)`.

Returns a tuple `(input_array, original_img)` — the batch-ready float32 array and a copy of the original PIL image at its original resolution (needed later for Grad-CAM overlay).

#### `resize_for_display(pil_image, max_size=(420, 320))`

Returns a copy of an image scaled down to fit within `max_size` while preserving aspect ratio. Uses `Image.thumbnail()` with Lanczos resampling. Used by the UI to fill the preview panel without distortion.

---

### `inference.py`

Wraps the TFLite model for fast, synchronous single-image classification.

#### Module-level setup

At import time the module tries to load `tflite_runtime` (the lightweight standalone package used on Raspberry Pi). If not available, it falls back to `tensorflow.lite` (the full TensorFlow package used on Mac during development). Either way, `_Interpreter` points to the correct class.

#### `class TFLiteClassifier`

##### `__init__(self, model_path)`

1. Instantiates the TFLite interpreter and calls `allocate_tensors()` to prepare memory buffers.
2. Caches the input and output tensor indices (`_in_idx`, `_out_idx`) so they don't need to be looked up on every call.
3. **Warm-up pass** — runs a blank (all-zeros) forward pass once. This forces TFLite to JIT-compile any lazy operations and allocates all internal buffers, so the first real prediction has no cold-start latency.

##### `predict(self, input_array) → (class_name, confidence, class_idx)`

1. Casts the input to `float32`.
2. Feeds it into the interpreter via `set_tensor`, runs inference with `invoke()`.
3. Reads raw output logits.
4. **Softmax decision** — calls `_is_distribution()` to check if the output already sums to ~1 (i.e., the model already has a softmax output layer). If yes, uses raw outputs as probabilities. If no, applies softmax manually. This makes the inference code robust to both softmax and logit-output models.
5. Takes `argmax` to find the predicted class, computes confidence as a percentage (0–100).
6. Returns `(class_name, confidence_percent, class_idx)`.

#### `_softmax(x)` and `_is_distribution(x, tol=0.02)`

Helper functions. `_softmax` computes numerically stable softmax (subtracts `x.max()` before exp to avoid overflow). `_is_distribution` returns `True` if `x` is non-negative and sums to within `tol` of 1.0 — used to decide whether softmax is needed.

---

### `gradcam.py`

Implements Gradient-weighted Class Activation Mapping (Grad-CAM) for visual explanations of predictions.

#### Why two chained models?

EfficientNetB0 is stored as a **nested submodel** inside the Keras wrapper. Keras cannot build a single `Model` that spans from the outer input across a submodel boundary to an intermediate layer inside it (graph boundary restriction). The fix is to split into two chained sub-models:

- `_conv_model`: takes the outer input → outputs `top_conv` activations `(H, W, C)`.
- `_tail_model`: takes `top_conv` activations → outputs class predictions, re-using the trained weight tensors (`top_bn → top_activation → gap → bn → fc1 → drop → predictions`).

`GradientTape` watches the tensor that flows between the two models (the `top_conv` output), which gives true Grad-CAM gradients.

#### `class GradCAMExplainer`

##### `__init__(self, model_path)`

Loads the full Keras model from disk and calls `_build_grad_models()`. TensorFlow is imported lazily here (not at module level) so the rest of the app starts quickly without triggering a TF import when Grad-CAM is not used.

A `threading.Lock` is stored as `_lock` to make the explainer thread-safe — Grad-CAM runs in a background thread and the lock prevents concurrent forward passes.

##### `_build_grad_models(self, full_model)`

Tries to build the nested model path (described above). If the model was saved with a flat architecture (an older build approach), it falls back to building a single flat `grad_model` with two outputs: `[top_conv.output, full_model.output]`. The `_nested` flag records which path was taken.

##### `explain(self, input_array, class_idx, original_image, alpha=0.45)`

Public entry point. Acquires the lock, calls `_compute_gradcam()`, then passes the heatmap to `_overlay()`. Returns a PIL Image.

##### `_compute_gradcam(self, input_array, class_idx) → np.ndarray`

Core Grad-CAM computation:

1. Wraps the input in a TF constant.
2. Opens a `GradientTape` context.
   - **Nested path**: runs `_conv_model` to get `conv_outputs`, then uses `tape.watch(conv_outputs)` to start recording, then runs `_tail_model` to get predictions.
   - **Flat path**: runs `_flat_grad_model` to get both `conv_outputs` and `predictions` in one pass, then calls `tape.watch()`.
3. Extracts `class_score = predictions[:, class_idx]` — the score for the target class.
4. `tape.gradient(class_score, conv_outputs)` — computes ∂class_score/∂conv_outputs, giving gradients of shape `(1, H, W, C)`.
5. **Global Average Pooling of gradients** — `tf.reduce_mean(grads, axis=(0, 1, 2))` gives a weight vector of shape `(C,)`, one weight per feature map channel.
6. **Weighted sum of feature maps** — `tf.reduce_sum(conv_outputs[0] * pooled, axis=-1)` gives the heatmap `(H, W)`.
7. `tf.maximum(heatmap, 0)` — ReLU to keep only positive activations (regions that push towards the predicted class).
8. Normalizes to [0, 1] and returns as float32.

##### `_overlay(self, heatmap, original_image, alpha=0.45)`

1. Resizes the small heatmap (e.g., 7×7) up to the original image dimensions using OpenCV bilinear interpolation.
2. Applies the JET colormap (blue → green → red, where red = highest activation).
3. Converts from BGR (OpenCV default) to RGB.
4. Blends: `original * (1 − alpha) + heatmap * alpha` using `cv2.addWeighted`.
5. Returns the result as a PIL Image.

---

### `app.py`

The desktop application. Built with Tkinter for maximum portability (works on both macOS Aqua and Raspberry Pi's Raspbian without any extra GUI framework).

#### Color & font constants

Module-level constants define the entire visual theme: background grays, button colors (blue for Capture, green for Predict, red/orange for Explain, grey for Upload), and font tuples. These are used throughout `_build_ui()` to keep styling centralized.

#### `class SkinClassifierApp`

The main application class. Owns the Tkinter root window and all application state.

##### `__init__(self, root)`

1. Calls `_configure_window()` to set title, size, and minimum size.
2. Initializes state: `current_image` (PIL Image currently in the preview), `input_array` (preprocessed batch ready for inference), `last_class_idx` (result of last prediction, needed for Grad-CAM), `_photo_ref` (keeps a reference to the displayed Tkinter image to prevent garbage collection).
3. Calls `_load_tflite()` to instantiate `TFLiteClassifier`. If loading fails, shows an error dialog and exits.
4. Sets `_gradcam = None` (lazy — loaded only when Explain is first clicked).
5. Calls `_detect_default_source()` to auto-pick the camera.
6. Calls `_build_ui()`, updates the source label, and sets the initial status bar message.

##### `_configure_window(self)`

Sets the window title, geometry string, minimum size, and background color from `config.py` values.

##### `_load_tflite(self)`

Wraps `TFLiteClassifier(TFLITE_MODEL)` in a try/except. On failure shows a modal error dialog before exiting, so the user understands why the app won't start.

##### `_detect_default_source(self)`

Tries to open `cv2.VideoCapture(0)` (local camera 0). If it opens successfully, releases it and returns `0`. Otherwise returns `config.DEFAULT_STREAM_URL`. This means on a Mac with a built-in camera the app defaults to local camera, while on a Pi without a camera connected it defaults to the IP stream.

##### `_source_label(self)` / `_refresh_source_label(self)`

`_source_label` returns a human-readable string for the current camera source ("Camera 0 (local)" or the URL string). `_refresh_source_label` writes it into the `_src_var` StringVar displayed in the source bar.

##### `gradcam` property

A lazy property. The first time it is accessed it shows a status message, loads `GradCAMExplainer(TF_SAVEDMODEL)` (which imports TensorFlow and loads the full Keras model — potentially a few seconds), and caches the result. Subsequent accesses return the cached instance immediately.

##### `_build_ui(self)`

Constructs the entire widget tree in a single method using a 9-row responsive grid:

| Row | Content |
|---|---|
| 0 | Title label |
| 1 | Subtitle label |
| 2 | Image preview panel (this row has `weight=1` so it expands with the window) |
| 3 | Camera source bar with the ⚙ Camera settings button |
| 4 | Capture Image + Upload Image buttons |
| 5 | Predict button |
| 6 | Result card (Class + Confidence labels) |
| 7 | Explain (Grad-CAM) button |
| 8 | Status bar |

The preview panel uses a nested Frame structure with a 1-pixel ACCENT_LINE border. `_ColorButton` instances are used for all buttons (see below). The Predict and Explain buttons start disabled (`set_enabled(False)`).

##### `capture_image(self)`

1. Disables the Capture button, updates status.
2. Spawns a background daemon thread running `_worker()`.
3. `_worker` calls `_capture_frame(source)` (handles local camera, MJPEG, RTSP), then schedules `_load_pil(pil)` and a status update on the main thread via `root.after(0, ...)`.
4. On error, schedules a `messagebox.showerror` dialog.
5. Always re-enables the Capture button in the `finally` block.

The thread-based design keeps the UI responsive — a camera frame grab can take hundreds of milliseconds.

##### `_open_camera_settings(self)`

Opens a `_CameraSettingsDialog` modal. When the dialog closes, if `dlg.result` is not None (user clicked Save), updates `_camera_source` and refreshes the source label.

##### `upload_image(self)`

Opens a file dialog filtered to common image formats. On selection, opens the file as a PIL Image, converts to RGB, and passes to `_load_pil()`.

##### `predict(self)`

1. Guards against being called with no image loaded.
2. Calls `self.classifier.predict(self.input_array)` synchronously (TFLite inference is fast enough — typically < 100 ms — that threading is not necessary here).
3. Updates the Class and Confidence labels, enables the Explain button, updates status.

##### `explain(self)`

1. Disables both Explain and Predict buttons during the operation.
2. Spawns a background thread that calls `self.gradcam.explain(...)`. Loading the TF model on the first call is slow; subsequent calls are fast.
3. On success, schedules `_show_overlay(overlay)` on the main thread.
4. Re-enables buttons in the `finally` block regardless of success or failure.

##### `_load_pil(self, pil)`

Central method called whenever a new image arrives (from capture or upload):
- Stores the PIL image as `current_image`.
- Runs `preprocess_image()` to build `input_array`.
- Resets `last_class_idx` to None (clears any previous prediction).
- Calls `_update_preview()` to display the image.
- Enables Predict, disables Explain, resets the result card labels.

##### `_update_preview(self, pil)`

Reads the current pixel dimensions of the preview frame, calls `resize_for_display()` to get a thumbnail that fits, converts it to a `ImageTk.PhotoImage`, and updates the label. Stores the PhotoImage in `_photo_ref` — without this reference Tkinter's garbage collector would destroy the image and the preview would go blank.

##### `_on_preview_resize(self, _event)` / `_show_overlay(self, overlay)`

`_on_preview_resize` is bound to the `<Configure>` event of the preview frame; whenever the user resizes the window, it re-renders the current image at the new dimensions. `_show_overlay` replaces the preview with the Grad-CAM overlay image and updates the status bar.

---

#### Camera helper functions

##### `_scan_cameras(max_idx=6)`

Tries to open `cv2.VideoCapture(i)` for `i` in 0..5. Returns a list of indices for which the device opened successfully. Used by the Camera Settings dialog to populate the local camera dropdown.

##### `_url_error_message(url, exc)`

Translates network exceptions into plain-English user messages based on keyword matching in the exception string: "refused" → server not running, "timed out" → wrong IP or not on same WiFi, "nodename" → hostname not found.

##### `_grab_mjpeg_frame(url, timeout=8)`

Reads raw bytes from an HTTP MJPEG stream using `urllib`. Scans the byte buffer for JPEG Start-Of-Image (`\xff\xd8`) and End-Of-Image (`\xff\xd9`) markers, extracts the JPEG bytes, decodes with OpenCV, and converts to PIL. Reads in 4096-byte chunks for up to 512 iterations (≈ 2 MB), which is enough to find a frame in any standard MJPEG stream. More reliable than `cv2.VideoCapture` for HTTP streams on macOS.

##### `_fetch_snapshot(url, timeout=6)`

Downloads a static JPEG via HTTP GET. Decodes with OpenCV. If decoding fails (e.g., the URL is actually a MJPEG stream, not a static image), falls back to `_grab_mjpeg_frame()`.

##### `_test_connection(url, timeout=6)`

Non-destructive reachability check: opens the URL, reads 256 bytes, and closes. Returns an empty string on success, or a plain-English error message on failure. Used by the "Test Connection" button in Camera Settings without actually capturing a frame.

##### `_capture_frame(source)`

The unified capture dispatcher. Branches on source type:

- **`str` starting with `rtsp://`**: tries OpenCV backends in order `CAP_FFMPEG → CAP_GSTREAMER → CAP_ANY`. If all fail, attempts an HTTP fallback (replaces `rtsp://` with `http://`). Reads `IP_STREAM_WARMUP_FRAMES` discard frames before grabbing the final frame.
- **`str` starting with `http://` or `https://`**: if the URL ends in `.jpg/.jpeg`, calls `_fetch_snapshot()`. Otherwise calls `_grab_mjpeg_frame()`.
- **`int`**: opens a local device, reads one discard frame (for auto-exposure), then grabs the real frame.

---

#### Dialog classes

##### `_NumpadDialog`

A touch-friendly modal for entering IP addresses on a Pi touchscreen. Renders a 3×4 numpad grid (7–9, 4–6, 1–3, dot/0/backspace) plus Clear and OK buttons using large `tk.Label` widgets with click bindings. Stores the entered value in `_val` (StringVar) and writes it to `self.result` on confirm.

##### `_CameraSettingsDialog`

Modal dialog for selecting the camera source. Has two modes controlled by radio buttons:
- **Local camera**: shows a dropdown populated by `_scan_cameras()` (run in a background thread so the dialog opens immediately without blocking on camera scanning).
- **IP / WiFi stream**: shows a text entry for the URL plus an "IP" button that opens `_NumpadDialog` for touch input, and a "Test Connection" button that calls `_test_connection()` in a background thread.

On Save, writes the selected source to `self.result`. On Cancel, sets nothing.

##### `_ColorButton`

A `tk.Frame` containing a single `tk.Label`, styled to look and behave like a button. Exists because `tk.Button` ignores `bg`/`fg` on macOS Aqua (the native theme overrides them), while `tk.Label` always respects them. Provides:
- `set_enabled(bool)`: toggles between active styling and a grayed-out disabled state.
- Hover effects: `<Enter>` / `<Leave>` darken/restore background using `_darken()`.
- Click handler: fires `_cmd()` only if enabled.

##### `_darken(hex_color, factor)`

Pure utility: parses a `#RRGGBB` hex color, multiplies each channel by `factor` (e.g., 0.82 for hover darkening), and returns the result as a new hex string. Clamps channels to 0 to prevent underflow.

---

### `diagnose.py`

A standalone diagnostic script. Run it once when setting up the project to find the correct `NORM_MODE` for your model.

**What it does:**
1. Loads an image (from a command-line path argument, or generates a synthetic skin-tone patch if none provided).
2. Loads the TFLite model with either `tflite_runtime` or `tensorflow.lite`.
3. Prints the model's input/output tensor metadata (name, shape, dtype, quantization parameters).
4. Runs inference with all four normalization modes (`raw`, `simple`, `tf`, `imagenet`) and prints raw output, probabilities, predicted class, and confidence for each.
5. Computes Shannon entropy for each mode's output probability distribution. Higher entropy = predictions are more spread out across classes = preprocessing is more likely correct. A collapsed prediction (99% one class regardless of input) indicates wrong preprocessing.
6. Prints a recommendation: the mode with the highest entropy.

#### Key functions

- `apply_norm(arr_u8, mode)` — applies one of the four normalization modes to a uint8 array.
- `run(arr_f32)` — feeds a float32 array to the interpreter and returns the raw output tensor.
- `softmax(x)` — numerically stable softmax (inline, not imported from inference.py).

---

## 3. End-to-End App Workflow

```
User action
    │
    ▼
[Capture / Upload]
    │  _capture_frame() or filedialog
    │  returns PIL Image
    ▼
_load_pil()
    │  preprocess_image() → input_array (1,224,224,3) float32
    │  _update_preview() → resizes image for display
    │  Enables [Predict], resets result card
    ▼
[Predict]
    │  TFLiteClassifier.predict(input_array)
    │    → set_tensor → invoke → get_tensor
    │    → softmax (if needed) → argmax
    │  Updates Class / Confidence labels
    │  Enables [Explain]
    ▼
[Explain (Grad-CAM)]  ← optional
    │  Background thread
    │  GradCAMExplainer.explain(input_array, class_idx, current_image)
    │    _compute_gradcam():
    │      conv_model(input) → conv_outputs
    │      tail_model(conv_outputs) → predictions
    │      GradientTape → grads → weighted sum → ReLU → normalize
    │    _overlay():
    │      resize heatmap → JET colormap → blend with original
    │  _show_overlay() → replaces preview with saliency map
    ▼
Status bar updated throughout
```

---

## 4. Model — Training Notebook (`skinsential.ipynb`)

### Architecture

The model is a **transfer learning wrapper** around **EfficientNetB0** pre-trained on ImageNet.

```
Input: (224, 224, 3) — raw uint8 pixels [0, 255]
    │
    ▼
EfficientNetB0 (backbone)
    │  Built-in internal Rescaling + Normalization layers
    │  (no external preprocessing needed — NORM_MODE = "raw")
    │  Feature maps from 1000+ layers of depthwise separable convolutions
    │  Last convolutional layer: top_conv → output shape (7, 7, 1280)
    ▼
GlobalAveragePooling2D  [name: "gap"]
    │  (7, 7, 1280) → (1280,)
    ▼
BatchNormalization  [name: "bn"]
    ▼
Dense(256, activation="relu")  [name: "fc1"]
    ▼
Dropout(0.4)  [name: "drop"]
    ▼
Dense(4, activation="softmax")  [name: "predictions"]
    │
Output: probabilities for [melanoma, normal, psoriasis, ringworm]
```

**Why EfficientNetB0?**
- Highly efficient: achieves high accuracy with fewer parameters than ResNet or VGG.
- Small footprint: the TFLite model is only ~4 MB after fp16 quantization — suitable for a Raspberry Pi 4.
- Built-in preprocessing: the Keras version includes internal Rescaling and Normalization layers, so the model accepts raw [0, 255] inputs, simplifying the inference pipeline.
- `input_shape` (not `input_tensor`) is used intentionally so EfficientNetB0 becomes a nested named submodel (`"efficientnetb0"`) inside the outer model. This is required both for per-layer fine-tuning control and for the Grad-CAM layer access (`base.get_layer("top_conv")`).

---

### Dataset Assembly

**Sources:**
- **Melanoma, Psoriasis, Ringworm** — from the user's own dataset at `IMG_CLASSES/` with folder names:
  - `Melanoma` → `melanoma`
  - `Psoriasis pictures Lichen Planus and related diseases` → `psoriasis`
  - `Tinea Ringworm Candidiasis and other Fungal Infections` → `ringworm`
- **Normal skin** — downloaded via `kagglehub` from the "Psoriasis and Normal Skin" dataset on Kaggle (the NORMAL SKIN subfolder).

**`collect_images(directory)`** — recursively finds all `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` files in a directory tree.

**Capping** — each class is capped at `MAX_PER_CLASS = 1800` images (randomly shuffled before capping) to prevent any one class from dominating. Images are copied to `ASSEMBLED_DIR` with uniform naming (`melanoma_00000.jpg`, etc.).

---

### Data Cleaning

Every image in `ASSEMBLED_DIR` is opened with PIL, converted to RGB (strips alpha channels, converts palette images), and re-saved as JPEG at quality 95 into `CLEAN_DIR`. Images that raise any exception (corrupt files, truncated downloads, unsupported formats) are silently skipped and counted as "removed". This ensures a uniform, consistently-formatted dataset.

---

### Train / Val / Test Split

Uses `sklearn.model_selection.train_test_split` with `random_state=SEED` for reproducibility.

- **70% Train** — used for gradient updates.
- **20% Val** — used to monitor training, trigger early stopping and learning rate reduction, and save checkpoints.
- **10% Test** — held out entirely; evaluated only once after training to report final accuracy.

The split is applied per-class (stratified by iterating over CLASSES), so each split has a proportional representation of every class.

---

### Data Pipeline & Augmentation

**`make_dataset(split, augment=False)`**

Uses `tf.keras.utils.image_dataset_from_directory()` which reads images lazily from disk in batches of 32. A sanity assertion checks that the class names returned by Keras match the expected `CLASSES` list (alphabetical order) — catching any folder naming mistakes early.

**Augmentation** (applied to training set only):
- `RandomFlip("horizontal_and_vertical")` — randomly mirrors the image, quadrupling effective diversity.
- `RandomRotation(0.1)` — rotates up to ±10% of 360°.
- `RandomZoom(0.1)` — zooms in/out up to 10%.
- `RandomBrightness(0.1)` — varies brightness ±10%.
- `RandomContrast(0.1)` — varies contrast ±10%.

Augmentation is applied online (during training) via `ds.map(aug, num_parallel_calls=AUTOTUNE)`. The pipeline uses `.prefetch(AUTOTUNE)` so preprocessing and GPU computation overlap.

---

### Class Weights

Computed with `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` using all training labels. This produces a weight inversely proportional to each class's frequency.

For example, if `ringworm` has half as many images as `normal`, its weight is doubled. The weights dictionary is passed to `model.fit(..., class_weight=class_weights)`, making the optimizer penalize misclassifications of rarer classes more heavily. This prevents the model from learning to predict only the majority class.

---

### Phase 1 — Head Training

**Goal:** Train only the new classification head while the EfficientNetB0 backbone is frozen.

- `base.trainable = False` — all 1000+ backbone layers are non-trainable.
- **Optimizer**: Adam at `lr = 1e-3` (relatively high, safe since backbone is frozen).
- **Loss**: `sparse_categorical_crossentropy` (labels are integer indices, not one-hot vectors).
- **Metrics**: accuracy.
- **Up to 15 epochs** with three callbacks:
  - `EarlyStopping(monitor="val_loss", patience=5)` — stops training if validation loss doesn't improve for 5 consecutive epochs, restores the best weights automatically.
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3)` — if val loss plateaus for 3 epochs, multiplies learning rate by 0.3 (drops it significantly). Helps escape local minima.
  - `ModelCheckpoint(save_best_only=True, monitor="val_accuracy")` — saves a checkpoint whenever validation accuracy improves.

---

### Phase 2 — Fine-Tuning

**Goal:** Unfreeze the top layers of EfficientNetB0 and fine-tune the entire upper stack jointly with the head.

- `base.trainable = True` — enables all backbone weights.
- Freeze all but the last `FINETUNE_LAYERS = 30` layers: `for layer in base.layers[:-30]: layer.trainable = False`. This keeps the lower, more generic feature extractors (edges, textures) frozen and only adjusts the higher-level, task-specific features.
- **Optimizer**: Adam at `lr = 5e-5` (10× smaller than Phase 1). Fine-tuning requires a low learning rate to avoid destroying the pre-trained weights.
- **Up to 20 epochs** with similar callbacks (EarlyStopping patience=6, ReduceLROnPlateau, ModelCheckpoint).

After both phases, training curves (accuracy and loss for train/val, with a dashed line marking where fine-tuning began) are plotted and saved.

---

### Evaluation & Grad-CAM in Notebook

**`model.evaluate(test_ds)`** — computes final accuracy and loss on the held-out test set.

**`classification_report`** — per-class precision, recall, F1-score, and support from scikit-learn. Reveals whether the model is systematically confusing specific pairs of classes.

**Confusion matrix** — visualized as a heatmap with seaborn. Diagonal values are correct predictions; off-diagonal are confusions.

**`make_gradcam(img_array, full_model)`** — a simplified Grad-CAM for notebook visualization. Unlike `gradcam.py` in the app (which handles the nested submodel split), this version uses a single flat `grad_model` with two outputs (possible in the notebook because the model was just built in the same session — no serialization/deserialization boundary). Produces original, heatmap, and overlay images for one random sample per class.

---

### Model Export

Two model files are saved to `/kaggle/working/` and then downloaded and placed in `proj/`:

1. **`skinsential_model.keras`** — saved with `model.save()` in Keras native format (`.keras`). This is the full model including weights, architecture, optimizer state, and all layer names. Used by `gradcam.py` for Grad-CAM computation.

2. **`model_fp16.tflite`** — converted from the Keras model with `TFLiteConverter`:
   - `optimizations = [Optimize.DEFAULT]` — enables default optimizations (includes quantization-aware weight compression).
   - `target_spec.supported_types = [tf.float16]` — converts weights from float32 to float16, halving model size with negligible accuracy loss.
   - The resulting model is ~4 MB, fast enough for real-time inference on a Raspberry Pi 4.
   - A sanity check runs one test image per class through the TFLite interpreter to verify the conversion didn't break predictions.

---

## 5. Grad-CAM — How It Works

Grad-CAM (Gradient-weighted Class Activation Mapping) answers the question: *which regions of the input image were most important for this prediction?*

**Core idea:**

1. Choose a convolutional layer near the end of the network (here, `top_conv` in EfficientNetB0 — the last conv layer before the global pooling).
2. Run a forward pass to get both the feature maps (activation volumes) at that layer and the final class score.
3. Run a backward pass to compute how much the class score changes with respect to each spatial location in each feature map channel — these are the gradients.
4. Average the gradients across the spatial dimensions to get one importance weight per channel.
5. Compute a weighted sum of the feature maps using those weights. This collapses the 1280 channels into a single 2D heatmap.
6. Apply ReLU to keep only positive contributions (pixels that increase the class score).
7. Normalize to [0, 1] and resize back to the original image dimensions.
8. Color-code with a JET colormap and blend with the original image.

**Result:** warm (red/orange/yellow) regions in the overlay are the areas the model "looked at" most to make its decision. Cool (blue/green) regions were largely ignored.

This gives genuine interpretability — for a melanoma prediction you can verify the model is focusing on the lesion and not some background artifact.

---

## 6. Key Design Decisions

| Decision | Reason |
|---|---|
| Two separate model files (TFLite + Keras) | TFLite is fast and lightweight for inference; the full Keras model is only needed for Grad-CAM which requires TensorFlow's GradientTape. Loading TF at startup would slow app launch unnecessarily. |
| `NORM_MODE = "raw"` (no external preprocessing) | EfficientNetB0 in Keras includes internal Rescaling + Normalization. Adding an external preprocessing layer causes double-scaling and breaks training. Raw [0, 255] is passed directly. |
| `input_shape` (not `input_tensor`) for EfficientNetB0 | Keeps EfficientNetB0 as a named nested submodel, required for fine-tuning (per-layer control) and Grad-CAM (accessing `top_conv` by name across a graph boundary). |
| Two-phase training | Phase 1 trains only the head quickly and cheaply, giving the random head a good starting point. Phase 2 fine-tunes with a much lower LR to refine higher-level features without destroying ImageNet weights. |
| Two chained models for Grad-CAM | Keras can't build a Model crossing a nested submodel's graph boundary. Splitting into `_conv_model` + `_tail_model` allows `GradientTape` to watch the intermediate tensor between them. |
| `_ColorButton` (Label-based) instead of `tk.Button` | On macOS Aqua, `tk.Button` ignores custom `bg`/`fg` colors. `tk.Label` with click bindings always respects them on all platforms. |
| Background threads for capture and Grad-CAM | Both operations can take several seconds. Running them on the main thread would freeze the UI. `root.after(0, callback)` schedules UI updates safely back on the main thread. |
| Lazy TF/Grad-CAM loading | TensorFlow import + model load adds 2–5 seconds of startup time. Deferring it to the first Explain click means the app opens instantly. |
| Class weight balancing | Prevents the optimizer from learning to always predict the majority class. Especially important when class sizes differ after capping at 1800 per class. |

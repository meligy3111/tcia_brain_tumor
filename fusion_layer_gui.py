from __future__ import annotations

import json
import os
import random
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk


PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "archive" / "Testing"
CLASS_NAMES_PATH = PROJECT_DIR / "class_names.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
MODEL_PRIORITY = [
    "fusion_layer_model.keras",
    "fusion_model.keras",
    "fusionnet.keras",
    "new_resnet18_rnn_best.keras",
    "new_resnet18_rnn_final.keras",
    "tumor_resnet18_model.keras",
    "tumor_model.keras",
]


try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover - shown in the GUI at runtime.
    Image = None
    ImageTk = None


@dataclass
class PredictionResult:
    image_path: Path
    expected_label: str | None
    predicted_label: str
    confidence: float
    probabilities: list[tuple[str, float]]
    preprocess_mode: str


def load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.exists():
        try:
            with CLASS_NAMES_PATH.open("r", encoding="utf-8") as handle:
                names = json.load(handle)
            if isinstance(names, list) and names:
                return [str(name) for name in names]
        except (OSError, json.JSONDecodeError):
            pass
    return DEFAULT_CLASSES.copy()


def discover_models() -> list[Path]:
    models = list(PROJECT_DIR.glob("*.keras")) + list(PROJECT_DIR.glob("*.h5"))
    priority = {name.lower(): idx for idx, name in enumerate(MODEL_PRIORITY)}
    return sorted(
        models,
        key=lambda path: (priority.get(path.name.lower(), 999), path.name.lower()),
    )


def discover_test_images(class_name: str | None = None) -> list[Path]:
    if not TEST_DIR.exists():
        return []

    search_root = TEST_DIR / class_name if class_name and class_name != "All" else TEST_DIR
    if not search_root.exists():
        return []

    return sorted(
        path
        for path in search_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_from_path(path: Path, class_names: list[str]) -> str | None:
    parent = path.parent.name
    return parent if parent in class_names else None


def flatten_layers(model: Any) -> list[Any]:
    layers: list[Any] = []
    for layer in getattr(model, "layers", []):
        layers.append(layer)
        if hasattr(layer, "layers"):
            layers.extend(flatten_layers(layer))
    return layers


def infer_input_size(model: Any) -> tuple[int, int]:
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list):
        shape = shape[0]
    if shape and len(shape) >= 3:
        height = shape[1] or 224
        width = shape[2] or 224
        return int(width), int(height)
    return (224, 224)


def has_rescaling_layer(model: Any) -> bool:
    return any(layer.__class__.__name__ == "Rescaling" for layer in flatten_layers(model))


def has_fusion_layer(model: Any) -> bool:
    for layer in flatten_layers(model):
        layer_name = getattr(layer, "name", "").lower()
        layer_type = layer.__class__.__name__.lower()
        if "fusion" in layer_name or layer_type == "concatenate":
            return True
    return False


def describe_model(model: Any, model_path: Path) -> str:
    input_size = infer_input_size(model)
    layers = flatten_layers(model)
    fusion_state = "Fusion/Concat layer: found" if has_fusion_layer(model) else "Fusion/Concat layer: not found"
    rescale_state = "Rescaling layer: found" if has_rescaling_layer(model) else "Rescaling layer: not found"
    return (
        f"Model: {model_path.name}\n"
        f"Name: {getattr(model, 'name', 'unknown')}\n"
        f"Input: {getattr(model, 'input_shape', 'unknown')} -> {input_size[0]}x{input_size[1]}\n"
        f"Output: {getattr(model, 'output_shape', 'unknown')}\n"
        f"Layers: {len(layers)}\n"
        f"{fusion_state}\n"
        f"{rescale_state}"
    )


def import_runtime_modules() -> tuple[Any, Any]:
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import numpy as np
    import tensorflow as tf

    return np, tf


def resolve_preprocess_mode(requested_mode: str, model: Any) -> str:
    if requested_mode == "Auto":
        return "0-255" if has_rescaling_layer(model) else "0-1"
    return requested_mode


def prepare_image_array(
    image_path: Path,
    target_size: tuple[int, int],
    preprocess_mode: str,
    model: Any,
    np: Any,
    tf: Any,
) -> tuple[Any, str]:
    if Image is None:
        raise RuntimeError("Pillow is required to load images. Install it with: pip install pillow")

    image = Image.open(image_path).convert("RGB")
    image = image.resize(target_size, image_resample_filter())
    array = np.asarray(image, dtype="float32")

    active_mode = resolve_preprocess_mode(preprocess_mode, model)
    if active_mode == "0-1":
        array = array / 255.0
    elif active_mode == "0-255":
        pass
    elif active_mode == "ResNet50":
        array = tf.keras.applications.resnet50.preprocess_input(array)
    else:
        raise ValueError(f"Unknown preprocess mode: {active_mode}")

    return np.expand_dims(array, axis=0), active_mode


def image_resample_filter() -> Any:
    if Image is None:
        return None
    return getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)


def normalize_predictions(raw_output: Any, class_names: list[str], np: Any) -> list[tuple[str, float]]:
    output = raw_output[0] if isinstance(raw_output, list) else raw_output
    values = np.asarray(output)
    if values.ndim > 1:
        values = values[0]
    values = values.astype("float64")

    if values.size != len(class_names):
        raise ValueError(
            f"Model returned {values.size} outputs, but {len(class_names)} class names are configured."
        )

    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-3):
        values = np.exp(values - np.max(values))
        values = values / values.sum()

    return [(class_names[idx], float(values[idx])) for idx in range(len(class_names))]


class FusionLayerTesterApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Fusion Layer Tester")
        self.root.geometry("980x680")
        self.root.minsize(900, 620)

        self.class_names = load_class_names()
        self.models = discover_models()
        self.model: Any | None = None
        self.model_path: Path | None = None
        self.selected_image: Path | None = None
        self.preview_photo: Any | None = None
        self.queue: Queue[tuple[str, Any]] = Queue()
        self.busy = False

        self.model_var = tk.StringVar(value=str(self.models[0]) if self.models else "")
        self.preprocess_var = tk.StringVar(value="Auto")
        self.sample_class_var = tk.StringVar(value="All")
        self.status_var = tk.StringVar(value="Ready")
        self.file_var = tk.StringVar(value="No image selected")
        self.expected_var = tk.StringVar(value="-")
        self.prediction_var = tk.StringVar(value="-")
        self.confidence_var = tk.StringVar(value="-")

        self.prob_vars: dict[str, tk.StringVar] = {}
        self.prob_bars: dict[str, ttk.Progressbar] = {}

        self.configure_style()
        self.build_layout()
        self.root.after(100, self.poll_queue)

        if self.models:
            self.root.after(250, self.load_selected_model)
        else:
            self.log("No .keras or .h5 model was found in the project folder.")

    def configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Result.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Muted.TLabel", foreground="#667085")
        style.configure("Accent.TButton", padding=(12, 7))
        style.configure("Horizontal.TProgressbar", thickness=14)

    def build_layout(self) -> None:
        root_frame = ttk.Frame(self.root, padding=16)
        root_frame.pack(fill=tk.BOTH, expand=True)

        header = ttk.Frame(root_frame)
        header.pack(fill=tk.X)
        ttk.Label(header, text="Fusion Layer Tester", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(header, textvariable=self.status_var, style="Muted.TLabel").pack(side=tk.RIGHT)

        controls = ttk.LabelFrame(root_frame, text="Model")
        controls.pack(fill=tk.X, pady=(12, 10))
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="Model file").grid(row=0, column=0, padx=8, pady=8, sticky="w")
        self.model_combo = ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=[str(path) for path in self.models],
            state="readonly" if self.models else "normal",
        )
        self.model_combo.grid(row=0, column=1, padx=8, pady=8, sticky="ew")
        ttk.Button(controls, text="Browse", command=self.browse_model).grid(row=0, column=2, padx=4, pady=8)
        ttk.Button(controls, text="Load", command=self.load_selected_model).grid(row=0, column=3, padx=4, pady=8)
        ttk.Button(controls, text="Refresh", command=self.refresh_models).grid(row=0, column=4, padx=8, pady=8)

        ttk.Label(controls, text="Preprocess").grid(row=1, column=0, padx=8, pady=(0, 8), sticky="w")
        ttk.Combobox(
            controls,
            textvariable=self.preprocess_var,
            values=["Auto", "0-1", "0-255", "ResNet50"],
            state="readonly",
            width=14,
        ).grid(row=1, column=1, padx=8, pady=(0, 8), sticky="w")

        body = ttk.Frame(root_frame)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(body, text="Image")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        image_controls = ttk.Frame(left)
        image_controls.grid(row=0, column=0, sticky="ew", padx=10, pady=10)
        ttk.Button(image_controls, text="Choose Image", command=self.choose_image).pack(side=tk.LEFT)
        ttk.Label(image_controls, text="Test class").pack(side=tk.LEFT, padx=(14, 6))
        ttk.Combobox(
            image_controls,
            textvariable=self.sample_class_var,
            values=["All"] + self.class_names,
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT)
        ttk.Button(image_controls, text="Random Sample", command=self.pick_random_sample).pack(side=tk.LEFT, padx=8)

        preview_shell = ttk.Frame(left, padding=10)
        preview_shell.grid(row=1, column=0, sticky="nsew")
        preview_shell.rowconfigure(0, weight=1)
        preview_shell.columnconfigure(0, weight=1)
        self.image_label = tk.Label(
            preview_shell,
            text="Select an MRI image",
            bg="#101828",
            fg="#f2f4f7",
            anchor="center",
            font=("Segoe UI", 12),
        )
        self.image_label.grid(row=0, column=0, sticky="nsew")

        ttk.Label(left, textvariable=self.file_var, style="Muted.TLabel").grid(
            row=2, column=0, sticky="ew", padx=10, pady=(0, 10)
        )

        right = ttk.LabelFrame(body, text="Prediction")
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(4, weight=1)

        action_row = ttk.Frame(right)
        action_row.grid(row=0, column=0, sticky="ew", padx=10, pady=10)
        ttk.Button(action_row, text="Predict", style="Accent.TButton", command=self.predict_selected).pack(side=tk.LEFT)
        ttk.Button(action_row, text="Evaluate Test Set", command=self.evaluate_test_set).pack(side=tk.LEFT, padx=8)

        summary = ttk.Frame(right)
        summary.grid(row=1, column=0, sticky="ew", padx=10)
        summary.columnconfigure(1, weight=1)
        ttk.Label(summary, text="Expected").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Label(summary, textvariable=self.expected_var).grid(row=0, column=1, sticky="w", padx=8, pady=2)
        ttk.Label(summary, text="Predicted").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Label(summary, textvariable=self.prediction_var, style="Result.TLabel").grid(
            row=1, column=1, sticky="w", padx=8, pady=2
        )
        ttk.Label(summary, text="Confidence").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Label(summary, textvariable=self.confidence_var).grid(row=2, column=1, sticky="w", padx=8, pady=2)

        probabilities = ttk.LabelFrame(right, text="Class Probabilities")
        probabilities.grid(row=2, column=0, sticky="ew", padx=10, pady=10)
        probabilities.columnconfigure(1, weight=1)
        for row, class_name in enumerate(self.class_names):
            ttk.Label(probabilities, text=class_name).grid(row=row, column=0, sticky="w", padx=8, pady=5)
            bar = ttk.Progressbar(probabilities, maximum=100)
            bar.grid(row=row, column=1, sticky="ew", padx=8, pady=5)
            value_var = tk.StringVar(value="0.00%")
            ttk.Label(probabilities, textvariable=value_var, width=9).grid(row=row, column=2, padx=8, pady=5)
            self.prob_bars[class_name] = bar
            self.prob_vars[class_name] = value_var

        model_info = ttk.LabelFrame(right, text="Model Info")
        model_info.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.model_info = tk.Text(model_info, height=7, wrap="word", borderwidth=0)
        self.model_info.pack(fill=tk.X, padx=8, pady=8)
        self.model_info.configure(state=tk.DISABLED)

        log_frame = ttk.LabelFrame(right, text="Evaluation Log")
        log_frame.grid(row=4, column=0, sticky="nsew", padx=10, pady=(0, 10))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=8, wrap="word")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

    def set_busy(self, busy: bool, status: str | None = None) -> None:
        self.busy = busy
        if status:
            self.status_var.set(status)

    def log(self, message: str) -> None:
        self.log_text.insert(tk.END, message.rstrip() + "\n")
        self.log_text.see(tk.END)

    def set_model_info(self, text: str) -> None:
        self.model_info.configure(state=tk.NORMAL)
        self.model_info.delete("1.0", tk.END)
        self.model_info.insert("1.0", text)
        self.model_info.configure(state=tk.DISABLED)

    def browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Keras model",
            initialdir=PROJECT_DIR,
            filetypes=[("Keras models", "*.keras *.h5"), ("All files", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def refresh_models(self) -> None:
        self.models = discover_models()
        values = [str(path) for path in self.models]
        self.model_combo.configure(values=values, state="readonly" if values else "normal")
        if values and (not self.model_var.get() or not Path(self.model_var.get()).exists()):
            self.model_var.set(values[0])
        self.log(f"Found {len(values)} model file(s).")

    def load_selected_model(self) -> None:
        if self.busy:
            return
        model_path = Path(self.model_var.get().strip())
        if not model_path.exists():
            messagebox.showerror("Model not found", f"Could not find model:\n{model_path}")
            return

        self.set_busy(True, f"Loading {model_path.name}...")
        self.log(f"Loading model: {model_path}")

        def worker() -> None:
            try:
                _, tf = import_runtime_modules()
                model = tf.keras.models.load_model(model_path, compile=False)
                info = describe_model(model, model_path)
                self.queue.put(("model_loaded", (model, model_path, info)))
            except Exception:
                self.queue.put(("error", traceback.format_exc()))

        threading.Thread(target=worker, daemon=True).start()

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select MRI image",
            initialdir=TEST_DIR if TEST_DIR.exists() else PROJECT_DIR,
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if path:
            self.set_selected_image(Path(path))

    def pick_random_sample(self) -> None:
        class_name = self.sample_class_var.get()
        images = discover_test_images(class_name)
        if not images:
            messagebox.showwarning("No images", f"No test images found for: {class_name}")
            return
        self.set_selected_image(random.choice(images))

    def set_selected_image(self, path: Path) -> None:
        self.selected_image = path
        self.file_var.set(str(path.relative_to(PROJECT_DIR)) if path.is_relative_to(PROJECT_DIR) else str(path))
        self.expected_var.set(label_from_path(path, self.class_names) or "-")
        self.prediction_var.set("-")
        self.confidence_var.set("-")
        self.reset_probability_bars()
        self.show_preview(path)

    def show_preview(self, path: Path) -> None:
        if Image is None or ImageTk is None:
            self.image_label.configure(text="Pillow is not installed", image="")
            return
        try:
            image = Image.open(path).convert("RGB")
            image.thumbnail((430, 430), image_resample_filter())
            self.preview_photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.preview_photo, text="")
        except Exception as exc:
            self.image_label.configure(text=f"Could not preview image:\n{exc}", image="")

    def reset_probability_bars(self) -> None:
        for class_name in self.class_names:
            self.prob_bars[class_name]["value"] = 0
            self.prob_vars[class_name].set("0.00%")

    def predict_selected(self) -> None:
        if self.busy:
            return
        if self.model is None:
            messagebox.showwarning("No model", "Load a model first.")
            return
        if self.selected_image is None:
            messagebox.showwarning("No image", "Choose an image first.")
            return

        model = self.model
        image_path = self.selected_image
        preprocess_mode = self.preprocess_var.get()
        target_size = infer_input_size(model)
        self.set_busy(True, "Running prediction...")

        def worker() -> None:
            try:
                np, tf = import_runtime_modules()
                batch, active_mode = prepare_image_array(image_path, target_size, preprocess_mode, model, np, tf)
                raw = model.predict(batch, verbose=0)
                probabilities = normalize_predictions(raw, self.class_names, np)
                top_label, top_prob = max(probabilities, key=lambda item: item[1])
                result = PredictionResult(
                    image_path=image_path,
                    expected_label=label_from_path(image_path, self.class_names),
                    predicted_label=top_label,
                    confidence=top_prob,
                    probabilities=probabilities,
                    preprocess_mode=active_mode,
                )
                self.queue.put(("prediction_done", result))
            except Exception:
                self.queue.put(("error", traceback.format_exc()))

        threading.Thread(target=worker, daemon=True).start()

    def evaluate_test_set(self) -> None:
        if self.busy:
            return
        if self.model is None:
            messagebox.showwarning("No model", "Load a model first.")
            return

        images = discover_test_images("All")
        labeled_images = [path for path in images if label_from_path(path, self.class_names) is not None]
        if not labeled_images:
            messagebox.showwarning("No test set", f"No labeled images found under:\n{TEST_DIR}")
            return

        model = self.model
        preprocess_mode = self.preprocess_var.get()
        target_size = infer_input_size(model)
        self.set_busy(True, "Evaluating test set...")
        self.log(f"Evaluating {len(labeled_images)} test image(s)...")

        def worker() -> None:
            try:
                np, tf = import_runtime_modules()
                class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
                true_labels: list[int] = []
                pred_labels: list[int] = []
                active_mode = resolve_preprocess_mode(preprocess_mode, model)
                batch_size = 16

                for start in range(0, len(labeled_images), batch_size):
                    batch_paths = labeled_images[start : start + batch_size]
                    arrays = []
                    labels = []
                    for path in batch_paths:
                        batch, active_mode = prepare_image_array(path, target_size, preprocess_mode, model, np, tf)
                        arrays.append(batch[0])
                        labels.append(class_to_idx[label_from_path(path, self.class_names)])
                    raw = model.predict(np.asarray(arrays), verbose=0)
                    probs = raw[0] if isinstance(raw, list) else raw
                    pred = np.argmax(probs, axis=1)
                    true_labels.extend(labels)
                    pred_labels.extend([int(value) for value in pred])
                    self.queue.put(("eval_progress", min(start + batch_size, len(labeled_images))))

                report = self.build_evaluation_report(true_labels, pred_labels, active_mode, np)
                self.queue.put(("eval_done", report))
            except Exception:
                self.queue.put(("error", traceback.format_exc()))

        threading.Thread(target=worker, daemon=True).start()

    def build_evaluation_report(
        self,
        true_labels: list[int],
        pred_labels: list[int],
        preprocess_mode: str,
        np: Any,
    ) -> str:
        true_array = np.asarray(true_labels)
        pred_array = np.asarray(pred_labels)
        total = int(true_array.size)
        correct = int((true_array == pred_array).sum())
        accuracy = correct / total if total else 0.0

        lines = [
            "",
            "Evaluation summary",
            f"Preprocess: {preprocess_mode}",
            f"Total: {total}",
            f"Correct: {correct}",
            f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)",
            "",
            "Per-class accuracy",
        ]

        confusion = np.zeros((len(self.class_names), len(self.class_names)), dtype=int)
        for truth, pred in zip(true_array, pred_array):
            confusion[int(truth), int(pred)] += 1

        for idx, class_name in enumerate(self.class_names):
            support = int((true_array == idx).sum())
            class_correct = int(confusion[idx, idx])
            class_acc = class_correct / support if support else 0.0
            lines.append(f"{class_name:12s}: {class_acc:.4f} ({class_correct}/{support})")

        header = "true\\pred    " + " ".join(f"{name[:4]:>6s}" for name in self.class_names)
        lines.extend(["", "Confusion matrix", header])
        for idx, class_name in enumerate(self.class_names):
            values = " ".join(f"{int(value):6d}" for value in confusion[idx])
            lines.append(f"{class_name[:10]:10s} {values}")
        return "\n".join(lines)

    def apply_prediction(self, result: PredictionResult) -> None:
        self.expected_var.set(result.expected_label or "-")
        self.prediction_var.set(result.predicted_label)
        self.confidence_var.set(f"{result.confidence:.4f} ({result.confidence * 100:.2f}%)")
        for class_name, value in result.probabilities:
            self.prob_bars[class_name]["value"] = value * 100
            self.prob_vars[class_name].set(f"{value * 100:.2f}%")
        self.log(
            f"{result.image_path.name}: predicted={result.predicted_label} "
            f"confidence={result.confidence:.4f} preprocess={result.preprocess_mode}"
        )

    def poll_queue(self) -> None:
        try:
            while True:
                event, payload = self.queue.get_nowait()
                if event == "model_loaded":
                    model, model_path, info = payload
                    self.model = model
                    self.model_path = model_path
                    self.set_model_info(info)
                    self.log("Model loaded successfully.")
                    self.set_busy(False, f"Loaded {model_path.name}")
                elif event == "prediction_done":
                    self.apply_prediction(payload)
                    self.set_busy(False, "Prediction finished")
                elif event == "eval_progress":
                    self.status_var.set(f"Evaluated {payload} image(s)...")
                elif event == "eval_done":
                    self.log(payload)
                    self.set_busy(False, "Evaluation finished")
                elif event == "error":
                    self.log(payload)
                    self.set_busy(False, "Error")
                    messagebox.showerror("Error", payload.splitlines()[-1] if payload else "Unknown error")
        except Empty:
            pass
        self.root.after(100, self.poll_queue)


def main() -> None:
    root = tk.Tk()
    app = FusionLayerTesterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

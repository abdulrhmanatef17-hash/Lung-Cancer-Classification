
import csv
import importlib.util
import threading
import queue
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np

from PIL import Image, ImageTk


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

RESULTS_PATH = BASE_PATH / "Results"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#0B1120"
PANEL = "#111C2E"
CARD = "#162235"
BORDER = "#29384D"

TEXT = "#F1F5F9"
MUTED = "#94A3B8"
BLUE = "#38BDF8"
GREEN = "#22C55E"
ORANGE = "#F59E0B"
RED = "#EF4444"

IMAGE_SIZE = 250

MODEL_NAMES = [
    "ResNet50 + FC",
    "GoogLeNet + FC",
    "ResNet50 + SVM",
    "GoogLeNet + SVM"
]

SHORT_CLASSES = [
    "ACA",
    "Normal",
    "SCC"
]


# ==========================================
# Import Prediction Engine
# ==========================================

spec = importlib.util.spec_from_file_location(
    "prediction_engine",
    BASE_PATH / "Image Prediction.py"
)

engine = importlib.util.module_from_spec(spec)

spec.loader.exec_module(engine)


# ==========================================
# Load Test Accuracies
# ==========================================

def load_test_accuracies():

    accuracies = {}

    path = (
        RESULTS_PATH /
        "Final Models Comparison.csv"
    )

    if path.exists():

        with open(
            path,
            newline="",
            encoding="utf-8-sig"
        ) as file:

            for row in csv.DictReader(file):

                accuracies[row["Model"]] = float(
                    row["Test Accuracy"]
                )

    return accuracies


# ==========================================
# Prediction Card
# ==========================================

class PredictionCard(ctk.CTkFrame):

    def __init__(
            self,
            parent,
            model_name,
            test_accuracy=None
    ):

        super().__init__(
            parent,
            fg_color=CARD,
            corner_radius=14,
            border_width=1,
            border_color=BORDER
        )

        self.model_name = model_name

        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self,
            text=model_name,
            font=("Segoe UI", 17, "bold"),
            text_color=TEXT
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=16,
            pady=(12, 0)
        )

        approach = (
            "Deep Learning + Machine Learning"
            if "SVM" in model_name
            else "Deep Learning"
        )

        ctk.CTkLabel(
            self,
            text=approach,
            font=("Segoe UI", 11),
            text_color=MUTED
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=16
        )

        self.prediction_label = ctk.CTkLabel(
            self,
            text="Awaiting analysis",
            font=("Segoe UI", 15, "bold"),
            text_color=BLUE,
            wraplength=320
        )

        self.prediction_label.grid(
            row=2,
            column=0,
            sticky="w",
            padx=16,
            pady=(8, 0)
        )

        self.confidence_label = ctk.CTkLabel(
            self,
            text="--%",
            font=("Segoe UI", 29, "bold"),
            text_color=GREEN
        )

        self.confidence_label.grid(
            row=3,
            column=0,
            sticky="w",
            padx=16
        )

        ctk.CTkLabel(
            self,
            text="Estimated Probability",
            font=("Segoe UI", 11),
            text_color=MUTED
        ).grid(
            row=4,
            column=0,
            sticky="w",
            padx=16
        )

        self.probability_bars = []
        self.probability_labels = []

        for index, name in enumerate(SHORT_CLASSES):

            line = ctk.CTkFrame(
                self,
                fg_color="transparent"
            )

            line.grid(
                row=5 + index,
                column=0,
                sticky="ew",
                padx=16,
                pady=3
            )

            line.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(
                line,
                text=name,
                width=50,
                anchor="w",
                font=("Segoe UI", 11)
            ).grid(
                row=0,
                column=0
            )

            bar = ctk.CTkProgressBar(
                line,
                height=7,
                progress_color=BLUE,
                fg_color=BORDER
            )

            bar.grid(
                row=0,
                column=1,
                sticky="ew",
                padx=8
            )

            bar.set(0)

            value = ctk.CTkLabel(
                line,
                text="--%",
                width=65,
                font=("Segoe UI", 11)
            )

            value.grid(
                row=0,
                column=2
            )

            self.probability_bars.append(bar)
            self.probability_labels.append(value)

        self.time_label = ctk.CTkLabel(
            self,
            text="Inference: -- ms",
            font=("Segoe UI", 11),
            text_color=MUTED
        )

        self.time_label.grid(
            row=8,
            column=0,
            sticky="w",
            padx=16,
            pady=(8, 0)
        )

        accuracy_text = (
            f"Test Accuracy: {test_accuracy:.2f}%"
            if test_accuracy is not None
            else "Test Accuracy: unavailable"
        )

        ctk.CTkLabel(
            self,
            text=accuracy_text,
            font=("Segoe UI", 12, "bold"),
            text_color=BLUE
        ).grid(
            row=9,
            column=0,
            sticky="w",
            padx=16,
            pady=(0, 12)
        )

    # ======================================
    # Update Prediction Card
    # ======================================

    def update_result(self, result):

        self.prediction_label.configure(
            text=result["Prediction"]
        )

        self.confidence_label.configure(
            text=f"{result['Confidence']:.2f}%"
        )

        self.time_label.configure(
            text=(
                f"Inference: "
                f"{result['Inference Time']:.2f} ms"
            )
        )

        for index, probability in enumerate(
                result["Probabilities"]
        ):

            probability = float(probability)

            self.probability_bars[index].set(
                probability / 100
            )

            self.probability_bars[index].configure(
                progress_color=(
                    GREEN
                    if index == result["Class Index"]
                    else BLUE
                )
            )

            self.probability_labels[index].configure(
                text=f"{probability:.2f}%"
            )

    # ======================================
    # Reset Prediction Card
    # ======================================

    def reset(self):

        self.prediction_label.configure(
            text="Awaiting analysis"
        )

        self.confidence_label.configure(
            text="--%"
        )

        self.time_label.configure(
            text="Inference: -- ms"
        )

        for bar, label in zip(
                self.probability_bars,
                self.probability_labels
        ):

            bar.set(0)

            bar.configure(
                progress_color=BLUE
            )

            label.configure(
                text="--%"
            )


# ==========================================
# Main Application
# ==========================================

class LungCancerAI(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("Lung Cancer AI")

        self.geometry("1450x950")

        self.minsize(1000, 700)

        self.configure(fg_color=BG)

        self.image_path = None

        self.original_image = None

        self.results = None

        self.overlays = None

        self.busy = False

        # Image references

        self.image_refs = {}

        self.image_labels = {}

        self.cards = {}

        # Thread-safe communication

        self.analysis_queue = queue.Queue()

        self.test_accuracies = (
            load_test_accuracies()
        )

        self.build_ui()

        self.after(
            100,
            self.process_analysis_queue
        )

        self.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

    # ======================================
    # Build User Interface
    # ======================================

    def build_ui(self):

        self.grid_columnconfigure(0, weight=1)

        self.grid_rowconfigure(1, weight=1)

        # Header

        header = ctk.CTkFrame(
            self,
            fg_color=PANEL,
            corner_radius=0
        )

        header.grid(
            row=0,
            column=0,
            sticky="ew"
        )

        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="LUNG CANCER AI",
            font=("Segoe UI", 30, "bold"),
            text_color=TEXT
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=25,
            pady=(16, 0)
        )

        ctk.CTkLabel(
            header,
            text=(
                "Histopathological Image Classification"
                " | Comparative AI System"
            ),
            font=("Segoe UI", 13),
            text_color=MUTED
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=25,
            pady=(0, 16)
        )

        device_text = (
            "CUDA GPU"
            if engine.DEVICE.type == "cuda"
            else "CPU"
        )

        ctk.CTkLabel(
            header,
            text=device_text,
            font=("Segoe UI", 13, "bold"),
            text_color=GREEN,
            fg_color="#15352C",
            corner_radius=8,
            width=110,
            height=34
        ).grid(
            row=0,
            column=1,
            rowspan=2,
            padx=25
        )

        # Main Content

        content = ctk.CTkScrollableFrame(
            self,
            fg_color=BG
        )

        content.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=15,
            pady=10
        )

        content.grid_columnconfigure(0, weight=1)

        # Toolbar

        toolbar = ctk.CTkFrame(
            content,
            fg_color=PANEL,
            corner_radius=12
        )

        toolbar.grid(
            row=0,
            column=0,
            sticky="ew",
            pady=(0, 12)
        )

        for index in range(4):

            toolbar.grid_columnconfigure(
                index,
                weight=1
            )

        self.upload_button = ctk.CTkButton(
            toolbar,
            text="Upload Image",
            command=self.upload_image,
            height=42,
            font=("Segoe UI", 13, "bold")
        )

        self.analyse_button = ctk.CTkButton(
            toolbar,
            text="Analyse Image",
            command=self.start_analysis,
            height=42,
            fg_color="#0284C7",
            font=("Segoe UI", 13, "bold"),
            state="disabled"
        )

        self.export_button = ctk.CTkButton(
            toolbar,
            text="Export Results",
            command=self.export_results,
            height=42,
            fg_color="#15803D",
            font=("Segoe UI", 13, "bold"),
            state="disabled"
        )

        self.clear_button = ctk.CTkButton(
            toolbar,
            text="Clear Results",
            command=self.clear_results,
            height=42,
            fg_color="#334155",
            font=("Segoe UI", 13, "bold")
        )

        buttons = [
            self.upload_button,
            self.analyse_button,
            self.export_button,
            self.clear_button
        ]

        for index, button in enumerate(buttons):

            button.grid(
                row=0,
                column=index,
                sticky="ew",
                padx=8,
                pady=12
            )

        # Selected File

        self.file_label = ctk.CTkLabel(
            content,
            text="No image selected",
            font=("Segoe UI", 12),
            text_color=MUTED
        )

        self.file_label.grid(
            row=1,
            column=0,
            sticky="w",
            padx=8,
            pady=(0, 8)
        )

        # Image Panels

        image_section = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )

        image_section.grid(
            row=2,
            column=0,
            sticky="ew",
            pady=(0, 12)
        )

        image_titles = [
            "Original Image",
            "ResNet50 FC Grad-CAM",
            "GoogLeNet FC Grad-CAM"
        ]

        for index, title in enumerate(image_titles):

            image_section.grid_columnconfigure(
                index,
                weight=1
            )

            frame = ctk.CTkFrame(
                image_section,
                fg_color=PANEL,
                corner_radius=12
            )

            frame.grid(
                row=0,
                column=index,
                sticky="nsew",
                padx=5
            )

            ctk.CTkLabel(
                frame,
                text=title,
                font=("Segoe UI", 14, "bold"),
                text_color=TEXT
            ).pack(
                pady=(12, 5)
            )

            image_container = ctk.CTkFrame(
                frame,
                width=IMAGE_SIZE,
                height=IMAGE_SIZE,
                fg_color="#0B1424",
                corner_radius=0
            )

            image_container.pack(
                padx=10,
                pady=(0, 12)
            )

            image_container.pack_propagate(False)

            label = tk.Label(
                image_container,
                text="No image",
                background="#0B1424",
                foreground=MUTED,
                font=("Segoe UI", 12),
                borderwidth=0,
                highlightthickness=0
            )

            label.pack(
                fill="both",
                expand=True
            )

            label.image = None

            self.image_labels[title] = label

        # Classification Results

        ctk.CTkLabel(
            content,
            text="Comparative Classification Results",
            font=("Segoe UI", 21, "bold"),
            text_color=TEXT
        ).grid(
            row=3,
            column=0,
            sticky="w",
            padx=8,
            pady=(5, 10)
        )

        cards_section = ctk.CTkFrame(
            content,
            fg_color="transparent"
        )

        cards_section.grid(
            row=4,
            column=0,
            sticky="ew"
        )

        cards_section.grid_columnconfigure(
            0,
            weight=1
        )

        cards_section.grid_columnconfigure(
            1,
            weight=1
        )

        for index, model_name in enumerate(
                MODEL_NAMES
        ):

            card = PredictionCard(
                cards_section,
                model_name,
                self.test_accuracies.get(model_name)
            )

            card.grid(
                row=index // 2,
                column=index % 2,
                sticky="nsew",
                padx=5,
                pady=5
            )

            self.cards[model_name] = card

        # Model Agreement

        self.agreement_label = ctk.CTkLabel(
            content,
            text="Model Agreement: Awaiting analysis",
            font=("Segoe UI", 15, "bold"),
            fg_color=PANEL,
            corner_radius=10,
            height=45,
            text_color=MUTED
        )

        self.agreement_label.grid(
            row=5,
            column=0,
            sticky="ew",
            pady=12
        )

        # Footer

        footer = ctk.CTkFrame(
            self,
            fg_color=PANEL,
            corner_radius=0
        )

        footer.grid(
            row=2,
            column=0,
            sticky="ew"
        )

        footer.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            footer,
            text="Ready",
            font=("Segoe UI", 12),
            text_color=GREEN
        )

        self.status_label.grid(
            row=0,
            column=0,
            sticky="w",
            padx=20,
            pady=10
        )

        ctk.CTkLabel(
            footer,
            text=(
                "Academic Research Only"
                " - Not for Clinical Diagnosis"
            ),
            font=("Segoe UI", 11),
            text_color=MUTED
        ).grid(
            row=0,
            column=1,
            padx=20
        )

    # ======================================
    # Safe Image Display
    # ======================================

    def display_image(self, key, image):

        preview = image.copy().convert("RGB")

        preview.thumbnail(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS
        )

        label = self.image_labels[key]

        photo = ImageTk.PhotoImage(
            preview,
            master=self
        )

        old_photo = self.image_refs.get(key)

        label.configure(
            image=photo,
            text=""
        )

        label.image = photo

        self.image_refs[key] = photo

        del old_photo

    # ======================================
    # Safe Image Reset
    # ======================================

    def reset_image(
            self,
            key,
            text="No image"
    ):

        label = self.image_labels[key]

        label.configure(
            image="",
            text=text
        )

        label.image = None

        self.image_refs.pop(key, None)

    # ======================================
    # Upload Image
    # ======================================

    def upload_image(self):

        if self.busy:

            return

        path = filedialog.askopenfilename(
            parent=self,
            title="Select Histopathology Image",
            filetypes=[
                (
                    "Image Files",
                    "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"
                ),
                (
                    "All Files",
                    "*.*"
                )
            ]
        )

        if not path:

            return

        # Reject macOS metadata files (._filename)

        if Path(path).name.startswith("._"):

            messagebox.showwarning(
                "Invalid Image",
                "This is a macOS metadata file, not an actual image.\n\nPlease select a valid histopathology image.",
                parent=self
            )

            return

        try:

            with Image.open(path) as image:

                original = image.convert("RGB")

            self.clear_results()

            self.image_path = path

            self.original_image = original

            self.display_image(
                "Original Image",
                original
            )

            self.file_label.configure(
                text=Path(path).name
            )

            self.analyse_button.configure(
                state="normal"
            )

            self.status_label.configure(
                text="Image loaded successfully",
                text_color=GREEN
            )

        except Exception as error:

            self.status_label.configure(
                text="Image loading failed",
                text_color=RED
            )

            messagebox.showerror(
                "Image Error",
                str(error),
                parent=self
            )

    # ======================================
    # Start Analysis
    # ======================================

    def start_analysis(self):

        if self.busy or not self.image_path:

            return

        self.busy = True

        self.results = None

        self.overlays = None

        for card in self.cards.values():

            card.reset()

        self.agreement_label.configure(
            text="Model Agreement: Analysing...",
            text_color=MUTED
        )

        for key in [
            "ResNet50 FC Grad-CAM",
            "GoogLeNet FC Grad-CAM"
        ]:

            self.reset_image(
                key,
                "Analysing..."
            )

        for button in [
            self.upload_button,
            self.analyse_button,
            self.export_button,
            self.clear_button
        ]:

            button.configure(
                state="disabled"
            )

        self.status_label.configure(
            text="Analysing image using four models...",
            text_color=ORANGE
        )

        thread = threading.Thread(
            target=self.analysis_worker,
            args=(self.image_path,),
            daemon=True
        )

        thread.start()

    # ======================================
    # Background Analysis
    # ======================================

    def analysis_worker(self, path):

        try:

            original, results, overlays = (
                engine.analyse_image(path)
            )

            self.analysis_queue.put(
                (
                    "success",
                    original,
                    results,
                    overlays
                )
            )

        except Exception as error:

            self.analysis_queue.put(
                (
                    "error",
                    str(error)
                )
            )

    # ======================================
    # Process Background Results
    # ======================================

    def process_analysis_queue(self):

        try:

            while True:

                message = (
                    self.analysis_queue.get_nowait()
                )

                if message[0] == "success":

                    try:

                        self.analysis_completed(
                            message[1],
                            message[2],
                            message[3]
                        )

                    except Exception as error:

                        self.analysis_failed(
                            str(error)
                        )

                elif message[0] == "error":

                    self.analysis_failed(
                        message[1]
                    )

        except queue.Empty:

            pass

        finally:

            self.after(
                100,
                self.process_analysis_queue
            )

    # ======================================
    # Analysis Completed
    # ======================================

    def analysis_completed(
            self,
            original,
            results,
            overlays
    ):

        self.original_image = original

        self.results = results

        self.overlays = overlays

        for result in results:

            self.cards[
                result["Model"]
            ].update_result(result)

        for model_name, overlay in overlays.items():

            overlay_image = Image.fromarray(
                (
                    np.clip(overlay, 0, 1) * 255
                ).astype(np.uint8)
            )

            self.display_image(
                f"{model_name} FC Grad-CAM",
                overlay_image
            )

        classes = [
            result["Class Index"]
            for result in results
        ]

        counts = np.bincount(
            classes,
            minlength=3
        )

        agreement = int(counts.max())

        if agreement == 4:

            agreement_text = (
                "Model Agreement: 4/4"
                " - All models agree"
            )

            color = GREEN

        else:

            agreement_text = (
                f"Model Agreement: {agreement}/4"
                " - Models disagree"
            )

            color = ORANGE

        self.agreement_label.configure(
            text=agreement_text,
            text_color=color
        )

        self.busy = False

        self.upload_button.configure(
            state="normal"
        )

        self.analyse_button.configure(
            state="normal"
        )

        self.export_button.configure(
            state="normal"
        )

        self.clear_button.configure(
            state="normal"
        )

        self.status_label.configure(
            text="Analysis completed successfully",
            text_color=GREEN
        )

    # ======================================
    # Analysis Failed
    # ======================================

    def analysis_failed(self, error):

        self.busy = False

        self.results = None

        self.overlays = None

        for card in self.cards.values():

            card.reset()

        for key in [
            "ResNet50 FC Grad-CAM",
            "GoogLeNet FC Grad-CAM"
        ]:

            self.reset_image(key)

        self.upload_button.configure(
            state="normal"
        )

        self.analyse_button.configure(
            state=(
                "normal"
                if self.image_path
                else "disabled"
            )
        )

        self.clear_button.configure(
            state="normal"
        )

        self.export_button.configure(
            state="disabled"
        )

        self.status_label.configure(
            text="Analysis failed",
            text_color=RED
        )

        self.agreement_label.configure(
            text="Model Agreement: Unavailable",
            text_color=MUTED
        )

        messagebox.showerror(
            "Analysis Error",
            error,
            parent=self
        )

    # ======================================
    # Export Results
    # ======================================

    def export_results(self):

        if self.busy or self.results is None:

            return

        try:

            folder = engine.export_results(
                self.image_path,
                self.original_image,
                self.results,
                self.overlays
            )

            lines = [
                "LUNG CANCER AI",
                "COMPARATIVE ANALYSIS REPORT",
                "=" * 60,
                f"Image: {Path(self.image_path).name}",
                ""
            ]

            for result in self.results:

                model_name = result["Model"]

                accuracy = self.test_accuracies.get(
                    model_name
                )

                accuracy_text = (
                    f"{accuracy:.2f}%"
                    if accuracy is not None
                    else "Unavailable"
                )

                lines.extend([
                    f"Model: {model_name}",

                    f"Prediction: "
                    f"{result['Prediction']}",

                    f"Estimated Probability: "
                    f"{result['Confidence']:.2f}%",

                    f"Inference Time: "
                    f"{result['Inference Time']:.2f} ms",

                    f"Test Accuracy: {accuracy_text}",

                    "",

                    "Class Probabilities:"
                ])

                for name, probability in zip(
                        SHORT_CLASSES,
                        result["Probabilities"]
                ):

                    lines.append(
                        f"{name}: {probability:.2f}%"
                    )

                lines.extend([
                    "-" * 60,
                    ""
                ])

            lines.extend([
                self.agreement_label.cget("text"),
                "",
                "Grad-CAM explains FC predictions only.",
                "Probabilities are model estimates.",
                "Academic research only.",
                "Not for clinical diagnosis."
            ])

            (
                folder / "Analysis Summary.txt"
            ).write_text(
                "\n".join(lines),
                encoding="utf-8"
            )

            self.status_label.configure(
                text="Results exported successfully",
                text_color=GREEN
            )

            messagebox.showinfo(
                "Export Successful",
                f"Results saved to:\n\n{folder}",
                parent=self
            )

        except Exception as error:

            self.status_label.configure(
                text="Export failed",
                text_color=RED
            )

            messagebox.showerror(
                "Export Error",
                str(error),
                parent=self
            )

    # ======================================
    # Clear Results
    # ======================================

    def clear_results(self):

        if self.busy:

            return

        self.image_path = None

        self.original_image = None

        self.results = None

        self.overlays = None

        for key in self.image_labels:

            self.reset_image(key)

        for card in self.cards.values():

            card.reset()

        self.file_label.configure(
            text="No image selected"
        )

        self.agreement_label.configure(
            text="Model Agreement: Awaiting analysis",
            text_color=MUTED
        )

        self.upload_button.configure(
            state="normal"
        )

        self.analyse_button.configure(
            state="disabled"
        )

        self.export_button.configure(
            state="disabled"
        )

        self.clear_button.configure(
            state="normal"
        )

        self.status_label.configure(
            text="Ready",
            text_color=GREEN
        )

    # ======================================
    # Close Application
    # ======================================

    def close_application(self):

        if self.busy:

            messagebox.showwarning(
                "Analysis in Progress",
                "Please wait until analysis is completed.",
                parent=self
            )

            return

        self.clear_results()

        self.destroy()


# ==========================================
# Run Application
# ==========================================

if __name__ == "__main__":

    app = LungCancerAI()

    app.mainloop()

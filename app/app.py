"""
CardioSense PySide6 Desktop Clinical Decision-Support Application.

Supports both:
- Offline Local Inference: Loads `models/global_model.pt` and `models/scaler.pkl` directly.
- Online Backend Inference: Sends patient features to the FastAPI `/predict` endpoint.
"""

import json
import os
import pickle
import sys
import urllib.error
import urllib.request
from typing import Dict, List, Tuple

import pandas as pd
import torch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.model import DiagnosticModel
from preprocessing.preprocess import FEATURE_COLUMNS, transform_new_patient


class LocalInferenceEngine:
    """Loads the saved global PyTorch model and federated StandardScaler for offline inference."""

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        self.load()

    def load(self) -> None:
        model_path = os.path.join(self.models_dir, "global_model.pt")
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Global model not found at {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Global scaler not found at {scaler_path}")

        model = DiagnosticModel(input_size=11, hidden_size1=64, hidden_size2=32)
        state_dict = torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

        self.model = model
        self.scaler = scaler

    def predict(self, patient: Dict) -> Tuple[int, float]:
        df = pd.DataFrame([patient])[FEATURE_COLUMNS]
        x_tensor = transform_new_patient(df, self.scaler)
        with torch.no_grad():
            logit = self.model(x_tensor)
            prob = torch.sigmoid(logit).item()
            pred_class = 1 if prob >= 0.5 else 0
        return pred_class, round(prob, 4)


def compute_clinical_factors(patient: Dict) -> Tuple[float, List[str]]:
    """Computes BMI and highlights notable clinical risk indicators."""
    height_m = max(patient["height"] / 100.0, 0.5)
    bmi = round(patient["weight"] / (height_m * height_m), 1)
    factors: List[str] = []
    if patient["ap_hi"] >= 140 or patient["ap_lo"] >= 90:
        factors.append(f"Elevated Blood Pressure ({patient['ap_hi']}/{patient['ap_lo']} mmHg)")
    if patient["cholesterol"] > 1:
        factors.append("Elevated Cholesterol")
    if patient["gluc"] > 1:
        factors.append("Elevated Glucose")
    if bmi >= 30.0:
        factors.append(f"High BMI ({bmi})")
    if patient["smoke"] == 1:
        factors.append("Active Smoker")
    if patient["active"] == 0:
        factors.append("Low Physical Activity")
    if not factors:
        factors.append("No major clinical risk flags detected")
    return bmi, factors


class CardioSenseWindow(QMainWindow):
    """Main PySide6 window for CardioSense clinical risk assessment."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("CardioSense — Federated Diagnostic Co-Pilot")
        self.setMinimumWidth(560)
        self.local_engine = None
        self._init_local_engine()
        self._build_ui()

    def _init_local_engine(self) -> None:
        models_dir = os.path.join(PROJECT_ROOT, "models")
        try:
            self.local_engine = LocalInferenceEngine(models_dir)
        except Exception as exc:
            self.local_engine = None
            self._local_load_error = str(exc)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # Inference Mode & Backend Connection
        mode_group = QGroupBox("Inference Mode")
        mode_layout = QFormLayout(mode_group)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Offline (Local Global Model)", "Online (FastAPI Backend)"])
        self.api_url_input = QLineEdit("http://127.0.0.1:8000")
        mode_layout.addRow("Execution Mode:", self.mode_combo)
        mode_layout.addRow("Backend URL:", self.api_url_input)
        main_layout.addWidget(mode_group)

        # Patient Clinical Inputs
        form_group = QGroupBox("Patient Clinical Parameters")
        form_layout = QFormLayout(form_group)

        self.age_input = QDoubleSpinBox()
        self.age_input.setRange(18.0, 110.0)
        self.age_input.setValue(55.5)
        self.age_input.setSingleStep(0.5)

        self.gender_input = QComboBox()
        self.gender_input.addItem("Female (1)", 1)
        self.gender_input.addItem("Male (2)", 2)

        self.height_input = QDoubleSpinBox()
        self.height_input.setRange(100.0, 230.0)
        self.height_input.setValue(165.0)

        self.weight_input = QDoubleSpinBox()
        self.weight_input.setRange(30.0, 250.0)
        self.weight_input.setValue(70.0)

        self.ap_hi_input = QSpinBox()
        self.ap_hi_input.setRange(60, 260)
        self.ap_hi_input.setValue(140)

        self.ap_lo_input = QSpinBox()
        self.ap_lo_input.setRange(40, 160)
        self.ap_lo_input.setValue(90)

        self.chol_input = QComboBox()
        self.chol_input.addItem("Normal (1)", 1)
        self.chol_input.addItem("Above Normal (2)", 2)
        self.chol_input.addItem("Well Above Normal (3)", 3)
        self.chol_input.setCurrentIndex(1)

        self.gluc_input = QComboBox()
        self.gluc_input.addItem("Normal (1)", 1)
        self.gluc_input.addItem("Above Normal (2)", 2)
        self.gluc_input.addItem("Well Above Normal (3)", 3)

        self.smoke_check = QCheckBox("Smoker")
        self.alco_check = QCheckBox("Alcohol Intake")
        self.active_check = QCheckBox("Physically Active")
        self.active_check.setChecked(True)

        form_layout.addRow("Age (years):", self.age_input)
        form_layout.addRow("Gender:", self.gender_input)
        form_layout.addRow("Height (cm):", self.height_input)
        form_layout.addRow("Weight (kg):", self.weight_input)
        form_layout.addRow("Systolic BP (ap_hi):", self.ap_hi_input)
        form_layout.addRow("Diastolic BP (ap_lo):", self.ap_lo_input)
        form_layout.addRow("Cholesterol:", self.chol_input)
        form_layout.addRow("Glucose:", self.gluc_input)

        flags_row = QHBoxLayout()
        flags_row.addWidget(self.smoke_check)
        flags_row.addWidget(self.alco_check)
        flags_row.addWidget(self.active_check)
        form_layout.addRow("Lifestyle:", flags_row)
        main_layout.addWidget(form_group)

        # Action Button
        self.predict_btn = QPushButton("Run Diagnostic Risk Assessment")
        self.predict_btn.clicked.connect(self.run_prediction)
        main_layout.addWidget(self.predict_btn)

        # Results Panel
        result_group = QGroupBox("Diagnostic Assessment Output")
        result_layout = QFormLayout(result_group)
        self.risk_label = QLabel("—")
        self.risk_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.prob_label = QLabel("—")
        self.bmi_label = QLabel("—")
        self.factors_label = QLabel("—")
        self.factors_label.setWordWrap(True)

        result_layout.addRow("Predicted Risk:", self.risk_label)
        result_layout.addRow("Probability:", self.prob_label)
        result_layout.addRow("BMI:", self.bmi_label)
        result_layout.addRow("Key Indicators:", self.factors_label)
        main_layout.addWidget(result_group)

    def _collect_patient_payload(self) -> Dict:
        return {
            "age": float(self.age_input.value()),
            "gender": int(self.gender_input.currentData()),
            "height": float(self.height_input.value()),
            "weight": float(self.weight_input.value()),
            "ap_hi": int(self.ap_hi_input.value()),
            "ap_lo": int(self.ap_lo_input.value()),
            "cholesterol": int(self.chol_input.currentData()),
            "gluc": int(self.gluc_input.currentData()),
            "smoke": 1 if self.smoke_check.isChecked() else 0,
            "alco": 1 if self.alco_check.isChecked() else 0,
            "active": 1 if self.active_check.isChecked() else 0,
        }

    def run_prediction(self) -> None:
        patient = self._collect_patient_payload()
        use_online = self.mode_combo.currentIndex() == 1

        try:
            if use_online:
                base_url = self.api_url_input.text().strip().rstrip("/")
                data = json.dumps(patient).encode("utf-8")
                req = urllib.request.Request(
                    f"{base_url}/predict",
                    data=data,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                pred_class = int(res["predicted_class"])
                prob = float(res["probability"])
            else:
                if self.local_engine is None:
                    raise RuntimeError(f"Local model failed to load: {getattr(self, '_local_load_error', 'Unknown error')}")
                pred_class, prob = self.local_engine.predict(patient)
        except Exception as exc:
            QMessageBox.critical(self, "Inference Error", str(exc))
            return

        tier = "High Risk" if prob >= 0.7 else ("Moderate Risk" if prob >= 0.4 else "Low Risk")
        class_text = "High Risk (1)" if pred_class == 1 else "Low Risk (0)"
        bmi, factors = compute_clinical_factors(patient)

        self.risk_label.setText(f"{class_text} — {tier}")
        self.prob_label.setText(f"{prob:.4f} ({prob * 100:.2f}%)")
        self.bmi_label.setText(f"{bmi} kg/m²")
        self.factors_label.setText("; ".join(factors))


def main() -> None:
    app = QApplication(sys.argv)
    window = CardioSenseWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

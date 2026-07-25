import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afyaplus_agent.tools.clinical_math import calculate_bmi, calculate_medication_dose


def test_calculate_medication_dose_happy_path():
    result = calculate_medication_dose.invoke({"weight_kg": 10, "mg_per_kg": 5})
    assert "50.00 mg" in result


def test_calculate_medication_dose_caps_at_max():
    result = calculate_medication_dose.invoke(
        {"weight_kg": 100, "mg_per_kg": 10, "max_dose_mg": 500}
    )
    assert "exceeds" in result
    assert "500.00 mg" in result


def test_calculate_medication_dose_rejects_negative_weight():
    result = calculate_medication_dose.invoke({"weight_kg": -1, "mg_per_kg": 5})
    assert "Invalid input" in result


def test_calculate_bmi_happy_path():
    result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 1.75})
    assert "22.9" in result
    assert "Normal weight" in result


def test_calculate_bmi_rejects_height_in_centimeters():
    result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 175})
    assert "Invalid input" in result


def test_calculate_bmi_rejects_zero_height():
    result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 0})
    assert "Invalid input" in result

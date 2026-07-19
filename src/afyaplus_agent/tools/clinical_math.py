"""Structured clinical math tools exposed to the LangChain agent.

Every tool is decorated with `@tool` so the agent gets an explicit schema
derived from type hints and the docstring, and every tool validates its
inputs defensively — a malformed argument returns a clear error string to
the agent instead of raising and breaking the orchestration loop.
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def calculate_medication_dose(
    weight_kg: float, mg_per_kg: float, max_dose_mg: float | None = None
) -> str:
    """Calculate a weight-based medication dose in milligrams.

    Args:
        weight_kg: Patient weight in kilograms. Must be greater than 0.
        mg_per_kg: Prescribed dose rate in milligrams per kilogram. Must be
            greater than 0.
        max_dose_mg: Optional clinical ceiling in milligrams. If the computed
            dose exceeds this, the dose is capped and the response flags it.

    Returns:
        A human-readable string with the computed dose in mg, or a
        validation error message if the inputs are unsafe/invalid.
    """
    try:
        if weight_kg <= 0:
            return f"Invalid input: weight_kg must be > 0, got {weight_kg}."
        if mg_per_kg <= 0:
            return f"Invalid input: mg_per_kg must be > 0, got {mg_per_kg}."
        if max_dose_mg is not None and max_dose_mg <= 0:
            return f"Invalid input: max_dose_mg must be > 0, got {max_dose_mg}."

        computed_dose = weight_kg * mg_per_kg

        if max_dose_mg is not None and computed_dose > max_dose_mg:
            return (
                f"Computed dose {computed_dose:.2f} mg exceeds the maximum "
                f"safe dose of {max_dose_mg:.2f} mg. Capped dose: "
                f"{max_dose_mg:.2f} mg. Escalate to a clinician before "
                "administering."
            )

        return f"Recommended dose: {computed_dose:.2f} mg."
    except (TypeError, ValueError) as exc:
        return f"Dose calculation failed due to invalid input: {exc}"


@tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """Calculate Body Mass Index (BMI) and its WHO weight-status category.

    Args:
        weight_kg: Patient weight in kilograms. Must be greater than 0.
        height_m: Patient height in meters. Must be greater than 0
            (e.g. 1.75, not 175).

    Returns:
        A human-readable string with the BMI value and category, or a
        validation error message if the inputs are unsafe/invalid.
    """
    try:
        if weight_kg <= 0:
            return f"Invalid input: weight_kg must be > 0, got {weight_kg}."
        if height_m <= 0:
            return f"Invalid input: height_m must be > 0, got {height_m}."
        if height_m > 3:
            return (
                f"Invalid input: height_m={height_m} looks like it's in "
                "centimeters, not meters (e.g. use 1.75, not 175)."
            )

        bmi = weight_kg / (height_m**2)

        if bmi < 18.5:
            category = "Underweight"
        elif bmi < 25:
            category = "Normal weight"
        elif bmi < 30:
            category = "Overweight"
        else:
            category = "Obese"

        return f"BMI: {bmi:.1f} ({category})."
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        return f"BMI calculation failed due to invalid input: {exc}"

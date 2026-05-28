# personalization.py
import numpy as np

def update_profile(profile: dict, stress_prob: float) -> dict:
    """
    Update user profile with new observation.
    Uses Welford's algorithm for numerically stable running mean/variance.
    Also tracks personal stress range with slow EMA.
    """
    # Welford update
    profile["count"] += 1
    delta = stress_prob - profile["mean"]
    profile["mean"] += delta / profile["count"]
    delta2 = stress_prob - profile["mean"]
    profile["M2"] += delta * delta2

    # Range tracking — slow EMA so it doesn't chase noise
    alpha = 0.02  # Very slow adaptation
    if stress_prob < profile["range_min"]:
        profile["range_min"] = (1 - alpha) * profile["range_min"] + alpha * stress_prob
    if stress_prob > profile["range_max"]:
        profile["range_max"] = (1 - alpha) * profile["range_max"] + alpha * stress_prob

    return profile

def personalized_std(profile: dict) -> float:
    """Welford population std — stable even for early samples."""
    if profile["count"] < 2:
        return 0.1
    return np.sqrt(profile["M2"] / profile["count"])

def personalized_threshold(profile: dict) -> float:
    """
    Adaptive decision threshold.
    Sits 0.5 std above the user's mean — shifts with their baseline.
    """
    return np.clip(
        profile["mean"] + 0.5 * personalized_std(profile),
        0.3, 0.8  # Hard bounds — don't let threshold collapse
    )

def personalized_workload(cw_prob: float, profile: dict) -> float:
    """
    Map raw cognitive workload probability to 0–100 workload score.
    0% = fully rested, 100% = maxed out.
    """
    lo = profile["range_min"]
    hi = profile["range_max"]
    denom = max(hi - lo, 0.05)
    normalized = (cw_prob - lo) / denom
    normalized = np.clip(normalized, 0.0, 1.0)
    return round(normalized * 100.0, 1)

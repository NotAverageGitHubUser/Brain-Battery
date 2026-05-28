# user_profiles.py — standalone module, import into dashboard.py
import json
import numpy as np
from pathlib import Path

PROFILES_DIR = Path("user_profiles")
PROFILES_DIR.mkdir(exist_ok=True)

def default_profile() -> dict:
    return {
        "mean": 0.5,          # Running mean of stress_prob
        "M2": 0.0,            # For Welford variance
        "count": 1,
        "range_min": 0.35,    # Personal stress floor
        "range_max": 0.65,    # Personal stress ceiling
        "sessions": 0
    }

def load_profile(user_id: str) -> dict:
    path = PROFILES_DIR / f"{user_id}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default_profile()

def save_profile(user_id: str, profile: dict) -> None:
    with open(PROFILES_DIR / f"{user_id}.json", "w") as f:
        json.dump(profile, f, indent=2)

def list_users() -> list[str]:
    return [p.stem for p in PROFILES_DIR.glob("*.json")]

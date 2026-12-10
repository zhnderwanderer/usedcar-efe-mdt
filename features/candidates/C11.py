"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# mileage_age_load = log1p(odo) * (age + 1)
# retail_gap_usd = ra - cost

def build_feature_program():
    return Program(('mileage_age_load', 'retail_gap_usd'))

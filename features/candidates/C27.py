"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# mileage_age_load = log1p(odo) * (age + 1)
# value_per_mile = ra / (odo + 1000)

def build_feature_program():
    return Program(('mileage_age_load', 'value_per_mile'))

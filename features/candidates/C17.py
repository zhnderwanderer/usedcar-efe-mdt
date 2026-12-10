"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# mileage_age_load = log1p(odo) * (age + 1)
# miles_per_year = odo / (age + 1)

def build_feature_program():
    return Program(('mileage_age_load', 'miles_per_year'))

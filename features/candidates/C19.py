"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# cost_per_year = cost / (age + 1)
# mileage_age_load = log1p(odo) * (age + 1)
# retail_margin = (ra - cost) / maximum(ra, 100)

def build_feature_program():
    return Program(('cost_per_year', 'mileage_age_load', 'retail_margin'))

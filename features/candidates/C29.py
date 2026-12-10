"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# cost_vs_clean = (cost - ac) / maximum(ac, 100)
# mileage_age_load = log1p(odo) * (age + 1)

def build_feature_program():
    return Program(('cost_vs_clean', 'mileage_age_load'))

"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# miles_per_year = odo / (age + 1)
# retail_gap_usd = ra - cost

def build_feature_program():
    return Program(('miles_per_year', 'retail_gap_usd'))

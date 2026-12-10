"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# retail_condition_spread = (rc - ra) / maximum(ra, 100)

def build_feature_program():
    return Program(('retail_condition_spread',))

"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# retail_margin = (ra - cost) / maximum(ra, 100)

def build_feature_program():
    return Program(('retail_margin',))

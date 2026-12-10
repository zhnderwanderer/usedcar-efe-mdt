"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# clean_retail_uplift = (rc - ac) / maximum(ac, 100)

def build_feature_program():
    return Program(('clean_retail_uplift',))

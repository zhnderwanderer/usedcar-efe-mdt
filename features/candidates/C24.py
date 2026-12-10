"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# clean_retail_uplift = (rc - ac) / maximum(ac, 100)
# cost_per_year = cost / (age + 1)

def build_feature_program():
    return Program(('clean_retail_uplift', 'cost_per_year'))

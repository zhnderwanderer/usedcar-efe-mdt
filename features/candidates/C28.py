"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# auction_condition_spread = (ac - aa) / maximum(aa, 100)
# cost_per_year = cost / (age + 1)

def build_feature_program():
    return Program(('auction_condition_spread', 'cost_per_year'))

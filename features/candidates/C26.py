"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# auction_condition_spread = (ac - aa) / maximum(aa, 100)
# mileage_age_load = log1p(odo) * (age + 1)

def build_feature_program():
    return Program(('auction_condition_spread', 'mileage_age_load'))

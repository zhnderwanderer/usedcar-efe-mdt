"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# auction_gap_usd = cost - aa
# mileage_age_load = log1p(odo) * (age + 1)

def build_feature_program():
    return Program(('auction_gap_usd', 'mileage_age_load'))

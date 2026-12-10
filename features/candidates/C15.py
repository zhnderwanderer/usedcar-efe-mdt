"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# auction_gap_usd = cost - aa
# cost_per_mile = cost / (odo + 1000)

def build_feature_program():
    return Program(('auction_gap_usd', 'cost_per_mile'))

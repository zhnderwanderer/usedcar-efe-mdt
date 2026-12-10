"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# auction_discount = (aa - cost) / maximum(aa, 100)
# mileage_age_load = log1p(odo) * (age + 1)

def build_feature_program():
    return Program(('auction_discount', 'mileage_age_load'))

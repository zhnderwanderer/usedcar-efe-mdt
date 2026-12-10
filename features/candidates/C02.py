"""Frozen feature program. Run from project root."""
from src.feature_program import Program

# auction_discount = (aa - cost) / maximum(aa, 100)

def build_feature_program():
    return Program(('auction_discount',))

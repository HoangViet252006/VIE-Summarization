"""Model-level architecture modifications (X4 onward)."""

from src.models.coverage_attention import (
    CoverageGate,
    CoverageT5Attention,
    apply_coverage_attention,
    reset_coverage,
)
from src.models.segment_grounding import (
    SegmentGrounding,
    SegmentGroundedT5Attention,
    apply_segment_grounding,
    reset_segment_state,
)

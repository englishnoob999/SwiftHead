"""SwiftHead approximate LM head inference."""
from .head import SwiftHead
from .groupwise import GroupwiseHead
from .sampler import sample_candidates
__all__=["SwiftHead", "GroupwiseHead", "sample_candidates"]

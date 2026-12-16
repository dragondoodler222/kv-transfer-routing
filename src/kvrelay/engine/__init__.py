# Kept lightweight so external-source worker images can import PREFILL without the dense engine.
from resin import SamplingParams

# Bare prefill needs max_output_tokens=1 in Resin without prompt scoring.
PREFILL = SamplingParams(max_output_tokens=1, temperature=0.0)

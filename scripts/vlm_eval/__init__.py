"""Offline VLM evaluation and compatibility imports for earlier experiments."""

import sys

from model import rubrics
from utils import video_utils

# Legacy callers share a single copy of the scoring and video implementations.
sys.modules[__name__ + ".rubrics"] = rubrics
sys.modules[__name__ + ".video_utils"] = video_utils

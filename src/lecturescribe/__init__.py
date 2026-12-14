"""lecturescribe: speech to text in Python with open-weight models.

Transcribe lecture audio with word timestamps, export SRT/VTT subtitles and
searchable Markdown notes, and score accuracy with word error rate (WER).
"""
__version__ = "1.0.0"

from .models import Segment, Transcript, Word  # noqa: E402
from .wer import WERResult, wer  # noqa: E402

__all__ = ["Segment", "Transcript", "Word", "WERResult", "wer", "__version__"]

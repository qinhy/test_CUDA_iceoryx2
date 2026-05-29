"""Compatibility wrapper for encoded video payload helpers.

New code should import these from `msg` or `src.msg`.
"""
from __future__ import annotations

try:
    from .msg import (
        CODEC_H264,
        CODEC_HEVC,
        DEFAULT_MAX_PAYLOAD_BYTES,
        EncodedPacketLike,
        EncodedVideoSample,
        codec_from_name,
        codec_name,
        encoded_payload_bytes,
        encoded_service_name,
        fill_encoded_video_sample,
        write_encoded_payload,
    )
except ImportError:
    from msg import (
        CODEC_H264,
        CODEC_HEVC,
        DEFAULT_MAX_PAYLOAD_BYTES,
        EncodedPacketLike,
        EncodedVideoSample,
        codec_from_name,
        codec_name,
        encoded_payload_bytes,
        encoded_service_name,
        fill_encoded_video_sample,
        write_encoded_payload,
    )

__all__ = [
    "CODEC_H264",
    "CODEC_HEVC",
    "DEFAULT_MAX_PAYLOAD_BYTES",
    "EncodedPacketLike",
    "EncodedVideoSample",
    "codec_from_name",
    "codec_name",
    "encoded_payload_bytes",
    "encoded_service_name",
    "fill_encoded_video_sample",
    "write_encoded_payload",
]

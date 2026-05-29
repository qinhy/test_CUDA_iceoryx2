from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from typing import ClassVar, Protocol

IOX2_MAGIC = b"CIPCIOX2"
IOX2_VERSION = 1

CUDA_IPC_HANDLE_BYTES = 64
STREAM_NAME_BYTES = 32
LAYOUT_BYTES = 32

CODEC_H264 = 1
CODEC_HEVC = 2
DEFAULT_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024


class EncodedPacketLike(Protocol):
    sequence_number: int
    timestamp_ns: int
    codec: str
    width: int
    height: int
    fps: float
    payload: bytes
    is_keyframe: bool
    has_headers: bool
    stream_id: int


class EncodedVideoSample(ctypes.Structure):
    """Fixed-size iceoryx2 payload carrying one encoded video access unit."""

    _fields_ = [
        ("sequence_number", ctypes.c_uint64),
        ("timestamp_ns", ctypes.c_uint64),
        ("codec", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("fps_num", ctypes.c_uint32),
        ("fps_den", ctypes.c_uint32),
        ("payload_size", ctypes.c_uint32),
        ("is_keyframe", ctypes.c_uint8),
        ("has_headers", ctypes.c_uint8),
        ("stream_id", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("reserved1", ctypes.c_uint32),
        ("payload", ctypes.c_uint8 * DEFAULT_MAX_PAYLOAD_BYTES),
    ]

    @staticmethod
    def type_name() -> str:
        return "EncodedVideoSample.v1.max4MiB"


def codec_name(codec: int) -> str:
    if codec == CODEC_H264:
        return "h264"
    if codec == CODEC_HEVC:
        return "hevc"
    return f"unknown({codec})"


def codec_from_name(name: str) -> int:
    n = name.lower()
    if n in ("h264", "avc"):
        return CODEC_H264
    if n in ("hevc", "h265"):
        return CODEC_HEVC
    raise ValueError(f"unsupported codec: {name}")


def encoded_service_name(prefix: str, stream_name: str) -> str:
    """Build the iceoryx2 service name for encoded access-unit samples."""
    return f"{prefix.rstrip('/')}/{stream_name}"


def encoded_payload_bytes(msg: EncodedVideoSample) -> bytes:
    """Copy the valid payload bytes from an encoded iceoryx2 sample."""
    n = int(msg.payload_size)
    cap = len(msg.payload)

    if n < 0 or n > cap:
        raise RuntimeError(f"invalid encoded payload_size: {n} > {cap}")

    if n == 0:
        return b""

    return bytes(msg.payload[:n])


def write_encoded_payload(dst_sample: EncodedVideoSample, payload: bytes) -> None:
    if len(payload) > len(dst_sample.payload):
        raise RuntimeError(
            f"encoded packet too large: {len(payload)} > {len(dst_sample.payload)}"
        )
    dst_sample.payload_size = len(payload)
    dst_sample.payload[: len(payload)] = payload


def fill_encoded_video_sample(dst_sample: EncodedVideoSample, pkt: EncodedPacketLike) -> None:
    """Fill an EncodedVideoSample from a DepthAI-like encoded packet object."""
    dst_sample.sequence_number = int(pkt.sequence_number)
    dst_sample.timestamp_ns = int(pkt.timestamp_ns)
    dst_sample.codec = codec_from_name(pkt.codec)
    dst_sample.width = int(pkt.width)
    dst_sample.height = int(pkt.height)
    dst_sample.fps_num = int(round(float(pkt.fps) * 1000.0))
    dst_sample.fps_den = 1000
    dst_sample.is_keyframe = 1 if pkt.is_keyframe else 0
    dst_sample.has_headers = 1 if pkt.has_headers else 0
    dst_sample.stream_id = int(pkt.stream_id)
    write_encoded_payload(dst_sample, pkt.payload)


class Iox2PayloadError(RuntimeError):
    """Raised when an iceoryx2 CUDA IPC control-plane payload is invalid."""


class FixedBytes:
    """Helpers for null-terminated, fixed-size C string fields."""

    @staticmethod
    def encode(text: str, size: int, *, truncate: bool = True) -> bytes:
        raw = text.encode("utf-8")
        if len(raw) >= size:
            if not truncate:
                raise ValueError(f"{text!r} is too large for a {size}-byte fixed field")
            raw = raw[: size - 1]
        return raw + b"\x00" * (size - len(raw))

    @staticmethod
    def decode(raw: object) -> str:
        return bytes(raw).split(b"\x00", 1)[0].decode("utf-8", errors="replace")


class Iox2PayloadMixin:
    """Common header behavior for all fixed-size iceoryx2 payload structs."""

    payload_type: ClassVar[str]

    @classmethod
    def type_name(cls) -> str:
        return cls.payload_type

    def init_header(self) -> None:
        self.magic = IOX2_MAGIC
        self.version = IOX2_VERSION

    def validate_header(self) -> None:
        if bytes(self.magic) != IOX2_MAGIC:
            raise Iox2PayloadError(
                f"bad {self.type_name()} magic: {bytes(self.magic)!r}"
            )

        if int(self.version) != IOX2_VERSION:
            raise Iox2PayloadError(
                f"bad {self.type_name()} version: {int(self.version)}"
            )


@dataclass(frozen=True, slots=True)
class StreamInfoSnapshot:
    """
    Detached Python copy of Iox2CUDAIPCStreamInfo.

    Use this only at slow boundaries: logs, tests, JSON, diagnostics, config, etc.
    The hot path should read Iox2CUDAIPCStreamInfo directly.
    """

    stream_name: str
    layout: str
    width: int
    height: int
    channels: int
    num_slots: int
    itemsize: int
    frame_bytes: int
    cuda_ipc_handle: bytes
    producer_pid: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return self.num_slots, self.channels, self.height, self.width

    @property
    def expected_frame_bytes(self) -> int:
        return self.width * self.height * self.channels * self.itemsize

    @property
    def is_tightly_packed(self) -> bool:
        return self.frame_bytes == self.expected_frame_bytes

    def to_payload(self) -> "Iox2CUDAIPCStreamInfo":
        return Iox2CUDAIPCStreamInfo.create(
            stream_name=self.stream_name,
            layout=self.layout,
            width=self.width,
            height=self.height,
            channels=self.channels,
            num_slots=self.num_slots,
            itemsize=self.itemsize,
            frame_bytes=self.frame_bytes,
            cuda_ipc_handle=self.cuda_ipc_handle,
            producer_pid=self.producer_pid,
        )


@dataclass(frozen=True, slots=True)
class FrameReadySnapshot:
    """
    Detached Python copy of Iox2FrameCHWReady.

    Avoid this in tight frame loops if you need true zero-copy control flow.
    """

    stream_name: str
    seq: int
    slot: int
    generation: int
    timestamp_ns: int

    @property
    def has_expected_generation(self) -> bool:
        return self.generation == expected_generation(self.seq)

    def to_payload(self) -> "Iox2FrameCHWReady":
        return Iox2FrameCHWReady.create(
            stream_name=self.stream_name,
            seq=self.seq,
            slot=self.slot,
            generation=self.generation,
            timestamp_ns=self.timestamp_ns,
        )


class Iox2CUDAIPCStreamInfo(Iox2PayloadMixin, ctypes.Structure):
    """
    Fixed-size binary ABI payload for CUDA IPC stream discovery.

    This is the primary runtime object. It can be used directly without creating
    a StreamInfoSnapshot.
    """

    payload_type = "CudaIpcStreamInfoV1"

    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint32),
        ("stream_name", ctypes.c_char * STREAM_NAME_BYTES),
        ("layout", ctypes.c_char * LAYOUT_BYTES),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("itemsize", ctypes.c_uint64),
        ("frame_bytes", ctypes.c_uint64),
        ("handle_len", ctypes.c_uint64),
        ("producer_pid", ctypes.c_uint64),
        ("cuda_ipc_handle", ctypes.c_uint8 * CUDA_IPC_HANDLE_BYTES),
    ]

    @classmethod
    def create(
        cls,
        *,
        stream_name: str,
        layout: str,
        width: int,
        height: int,
        channels: int,
        num_slots: int,
        itemsize: int,
        frame_bytes: int,
        cuda_ipc_handle: bytes,
        producer_pid: int,
    ) -> "Iox2CUDAIPCStreamInfo":
        obj = cls()
        obj.init_header()
        obj.configure(
            stream_name=stream_name,
            layout=layout,
            width=width,
            height=height,
            channels=channels,
            num_slots=num_slots,
            itemsize=itemsize,
            frame_bytes=frame_bytes,
            cuda_ipc_handle=cuda_ipc_handle,
            producer_pid=producer_pid,
        )
        return obj

    def configure(
        self,
        *,
        stream_name: str,
        layout: str,
        width: int,
        height: int,
        channels: int,
        num_slots: int,
        itemsize: int,
        frame_bytes: int,
        cuda_ipc_handle: bytes,
        producer_pid: int,
    ) -> None:
        """Fill this existing ctypes object in place."""
        self.stream_name = FixedBytes.encode(stream_name, STREAM_NAME_BYTES)
        self.layout = FixedBytes.encode(layout, LAYOUT_BYTES)
        self.width = int(width)
        self.height = int(height)
        self.channels = int(channels)
        self.num_slots = int(num_slots)
        self.itemsize = int(itemsize)
        self.frame_bytes = int(frame_bytes)
        self.producer_pid = int(producer_pid)
        self.set_cuda_ipc_handle(cuda_ipc_handle)

    @property
    def stream_name_text(self) -> str:
        return FixedBytes.decode(self.stream_name)

    @property
    def layout_text(self) -> str:
        return FixedBytes.decode(self.layout)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return int(self.num_slots), int(self.channels), int(self.height), int(self.width)

    @property
    def expected_frame_bytes(self) -> int:
        return int(self.width) * int(self.height) * int(self.channels) * int(self.itemsize)

    @property
    def is_tightly_packed(self) -> bool:
        return int(self.frame_bytes) == self.expected_frame_bytes

    @property
    def cuda_ipc_handle_bytes(self) -> bytes:
        """
        Return the active CUDA IPC handle bytes.

        This copies only the tiny 64-byte handle out of the payload. The video
        frame data remains zero-copy in CUDA IPC memory.
        """
        handle_len = int(self.handle_len)
        if handle_len <= 0 or handle_len > CUDA_IPC_HANDLE_BYTES:
            raise Iox2PayloadError(f"invalid CUDA IPC handle length: {handle_len}")
        return bytes(bytearray(self.cuda_ipc_handle)[:handle_len])

    def set_cuda_ipc_handle(self, handle: bytes) -> None:
        handle = bytes(handle)
        if not handle:
            raise ValueError("CUDA IPC handle cannot be empty")
        if len(handle) > CUDA_IPC_HANDLE_BYTES:
            raise ValueError(
                f"CUDA IPC handle too large: {len(handle)} > {CUDA_IPC_HANDLE_BYTES}"
            )

        self.handle_len = len(handle)
        padded = handle + b"\x00" * (CUDA_IPC_HANDLE_BYTES - len(handle))
        self.cuda_ipc_handle = (ctypes.c_uint8 * CUDA_IPC_HANDLE_BYTES)(*padded)

    def validate_payload(self) -> None:
        self.validate_header()

        if int(self.width) <= 0:
            raise Iox2PayloadError(f"width must be positive: {int(self.width)}")
        if int(self.height) <= 0:
            raise Iox2PayloadError(f"height must be positive: {int(self.height)}")
        if int(self.channels) <= 0:
            raise Iox2PayloadError(f"channels must be positive: {int(self.channels)}")
        if int(self.num_slots) <= 0:
            raise Iox2PayloadError(f"num_slots must be positive: {int(self.num_slots)}")
        if int(self.itemsize) <= 0:
            raise Iox2PayloadError(f"itemsize must be positive: {int(self.itemsize)}")
        if int(self.frame_bytes) <= 0:
            raise Iox2PayloadError(f"frame_bytes must be positive: {int(self.frame_bytes)}")

        # Also validates handle_len.
        _ = self.cuda_ipc_handle_bytes

    def snapshot(self) -> StreamInfoSnapshot:
        """Create a detached Python copy. Avoid in the hot path."""
        self.validate_payload()
        return StreamInfoSnapshot(
            stream_name=self.stream_name_text,
            layout=self.layout_text,
            width=int(self.width),
            height=int(self.height),
            channels=int(self.channels),
            num_slots=int(self.num_slots),
            itemsize=int(self.itemsize),
            frame_bytes=int(self.frame_bytes),
            cuda_ipc_handle=self.cuda_ipc_handle_bytes,
            producer_pid=int(self.producer_pid),
        )

    def __str__(self) -> str:
        return (
            "Iox2CUDAIPCStreamInfo("
            f"stream={self.stream_name_text!r}, "
            f"layout={self.layout_text!r}, "
            f"shape={self.shape}, "
            f"frame_bytes={int(self.frame_bytes)}, "
            f"handle_len={int(self.handle_len)}, "
            f"producer_pid={int(self.producer_pid)})"
        )


class Iox2FrameCHWReady(Iox2PayloadMixin, ctypes.Structure):
    """
    Fixed-size binary ABI payload announcing one completed CHW frame.

    This object is intentionally mutable so a publisher can reuse one instance
    and update it per frame instead of allocating a FrameReadySnapshot each time.
    """

    payload_type = "CudaIpcFrameReadyV1"

    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint32),
        ("stream_name", ctypes.c_char * STREAM_NAME_BYTES),
        ("seq", ctypes.c_int64),
        ("slot", ctypes.c_uint32),
        ("generation", ctypes.c_int64),
        ("timestamp_ns", ctypes.c_uint64),
    ]

    @classmethod
    def create(
        cls,
        *,
        stream_name: str,
        seq: int,
        slot: int,
        generation: int | None = None,
        timestamp_ns: int | None = None,
    ) -> "Iox2FrameCHWReady":
        obj = cls()
        obj.init_header()
        obj.stream_name = FixedBytes.encode(stream_name, STREAM_NAME_BYTES)
        obj.update(seq=seq, slot=slot, generation=generation, timestamp_ns=timestamp_ns)
        return obj

    def update(
        self,
        *,
        seq: int,
        slot: int,
        generation: int | None = None,
        timestamp_ns: int | None = None,
    ) -> None:
        """Mutate this existing payload in place for reuse in a producer loop."""
        self.seq = int(seq)
        self.slot = int(slot)
        self.generation = expected_generation(seq) if generation is None else int(generation)
        self.timestamp_ns = time.time_ns() if timestamp_ns is None else int(timestamp_ns)

    @property
    def stream_name_text(self) -> str:
        return FixedBytes.decode(self.stream_name)

    @property
    def has_expected_generation(self) -> bool:
        return int(self.generation) == expected_generation(int(self.seq))

    def validate_payload(self) -> None:
        self.validate_header()

        if int(self.seq) < 0:
            raise Iox2PayloadError(f"seq must be non-negative: {int(self.seq)}")
        if int(self.slot) < 0:
            raise Iox2PayloadError(f"slot must be non-negative: {int(self.slot)}")
        if int(self.timestamp_ns) < 0:
            raise Iox2PayloadError(
                f"timestamp_ns must be non-negative: {int(self.timestamp_ns)}"
            )

    def snapshot(self) -> FrameReadySnapshot:
        """Create a detached Python copy. Avoid in tight frame loops."""
        self.validate_payload()
        return FrameReadySnapshot(
            stream_name=self.stream_name_text,
            seq=int(self.seq),
            slot=int(self.slot),
            generation=int(self.generation),
            timestamp_ns=int(self.timestamp_ns),
        )

    def __str__(self) -> str:
        return (
            "Iox2FrameCHWReady("
            f"stream={self.stream_name_text!r}, "
            f"seq={int(self.seq)}, "
            f"slot={int(self.slot)}, "
            f"generation={int(self.generation)}, "
            f"timestamp_ns={int(self.timestamp_ns)})"
        )


@dataclass(frozen=True, slots=True)
class Iox2ServiceNames:
    """Build service names for one stream under one iceoryx2 namespace prefix."""

    prefix: str

    @property
    def normalized_prefix(self) -> str:
        return self.prefix.strip("/").replace("\\", "/")

    @staticmethod
    def sanitize_stream_name(stream_name: str) -> str:
        return "".join(
            ch if ch.isalnum() or ch in ("_", "-") else "_"
            for ch in stream_name
        )

    def base(self, stream_name: str) -> str:
        return f"{self.normalized_prefix}/{self.sanitize_stream_name(stream_name)}"

    def stream_info(self, stream_name: str) -> str:
        return f"{self.base(stream_name)}/StreamInfo"

    def frame_ready(self, stream_name: str) -> str:
        return f"{self.base(stream_name)}/FrameReady"


# Compatibility names for older call sites.
# Prefer StreamInfoSnapshot / FrameReadySnapshot in new code when you explicitly
# want a detached Python object.
StreamInfo = StreamInfoSnapshot
FrameReady = FrameReadySnapshot


def encode_fixed_bytes(text: str, size: int) -> bytes:
    return FixedBytes.encode(text, size)


def decode_fixed_bytes(raw: object) -> str:
    return FixedBytes.decode(raw)


def expected_generation(seq: int) -> int:
    return int(seq) * 2 + 2


def service_base_name(prefix: str, stream_name: str) -> str:
    return Iox2ServiceNames(prefix).base(stream_name)


def stream_info_service_name(prefix: str, stream_name: str) -> str:
    return Iox2ServiceNames(prefix).stream_info(stream_name)


def frame_ready_service_name(prefix: str, stream_name: str) -> str:
    return Iox2ServiceNames(prefix).frame_ready(stream_name)


def make_stream_info_payload(info: StreamInfoSnapshot) -> Iox2CUDAIPCStreamInfo:
    return info.to_payload()


def parse_stream_info_payload(obj: Iox2CUDAIPCStreamInfo) -> StreamInfoSnapshot:
    return obj.snapshot()


def make_frame_ready_payload(frame: FrameReadySnapshot) -> Iox2FrameCHWReady:
    return frame.to_payload()


def parse_frame_ready_payload(obj: Iox2FrameCHWReady) -> FrameReadySnapshot:
    return obj.snapshot()

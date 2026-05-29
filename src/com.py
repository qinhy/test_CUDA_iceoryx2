from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Generic, Optional, TypeVar

import cupy as cp
import iceoryx2 as iox2
import torch

try:
    from .utils import (
        decoded_tensor_to_chw_uint8,
        layout_for_channels,
        torch_tensor_to_cupy_view,
    )
    from .msg import (
        Iox2CUDAIPCStreamInfo,
        Iox2FrameCHWReady,
        Iox2PayloadError,
        Iox2ServiceNames,
        StreamInfoSnapshot,
        FrameReadySnapshot,
    )
except ImportError:
    from utils import (
        decoded_tensor_to_chw_uint8,
        layout_for_channels,
        torch_tensor_to_cupy_view,
    )
    from msg import (
        Iox2CUDAIPCStreamInfo,
        Iox2FrameCHWReady,
        Iox2PayloadError,
        Iox2ServiceNames,
        StreamInfoSnapshot,
        FrameReadySnapshot,
    )

PayloadT = TypeVar("PayloadT")


class Iox2LoanedPayload(Generic[PayloadT]):
    """
    Owns an iceoryx2 received sample and exposes its payload without copying.

    True zero-copy requires this wrapper because the payload memory belongs to
    the loaned sample. Do not return only `sample.payload().contents`; keep this
    object alive for as long as you read the payload.
    """

    __slots__ = ("_sample",)

    def __init__(self, sample: Any):
        self._sample = sample

    @property
    def is_released(self) -> bool:
        return self._sample is None

    @property
    def sample(self) -> Any:
        if self._sample is None:
            raise RuntimeError("iceoryx2 sample was already released")
        return self._sample

    @property
    def payload(self) -> PayloadT:
        """Borrowed ctypes payload view. Valid only while this wrapper is alive."""
        return self.sample.payload().contents

    def release(self) -> None:
        """Release the sample loan as soon as the caller is done with it."""
        self._sample = None

    def __enter__(self) -> "Iox2LoanedPayload[PayloadT]":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class LoanedStreamInfo(Iox2LoanedPayload[Iox2CUDAIPCStreamInfo]):
    @property
    def payload(self) -> Iox2CUDAIPCStreamInfo:
        return super().payload

    def validate(self) -> Iox2CUDAIPCStreamInfo:
        payload = self.payload
        payload.validate_payload()
        return payload

    def snapshot(self) -> StreamInfoSnapshot:
        return self.payload.snapshot()


class LoanedFrameReady(Iox2LoanedPayload[Iox2FrameCHWReady]):
    @property
    def payload(self) -> Iox2FrameCHWReady:
        return super().payload

    def validate(self) -> Iox2FrameCHWReady:
        payload = self.payload
        payload.validate_payload()
        return payload

    def snapshot(self) -> FrameReadySnapshot:
        return self.payload.snapshot()


class Iox2TransportBase:
    """Common iceoryx2 node/service setup for this CUDA IPC stream."""

    def __init__(self, stream_name: str, service_prefix: str = "CudaIpcVideo"):
        self.stream_name = stream_name
        self.service_prefix = service_prefix
        self.names = Iox2ServiceNames(service_prefix)

        self._configure_logging()

        self.node = iox2.NodeBuilder.new().create(iox2.ServiceType.Ipc)
        self.info_service_name = self.names.stream_info(stream_name)
        self.frame_service_name = self.names.frame_ready(stream_name)

        self.info_service = (
            self.node.service_builder(iox2.ServiceName.new(self.info_service_name))
            .publish_subscribe(Iox2CUDAIPCStreamInfo)
            .open_or_create()
        )
        self.frame_service = (
            self.node.service_builder(iox2.ServiceName.new(self.frame_service_name))
            .publish_subscribe(Iox2FrameCHWReady)
            .open_or_create()
        )

    @staticmethod
    def _configure_logging() -> None:
        try:
            iox2.set_log_level_from_env_or(iox2.LogLevel.Info)
        except Exception:
            # Logging setup should never prevent data-plane startup.
            pass


class Iox2PublisherTransport(Iox2TransportBase):
    """iceoryx2 publisher for CUDA IPC StreamInfo and FrameReady control messages."""

    def __init__(self, stream_name: str, service_prefix: str = "CudaIpcVideo"):
        super().__init__(stream_name=stream_name, service_prefix=service_prefix)
        self.info_pub = self.info_service.publisher_builder().create()
        self.frame_pub = self.frame_service.publisher_builder().create()

        print(
            f"[iox2-pub:{stream_name}] info={self.info_service_name} "
            f"frames={self.frame_service_name}",
            flush=True,
        )

    def publish_stream_info_payload(self, payload: Iox2CUDAIPCStreamInfo) -> None:
        payload.validate_payload()
        sample = self.info_pub.loan_uninit()
        sample = sample.write_payload(payload)
        sample.send()

    def publish_frame_ready_payload(self, payload: Iox2FrameCHWReady) -> None:
        payload.validate_payload()
        sample = self.frame_pub.loan_uninit()
        sample = sample.write_payload(payload)
        sample.send()

    # Compatibility helpers for slow-path code that already has snapshots.
    def publish_stream_info_snapshot(self, info: StreamInfoSnapshot) -> None:
        self.publish_stream_info_payload(info.to_payload())

    def publish_frame_ready_snapshot(self, frame: FrameReadySnapshot) -> None:
        self.publish_frame_ready_payload(frame.to_payload())


class Iox2SubscriberTransport(Iox2TransportBase):
    """iceoryx2 subscriber with true zero-copy loan ownership."""

    def __init__(self, stream_name: str, service_prefix: str = "CudaIpcVideo"):
        super().__init__(stream_name=stream_name, service_prefix=service_prefix)
        self.info_sub = self.info_service.subscriber_builder().create()
        self.frame_sub = self.frame_service.subscriber_builder().create()

        print(
            f"[iox2-sub:{stream_name}] info={self.info_service_name} "
            f"frames={self.frame_service_name}",
            flush=True,
        )

    def receive_stream_info_loaned_once(self) -> Optional[LoanedStreamInfo]:
        sample = self.info_sub.receive()
        if sample is None:
            return None
        loan = LoanedStreamInfo(sample)
        loan.validate()
        return loan

    def wait_stream_info_loaned(
        self,
        timeout_sec: float = 30.0,
        poll_sec: float = 0.01,
    ) -> LoanedStreamInfo:
        deadline = time.monotonic() + float(timeout_sec)
        last_err: Optional[BaseException] = None

        while time.monotonic() < deadline:
            try:
                loan = self.receive_stream_info_loaned_once()
                if loan is not None:
                    return loan
            except Exception as exc:
                last_err = exc
            time.sleep(poll_sec)

        raise TimeoutError(
            f"timed out waiting for iceoryx2 StreamInfo: {last_err}"
        )

    def receive_frame_ready_loaned_once(self) -> Optional[LoanedFrameReady]:
        sample = self.frame_sub.receive()
        if sample is None:
            return None
        loan = LoanedFrameReady(sample)
        loan.validate()
        return loan

    def drain_frame_ready_loaned(self) -> list[LoanedFrameReady]:
        """
        Drain all available frame messages and keep all loans alive.

        Use with care: holding many loans can temporarily prevent iceoryx from
        recycling chunks. For most consumers, receive_latest_frame_ready_loaned()
        is a better choice.
        """
        out: list[LoanedFrameReady] = []
        while True:
            loan = self.receive_frame_ready_loaned_once()
            if loan is None:
                return out
            out.append(loan)

    def receive_latest_frame_ready_loaned(self) -> Optional[LoanedFrameReady]:
        """
        Drain pending frame-ready messages and return only the newest loan.

        Older sample loans are released immediately, preserving zero-copy access
        to the latest payload without keeping unnecessary chunks borrowed.
        """
        latest: Optional[LoanedFrameReady] = None

        while True:
            loan = self.receive_frame_ready_loaned_once()
            if loan is None:
                return latest

            if latest is not None:
                latest.release()
            latest = loan

    # Explicit copy/snapshot APIs for slow-path callers.
    def receive_stream_info_snapshot_once(self) -> Optional[StreamInfoSnapshot]:
        loan = self.receive_stream_info_loaned_once()
        if loan is None:
            return None
        with loan:
            return loan.snapshot()

    def wait_stream_info_snapshot(
        self,
        timeout_sec: float = 30.0,
        poll_sec: float = 0.01,
    ) -> StreamInfoSnapshot:
        with self.wait_stream_info_loaned(timeout_sec=timeout_sec, poll_sec=poll_sec) as loan:
            return loan.snapshot()

    def receive_frame_ready_snapshot_once(self) -> Optional[FrameReadySnapshot]:
        loan = self.receive_frame_ready_loaned_once()
        if loan is None:
            return None
        with loan:
            return loan.snapshot()

    def receive_latest_frame_ready_snapshot(self) -> Optional[FrameReadySnapshot]:
        loan = self.receive_latest_frame_ready_loaned()
        if loan is None:
            return None
        with loan:
            return loan.snapshot()


@dataclass(slots=True)
class Iox2PublishStats:
    seq: int = 0
    published: int = 0


class Iox2CudaIpcRingPublisher:
    """Persistent GPU ring buffer with iceoryx2 metadata/pub-sub control plane."""

    def __init__(
        self,
        stream_name: str,
        first_frame_chw: torch.Tensor,
        num_slots: int = 16,
        gpu_id: int = 0,
        service_prefix: str = "CudaIpcVideo",
        stream_info_period_sec: float = 1.0,
    ):
        cp.cuda.Device(gpu_id).use()
        torch.cuda.set_device(gpu_id)

        self.stream_name = stream_name
        self.num_slots = int(num_slots)
        self.gpu_id = int(gpu_id)
        self.service_prefix = service_prefix
        self.stream_info_period_sec = float(stream_info_period_sec)
        self.last_info_time = 0.0

        first_frame_chw = decoded_tensor_to_chw_uint8(first_frame_chw)
        self.channels = int(first_frame_chw.shape[0])
        self.height = int(first_frame_chw.shape[1])
        self.width = int(first_frame_chw.shape[2])
        self.itemsize = 1
        self.frame_bytes = self.channels * self.height * self.width * self.itemsize
        self.layout = layout_for_channels(self.channels)

        self.frames = cp.empty(
            (self.num_slots, self.channels, self.height, self.width),
            dtype=cp.uint8,
        )
        self.handle = bytes(cp.cuda.runtime.ipcGetMemHandle(self.frames.data.ptr))

        self.transport = Iox2PublisherTransport(
            stream_name=self.stream_name,
            service_prefix=self.service_prefix,
        )

        # Built once and republished periodically. No StreamInfoSnapshot needed.
        self.stream_info_payload = Iox2CUDAIPCStreamInfo.create(
            stream_name=self.stream_name,
            layout=self.layout,
            width=self.width,
            height=self.height,
            channels=self.channels,
            num_slots=self.num_slots,
            itemsize=self.itemsize,
            frame_bytes=self.frame_bytes,
            cuda_ipc_handle=self.handle,
            producer_pid=os.getpid(),
        )

        # Built once and mutated per frame. This avoids FrameReady allocation in
        # the hot publish loop.
        self.frame_ready_payload = Iox2FrameCHWReady.create(
            stream_name=self.stream_name,
            seq=0,
            slot=0,
        )

        print(
            f"[iox2-ring:{self.stream_name}] shape={self.frames.shape} "
            f"layout={self.layout} gpu_ptr={hex(self.frames.data.ptr)} "
            f"handle_bytes={len(self.handle)}",
            flush=True,
        )

        self.stats = Iox2PublishStats()
        self.publish_stream_info(force=True)
        self.publish(first_frame_chw)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return self.num_slots, self.channels, self.height, self.width

    def publish_stream_info(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or (now - self.last_info_time) >= self.stream_info_period_sec:
            self.transport.publish_stream_info_payload(self.stream_info_payload)
            self.last_info_time = now

    def _check_shape(self, frame_chw: torch.Tensor) -> torch.Tensor:
        frame_chw = decoded_tensor_to_chw_uint8(frame_chw)
        expected = (self.channels, self.height, self.width)
        got = tuple(frame_chw.shape)
        if got != expected:
            raise RuntimeError(
                f"[{self.stream_name}] shape changed. expected={expected}, got={got}"
            )
        return frame_chw

    def _copy_frame_to_ring_slot(self, frame_chw: torch.Tensor, slot: int) -> None:
        # Synchronize producer-side torch work before CuPy reads the tensor.
        torch.cuda.synchronize(device=self.gpu_id)

        cp_src = torch_tensor_to_cupy_view(frame_chw)
        cp.copyto(self.frames[slot], cp_src)

        # Ensure the GPU ring slot is fully written before announcing FrameReady.
        cp.cuda.runtime.deviceSynchronize()

    def publish(self, frame_chw: torch.Tensor) -> int:
        frame_chw = self._check_shape(frame_chw)

        seq = self.stats.seq
        slot = seq % self.num_slots

        self._copy_frame_to_ring_slot(frame_chw, slot)

        self.frame_ready_payload.update(seq=seq, slot=slot)
        self.transport.publish_frame_ready_payload(self.frame_ready_payload)
        self.publish_stream_info(force=False)

        self.stats.seq += 1
        self.stats.published += 1
        return seq

    def close(self) -> None:
        # The CUDA allocation and iceoryx entities are owned by Python objects.
        # Keep this method for symmetry and future explicit cleanup.
        pass


# Optional aliases for older code names. These are snapshots, not zero-copy.
StreamInfo = StreamInfoSnapshot
FrameReady = FrameReadySnapshot

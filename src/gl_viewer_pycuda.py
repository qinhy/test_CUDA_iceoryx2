from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

CUDA_ROOT = os.environ.get("CUDA_PATH")
if CUDA_ROOT and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.path.join(CUDA_ROOT, "bin"))

from OpenGL.GL import *
from OpenGL.GLUT import *

import pycuda.driver as cuda
import pycuda.gl as cudagl
from pycuda.compiler import SourceModule

try:
    from .com import Iox2SubscriberTransport, LoanedFrameReady, LoanedStreamInfo
    from .msg import Iox2CUDAIPCStreamInfo, Iox2FrameCHWReady
except ImportError:
    from com import Iox2SubscriberTransport, LoanedFrameReady, LoanedStreamInfo
    from msg import Iox2CUDAIPCStreamInfo, Iox2FrameCHWReady


CUDA_SRC = r"""
extern "C" __global__
void chw_u8_to_rgba_pbo(
    const unsigned char *src,
    unsigned char *dst,
    int width,
    int height,
    int channels,
    int flip_y
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int src_y = flip_y ? (height - 1 - y) : y;
    int pix = src_y * width + x;
    int plane = width * height;

    unsigned char r, g, b, a;
    a = 255;
    if (channels == 1) {
        unsigned char v = src[pix];
        r = v; g = v; b = v;
    } else if (channels == 3) {
        r = src[0 * plane + pix];
        g = src[1 * plane + pix];
        b = src[2 * plane + pix];
    } else if (channels == 4) {
        r = src[0 * plane + pix];
        g = src[1 * plane + pix];
        b = src[2 * plane + pix];
        a = src[3 * plane + pix];
    } else {
        r = 255; g = 0; b = 255; a = 255;
    }

    int dst_i = 4 * (y * width + x);
    dst[dst_i + 0] = r;
    dst[dst_i + 1] = g;
    dst[dst_i + 2] = b;
    dst[dst_i + 3] = a;
}
"""


@dataclass(frozen=True, slots=True)
class Iox2GlViewerConfig:
    stream: str = "rgb"
    iox2_prefix: str = "CudaIpcVideo"
    gpu_id: int = 0
    timeout: float = 30.0
    flip_y: bool = True


__all__ = ["Iox2GlViewer", "Iox2GlViewerConfig", "main", "parse_args"]


class Iox2GlViewer:
    """
    iceoryx2 CUDA IPC -> PyCUDA/OpenGL viewer.

    The frame-ready control message path is zero-copy on the subscriber side:
    this class stores LoanedFrameReady objects and reads their ctypes payloads
    while the owning iceoryx sample is still alive.

    The video frame data itself is never copied through the CPU. The CUDA IPC
    handle opens the producer's GPU ring buffer, and the CUDA kernel converts
    CHW uint8 frames directly into an OpenGL PBO.
    """

    def __init__(self, config: Iox2GlViewerConfig):
        self.config = config

        self.transport: Optional[Iox2SubscriberTransport] = None
        self.stream_info_loan: Optional[LoanedStreamInfo] = None
        self.pending_latest_loan: Optional[LoanedFrameReady] = None

        self.tex: Optional[int] = None
        self.pbo: Optional[int] = None
        self.cuda_pbo = None
        self.cuda_ctx = None
        self.ipc_mem = None
        self.remote_base_ptr: Optional[int] = None
        self.copy_kernel = None

        self.closing = False
        self.last_displayed_seq = -1
        self.latest_received_seq: Optional[int] = None
        self.displayed_count = 0
        self.dropped_count = 0
        self.last_status_time = 0.0

    # ---------------------------------------------------------------------
    # Required live objects
    # ---------------------------------------------------------------------

    @property
    def info(self) -> Iox2CUDAIPCStreamInfo:
        """Borrowed StreamInfo payload view kept alive by self.stream_info_loan."""
        if self.stream_info_loan is None:
            raise RuntimeError("StreamInfo has not been received yet")
        return self.stream_info_loan.payload

    @property
    def width(self) -> int:
        return int(self.info.width)

    @property
    def height(self) -> int:
        return int(self.info.height)

    @property
    def channels(self) -> int:
        return int(self.info.channels)

    @property
    def num_slots(self) -> int:
        return int(self.info.num_slots)

    @property
    def frame_bytes(self) -> int:
        return int(self.info.frame_bytes)

    @property
    def stream_name(self) -> str:
        return self.info.stream_name_text

    # ---------------------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------------------

    def attach_iox2_and_wait_info(self) -> None:
        self.transport = Iox2SubscriberTransport(
            self.config.stream,
            service_prefix=self.config.iox2_prefix,
        )
        self.stream_info_loan = self.transport.wait_stream_info_loaned(
            timeout_sec=self.config.timeout,
        )

        info = self.info
        info.validate_payload()
        print(
            f"[viewer] stream info: stream={info.stream_name_text} "
            f"layout={info.layout_text} shape={info.shape} "
            f"frame_bytes={int(info.frame_bytes)}",
            flush=True,
        )

    def init_gl_window(self) -> None:
        glutInit(sys.argv)
        glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE)
        glutInitWindowSize(self.width, self.height)
        glutCreateWindow(
            f"iceoryx2 CUDA IPC {self.stream_name} -> OpenGL".encode("utf-8")
        )

        vendor = glGetString(GL_VENDOR)
        renderer = glGetString(GL_RENDERER)
        version = glGetString(GL_VERSION)
        print("[GL] vendor  :", vendor.decode(errors="replace") if vendor else None)
        print("[GL] renderer:", renderer.decode(errors="replace") if renderer else None)
        print("[GL] version :", version.decode(errors="replace") if version else None)

        glViewport(0, 0, self.width, self.height)
        glDisable(GL_DEPTH_TEST)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

    def init_gl_resources(self) -> None:
        self.tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGBA8,
            self.width,
            self.height,
            0,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            None,
        )

        self.pbo = glGenBuffers(1)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo)
        glBufferData(
            GL_PIXEL_UNPACK_BUFFER,
            self.width * self.height * 4,
            None,
            GL_STREAM_DRAW,
        )
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def init_cuda_after_gl_context_exists(self) -> None:
        if self.pbo is None:
            raise RuntimeError("OpenGL PBO has not been created")

        cuda.init()
        self.cuda_ctx = cudagl.make_context(cuda.Device(self.config.gpu_id))
        mod = SourceModule(CUDA_SRC, options=["--use_fast_math"])
        self.copy_kernel = mod.get_function("chw_u8_to_rgba_pbo")
        self.cuda_pbo = cudagl.RegisteredBuffer(
            int(self.pbo),
            cudagl.graphics_map_flags.WRITE_DISCARD,
        )

    def open_cuda_ipc_handle(self) -> None:
        # This copies only the tiny CUDA IPC handle bytes out of the control
        # message. The image frames remain in the producer's GPU ring buffer.
        self.ipc_mem = cuda.IPCMemoryHandle(bytearray(self.info.cuda_ipc_handle_bytes))
        self.remote_base_ptr = int(self.ipc_mem)
        print("[viewer] opened CUDA IPC base ptr:", hex(self.remote_base_ptr), flush=True)

    # ---------------------------------------------------------------------
    # Zero-copy frame-ready receive path
    # ---------------------------------------------------------------------

    def _require_transport(self) -> Iox2SubscriberTransport:
        if self.transport is None:
            raise RuntimeError("Iox2SubscriberTransport has not been created")
        return self.transport

    def _release_pending_latest_loan(self, *, count_as_dropped: bool) -> None:
        if self.pending_latest_loan is None:
            return

        self.pending_latest_loan.release()
        self.pending_latest_loan = None

        if count_as_dropped:
            self.dropped_count += 1

    def update_latest_message(self) -> None:
        """
        Drain frame-ready messages and keep only the newest loan alive.

        No FrameReady dataclass is allocated here. Older loans are released
        immediately, so iceoryx can recycle those chunks.
        """
        transport = self._require_transport()
        latest: Optional[LoanedFrameReady] = None
        newly_received = 0

        while True:
            loan = transport.receive_frame_ready_loaned_once()
            if loan is None:
                break

            newly_received += 1

            if latest is not None:
                latest.release()
                self.dropped_count += 1

            latest = loan

        if latest is None:
            return

        payload = latest.payload
        self.latest_received_seq = int(payload.seq)

        # If an older pending loan had not been displayed yet, replacing it
        # means that frame was intentionally skipped.
        self._release_pending_latest_loan(count_as_dropped=True)
        self.pending_latest_loan = latest

        # newly_received is kept for readability/debugging. dropped_count is
        # updated when older loans are released above.
        _ = newly_received

    # ---------------------------------------------------------------------
    # GPU copy and rendering
    # ---------------------------------------------------------------------

    def copy_frame_to_pbo(self, msg: Iox2FrameCHWReady) -> bool:
        msg.validate_payload()

        seq = int(msg.seq)
        slot = int(msg.slot)

        if seq == self.last_displayed_seq:
            return False

        if slot < 0 or slot >= self.num_slots:
            raise RuntimeError(f"FrameReady slot out of range: {slot} >= {self.num_slots}")

        if self.remote_base_ptr is None:
            raise RuntimeError("CUDA IPC memory has not been opened")
        if self.cuda_pbo is None:
            raise RuntimeError("CUDA/OpenGL PBO is not registered")
        if self.copy_kernel is None:
            raise RuntimeError("CUDA copy kernel is not initialized")

        src_ptr = self.remote_base_ptr + slot * self.frame_bytes
        mapping = self.cuda_pbo.map()

        try:
            pbo_ptr, pbo_size = mapping.device_ptr_and_size()
            needed = self.width * self.height * 4
            if pbo_size < needed:
                raise RuntimeError(f"PBO too small: {pbo_size} < {needed}")

            block = (16, 16, 1)
            grid = ((self.width + 15) // 16, (self.height + 15) // 16, 1)

            self.copy_kernel(
                np.uintp(src_ptr),
                np.uintp(pbo_ptr),
                np.int32(self.width),
                np.int32(self.height),
                np.int32(self.channels),
                np.int32(1 if self.config.flip_y else 0),
                block=block,
                grid=grid,
            )
            cuda.Context.synchronize()
        finally:
            mapping.unmap()

        self.last_displayed_seq = seq
        self.displayed_count += 1
        return True

    def upload_pbo_to_texture(self) -> None:
        if self.tex is None:
            raise RuntimeError("OpenGL texture has not been created")
        if self.pbo is None:
            raise RuntimeError("OpenGL PBO has not been created")

        glBindTexture(GL_TEXTURE_2D, self.tex)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo)
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            self.width,
            self.height,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            ctypes.c_void_p(0),
        )
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def draw_fullscreen_quad(self) -> None:
        if self.tex is None:
            return

        glClear(GL_COLOR_BUFFER_BIT)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self.tex)

        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(-1.0, -1.0)
        glTexCoord2f(1.0, 0.0); glVertex2f(1.0, -1.0)
        glTexCoord2f(1.0, 1.0); glVertex2f(1.0, 1.0)
        glTexCoord2f(0.0, 1.0); glVertex2f(-1.0, 1.0)
        glEnd()

        glutSwapBuffers()

    def display(self) -> None:
        if self.closing or self.cuda_pbo is None:
            return

        try:
            self.update_latest_message()

            loan = self.pending_latest_loan
            if loan is not None:
                try:
                    # Borrowed zero-copy ctypes payload view. This read is safe
                    # because `loan` keeps the iceoryx sample alive.
                    if self.copy_frame_to_pbo(loan.payload):
                        self.upload_pbo_to_texture()
                finally:
                    # After CUDA has synchronized, the frame-ready control chunk
                    # is no longer needed by this viewer.
                    self._release_pending_latest_loan(count_as_dropped=False)

            self.draw_fullscreen_quad()
            self.print_status_if_due()

        except Exception as exc:
            print("[viewer] display error:", repr(exc), flush=True)
            self.request_close()
            return

        if not self.closing:
            glutPostRedisplay()

    def print_status_if_due(self) -> None:
        now = time.time()
        if now - self.last_status_time < 1.0:
            return

        print(
            f"[viewer] latest={self.latest_received_seq} "
            f"shown={self.last_displayed_seq} "
            f"displayed={self.displayed_count} "
            f"dropped={self.dropped_count}",
            flush=True,
        )
        self.last_status_time = now

    # ---------------------------------------------------------------------
    # Cleanup and main loop
    # ---------------------------------------------------------------------

    def request_close(self) -> None:
        self.closing = True
        self.cleanup()
        try:
            glutLeaveMainLoop()
        except Exception:
            os._exit(0)

    def keyboard(self, key, x, y) -> None:
        if key in (b"q", b"\x1b"):
            self.request_close()

    def cleanup(self) -> None:
        self._release_pending_latest_loan(count_as_dropped=False)

        try:
            if self.stream_info_loan is not None:
                self.stream_info_loan.release()
                self.stream_info_loan = None
        except Exception as exc:
            print("[cleanup] stream_info_loan:", exc, flush=True)

        try:
            if self.cuda_pbo is not None:
                self.cuda_pbo.unregister()
                self.cuda_pbo = None
        except Exception as exc:
            print("[cleanup] cuda_pbo:", exc, flush=True)

        try:
            if self.ipc_mem is not None:
                self.ipc_mem.close()
                self.ipc_mem = None
        except Exception as exc:
            print("[cleanup] ipc_mem:", exc, flush=True)

        try:
            if self.pbo is not None:
                glDeleteBuffers(1, [self.pbo])
                self.pbo = None
        except Exception as exc:
            print("[cleanup] pbo:", exc, flush=True)

        try:
            if self.tex is not None:
                glDeleteTextures([self.tex])
                self.tex = None
        except Exception as exc:
            print("[cleanup] tex:", exc, flush=True)

        try:
            if self.cuda_ctx is not None:
                self.cuda_ctx.pop()
                self.cuda_ctx.detach()
                self.cuda_ctx = None
        except Exception as exc:
            print("[cleanup] cuda_ctx:", exc, flush=True)

    def run(self) -> None:
        try:
            self.attach_iox2_and_wait_info()
            self.init_gl_window()
            self.init_gl_resources()
            self.init_cuda_after_gl_context_exists()
            self.open_cuda_ipc_handle()

            glutDisplayFunc(self.display)
            glutKeyboardFunc(self.keyboard)
            try:
                glutCloseFunc(self.request_close)
            except Exception:
                pass

            print("[viewer] running. Press q or Esc to quit.", flush=True)
            glutMainLoop()

        except Exception:
            self.cleanup()
            raise


def parse_args() -> Iox2GlViewerConfig:
    parser = argparse.ArgumentParser(
        description="iceoryx2 StreamInfo/FrameReady + CUDA IPC -> OpenGL viewer"
    )
    parser.add_argument("--stream", default="rgb")
    parser.add_argument("--iox2-prefix", default="CudaIpcVideo")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--flip-y", action="store_true", default=True)
    parser.add_argument("--no-flip-y", dest="flip_y", action="store_false")
    args = parser.parse_args()
    return Iox2GlViewerConfig(
        stream=args.stream,
        iox2_prefix=args.iox2_prefix,
        gpu_id=args.gpu_id,
        timeout=args.timeout,
        flip_y=args.flip_y,
    )


def main() -> int:
    Iox2GlViewer(parse_args()).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

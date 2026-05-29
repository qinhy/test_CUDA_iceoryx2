from __future__ import annotations

import argparse
import time

try:
    from .msg import (
        EncodedVideoSample,
        encoded_service_name,
        fill_encoded_video_sample,
    )
    from .oakd_sim import OakdPoeLikeDevice, add_common_args, parse_stream_specs
except ImportError:
    from msg import (
        EncodedVideoSample,
        encoded_service_name,
        fill_encoded_video_sample,
    )
    from oakd_sim import OakdPoeLikeDevice, add_common_args, parse_stream_specs


__all__ = [
    "build_arg_parser",
    "main",
    "parse_args",
    "run_oakd_iox_publisher",
]


def run_oakd_iox_publisher(
    *,
    streams: str = "rgb",
    fps: float = 30.0,
    keyframe_seconds: float = 0.5,
    queue_size: int = 30,
    video_file: str | None = None,
    no_loop_video: bool = False,
    ffmpeg_bin: str = "ffmpeg",
    ffmpeg_loglevel: str = "warning",
    encoder_preset: str = "ultrafast",
    service_prefix: str = "sim/video",
) -> int:
    import iceoryx2 as iox2

    specs = parse_stream_specs(streams)
    iox2.set_log_level_from_env_or(iox2.LogLevel.Info)
    node = iox2.NodeBuilder.new().create(iox2.ServiceType.Ipc)

    publishers = {}
    for spec in specs:
        service_name = encoded_service_name(service_prefix, spec.name)
        service = (
            node.service_builder(iox2.ServiceName.new(service_name))
            .publish_subscribe(EncodedVideoSample)
            .open_or_create()
        )
        publishers[spec.name] = service.publisher_builder().create()
        print(f"[{spec.name}] publishing {spec.codec} to iceoryx2 service '{service_name}'")

    with OakdPoeLikeDevice(
        specs=specs,
        fps=fps,
        keyframe_seconds=keyframe_seconds,
        ffmpeg_bin=ffmpeg_bin,
        encoder_preset=encoder_preset,
        ffmpeg_loglevel=ffmpeg_loglevel,
        queue_size=queue_size,
        video_file=video_file,
        loop_video=not no_loop_video,
    ) as dev:
        queues = {s.name: dev.getOutputQueue(s.name, blocking=False) for s in specs}
        last_report = time.monotonic()
        counts = {s.name: 0 for s in specs}
        while True:
            any_pkt = False
            for spec in specs:
                pkt = queues[spec.name].tryGet()
                if pkt is None:
                    continue
                any_pkt = True
                sample = publishers[spec.name].loan_uninit()

                # Python iceoryx2 binding: SampleMutUninit exposes payload_ptr,
                # and payload() casts it to POINTER(EncodedVideoSample).
                payload = sample.payload().contents
                fill_encoded_video_sample(payload, pkt)

                sample.assume_init().send()
                counts[spec.name] += 1
            if not any_pkt:
                time.sleep(0.001)
            now = time.monotonic()
            if now - last_report >= 10.0:
                print("published " + ", ".join(f"{k}={v}" for k, v in counts.items()) + " packets/10s")
                counts = {s.name: 0 for s in specs}
                last_report = now


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OAK-D-PoE-like encoded simulator to iceoryx2 SHM")
    add_common_args(p)
    p.add_argument("--service-prefix", default="sim/video", help="services become <prefix>/<stream>")
    return p


def parse_args() -> argparse.Namespace:
    return build_arg_parser().parse_args()


def main() -> int:
    args = parse_args()
    return run_oakd_iox_publisher(
        streams=args.streams,
        fps=args.fps,
        keyframe_seconds=args.keyframe_seconds,
        queue_size=args.queue_size,
        video_file=args.video_file,
        no_loop_video=args.no_loop_video,
        ffmpeg_bin=args.ffmpeg_bin,
        ffmpeg_loglevel=args.ffmpeg_loglevel,
        encoder_preset=args.encoder_preset,
        service_prefix=args.service_prefix,
    )

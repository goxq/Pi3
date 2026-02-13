import argparse
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from PIL import Image, ImageFile

from llava.train.train import DataArguments
from llava.utils import process_video_with_decord, rank0_print
from pi3.models.pi3 import Pi3

ImageFile.LOAD_TRUNCATED_IMAGES = True

VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]


def find_video_files(input_dir):
    video_files = []
    rank0_print(f"Scanning for video files in {input_dir}...")
    input_path = Path(input_dir)
    for ext in VIDEO_EXTENSIONS:
        video_files.extend(input_path.rglob(f"*{ext}"))
        video_files.extend(input_path.rglob(f"*{ext.upper()}"))
    unique_video_files = sorted(list(set(video_files)))
    rank0_print(f"Found {len(unique_video_files)} potential video files.")
    return [str(f) for f in unique_video_files]


def get_output_path(input_file_path: Path, input_base_dir: Path, output_base_dir: Path) -> Path:
    try:
        relative_path = input_file_path.relative_to(input_base_dir)
    except ValueError:
        rank0_print(
            f"Warning: Input file {input_file_path} is not within base input dir {input_base_dir}. "
            f"Outputting directly to {output_base_dir}."
        )
        relative_path = Path(input_file_path.name)
    return output_base_dir / relative_path.with_suffix(".pt")


def _to_rgb_uint8(frame):
    if isinstance(frame, Image.Image):
        arr = np.asarray(frame.convert("RGB"))
    else:
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def preprocess_video_frames(video_frames, target_size):
    frame_tensors = []
    for frame in video_frames:
        arr = _to_rgb_uint8(frame)
        frame_tensors.append(torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0))

    if not frame_tensors:
        return None

    frames_tensor = torch.stack(frame_tensors, dim=0)  # (F, C, H, W)
    if tuple(frames_tensor.shape[-2:]) != target_size:
        frames_tensor = F.interpolate(frames_tensor, size=target_size, mode="bilinear", align_corners=False)
    return frames_tensor


def load_and_preprocess_video_frames(video_path, data_args, target_size, rank=0):
    try:
        video_frames, _, _, _ = process_video_with_decord(video_path, data_args)
    except Exception as e:
        rank0_print(f"[GPU {rank}] Error decoding video {video_path}: {e}")
        return None

    try:
        return preprocess_video_frames(video_frames, target_size)
    except Exception as e:
        rank0_print(f"[GPU {rank}] Error preprocessing frames for {video_path}: {e}")
        return None


def _extract_state_dict(raw_ckpt):
    if isinstance(raw_ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict", "module", "net"):
            value = raw_ckpt.get(key)
            if isinstance(value, dict):
                return value
        return raw_ckpt
    raise TypeError(f"Unsupported checkpoint type: {type(raw_ckpt)}")


def _strip_prefixes(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def load_pi3_model(weights_path, device, precision, pos_type="rope100", decoder_size="large"):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Pi3 weights not found: {weights_path}")

    model = Pi3(pos_type=pos_type, decoder_size=decoder_size)

    raw_ckpt = torch.load(weights_path, map_location="cpu")
    state_dict = _strip_prefixes(_extract_state_dict(raw_ckpt))

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        rank0_print(f"Warning: missing keys while loading Pi3 ({len(incompatible.missing_keys)}).")
    if incompatible.unexpected_keys:
        rank0_print(f"Warning: unexpected keys while loading Pi3 ({len(incompatible.unexpected_keys)}).")

    model_dtype = (
        torch.bfloat16
        if precision == "bf16"
        else torch.float16
        if precision == "fp16"
        else torch.float32
    )
    model.to(device=device, dtype=model_dtype).eval()
    return model, model_dtype


def process_videos_on_gpu(rank, gpu_id, args, video_files_chunk, input_base_dir, output_dir):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)

    processed_count = 0
    skipped_count = 0
    total_files_in_chunk = len(video_files_chunk)
    batch_size = args.batch_size

    rank0_print(f"[GPU {gpu_id}] Worker started, assigned {total_files_in_chunk} files.")

    try:
        model, model_dtype = load_pi3_model(
            weights_path=args.pi3_weights_path,
            device=device,
            precision=args.precision,
            pos_type=args.pos_type,
            decoder_size=args.decoder_size,
        )
        rank0_print(f"[GPU {gpu_id}] Pi3 loaded on {device}.")
    except Exception as e:
        rank0_print(f"[GPU {gpu_id}] Error loading Pi3: {e}\n{traceback.format_exc()}")
        return 0, total_files_in_chunk

    data_args = DataArguments(video_fps=args.video_fps, frames_upbound=args.frames_upbound, force_sample=True)
    target_size = (args.image_size, args.image_size)

    for i in range(0, total_files_in_chunk, batch_size):
        batch_paths_str = video_files_chunk[i:min(i + batch_size, total_files_in_chunk)]
        batch_paths = [Path(p) for p in batch_paths_str]

        batch_data_to_process = []
        skipped_in_batch = 0
        max_frames_in_batch = 0

        for video_full_path in batch_paths:
            output_filename_path = get_output_path(video_full_path, input_base_dir, output_dir)
            output_filename_path.parent.mkdir(parents=True, exist_ok=True)

            if output_filename_path.exists() and not args.overwrite:
                skipped_in_batch += 1
                continue

            preprocessed = load_and_preprocess_video_frames(
                str(video_full_path),
                data_args=data_args,
                target_size=target_size,
                rank=gpu_id,
            )
            if preprocessed is None or preprocessed.nelement() == 0:
                rank0_print(f"[GPU {gpu_id}] Failed to preprocess {video_full_path}. Skipping.")
                skipped_in_batch += 1
                continue

            num_frames = preprocessed.shape[0]
            max_frames_in_batch = max(max_frames_in_batch, num_frames)
            batch_data_to_process.append((preprocessed, num_frames, str(output_filename_path), str(video_full_path)))

        processed_in_batch = 0
        if batch_data_to_process:
            padded_tensors = []
            output_info = []

            for preprocessed, num_frames, output_filename, video_full_path in batch_data_to_process:
                if num_frames < max_frames_in_batch:
                    padded = torch.zeros(
                        (max_frames_in_batch, preprocessed.shape[1], preprocessed.shape[2], preprocessed.shape[3]),
                        dtype=preprocessed.dtype,
                    )
                    padded[:num_frames] = preprocessed
                else:
                    padded = preprocessed
                padded_tensors.append(padded)
                output_info.append((num_frames, output_filename, video_full_path))

            batch_tensor = torch.stack(padded_tensors, dim=0).to(device=device, dtype=model_dtype)  # (B, F, C, H, W)

            try:
                with torch.no_grad():
                    outputs = model(batch_tensor, return_hidden=True)

                local_points_batch = outputs["local_points"].cpu()
                camera_hidden_batch = outputs["camera_hidden"].cpu()
                point_hidden_batch = outputs["point_hidden"].cpu()

                print(f"Batch outputs shapes - local_points: {local_points_batch.shape}, camera_hidden: {camera_hidden_batch.shape}, point_hidden: {point_hidden_batch.shape}")

                for idx, (num_frames, output_filename, video_full_path) in enumerate(output_info):
                    try:
                        to_save = {
                            "local_points": local_points_batch[idx, :num_frames],
                            "camera_hidden": camera_hidden_batch[idx, :num_frames],
                            "point_hidden": point_hidden_batch[idx, :num_frames],
                        }
                        torch.save(to_save, output_filename)
                        processed_in_batch += 1
                    except Exception as e_save:
                        rank0_print(f"[GPU {gpu_id}] Error saving {video_full_path}: {e_save}")
                        skipped_in_batch += 1
                        if os.path.exists(output_filename):
                            try:
                                os.remove(output_filename)
                            except OSError:
                                rank0_print(f"[GPU {gpu_id}] Warning: could not remove {output_filename}")

            except Exception as e_batch:
                rank0_print(
                    f"[GPU {gpu_id}] Error during batch inference: {e_batch}\n{traceback.format_exc()}"
                )
                skipped_in_batch += len(batch_data_to_process) - processed_in_batch

        processed_count += processed_in_batch
        skipped_count += skipped_in_batch

        if (i // batch_size) % 10 == 0:
            rank0_print(
                f"[GPU {gpu_id}] Progress: Batch {i // batch_size + 1}/"
                f"{math.ceil(total_files_in_chunk / batch_size)}, "
                f"Processed: {processed_count}, Skipped: {skipped_count}"
            )

    rank0_print(f"[GPU {gpu_id}] Worker finished. Processed: {processed_count}, Skipped: {skipped_count}")
    return processed_count, skipped_count


def parse_gpu_ids(gpu_ids_arg):
    if gpu_ids_arg.lower() == "all":
        if not torch.cuda.is_available():
            raise RuntimeError("'all' GPUs requested, but CUDA is not available.")
        gpu_ids = list(range(torch.cuda.device_count()))
        if not gpu_ids:
            raise RuntimeError("'all' GPUs requested, but no CUDA devices found.")
        return gpu_ids

    gpu_ids = [int(x.strip()) for x in gpu_ids_arg.split(",")]
    if torch.cuda.is_available():
        max_gpu = torch.cuda.device_count()
        for gpu_id in gpu_ids:
            if gpu_id < 0 or gpu_id >= max_gpu:
                raise ValueError(f"Invalid GPU ID {gpu_id}. Available IDs: {list(range(max_gpu))}")
    return gpu_ids


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description="Extract Pi3 features (local_points/camera_hidden/point_hidden)")
    parser.add_argument("--pi3-weights-path", type=str, required=True, help="Path to Pi3 checkpoint (.pt/.pth)")
    parser.add_argument("--input-dir", type=str, default=None, help="Root directory containing video files")
    parser.add_argument("--input-file", type=str, default=None, help="Single video file to process")
    parser.add_argument("--output-dir", type=str, required=True, help="Root directory for output .pt files")
    parser.add_argument("--gpu-ids", type=str, default="0", help="Comma-separated GPU IDs or 'all'")
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--video-fps", type=int, default=1, help="FPS for video frame sampling")
    parser.add_argument("--frames-upbound", type=int, default=32, help="Max sampled frames per video")
    parser.add_argument("--batch-size", type=int, default=1, help="Videos per batch per GPU")
    parser.add_argument("--image-size", type=int, default=434, help="Square input size for Pi3 (must be multiple of 14)")
    parser.add_argument("--pos-type", type=str, default="rope100", help="Pi3 positional encoding type")
    parser.add_argument(
        "--decoder-size",
        type=str,
        default="large",
        choices=["small", "base", "large"],
        help="Pi3 decoder size",
    )
    args = parser.parse_args()

    if not args.input_dir and not args.input_file:
        parser.error("Either --input-dir or --input-file must be specified.")
    if args.input_dir and args.input_file:
        rank0_print("Warning: both --input-dir and --input-file are set. Using --input-file.")
        args.input_dir = None
    if args.image_size % 14 != 0:
        parser.error("--image-size must be a multiple of 14 for Pi3.")

    try:
        gpu_ids = parse_gpu_ids(args.gpu_ids)
    except Exception as e:
        rank0_print(f"Error parsing --gpu-ids: {e}")
        sys.exit(1)

    if not gpu_ids:
        rank0_print("Error: no valid GPUs available.")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_file:
        input_file_path = Path(args.input_file)
        if not input_file_path.is_file():
            rank0_print(f"Error: --input-file not found: {args.input_file}")
            sys.exit(1)
        all_video_files_paths = [input_file_path]
        if args.input_dir is not None:
            base_candidate = Path(args.input_dir)
            if input_file_path.is_relative_to(base_candidate):
                input_base_dir = base_candidate
            else:
                input_base_dir = input_file_path.parent
        else:
            input_base_dir = input_file_path.parent
        rank0_print(f"Processing single input file: {input_file_path}")
    else:
        input_base_dir = Path(args.input_dir)
        all_video_files_paths = [Path(p) for p in find_video_files(args.input_dir)]
        if not all_video_files_paths:
            rank0_print(f"No video files found in {args.input_dir}. Exiting.")
            sys.exit(0)
        rank0_print(f"Found {len(all_video_files_paths)} videos in {args.input_dir}.")

    num_workers = len(gpu_ids)
    files_per_worker = [[] for _ in range(num_workers)]
    for i, file_path in enumerate(all_video_files_paths):
        files_per_worker[i % num_workers].append(str(file_path))

    pool_args = []
    for rank, gpu_id in enumerate(gpu_ids):
        pool_args.append((rank, gpu_id, args, files_per_worker[rank], input_base_dir, output_dir))

    rank0_print(f"Starting extraction with {num_workers} workers on GPUs {gpu_ids}...")

    total_processed = 0
    total_skipped = 0
    try:
        with mp.Pool(processes=num_workers) as pool:
            results = pool.starmap(process_videos_on_gpu, pool_args)
        for processed, skipped in results:
            total_processed += processed
            total_skipped += skipped
    except Exception as e:
        rank0_print(f"Multiprocessing failed: {e}\n{traceback.format_exc()}")
        if "results" in locals():
            for processed, skipped in results:
                total_processed += processed
                total_skipped += skipped
        else:
            total_skipped = len(all_video_files_paths)

    rank0_print("-" * 30)
    rank0_print("Pi3 feature extraction complete.")
    rank0_print(f"Successfully processed: {total_processed}")
    rank0_print(f"Skipped (exists or error): {total_skipped}")
    rank0_print(f"Total files considered: {len(all_video_files_paths)}")
    rank0_print(f"Outputs saved in: {args.output_dir}")

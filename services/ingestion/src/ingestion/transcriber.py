import gc
import inspect
import json
import os
import sys
from pathlib import Path

import torch


def _register_torch_cuda_dlls() -> None:
    """Ensure PyTorch's bundled CUDA/cuDNN 9 DLLs (torch/lib) are discoverable
    by CTranslate2 on Windows."""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.is_dir():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
        os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"


_register_torch_cuda_dlls()


def _patch_speechbrain_windows_lazy_import() -> None:
    """Work around SpeechBrain LazyModule checking '/inspect.py' (POSIX slash),
    which fails on Windows ('\\inspect.py') during inspect.stack()."""
    try:
        from speechbrain.utils.importutils import LazyModule
    except ImportError:
        return

    if getattr(LazyModule.ensure_module, "_windows_patched", False):
        return

    original_ensure = LazyModule.ensure_module

    def _patched_ensure(self, stacklevel: int = 0):
        try:
            frame = inspect.getframeinfo(sys._getframe(stacklevel + 1))
        except (AttributeError, ValueError):
            frame = None
        if frame is not None and frame.filename.replace("\\", "/").endswith("/inspect.py"):
            raise AttributeError()
        return original_ensure(self, stacklevel + 1)

    _patched_ensure._windows_patched = True
    LazyModule.ensure_module = _patched_ensure


_patch_speechbrain_windows_lazy_import()


def _patch_hf_hub_use_auth_token() -> None:
    """Translate deprecated `use_auth_token` kwarg passed by pyannote.audio 3.3.2
    into `token` for huggingface_hub>=0.34."""
    import huggingface_hub
    import huggingface_hub.file_download as hf_file_download

    orig = huggingface_hub.hf_hub_download
    if getattr(orig, "_use_auth_token_patched", False):
        return

    def _compat_hf_hub_download(*args, use_auth_token=None, **kwargs):
        if use_auth_token is not None and "token" not in kwargs:
            kwargs["token"] = use_auth_token
        return orig(*args, **kwargs)

    _compat_hf_hub_download._use_auth_token_patched = True
    huggingface_hub.hf_hub_download = _compat_hf_hub_download
    hf_file_download.hf_hub_download = _compat_hf_hub_download


_patch_hf_hub_use_auth_token()

import whisperx
from whisperx.diarize import DiarizationPipeline


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def transcribe_video(video_file: Path, batch_size: int = 16) -> Path:
    """Transcribe the given video file using WhisperX with Pyannote speaker diarization.
    Outputs in a JSON file with the same name as the video file, but with a `.json` extension.

    Args:
        video_file (Path): Path to the video file to transcribe.
        batch_size (int): WhisperX inference batch size (use 8 for lower power/thermal draw on USB-C).

    Returns:
        Path: Path to the transcription json file.
    """
    DEVICE = "cuda"
    COMPUTE_TYPE = "float16"  # FP16 takes full advantage of RTX 4060 Tensor Cores
    BATCH_SIZE = batch_size
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError(
            "Hugging Face token is required for Pyannote speaker diarization. "
            "Pass it as an arg or set HF_TOKEN environment variable."
        )

    audio_path = str(video_file)
    output_json_path = video_file.with_suffix(".json")

    print(f"Transcribing video file: {audio_path}")
    audio = whisperx.load_audio(audio_path)
    model = whisperx.load_model(
        "large-v2", DEVICE, compute_type=COMPUTE_TYPE, language="en"
    )
    result = model.transcribe(audio, batch_size=BATCH_SIZE)
    print(f"Transcription completed for video file: {audio_path}")

    del model
    _clear_cuda_cache()

    print(f"Aligning transcription for video file: {audio_path}")
    language_code = result.get("language", "en")
    align_model, metadata = whisperx.load_align_model(
        language_code=language_code, device=DEVICE
    )
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, DEVICE
    )
    print(f"Alignment completed for video file: {audio_path}")

    del align_model
    _clear_cuda_cache()

    print(f"Running speaker diarization for video file: {audio_path}")
    diarize_model = DiarizationPipeline(use_auth_token=token, device=DEVICE)
    diarize_segments = diarize_model(audio, min_speakers=2)
    result = whisperx.assign_word_speakers(diarize_segments, result)
    print(f"Speaker diarization completed for video file: {audio_path}")

    del diarize_model
    _clear_cuda_cache()

    segment_json_payload = {
        "language": result.get("language", "en"),
        "segments": [
            {
                "speaker": segment.get("speaker", "UNKNOWN"),
                "start": segment.get("start"),
                "end": segment.get("end"),
                "text": segment.get("text", "").strip(),
            }
            for segment in result.get("segments", [])
        ],
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(segment_json_payload, f, ensure_ascii=False, indent=2)

    return output_json_path
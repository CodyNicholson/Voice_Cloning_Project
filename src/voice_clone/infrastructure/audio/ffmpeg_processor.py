"""FFmpeg and librosa audio preprocessing and encoding adapter."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404 - strictly uses resolved binary with list args and shell=False
import tempfile
from pathlib import Path

import librosa
import numpy as np
import numpy.typing as npt
import soundfile as sf

from voice_clone.domain.errors import InvalidAudioError
from voice_clone.domain.models import AudioFormat, AudioMetrics

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


class FFmpegAudioProcessor:
    """Cleans, normalizes, silence-trims, and encodes audio using FFmpeg + librosa."""

    def __init__(
        self,
        target_sample_rate: int = 24000,
        min_reference_sec: float = 3.0,
        max_reference_sec: float = 120.0,
        max_upload_bytes: int = 50 * 1024 * 1024,
        ffmpeg_binary: str = "ffmpeg",
    ) -> None:
        self.target_sample_rate = target_sample_rate
        self.min_reference_sec = min_reference_sec
        self.max_reference_sec = max_reference_sec
        self.max_upload_bytes = max_upload_bytes
        self.ffmpeg_binary = ffmpeg_binary

    def _resolve_ffmpeg(self) -> str:
        resolved = shutil.which(self.ffmpeg_binary)
        if not resolved:
            raise InvalidAudioError(
                f"FFmpeg binary {self.ffmpeg_binary!r} not found in PATH"
            )
        return resolved

    def _run_ffmpeg(self, args: list[str]) -> None:
        ffmpeg_exe = self._resolve_ffmpeg()
        cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y", *args]
        result = subprocess.run(  # noqa: S603  # nosec B603 - explicit arg list, shell=False
            cmd,
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown ffmpeg failure").strip()
            raise InvalidAudioError(f"FFmpeg processing failed: {detail}")

    def preprocess_reference(
        self,
        raw_path: Path,
        output_wav_path: Path,
    ) -> AudioMetrics:
        """Convert arbitrary audio into a clean, normalized, silence-trimmed mono 16-bit WAV."""
        if not raw_path.exists() or not raw_path.is_file():
            raise InvalidAudioError("Uploaded reference audio file does not exist")

        ext = raw_path.suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
            raise InvalidAudioError(f"Unsupported audio format {ext!r}. Allowed: {allowed}")

        size_bytes = raw_path.stat().st_size
        if size_bytes == 0:
            raise InvalidAudioError("Uploaded audio file is empty")
        if size_bytes > self.max_upload_bytes:
            raise InvalidAudioError(
                f"Uploaded audio exceeds maximum size of {self.max_upload_bytes} bytes"
            )

        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="vc_prep_") as tmp_dir:
            denoised_wav = Path(tmp_dir) / "denoised.wav"
            # Band-limit voice frequencies, reduce stationary background noise, loudnorm, mono PCM
            filter_chain = (
                "highpass=f=70,lowpass=f=11000,"
                "afftdn=nf=-25,"
                "loudnorm=I=-16:TP=-1.5:LRA=11"
            )
            self._run_ffmpeg(
                [
                    "-i",
                    str(raw_path),
                    "-vn",
                    "-af",
                    filter_chain,
                    "-ac",
                    "1",
                    "-ar",
                    str(self.target_sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(denoised_wav),
                ]
            )

            audio, sr = sf.read(denoised_wav, dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1, dtype=np.float32)

            if audio.size == 0:
                raise InvalidAudioError("Decoded reference audio contains no samples")

            trimmed, _ = librosa.effects.trim(audio, top_db=30)
            if trimmed.size == 0:
                raise InvalidAudioError("Reference audio is completely silent after trimming")

            duration_sec = float(trimmed.shape[0]) / float(sr)
            if duration_sec < self.min_reference_sec:
                raise InvalidAudioError(
                    f"Reference speech is too short ({duration_sec:.2f}s < "
                    f"{self.min_reference_sec:.2f}s minimum after silence trim)"
                )
            if duration_sec > self.max_reference_sec:
                raise InvalidAudioError(
                    f"Reference speech is too long ({duration_sec:.2f}s > "
                    f"{self.max_reference_sec:.2f}s maximum)"
                )

            # Peak normalize gently if close to clipping
            peak = float(np.max(np.abs(trimmed)))
            if peak > 0.98:
                trimmed = (trimmed * (0.98 / peak)).astype(np.float32)

            sf.write(output_wav_path, trimmed, sr, subtype="PCM_16")
            return self._compute_metrics(trimmed, sr)

    def _compute_metrics(self, audio: npt.NDArray[np.float32], sample_rate: int) -> AudioMetrics:
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms_dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
        peak_dbfs = float(20.0 * np.log10(max(peak, 1e-9)))

        # Frame-level energy ratio estimate of signal vs quiet noise floor
        frame_len = max(1, int(0.02 * sample_rate))
        hop = max(1, frame_len // 2)
        frames = librosa.util.frame(
            np.pad(audio, (0, max(0, frame_len - len(audio)))),
            frame_length=frame_len,
            hop_length=hop,
        )
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=0) + 1e-12)
        noise_floor = float(np.percentile(frame_rms, 10))
        signal_level = float(np.percentile(frame_rms, 90))
        snr_db = float(20.0 * np.log10(max(signal_level, 1e-9) / max(noise_floor, 1e-9)))
        clipped_samples = int(np.sum(np.abs(audio) >= 0.999))

        return AudioMetrics(
            duration_sec=round(float(audio.shape[0]) / float(sample_rate), 3),
            sample_rate=int(sample_rate),
            channels=1,
            rms_dbfs=round(rms_dbfs, 2),
            peak_dbfs=round(peak_dbfs, 2),
            snr_db=round(snr_db, 2),
            clipped_samples=clipped_samples,
        )

    def encode_output(
        self,
        waveform: npt.NDArray[np.float32],
        sample_rate: int,
        output_path: Path,
        output_format: AudioFormat,
    ) -> Path:
        """Write synthesized float32 waveform to PCM 16-bit WAV or 192kbps MP3."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mono = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            raise InvalidAudioError("Cannot encode empty waveform")

        if output_format == AudioFormat.WAV:
            sf.write(output_path, mono, sample_rate, subtype="PCM_16")
            return output_path

        if output_format == AudioFormat.MP3:
            with tempfile.TemporaryDirectory(prefix="vc_enc_") as tmp_dir:
                tmp_wav = Path(tmp_dir) / "raw.wav"
                sf.write(tmp_wav, mono, sample_rate, subtype="PCM_16")
                self._run_ffmpeg(
                    [
                        "-i",
                        str(tmp_wav),
                        "-codec:a",
                        "libmp3lame",
                        "-b:a",
                        "192k",
                        str(output_path),
                    ]
                )
            return output_path

        raise InvalidAudioError(f"Unsupported output format: {output_format}")

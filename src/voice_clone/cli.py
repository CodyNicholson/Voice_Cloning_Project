"""Phase 1 CLI prototype and operational entrypoint for local enrollment, synthesis, API, & MCP."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from voice_clone.application.container import AppContainer
from voice_clone.domain.models import AudioFormat, SynthesisOptions
from voice_clone.infrastructure.config import Settings

app = typer.Typer(
    name="voice-clone",
    help="Two-stage zero-shot voice cloning CLI, REST server, and FastMCP server.",
    no_args_is_help=True,
)
console = Console()


def _build_container(
    engine: str | None = None,
    storage_dir: Path | None = None,
    database_url: str | None = None,
) -> AppContainer:
    settings = Settings()
    if engine:
        settings.tts_engine = engine
    if storage_dir is not None:
        settings.storage_dir = storage_dir
    if database_url:
        settings.database_url = database_url
    return AppContainer(settings=settings)


@app.command()
def enroll(
    audio_file: Path = typer.Argument(..., exists=True, readable=True, help="Raw WAV/MP3/M4A clip"),
    name: str = typer.Option(..., "--name", "-n", help="Display name for the speaker profile"),
    consent: bool = typer.Option(
        False, "--consent", help="Confirm explicit speaker consent was obtained"
    ),
    language: str = typer.Option("en", "--language", "-l", help="Spoken language code"),
    reference_text: str | None = typer.Option(
        None, "--reference-text", "-t", help="Optional exact transcript override"
    ),
    consent_note: str | None = typer.Option(
        None, "--consent-note", help="Consent attestation note"
    ),
    engine: str | None = typer.Option(None, "--engine", help="Override TTS engine adapter"),
    owner_id: str = typer.Option("local-user", "--owner-id", help="Owner scope identifier"),
    storage_dir: Path | None = typer.Option(None, "--storage-dir", help="Storage root directory"),
    database_url: str | None = typer.Option(None, "--database-url", help="SQLAlchemy DB URL"),
) -> None:
    """Stage 1: Clean, transcribe, extract .safetensors state, and save speaker profile."""
    container = _build_container(engine=engine, storage_dir=storage_dir, database_url=database_url)
    profile = container.create_profile_uc.execute(
        owner_id=owner_id,
        raw_audio_path=audio_file,
        name=name,
        consent_granted=consent,
        language=language,
        reference_text=reference_text,
        consent_note=consent_note,
    )
    console.print(f"[green]Enrolled speaker[/green] [bold]{profile.id}[/bold] ({profile.name})")
    console.print(f"  Reference WAV : {profile.reference_audio_path}")
    console.print(f"  Embedding     : {profile.embedding_path}")
    console.print(f"  Engine        : {profile.engine_name} ({profile.model_version})")
    console.print(
        f"  Metrics       : {profile.audio_metrics.duration_sec}s, "
        f"{profile.audio_metrics.sample_rate} Hz, SNR={profile.audio_metrics.snr_db} dB"
    )
    console.print(f"  Transcript    : {profile.transcript}")


@app.command()
def synthesize(
    speaker_id: str = typer.Argument(..., help="Enrolled speaker ID (e.g. spk_...)"),
    text: str = typer.Option(..., "--text", "-t", help="Arbitrary text to synthesize"),
    out: Path = typer.Option(Path("output.wav"), "--out", "-o", help="Output WAV/MP3 path"),
    output_format: AudioFormat = typer.Option(AudioFormat.WAV, "--format", "-f"),
    speed: float = typer.Option(1.0, "--speed", min=0.5, max=2.0),
    temperature: float = typer.Option(0.7, "--temperature", min=0.0, max=2.0),
    crossfade_ms: int = typer.Option(50, "--crossfade-ms", min=0, max=200),
    style_prompt: str | None = typer.Option(None, "--style-prompt"),
    seed: int | None = typer.Option(None, "--seed"),
    eval_wer: bool = typer.Option(False, "--eval-wer", help="Run round-trip ASR WER check"),
    engine: str | None = typer.Option(None, "--engine"),
    owner_id: str = typer.Option("local-user", "--owner-id"),
    storage_dir: Path | None = typer.Option(None, "--storage-dir"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    """Stage 2: Synthesize text against a stored speaker profile and optionally check WER."""
    container = _build_container(engine=engine, storage_dir=storage_dir, database_url=database_url)
    opts = SynthesisOptions(
        output_format=output_format,
        speed=speed,
        temperature=temperature,
        style_prompt=style_prompt,
        seed=seed,
        crossfade_ms=crossfade_ms,
    )
    job = container.enqueue_synthesis_uc.execute(
        owner_id=owner_id,
        speaker_id=speaker_id,
        text=text,
        options=opts,
    )
    record = container.execute_job_uc.execute_sync(job.id)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(record.output_path, out)

    console.print(f"[green]Synthesized[/green] {out} (v{record.version}, {record.duration_sec}s)")
    console.print(
        f"  Engine={record.engine_name} | Chunks={record.chunks_count} | "
        f"RTF={record.rtf:.4f} | Watermarked={record.watermarked}"
    )

    if eval_wer:
        wer_res = container.evaluate_wer_uc.execute(owner_id, job.id)
        console.print(
            f"  [cyan]Round-trip WER[/cyan]: {wer_res.wer:.4f} (ASR={wer_res.asr_engine})"
        )
        console.print(f"  Hypothesis: {wer_res.hypothesis_text}")


@app.command("list-speakers")
def list_speakers(
    owner_id: str = typer.Option("local-user", "--owner-id"),
    storage_dir: Path | None = typer.Option(None, "--storage-dir"),
    database_url: str | None = typer.Option(None, "--database-url"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """List enrolled voice profiles."""
    container = _build_container(storage_dir=storage_dir, database_url=database_url)
    profiles = container.list_speakers_uc.execute(owner_id)
    if json_output:
        typer.echo(
            json.dumps(
                [
                    {
                        "id": p.id,
                        "name": p.name,
                        "language": p.language,
                        "engine_name": p.engine_name,
                        "duration_sec": p.audio_metrics.duration_sec,
                    }
                    for p in profiles
                ],
                indent=2,
            )
        )
        return

    table = Table(title=f"Speakers ({owner_id})")
    table.add_column("ID", style="cyan")
    table.add_column("Name")
    table.add_column("Language")
    table.add_column("Engine")
    table.add_column("Duration")
    for p in profiles:
        table.add_row(
            p.id,
            p.name,
            p.language,
            p.engine_name,
            f"{p.audio_metrics.duration_sec:.2f}s",
        )
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the FastAPI REST & SSE server."""
    uvicorn.run("voice_clone.api.app:app", host=host, port=port, reload=reload)


@app.command()
def mcp() -> None:
    """Start the local FastMCP stdio server for AI coding assistants."""
    from voice_clone.mcp_server import run_mcp_server

    run_mcp_server()


if __name__ == "__main__":
    app()

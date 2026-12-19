"""Tests for Phase 1 Typer CLI and Phase 4 FastMCP server tools."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import DeterministicTestASR
from typer.testing import CliRunner

from voice_clone.application.container import AppContainer
from voice_clone.cli import app as cli_app
from voice_clone.infrastructure.config import Settings
from voice_clone.mcp_server import build_mcp_server


def test_cli_enroll_and_synthesize_with_wer(tmp_path: Path, sample_wav: Path) -> None:
    runner = CliRunner()
    storage_dir = tmp_path / "cli_storage"
    db_url = f"sqlite:///{tmp_path / 'cli.db'}"
    out_wav = tmp_path / "cli_out.wav"

    enroll_res = runner.invoke(
        cli_app,
        [
            "enroll",
            str(sample_wav),
            "--name",
            "CLI Narrator",
            "--consent",
            "--reference-text",
            "Hello world this is a CLI test.",
            "--storage-dir",
            str(storage_dir),
            "--database-url",
            db_url,
        ],
    )
    assert enroll_res.exit_code == 0, enroll_res.output
    assert "Enrolled speaker spk_" in enroll_res.output

    speaker_dirs = list((storage_dir / "users" / "local-user" / "speakers").iterdir())
    assert len(speaker_dirs) == 1
    spk_dir = speaker_dirs[0]
    speaker_id = spk_dir.name
    assert (spk_dir / "reference.wav").exists()
    assert (spk_dir / "transcript.txt").exists()
    assert (spk_dir / "embedding.safetensors").exists()
    assert (spk_dir / "profile.json").exists()

    synth_res = runner.invoke(
        cli_app,
        [
            "synthesize",
            speaker_id,
            "--text",
            "Hello CLI world.",
            "--out",
            str(out_wav),
            "--eval-wer",
            "--storage-dir",
            str(storage_dir),
            "--database-url",
            db_url,
        ],
    )
    assert synth_res.exit_code == 0, synth_res.output
    assert out_wav.exists()
    assert "Round-trip WER" in synth_res.output

    list_res = runner.invoke(
        cli_app,
        [
            "list-speakers",
            "--storage-dir",
            str(storage_dir),
            "--database-url",
            db_url,
            "--json",
        ],
    )
    assert list_res.exit_code == 0
    assert speaker_id in list_res.output


@pytest.mark.asyncio
async def test_fastmcp_server_tools_roundtrip(tmp_path: Path, sample_wav: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'mcp.db'}",
        storage_dir=tmp_path / "mcp_storage",
        tts_engine="synthetic",
        asr_engine="fallback",
        idle_unload_seconds=0,
    )
    container = AppContainer(settings=settings, asr_engine=DeterministicTestASR())
    mcp = build_mcp_server(container=container)

    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "create_voice_profile",
        "list_voice_profiles",
        "delete_voice_profile",
        "generate_speech",
        "get_synthesis_job",
        "list_speaker_generations",
        "evaluate_generation_wer",
        "get_engine_status",
    }.issubset(tool_names)

    status_res = await mcp.call_tool("get_engine_status", {})
    assert status_res.structured_content["tts_engine"] == "synthetic"

    enrolled = await mcp.call_tool(
        "create_voice_profile",
        {
            "audio_path": str(sample_wav),
            "name": "MCP Speaker",
            "consent_granted": True,
        },
    )
    speaker_id = enrolled.structured_content["id"]

    generated = await mcp.call_tool(
        "generate_speech",
        {
            "speaker_id": speaker_id,
            "text": "Hello from FastMCP tool!",
            "seed": 123,
        },
    )
    gen_data = generated.structured_content
    assert Path(gen_data["output_path"]).exists()

    wer_res = await mcp.call_tool("evaluate_generation_wer", {"job_id": gen_data["job_id"]})
    assert "wer" in wer_res.structured_content

    deleted = await mcp.call_tool("delete_voice_profile", {"speaker_id": speaker_id})
    assert deleted.structured_content["deleted"] is True

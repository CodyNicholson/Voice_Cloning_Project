import { useEffect, useState, type FormEvent } from "react";
import {
  enqueueSynthesis,
  listGenerations,
  subscribeJobEvents,
  type GenerationRecord,
  type JobEventPayload,
  type SpeakerProfile,
} from "../api";

interface Props {
  speaker: SpeakerProfile | null;
}

export function SynthesisWorkbench({ speaker }: Props) {
  const [text, setText] = useState(
    "Hello! This is a zero-shot voice cloning test running through the serial worker queue."
  );
  const [format, setFormat] = useState<"wav" | "mp3">("wav");
  const [speed, setSpeed] = useState(1.0);
  const [temperature, setTemperature] = useState(0.7);
  const [crossfadeMs, setCrossfadeMs] = useState(50);
  const [stylePrompt, setStylePrompt] = useState("");
  const [seed, setSeed] = useState("");

  const [jobEvent, setJobEvent] = useState<JobEventPayload | null>(null);
  const [generations, setGenerations] = useState<GenerationRecord[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshGenerations = async (speakerId: string) => {
    try {
      const items = await listGenerations(speakerId);
      setGenerations(items);
    } catch {
      setGenerations([]);
    }
  };

  useEffect(() => {
    if (!speaker) {
      setGenerations([]);
      return;
    }
    void refreshGenerations(speaker.id);
  }, [speaker]);

  const handleSynthesize = async (e: FormEvent) => {
    e.preventDefault();
    if (!speaker) return;
    setError(null);
    setBusy(true);
    setJobEvent(null);

    try {
      const job = await enqueueSynthesis(speaker.id, {
        text,
        output_format: format,
        speed,
        temperature,
        crossfade_ms: crossfadeMs,
        style_prompt: stylePrompt.trim() || undefined,
        seed: seed.trim() ? Number(seed) : undefined,
      });

      const unsub = subscribeJobEvents(
        job.id,
        (ev) => {
          setJobEvent(ev);
          if (ev.status === "completed") {
            setBusy(false);
            void refreshGenerations(speaker.id);
          } else if (ev.status === "failed" || ev.status === "cancelled") {
            setBusy(false);
            setError(ev.error_message || "Synthesis job failed");
          }
        },
        (msg) => {
          setBusy(false);
          setError(msg);
        }
      );

      // Keep unsubscribe bound if component unmounts mid-stream
      void unsub;
    } catch (err) {
      setBusy(false);
      setError(err instanceof Error ? err.message : "Failed to enqueue synthesis");
    }
  };

  if (!speaker) {
    return (
      <section className="card">
        <h2>2. Synthesize Speech</h2>
        <p className="muted">Select or enroll a speaker profile on the left to start.</p>
      </section>
    );
  }

  return (
    <section className="card">
      <h2>2. Synthesize Speech — {speaker.name}</h2>
      <form onSubmit={handleSynthesize} className="stack">
        <div className="field">
          <label htmlFor="synth-text">
            Text ({text.length} chars · ~{Math.max(1, Math.ceil(text.length / 400))} chunk(s))
          </label>
          <textarea
            id="synth-text"
            rows={4}
            required
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <div className="controls-grid">
          <div className="field">
            <label htmlFor="synth-fmt">Format</label>
            <select
              id="synth-fmt"
              value={format}
              onChange={(e) => setFormat(e.target.value as "wav" | "mp3")}
            >
              <option value="wav">WAV (PCM 16-bit)</option>
              <option value="mp3">MP3 (192 kbps)</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="synth-speed">Speed ({speed.toFixed(2)}x)</label>
            <input
              id="synth-speed"
              type="range"
              min="0.5"
              max="2.0"
              step="0.05"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label htmlFor="synth-temp">Temperature ({temperature.toFixed(2)})</label>
            <input
              id="synth-temp"
              type="range"
              min="0.0"
              max="2.0"
              step="0.05"
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label htmlFor="synth-fade">Crossfade ({crossfadeMs} ms)</label>
            <input
              id="synth-fade"
              type="range"
              min="0"
              max="200"
              step="10"
              value={crossfadeMs}
              onChange={(e) => setCrossfadeMs(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="row">
          <div className="field">
            <label htmlFor="synth-style">Style / Emotion Prompt (optional)</label>
            <input
              id="synth-style"
              type="text"
              placeholder="e.g. Warm, measured studio delivery"
              value={stylePrompt}
              onChange={(e) => setStylePrompt(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="synth-seed">Seed (optional)</label>
            <input
              id="synth-seed"
              type="number"
              min="0"
              placeholder="Random"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
          </div>
        </div>

        {jobEvent && (
          <div className="progress-box">
            <div className="row-between small">
              <span>
                Job <code>{jobEvent.job_id}</code> — {jobEvent.status}
              </span>
              <span>
                Chunk {jobEvent.completed_chunks}/{jobEvent.total_chunks} (
                {Math.round(jobEvent.progress * 100)}%)
              </span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{ width: `${Math.round(jobEvent.progress * 100)}%` }}
              />
            </div>
          </div>
        )}

        {error && <p className="error-msg">{error}</p>}

        <button type="submit" className="btn-primary" disabled={busy}>
          {busy ? "Synthesizing..." : "Generate Speech"}
        </button>
      </form>

      <div className="history-section">
        <h3>Generation History & Lineage ({generations.length})</h3>
        {generations.length === 0 ? (
          <p className="muted">No takes generated for this speaker yet.</p>
        ) : (
          <ul className="gen-list">
            {generations.map((gen) => (
              <li key={gen.id} className="gen-item">
                <div className="row-between small">
                  <strong>
                    v{gen.version} · {gen.output_format.toUpperCase()} ·{" "}
                    {gen.duration_sec.toFixed(2)}s
                  </strong>
                  <span className="muted">
                    RTF {gen.rtf.toFixed(3)} · {gen.chunks_count} chunk(s)
                    {gen.watermarked ? " · Watermarked" : ""}
                  </span>
                </div>
                <p className="transcript-preview">{gen.input_text}</p>
                <div className="gen-actions">
                  <audio controls src={gen.audio_url} />
                  <a className="btn-secondary" href={gen.audio_url} download>
                    Download
                  </a>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => setText(gen.input_text)}
                  >
                    Reuse Text
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

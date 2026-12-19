import type { SpeakerProfile } from "../api";

interface Props {
  speakers: SpeakerProfile[];
  selectedSpeakerId: string | null;
  onSelect: (speakerId: string) => void;
  onDelete: (speakerId: string) => void;
}

export function SpeakerLibrary({
  speakers,
  selectedSpeakerId,
  onSelect,
  onDelete,
}: Props) {
  return (
    <section className="card">
      <h2>Speaker Library ({speakers.length})</h2>
      {speakers.length === 0 ? (
        <p className="muted">No speaker profiles enrolled yet.</p>
      ) : (
        <ul className="speaker-list">
          {speakers.map((spk) => {
            const active = spk.id === selectedSpeakerId;
            return (
              <li
                key={spk.id}
                className={`speaker-item ${active ? "speaker-item-active" : ""}`}
              >
                <div className="speaker-item-head">
                  <div>
                    <strong>{spk.name}</strong>
                    <div className="muted small">
                      {spk.language} · {spk.audio_metrics.duration_sec.toFixed(1)}s · SNR{" "}
                      {spk.audio_metrics.snr_db.toFixed(1)} dB · {spk.engine_name}
                    </div>
                  </div>
                  <div className="btn-group">
                    <button
                      type="button"
                      className={active ? "btn-primary" : "btn-secondary"}
                      onClick={() => onSelect(spk.id)}
                    >
                      {active ? "Selected" : "Use Voice"}
                    </button>
                    <button
                      type="button"
                      className="btn-danger"
                      onClick={() => onDelete(spk.id)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
                <p className="transcript-preview">{spk.transcript}</p>
                <audio controls src={spk.reference_audio_url} className="mini-audio" />
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

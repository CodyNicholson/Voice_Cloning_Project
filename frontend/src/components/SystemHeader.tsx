import type { HealthInfo } from "../api";

interface Props {
  health: HealthInfo | null;
  onUnload: () => void;
  onRefresh: () => void;
}

export function SystemHeader({ health, onUnload, onRefresh }: Props) {
  return (
    <>
      <header className="studio-header">
        <div>
          <h1>Zero-Shot Voice Cloning Studio</h1>
          <p className="subtitle">
            Two-stage local inference: enroll once to <code>.safetensors</code>, synthesize
            arbitrarily via serial queue.
          </p>
        </div>
        <div className="health-strip">
          {health ? (
            <>
              <span className="badge badge-ok">
                {health.tts_engine} ({health.tts_loaded ? "loaded" : "idle"})
              </span>
              <span className="badge">ASR: {health.asr_engine}</span>
              <span className="badge">Queue: {health.queue_size}</span>
              <button type="button" className="btn-secondary" onClick={onUnload}>
                Unload Weights
              </button>
            </>
          ) : (
            <span className="badge badge-warn">API Disconnected</span>
          )}
          <button type="button" className="btn-secondary" onClick={onRefresh}>
            Refresh
          </button>
        </div>
      </header>
      {health?.engine_notice && (
        <div className="notice-banner" role="alert">
          <strong>Setup Notice:</strong> {health.engine_notice}
        </div>
      )}
    </>
  );
}

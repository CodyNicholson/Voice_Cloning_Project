import { useCallback, useEffect, useState } from "react";
import {
  deleteSpeaker,
  fetchHealth,
  listSpeakers,
  unloadEngine,
  type HealthInfo,
  type SpeakerProfile,
} from "./api";
import { EnrollmentPanel } from "./components/EnrollmentPanel";
import { SpeakerLibrary } from "./components/SpeakerLibrary";
import { SynthesisWorkbench } from "./components/SynthesisWorkbench";
import { SystemHeader } from "./components/SystemHeader";

export function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [speakers, setSpeakers] = useState<SpeakerProfile[]>([]);
  const [selectedSpeakerId, setSelectedSpeakerId] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, spks] = await Promise.all([fetchHealth(), listSpeakers()]);
      setHealth(h);
      setSpeakers(spks);
      setSelectedSpeakerId((prev) => {
        if (prev && spks.some((s) => s.id === prev)) return prev;
        return spks[0]?.id ?? null;
      });
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleEnrolled = (profile: SpeakerProfile) => {
    setSpeakers((prev) => [profile, ...prev]);
    setSelectedSpeakerId(profile.id);
    void refreshAll();
  };

  const handleDelete = async (speakerId: string) => {
    await deleteSpeaker(speakerId);
    setSpeakers((prev) => prev.filter((s) => s.id !== speakerId));
    if (selectedSpeakerId === speakerId) {
      setSelectedSpeakerId(null);
    }
  };

  const handleUnload = async () => {
    await unloadEngine();
    await refreshAll();
  };

  const selectedSpeaker = speakers.find((s) => s.id === selectedSpeakerId) ?? null;

  return (
    <div className="container">
      <SystemHeader health={health} onUnload={handleUnload} onRefresh={refreshAll} />
      <main className="studio-grid">
        <div className="stack">
          <EnrollmentPanel onEnrolled={handleEnrolled} />
          <SpeakerLibrary
            speakers={speakers}
            selectedSpeakerId={selectedSpeakerId}
            onSelect={setSelectedSpeakerId}
            onDelete={handleDelete}
          />
        </div>
        <SynthesisWorkbench speaker={selectedSpeaker} />
      </main>
    </div>
  );
}

export default App;

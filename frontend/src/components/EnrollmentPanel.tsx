import { useEffect, useRef, useState, type FormEvent } from "react";
import { enrollSpeaker, type SpeakerProfile } from "../api";
import { startWavRecorder, type WavRecorderHandle } from "../audio/wavRecorder";

interface Props {
  onEnrolled: (profile: SpeakerProfile) => void;
}

const SAMPLE_SCRIPTS: Record<string, string> = {
  en: "Good morning, and welcome to the audio calibration studio. Today we are capturing a clear, natural voice sample with steady pacing and relaxed breathing. Notice how quiet rooms, crisp consonants, and open vowels help preserve warmth and subtle rhythm. Have you ever wondered why certain voices sound immediately familiar? From bright questions and thoughtful pauses to calm, confident explanations, every syllable shapes your vocal signature. Just speak comfortably, keep an even distance from the microphone, and finish each sentence smoothly.",
  es: "Buenos días y bienvenido al estudio de calibración de audio. Hoy grabamos una muestra de voz clara y natural, con un ritmo constante y una respiración tranquila. Observe cómo una habitación silenciosa, consonantes nítidas y vocales abiertas ayudan a conservar la calidez y la entonación. ¿Alguna vez se ha preguntado por qué ciertas voces resultan tan cercanas? Desde preguntas suaves hasta explicaciones serenas, cada sílaba define su timbre personal. Hable con comodidad y termine cada frase con naturalidad.",
  fr: "Bonjour et bienvenue dans le studio de calibration audio. Aujourd'hui, nous enregistrons un échantillon vocal clair et naturel, avec un rythme posé et une respiration détendue. Remarquez combien une pièce calme, des consonnes nettes et des voyelles ouvertes préservent la chaleur du timbre. Vous êtes-vous déjà demandé pourquoi certaines voix semblent aussitôt familières ? Des questions légères aux explications calmes, chaque syllabe façonne votre signature vocale. Parlez confortablement et terminez chaque phrase avec fluidité.",
  de: "Guten Morgen und willkommen im Audiokalibrierungsstudio. Heute nehmen wir eine klare, natürliche Stimmprobe mit gleichmäßigem Tempo und ruhiger Atmung auf. Achten Sie darauf, wie ein ruhiger Raum, deutliche Konsonanten und offene Vokale Wärme und Klangfarbe bewahren. Haben Sie sich jemals gefragt, warum manche Stimmen sofort vertraut klingen? Von neugierigen Fragen bis zu ruhigen Erklärungen formt jede Silbe Ihre persönliche Stimmcharakteristik. Sprechen Sie entspannt und beenden Sie jeden Satz sauber.",
  ja: "おはようございます。音声キャリブレーションスタジオへようこそ。本日は、落ち着いた呼吸と一定のペースで、明瞭で自然な声のサンプルを収録します。静かな環境ではっきりとした子音と豊かな母音を意識すると、声の温かみや抑揚がしっかり保たれます。特定の声がすぐに親しみやすく感じられる理由を考えたことはありますか。明るい問いかけから穏やかな説明まで、一音一音があなたの声の特徴を形づくります。リラックスして、最後まで滑らかに話してください。",
  zh: "早上好，欢迎来到音频校准实验室。今天我们将以平稳的语速和放松的呼吸，录制一段清晰自然的人声样本。请注意，在安静的房间里，清晰的辅音和饱满的元音能够很好地保留声音的温度与节奏感。你有没有想过，为什么有些声音一听就令人感到亲切？从轻快的提问到沉稳的讲解，每一个音节都在塑造你独特的声音印记。请保持舒适自然的语气，平稳地读完每一句话。",
};

export function EnrollmentPanel({ onEnrolled }: Props) {
  const [name, setName] = useState("");
  const [language, setLanguage] = useState("en");
  const [referenceText, setReferenceText] = useState("");
  const [consentGranted, setConsentGranted] = useState(false);
  const [consentNote, setConsentNote] = useState("");
  const [selectedFile, setSelectedFile] = useState<{ blob: Blob; filename: string } | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [recording, setRecording] = useState(false);
  const [recordSec, setRecordSec] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const recorderRef = useRef<WavRecorderHandle | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!recording) return undefined;
    const timer = window.setInterval(() => setRecordSec((s) => s + 1), 1000);
    return () => window.clearInterval(timer);
  }, [recording]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const selectedSpeakerScript = SAMPLE_SCRIPTS[language] ?? SAMPLE_SCRIPTS.en;

  const setAudioPreview = (blob: Blob, filename: string) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile({ blob, filename });
    setPreviewUrl(URL.createObjectURL(blob));
  };

  const toggleRecording = async () => {
    setError(null);
    if (!recording) {
      try {
        setRecordSec(0);
        const handle = await startWavRecorder((rms) => setMicLevel(Math.min(1, rms * 6)));
        recorderRef.current = handle;
        setRecording(true);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Microphone access failed");
      }
      return;
    }

    if (recorderRef.current) {
      const wavBlob = await recorderRef.current.stop();
      recorderRef.current = null;
      setRecording(false);
      setMicLevel(0);
      setAudioPreview(wavBlob, `mic_recording_${Date.now()}.wav`);
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Please upload or record a 10-30s clean reference clip first.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      const profile = await enrollSpeaker({
        file: selectedFile.blob,
        filename: selectedFile.filename,
        name,
        consentGranted,
        language,
        referenceText,
        consentNote,
      });
      setName("");
      setReferenceText("");
      setConsentNote("");
      setConsentGranted(false);
      setSelectedFile(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      onEnrolled(profile);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Enrollment failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="card">
      <h2>1. Enroll Speaker Profile</h2>
      <form onSubmit={handleSubmit} className="stack">
        <div className="field">
          <label htmlFor="speaker-name">Speaker Name</label>
          <input
            id="speaker-name"
            type="text"
            required
            placeholder="e.g. Studio Narrator"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        <div className="row">
          <div className="field">
            <label htmlFor="speaker-lang">Language</label>
            <select
              id="speaker-lang"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              <option value="en">English (en)</option>
              <option value="es">Spanish (es)</option>
              <option value="fr">French (fr)</option>
              <option value="de">German (de)</option>
              <option value="ja">Japanese (ja)</option>
              <option value="zh">Chinese (zh)</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="audio-upload">Upload Audio (WAV / MP3 / M4A)</label>
            <input
              id="audio-upload"
              type="file"
              accept=".wav,.mp3,.m4a,.flac,.ogg,.webm,audio/*"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) setAudioPreview(f, f.name);
              }}
            />
          </div>
        </div>

        <div className="script-card">
          <div className="row-between">
            <strong>Recommended ~30s Reference Script</strong>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => setReferenceText(selectedSpeakerScript)}
            >
              Use as Transcript
            </button>
          </div>
          <p className="script-quote">{selectedSpeakerScript}</p>
          <p className="muted small" style={{ margin: 0 }}>
            Tip: Read at a natural, relaxed pace in a quiet room (~6–8 in from your mic).
          </p>
        </div>

        <div className="mic-box">
          <button
            type="button"
            className={recording ? "btn-danger" : "btn-secondary"}
            onClick={toggleRecording}
          >
            {recording ? `Stop Recording (${recordSec}s / ~30s)` : "Record Microphone (WAV)"}
          </button>
          <div className="meter-track" aria-hidden="true">
            <div className="meter-fill" style={{ width: `${Math.round(micLevel * 100)}%` }} />
          </div>
        </div>

        {previewUrl && (
          <div className="preview-box">
            <span className="muted">Selected: {selectedFile?.filename}</span>
            <audio controls src={previewUrl} />
          </div>
        )}

        <div className="field">
          <label htmlFor="ref-text">Reference Transcript (optional — auto-transcribed if blank)</label>
          <textarea
            id="ref-text"
            rows={2}
            placeholder="Leave blank to transcribe with local Whisper ASR..."
            value={referenceText}
            onChange={(e) => setReferenceText(e.target.value)}
          />
        </div>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={consentGranted}
            onChange={(e) => setConsentGranted(e.target.checked)}
          />
          <span>
            I confirm explicit speaker consent was granted to clone this voice.
          </span>
        </label>

        <div className="field">
          <label htmlFor="consent-note">Consent Note (optional)</label>
          <input
            id="consent-note"
            type="text"
            placeholder="e.g. Self-recorded studio test"
            value={consentNote}
            onChange={(e) => setConsentNote(e.target.value)}
          />
        </div>

        {error && <p className="error-msg">{error}</p>}

        <button type="submit" className="btn-primary" disabled={submitting}>
          {submitting ? "Processing & Extracting State..." : "Create Voice Profile"}
        </button>
      </form>
    </section>
  );
}

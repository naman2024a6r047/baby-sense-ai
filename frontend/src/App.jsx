import { useEffect, useRef, useState } from "react";
import {
  BabyFaceState,
  BottleIcon,
  BrandBabyIcon,
  MicIcon,
  NavIcon,
  SleepingBabyMoon,
} from "./components/Icons";
import { prepareWavBlob } from "./utils/wavEncoder";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard" },
  { id: "analysis", label: "Analysis" },
  { id: "history", label: "History" },
  { id: "reports", label: "Reports" },
  { id: "developer", label: "Developer" },
];

const TASK_OPTIONS = [
  { id: "4class", label: "4-Class", desc: "Hungry, Physical Distress, Tired, Burping" },
  { id: "binary", label: "Binary", desc: "Hungry vs. Non-Hungry (highest PR-AUC)" },
  { id: "5class", label: "5-Class", desc: "All 5 fine-grained dataset labels" },
  { id: "all", label: "All 3 Models", desc: "Compare every ONNX head side-by-side" },
];

const LABEL_META = {
  hungry: {
    title: "Possible Hunger",
    short: "Hunger-like",
    color: "#f97316",
    pillBg: "#ffedd5",
    pillText: "#c2410c",
    tip: "Cry pattern matches hunger-related characteristics. Check feeding schedule.",
  },
  physical_distress: {
    title: "Physical Distress",
    short: "Discomfort / Pain",
    color: "#ef4444",
    pillBg: "#fee2e2",
    pillText: "#b91c1c",
    tip: "Check diaper, clothing tightness, temperature, or tummy gas.",
  },
  discomfort: {
    title: "Discomfort",
    short: "Discomfort",
    color: "#f59e0b",
    pillBg: "#fef3c7",
    pillText: "#b45309",
    tip: "Check wet diaper, room temperature, or uncomfortable posture.",
  },
  belly_pain: {
    title: "Belly Pain / Gas",
    short: "Belly Pain",
    color: "#ef4444",
    pillBg: "#fee2e2",
    pillText: "#b91c1c",
    tip: "Often tense or sharp; gentle tummy massage or bicycle legs may soothe.",
  },
  tired: {
    title: "Possible Tiredness",
    short: "Tired / Sleepy",
    color: "#6366f1",
    pillBg: "#e0e7ff",
    pillText: "#4338ca",
    tip: "Breathy or drawn-out cry often linked with yawning and sleep cues.",
  },
  burping: {
    title: "Needs Burping",
    short: "Burping-like",
    color: "#14b8a6",
    pillBg: "#ccfbf1",
    pillText: "#0f766e",
    tip: "Short choppy cries after feeding; try upright shoulder burping.",
  },
  other: {
    title: "Non-Hungry Need",
    short: "Non-Hungry",
    color: "#38bdf8",
    pillBg: "#e0f2fe",
    pillText: "#0369a1",
    tip: "Acoustics lean away from hunger—check comfort, sleepiness, or burping.",
  },
};

const DEFAULT_PROFILE = {
  name: "My Baby",
  age: "4 Months",
  weight: "6.8 kg",
  height: "62 cm",
  lastFeed: "2 h 15 min ago",
  lastSleep: "5 h 40 min ago",
};

const IDLE_BARS = [
  0.12, 0.14, 0.18, 0.24, 0.16, 0.22, 0.34, 0.28, 0.45, 0.62, 0.48, 0.78, 0.56, 0.92, 0.72, 0.84,
  0.54, 0.68, 0.42, 0.52, 0.31, 0.39, 0.24, 0.28, 0.18, 0.15, 0.12,
];

function getMeta(label) {
  return (
    LABEL_META[label] || {
      title: label,
      short: label,
      color: "#7c5dfa",
      pillBg: "#ede9fe",
      pillText: "#5b21b6",
      tip: "Combine acoustic cues with caregiver observation.",
    }
  );
}

function getGreeting() {
  const hr = new Date().getHours();
  if (hr < 12) return "Good Morning!";
  if (hr < 17) return "Good Afternoon!";
  return "Good Evening!";
}

function formatAgo(ts) {
  const diffMin = Math.max(0, Math.floor((Date.now() - ts) / 60000));
  if (diffMin < 1) return "Just now";
  if (diffMin < 60) return `${diffMin} min ago`;
  const h = Math.floor(diffMin / 60);
  const m = diffMin % 60;
  return `${h}h ${m}m ago`;
}

function scoreTier(prob) {
  if (prob >= 0.75) return { text: "High model score", cls: "tier-high" };
  if (prob >= 0.55) return { text: "Moderate model score", cls: "tier-mid" };
  return { text: "Low model score", cls: "tier-low" };
}

function getPrimaryPrediction(data, preferredMode = "4class") {
  if (!data || !data.predictions) return null;
  if (data.predictions.predicted_label) return data.predictions;
  return data.predictions[preferredMode] || data.predictions["4class"] || Object.values(data.predictions)[0] || null;
}

function formatClarity(diag) {
  if (!diag) return "Not checked";
  if (diag.warnings?.includes("low_volume")) return "Too Quiet";
  if (diag.warnings?.includes("high_silence")) return "Mostly Quiet";
  if (diag.warnings?.includes("input_clipping")) return "Too Loud";
  return "Clear Audio";
}

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [apiBase, setApiBase] = useState("");
  const [health, setHealth] = useState({ status: "checking", loaded_tasks: [], onnx_backbones: [] });
  const [taskMode, setTaskMode] = useState("all");
  const [demoSamples, setDemoSamples] = useState([]);

  const [profile, setProfile] = useState(() => {
    try {
      const saved = localStorage.getItem("bs_profile");
      return saved ? { ...DEFAULT_PROFILE, ...JSON.parse(saved) } : DEFAULT_PROFILE;
    } catch {
      return DEFAULT_PROFILE;
    }
  });
  const [editingProfile, setEditingProfile] = useState(false);

  const [audioFile, setAudioFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState("");
  const [eqBars, setEqBars] = useState(IDLE_BARS);
  const [audioDuration, setAudioDuration] = useState(0);

  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [rejectedInfo, setRejectedInfo] = useState(null);
  const [result, setResult] = useState(null);
  const [showBellMenu, setShowBellMenu] = useState(false);

  const [history, setHistory] = useState(() => {
    try {
      const saved = localStorage.getItem("bs_history");
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const fileInputRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);
  const rafRef = useRef(null);
  const audioCtxRef = useRef(null);

  const endpoint = (path) => `${apiBase.replace(/\/$/, "")}${path}`;

  useEffect(() => {
    localStorage.setItem("bs_profile", JSON.stringify(profile));
  }, [profile]);

  useEffect(() => {
    localStorage.setItem("bs_history", JSON.stringify(history.slice(0, 20)));
  }, [history]);

  useEffect(() => {
    let active = true;
    async function loadServer() {
      try {
        const res = await fetch(endpoint("/health"));
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (active) setHealth(data);
      } catch {
        if (active) setHealth({ status: "offline", loaded_tasks: [], onnx_backbones: [] });
      }
      try {
        const sres = await fetch(endpoint("/samples"));
        if (sres.ok) {
          const sdata = await sres.json();
          if (active) setDemoSamples(sdata.samples || []);
        }
      } catch {
        // optional
      }
    }
    loadServer();
    return () => {
      active = false;
    };
  }, [apiBase]);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      stopMicHardware();
    };
  }, [audioUrl]);

  function stopMicHardware() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
  }

  async function ingestAudioBlob(blob, filename, autoAnalyze = true) {
    setErrorMsg("");
    try {
      const { wavBlob, bars, durationSec } = await prepareWavBlob(blob);
      const cleanName = filename.replace(/\.[^.]+$/, "") + ".wav";
      const file = new File([wavBlob], cleanName, { type: "audio/wav" });
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      setAudioUrl(URL.createObjectURL(wavBlob));
      setAudioFile(file);
      setEqBars(bars.slice(0, 27));
      setAudioDuration(durationSec);
      if (autoAnalyze) {
        await runAnalysis(file, taskMode);
      }
      return file;
    } catch (err) {
      const file = new File([blob], filename, { type: blob.type || "audio/wav" });
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      setAudioUrl(URL.createObjectURL(blob));
      setAudioFile(file);
      setEqBars(IDLE_BARS);
      if (autoAnalyze) {
        await runAnalysis(file, taskMode);
      }
      return file;
    }
  }

  async function startRecording() {
    setErrorMsg("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setErrorMsg(
        "Live mic streaming requires HTTPS or localhost. On mobile over HTTP, tap 'Upload / Native Mic' to record with your phone."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      streamRef.current = stream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 64;
      source.connect(analyser);
      const freqData = new Uint8Array(analyser.frequencyBinCount);

      const tickEq = () => {
        analyser.getByteFrequencyData(freqData);
        const nextBars = Array.from({ length: 27 }, (_, i) => {
          const distFromCenter = Math.abs(i - 13);
          const binVal = freqData[Math.min(freqData.length - 1, distFromCenter)] || 0;
          return Math.max(0.12, Math.min(1, binVal / 195));
        });
        setEqBars(nextBars);
        rafRef.current = requestAnimationFrame(tickEq);
      };
      tickEq();

      const preferredTypes = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
      const mimeType = preferredTypes.find((t) => MediaRecorder.isTypeSupported?.(t));
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = async () => {
        const mime = recorder.mimeType || "audio/webm";
        const ext = mime.includes("mp4") ? "m4a" : mime.includes("ogg") ? "ogg" : "webm";
        const blob = new Blob(chunksRef.current, { type: mime });
        stopMicHardware();
        setIsRecording(false);
        setRecordSeconds(0);
        if (blob.size > 0) {
          await ingestAudioBlob(blob, `live_cry_${Date.now()}.${ext}`, true);
        }
      };

      recorder.start(250);
      setIsRecording(true);
      setRecordSeconds(0);
      const started = Date.now();
      timerRef.current = setInterval(() => {
        const elapsed = (Date.now() - started) / 1000;
        setRecordSeconds(elapsed);
        if (elapsed >= 7.0) stopRecording();
      }, 100);
    } catch (err) {
      stopMicHardware();
      setIsRecording(false);
      setErrorMsg(`Microphone unavailable: ${err.message}`);
    }
  }

  function stopRecording() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    } else {
      stopMicHardware();
      setIsRecording(false);
    }
  }

  async function runAnalysis(targetFile = audioFile, mode = taskMode) {
    if (!targetFile) {
      setErrorMsg("Record or upload a baby cry clip first, or tap a Demo Sample.");
      return;
    }
    setIsAnalyzing(true);
    setErrorMsg("");
    setRejectedInfo(null);
    try {
      const form = new FormData();
      form.append("file", targetFile, targetFile.name);
      const res = await fetch(endpoint(`/predict?task=${encodeURIComponent(mode)}`), {
        method: "POST",
        body: form,
      });
      let data = null;
      try {
        data = await res.json();
      } catch {
        data = null;
      }

      if (res.status === 422 || data?.status === "rejected" || data?.error_code === "unusable_audio") {
        setResult(null);
        const msg = "No usable audio detected. Try another recording.";
        setRejectedInfo({
          message: msg,
          detail: data?.detail || msg,
          reasons: data?.reasons || [],
          diagnostics: data?.audio_diagnostics || null,
        });
        setErrorMsg(msg);
        return;
      }

      if (!res.ok) {
        setResult(null);
        throw new Error(data?.detail || `Server error (${res.status})`);
      }

      setRejectedInfo(null);
      setResult(data);
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(16).slice(2, 6)}`,
          createdAt: Date.now(),
          filename: targetFile.name,
          mode,
          data,
        },
        ...prev.slice(0, 19),
      ]);
    } catch (err) {
      setResult(null);
      setErrorMsg(`Analysis failed: ${err.message}`);
    } finally {
      setIsAnalyzing(false);
    }
  }

  async function handleDemoSample(className) {
    setErrorMsg("");
    try {
      const res = await fetch(endpoint(`/samples/${encodeURIComponent(className)}`));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      await ingestAudioBlob(blob, `sample_${className}.wav`, true);
    } catch (err) {
      setErrorMsg(`Could not load demo clip: ${err.message}`);
    }
  }

  const normalizedPreds = result
    ? result.predictions && result.predictions.predicted_label
      ? { [result.predictions.task]: result.predictions }
      : result.predictions || {}
    : {};

  const primaryKey =
    taskMode === "all"
      ? normalizedPreds["4class"]
        ? "4class"
        : Object.keys(normalizedPreds)[0]
      : taskMode;
  const primaryPred = primaryKey ? normalizedPreds[primaryKey] : null;
  const primaryMeta = primaryPred ? getMeta(primaryPred.predicted_label) : null;
  const scorePct = primaryPred ? Math.round(primaryPred.confidence * 100) : 0;
  const tier = primaryPred ? scoreTier(primaryPred.confidence) : null;
  const activeDiagnostics = result?.audio_diagnostics || rejectedInfo?.diagnostics || null;

  const totalAudioSec = history.reduce((acc, h) => acc + (h.data?.audio_diagnostics?.raw_duration_s || 0), 0);
  const cryCount = history.length;

  return (
    <div className="layout-shell">
      {/* DESKTOP SIDEBAR */}
      <aside className="sidebar">
        <div className="sidebar-brand">
          <BrandBabyIcon className="sidebar-logo" />
          <div>
            <div className="brand-name">BabySense AI</div>
            <div className="brand-sub">Infant Behaviour &amp; Need Analysis</div>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${activeTab === item.id ? "active" : ""}`}
              onClick={() => setActiveTab(item.id)}
            >
              <NavIcon name={item.id} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <SleepingBabyMoon />
          <div className="version-pill">
            <strong>BabySense AI</strong>
            <span>v1.0 (Debiased ONNX)</span>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <div className="main-wrap">
        <header className="top-header">
          <div className="header-left">
            <div className="mobile-brand-inline">
              <BrandBabyIcon className="mobile-logo" />
            </div>
            <div>
              <h1>👋 {getGreeting()}</h1>
              <p>{isRecording ? "Recording from microphone..." : "Analyze a baby cry recording or demo clip."}</p>
            </div>
          </div>

          <div className="header-right">
            <span
              className={`monitor-pill ${
                isRecording
                  ? "listening"
                  : isAnalyzing
                    ? "analyzing"
                    : health.status === "offline"
                      ? "offline"
                      : "idle"
              }`}
            >
              <span className="pulse-dot" />
              {isRecording
                ? "Listening"
                : isAnalyzing
                  ? "Analyzing..."
                  : health.status === "offline"
                    ? "API Offline"
                    : "Not listening"}
            </span>

            <div className="bell-wrap">
              <button
                type="button"
                className="icon-circle-btn"
                aria-label="Notifications"
                onClick={() => setShowBellMenu((v) => !v)}
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="18" height="18">
                  <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" />
                  <path d="M13.73 21a2 2 0 0 1-3.46 0" />
                </svg>
                {history.length > 0 && <span className="bell-badge">{Math.min(9, history.length)}</span>}
              </button>

              {showBellMenu && (
                <div className="bell-popover">
                  <div className="popover-title">Recent Alerts</div>
                  {history.length === 0 ? (
                    <div className="popover-empty">No predictions yet in this session.</div>
                  ) : (
                    history.slice(0, 4).map((item) => {
                      const p = getPrimaryPrediction(item.data, item.mode);
                      return (
                        <div key={item.id} className="popover-row">
                          <span>{p ? getMeta(p.predicted_label).title : "Analyzed"}</span>
                          <small>{formatAgo(item.createdAt)}</small>
                        </div>
                      );
                    })
                  )}
                </div>
              )}
            </div>

            <button
              type="button"
              className="avatar-btn"
              title="Edit Infant Profile"
              onClick={() => {
                setActiveTab("dashboard");
                setEditingProfile((v) => !v);
              }}
            >
              <span>👶</span>
            </button>
          </div>
        </header>

        {errorMsg && (
          <div className="banner-error" role="alert">
            <span>{errorMsg}</span>
            <button type="button" onClick={() => setErrorMsg("")}>
              Dismiss
            </button>
          </div>
        )}

        {/* TAB 1: BENTO DASHBOARD */}
        {activeTab === "dashboard" && (
          <div className="bento-grid">
            {/* ROW 1 - CARD 1: Real-Time Audio Analysis */}
            <section className="bento-card span-wide">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon violet">
                    <MicIcon size={16} />
                  </span>
                  <h2>Real-Time Audio Analysis</h2>
                </div>
                <span className={`live-pill ${isRecording ? "recording" : "idle"}`}>
                  <span className="live-dot" />
                  {isRecording ? `Listening • ${recordSeconds.toFixed(1)}s` : isAnalyzing ? "Analyzing..." : "Not listening"}
                </span>
              </div>

              <div className="eq-stage">
                {eqBars.map((val, idx) => (
                  <div key={idx} className="eq-col">
                    <span className="eq-pill" style={{ height: `${Math.round(val * 100)}%` }} />
                  </div>
                ))}
              </div>

              <div className="listening-bar">
                <button
                  type="button"
                  className={`listen-trigger ${isRecording ? "active" : ""}`}
                  onClick={isRecording ? stopRecording : startRecording}
                  disabled={isAnalyzing}
                >
                  <span className="listen-mic">
                    <MicIcon size={18} />
                  </span>
                  <span className="listen-copy">
                    <strong>
                    {isAnalyzing
                      ? "Analyzing audio..."
                      : isRecording
                        ? "Listening... Tap to Stop & Check"
                        : "Tap to Listen (Live Mic)"}
                  </strong>
                  <small>Record 3–7 seconds of audio to inspect model scores.</small>
                  </span>
                </button>

                <div className="quick-upload-row">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.caf"
                    hidden
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) ingestAudioBlob(f, f.name, true);
                    }}
                  />
                  <button
                    type="button"
                    className="soft-btn"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={isAnalyzing || isRecording}
                  >
                    Upload / Native Mic
                  </button>
                  {demoSamples.slice(0, 3).map((s) => (
                    <button
                      key={s.class_name}
                      type="button"
                      className="chip-demo"
                      onClick={() => handleDemoSample(s.class_name)}
                      disabled={isAnalyzing || isRecording}
                    >
                      Try {s.class_name.replace("_", " ")}
                    </button>
                  ))}
                </div>
              </div>
            </section>

            {/* ROW 1 - CARD 2: Current State */}
            <section className="bento-card state-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon indigo">〰️</span>
                  <h2>Current State</h2>
                </div>
              </div>

              <div className="gauge-wrap">
                <svg viewBox="0 0 140 120" className="gauge-svg">
                  <path
                    d="M 24 96 A 52 52 0 1 1 116 96"
                    fill="none"
                    stroke="#e2e8f0"
                    strokeWidth="10"
                    strokeLinecap="round"
                  />
                  <path
                    d="M 24 96 A 52 52 0 1 1 116 96"
                    fill="none"
                    stroke={rejectedInfo ? "#f59e0b" : primaryPred ? primaryMeta.color : "#cbd5e1"}
                    strokeWidth="10"
                    strokeLinecap="round"
                    strokeDasharray="215"
                    strokeDashoffset={primaryPred && !rejectedInfo ? Math.round(215 * (1 - primaryPred.confidence)) : 215}
                  />
                </svg>
                <div className="gauge-center">
                  <BabyFaceState
                    state={rejectedInfo ? "rejected" : !primaryPred ? "idle" : primaryPred.predicted_label}
                    color={primaryMeta?.color || "#64748b"}
                  />
                </div>
              </div>

              <div className="state-headline">
                {rejectedInfo ? (
                  <span className="state-rejected">Audio Rejected</span>
                ) : !primaryPred ? (
                  <span>No audio analyzed yet.</span>
                ) : (
                  <span style={{ color: primaryMeta.color }}>{primaryMeta.title}</span>
                )}
              </div>
              <p className="state-sub">
                {rejectedInfo
                  ? rejectedInfo.message
                  : !primaryPred
                    ? "Not listening — record, upload, or try a demo clip."
                    : `${tier?.text || "Model score"} (${scorePct}% model score)`}
              </p>
            </section>

            {/* ROW 1 - CARD 3: Infant Profile */}
            <section className="bento-card profile-card">
              <div className="card-head">
                <h2>Infant Profile</h2>
                <button
                  type="button"
                  className="edit-pencil"
                  onClick={() => setEditingProfile((v) => !v)}
                  aria-label="Edit Infant Profile"
                >
                  {editingProfile ? "Done" : "✎"}
                </button>
              </div>

              <div className="profile-top">
                <div className="baby-avatar-circle">👶</div>
                <div>
                  {editingProfile ? (
                    <input
                      className="inline-input"
                      value={profile.name}
                      onChange={(e) => setProfile({ ...profile, name: e.target.value })}
                    />
                  ) : (
                    <strong>{profile.name}</strong>
                  )}
                  <div className="profile-age">
                    Age:{" "}
                    {editingProfile ? (
                      <input
                        className="inline-input small"
                        value={profile.age}
                        onChange={(e) => setProfile({ ...profile, age: e.target.value })}
                      />
                    ) : (
                      profile.age
                    )}
                  </div>
                </div>
              </div>

              <div className="profile-rows">
                {[
                  ["weight", "Weight", "#ede9fe"],
                  ["height", "Height", "#e0f2fe"],
                  ["lastFeed", "Last Feed", "#ffedd5"],
                  ["lastSleep", "Last Sleep", "#e0e7ff"],
                ].map(([field, label, bg]) => (
                  <div key={field} className="profile-row">
                    <span className="profile-label">
                      <span className="mini-badge" style={{ background: bg }} />
                      {label}
                    </span>
                    {editingProfile ? (
                      <input
                        className="inline-input right"
                        value={profile[field]}
                        onChange={(e) => setProfile({ ...profile, [field]: e.target.value })}
                      />
                    ) : (
                      <strong>{profile[field]}</strong>
                    )}
                  </div>
                ))}
              </div>
            </section>

            {/* ROW 2 - CARD 4: Predicted Need */}
            <section className="bento-card need-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon indigo">🎯</span>
                  <h2>Predicted Need</h2>
                </div>
              </div>

              <div className="need-body">
                <div className="need-left">
                  <div
                    className="need-icon-box"
                    style={{ background: rejectedInfo ? "#fef3c7" : primaryMeta?.pillBg || "#ede9fe" }}
                  >
                    <BottleIcon color={rejectedInfo ? "#d97706" : primaryMeta?.color || "#7c5dfa"} size={26} />
                  </div>
                  <div>
                    <div className="need-title-line">
                      <strong>
                        {rejectedInfo
                          ? "No usable audio detected"
                          : primaryMeta
                            ? primaryMeta.title
                            : "No audio analyzed yet."}
                      </strong>
                      {tier && !rejectedInfo && (
                        <span className={`tier-pill ${tier.cls}`}>({tier.text})</span>
                      )}
                    </div>
                    <p className="need-desc">
                      {rejectedInfo
                        ? rejectedInfo.message
                        : primaryMeta
                          ? primaryMeta.tip
                          : "Record live audio, upload a file, or choose a demo clip to inspect model scores."}
                    </p>
                  </div>
                </div>

                <div className="donut-box">
                  <svg viewBox="0 0 80 80" className="donut-svg">
                    <circle cx="40" cy="40" r="31" fill="none" stroke="#ede9fe" strokeWidth="9" />
                    <circle
                      cx="40"
                      cy="40"
                      r="31"
                      fill="none"
                      stroke="#7c5dfa"
                      strokeWidth="9"
                      strokeLinecap="round"
                      strokeDasharray={195}
                      strokeDashoffset={195 - (195 * (primaryPred && !rejectedInfo ? scorePct : 0)) / 100}
                      transform="rotate(-90 40 40)"
                    />
                  </svg>
                  <div className="donut-text">
                    <small>Model score</small>
                    <strong>{primaryPred && !rejectedInfo ? `${scorePct}%` : "--"}</strong>
                  </div>
                </div>
              </div>

              {primaryPred && !rejectedInfo && (
                <p className="medical-disclaimer">
                  Experimental demo. Not for medical or caregiving decisions.
                </p>
              )}

              {activeDiagnostics?.warnings?.length > 0 && (
                <div className="diag-strip">
                  Audio Note: {activeDiagnostics.warnings.join(", ").replaceAll("_", " ")} (
                  {activeDiagnostics.raw_duration_s}s clip, {activeDiagnostics.silence_pct}% silence, RMS{" "}
                  {activeDiagnostics.raw_rms})
                </div>
              )}
            </section>

            {/* ROW 2 - CARD 5: System Status */}
            <section className="bento-card status-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon violet">❖</span>
                  <h2>System Status</h2>
                </div>
              </div>

              <div className="status-rows">
                <div className="status-row">
                  <span>Microphone (Audio)</span>
                  <span className={`stat-pill ${isRecording ? "green" : "blue"}`}>
                    {isRecording ? "● Listening" : "● Not listening"}
                  </span>
                </div>
                <div className="status-row">
                  <span>Cry Analyzer</span>
                  <span className={`stat-pill ${health.status === "ok" ? "green" : health.status === "checking" ? "amber" : "red"}`}>
                    {health.status === "ok" ? "● Ready" : health.status === "checking" ? "● Checking" : "● Offline"}
                  </span>
                </div>
                <div className="status-row">
                  <span>Connection</span>
                  <span className={`stat-pill ${health.status === "ok" ? "green" : health.status === "offline" ? "red" : "amber"}`}>
                    {health.status === "ok" ? "● Stable" : health.status === "offline" ? "● Offline" : "● Checking"}
                  </span>
                </div>
              </div>
            </section>

            {/* ROW 2 - CARD 6: Recent Detections */}
            <section className="bento-card recent-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon indigo">🕒</span>
                  <h2>Recent Detections</h2>
                </div>
                <button type="button" className="link-btn" onClick={() => setActiveTab("history")}>
                  View All
                </button>
              </div>

              {history.length === 0 ? (
                <div className="empty-mini">No detections yet. Tap a demo clip or record audio!</div>
              ) : (
                <div className="recent-list">
                  {history.slice(0, 4).map((item) => {
                    const p = getPrimaryPrediction(item.data, item.mode);
                    const m = getMeta(p?.predicted_label || "hungry");
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className="recent-row"
                        onClick={() => {
                          setRejectedInfo(null);
                          setErrorMsg("");
                          setResult(item.data);
                        }}
                      >
                        <span className="recent-left">
                          <span className="recent-dot" style={{ background: m.color }} />
                          <span>{m.title}</span>
                        </span>
                        <small>{formatAgo(item.createdAt)}</small>
                      </button>
                    );
                  })}
                </div>
              )}
            </section>

            {/* ROW 3 - CARD 7: Cry Analysis (Audio) */}
            <section className="bento-card cry-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon indigo">🎧</span>
                  <h2>Cry Summary</h2>
                </div>
                <button type="button" className="link-btn" onClick={() => setActiveTab("analysis")}>
                  Details
                </button>
              </div>

              <div className="mini-eq-stage">
                {eqBars.map((val, idx) => (
                  <span key={idx} className="mini-eq-bar" style={{ height: `${Math.round(val * 100)}%` }} />
                ))}
              </div>

              {audioUrl && <audio controls src={audioUrl} className="mini-audio-player" />}

              <div className="cry-type-footer">
                <span>Primary Pattern:</span>
                <span
                  className="cry-type-pill"
                  style={{
                    background: rejectedInfo ? "#fef3c7" : primaryMeta?.pillBg || "#ede9fe",
                    color: rejectedInfo ? "#b45309" : primaryMeta?.pillText || "#5b21b6",
                  }}
                >
                  {rejectedInfo ? "No usable audio" : primaryMeta ? primaryMeta.short : "No audio analyzed yet"}
                </span>
              </div>

              {primaryPred && !rejectedInfo ? (
                <div className="top-guesses-row">
                  <span className="scores-label">Model scores:</span>
                  {Object.entries(primaryPred.probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 3)
                    .map(([cname, prob]) => (
                      <span key={cname} className="guess-pill">
                        {getMeta(cname).short}: <strong>{Math.round(prob * 100)}%</strong>
                      </span>
                    ))}
                </div>
              ) : (
                <div className="guess-hint">
                  {rejectedInfo
                    ? rejectedInfo.message
                    : "Scores reflect acoustic model outputs across hunger, tiredness, discomfort, and burping."}
                </div>
              )}
            </section>

            {/* ROW 3 - CARD 8: Behaviour Metrics */}
            <section className="bento-card metrics-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon indigo">📊</span>
                  <h2>
                    Behaviour Metrics <span className="muted-head">(Session)</span>
                  </h2>
                </div>
              </div>

              <div className="metric-rows">
                <div className="metric-row">
                  <span className="metric-name">
                    <span className="m-icon pink">😢</span> Cry Checks
                  </span>
                  <strong>{cryCount} clips</strong>
                </div>
                <div className="metric-row">
                  <span className="metric-name">
                    <span className="m-icon blue">⏱️</span> Audio Checked
                  </span>
                  <strong>{totalAudioSec.toFixed(1)} sec</strong>
                </div>
                <div className="metric-row">
                  <span className="metric-name">
                    <span className="m-icon violet">✨</span> Sound Clarity
                  </span>
                  <strong>{formatClarity(activeDiagnostics)}</strong>
                </div>
              </div>
            </section>

            {/* ROW 3 - CARD 9: Baby State Timeline */}
            <section className="bento-card timeline-card">
              <div className="card-head">
                <div className="card-title-row">
                  <span className="title-icon indigo">📅</span>
                  <h2>
                    Baby State <span className="muted-head">(Timeline)</span>
                  </h2>
                </div>
              </div>

              <div className="timeline-bar">
                {history.length === 0 ? (
                  <div className="tl-seg empty" style={{ width: "100%" }} />
                ) : (
                  history
                    .slice(0, 6)
                    .reverse()
                    .map((item) => {
                      const p = getPrimaryPrediction(item.data, item.mode);
                      const lbl = p?.predicted_label || "hungry";
                      const cls =
                        lbl === "hungry"
                          ? "feeding"
                          : lbl === "tired"
                            ? "sleeping"
                            : lbl === "other"
                              ? "calm"
                              : "crying";
                      return <div key={item.id} className={`tl-seg ${cls}`} style={{ flex: 1 }} title={lbl} />;
                    })
                )}
              </div>

              <div className="timeline-times">
                <span>Start</span>
                <span>Session Activity</span>
                <span>Now</span>
              </div>

              <div className="timeline-legend">
                <span><i className="leg-dot calm" /> Calm</span>
                <span><i className="leg-dot crying" /> Crying</span>
                <span><i className="leg-dot feeding" /> Hunger</span>
                <span><i className="leg-dot sleeping" /> Tired</span>
              </div>
            </section>
          </div>
        )}

        {/* TAB 2: ANALYSIS DETAILS */}
        {activeTab === "analysis" && (
          <div className="subpage-grid">
            <section className="bento-card">
              <div className="card-head">
                <h2>Detailed Model Scores &amp; Demo Samples</h2>
                <button
                  type="button"
                  className="primary-pill-btn"
                  disabled={!audioFile || isAnalyzing}
                  onClick={() => runAnalysis(audioFile, "all")}
                >
                  {isAnalyzing ? "Running..." : "Compare All 3 Models"}
                </button>
              </div>

              <div className="demo-grid-bar">
                {demoSamples.map((s) => (
                  <button
                    key={s.class_name}
                    type="button"
                    className="chip-demo"
                    onClick={() => handleDemoSample(s.class_name)}
                    disabled={isAnalyzing}
                  >
                    Sample: {s.class_name.replace("_", " ")}
                  </button>
                ))}
              </div>

              {rejectedInfo ? (
                <div className="empty-mini">{rejectedInfo.message}</div>
              ) : !result ? (
                <div className="empty-mini">
                  No audio analyzed yet. Run any recording or sample clip to inspect per-class model scores.
                </div>
              ) : (
                <>
                  <p className="medical-disclaimer" style={{ marginBottom: "12px" }}>
                    Experimental demo. Not for medical or caregiving decisions.
                  </p>
                  <div className="prob-cards-grid">
                    {Object.entries(normalizedPreds).map(([tkey, pred]) => (
                      <div key={tkey} className="prob-subcard">
                        <div className="prob-subhead">
                          <strong>{tkey.toUpperCase()} Model Scores</strong>
                          <small>{pred.model_name}</small>
                        </div>
                        {Object.entries(pred.probabilities)
                          .sort((a, b) => b[1] - a[1])
                          .map(([cname, prob]) => {
                            const m = getMeta(cname);
                            return (
                              <div key={cname} className="bar-item">
                                <div className="bar-labels">
                                  <span>{m.short}</span>
                                  <strong>{(prob * 100).toFixed(1)}%</strong>
                                </div>
                                <div className="bar-track">
                                  <div className="bar-fill" style={{ width: `${Math.max(2, prob * 100)}%`, background: m.color }} />
                                </div>
                              </div>
                            );
                          })}
                      </div>
                    ))}
                  </div>
                </>
              )}
            </section>
          </div>
        )}

        {/* TAB 3: HISTORY */}
        {activeTab === "history" && (
          <section className="bento-card">
            <div className="card-head">
              <h2>Detection History ({history.length})</h2>
              {history.length > 0 && (
                <button type="button" className="soft-btn" onClick={() => setHistory([])}>
                  Clear History
                </button>
              )}
            </div>
            {history.length === 0 ? (
              <div className="empty-mini">No analyses recorded yet.</div>
            ) : (
              <div className="history-table">
                {history.map((item) => {
                  const p = getPrimaryPrediction(item.data, item.mode);
                  const m = getMeta(p?.predicted_label || "hungry");
                  return (
                    <div key={item.id} className="history-row-card">
                      <div>
                        <strong>{item.filename}</strong>
                        <div className="history-sub">
                          {formatAgo(item.createdAt)} • {item.mode} •{" "}
                          {item.data.audio_diagnostics?.raw_duration_s}s
                        </div>
                      </div>
                      <span className="tier-pill" style={{ background: m.pillBg, color: m.pillText }}>
                        {m.title} ({Math.round((p?.confidence || 0) * 100)}% model score)
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {/* TAB 4: REPORTS (Model Fairness & Evaluation) */}
        {activeTab === "reports" && (
          <div className="subpage-grid">
            <section className="bento-card">
              <div className="card-head">
                <h2>Debiased Model Evaluation Report (5-Fold UUID-Disjoint CV)</h2>
              </div>
              <div className="report-kpis">
                <div className="kpi-box">
                  <span>Binary Macro PR-AUC</span>
                  <strong>0.8627</strong>
                  <small>Hungry vs. Other</small>
                </div>
                <div className="kpi-box">
                  <span>4-Class Macro-F1</span>
                  <strong>0.2839</strong>
                  <small>Up from 0.2727</small>
                </div>
                <div className="kpi-box">
                  <span>Gender Gap (Binary)</span>
                  <strong>0.38 pts</strong>
                  <small>Reduced from 7.02 pts</small>
                </div>
                <div className="kpi-box">
                  <span>Loudness Corr |r|</span>
                  <strong>0.039</strong>
                  <small>Reduced from 0.276</small>
                </div>
              </div>
              <p className="report-note">
                Models are trained on the Donate-a-Cry cleaned corpus (457 WAV clips from 221 babies) using
                Wav2Vec2 embeddings + Domain-Adversarial MLP with Logit-Adjusted Loss on an RTX 3050 GPU.
                Because minority categories (e.g. burping=8 clips, belly_pain=16 clips) have very small sample
                counts, predictions are intended as research decision support rather than medical diagnosis.
              </p>
            </section>
          </div>
        )}

        {/* TAB 5: DEVELOPER */}
        {activeTab === "developer" && (
          <section className="bento-card">
            <div className="card-head">
              <h2>Developer &amp; ONNX API Settings</h2>
            </div>
            <label className="dev-label" htmlFor="dev-api-input">
              Backend Base URL (blank = same origin / Vite proxy)
            </label>
            <div className="dev-row">
              <input
                id="dev-api-input"
                type="url"
                placeholder="http://127.0.0.1:8000"
                value={apiBase}
                onChange={(e) => setApiBase(e.target.value)}
              />
              <button type="button" className="soft-btn" onClick={() => setApiBase("")}>
                Reset
              </button>
            </div>
            <label className="dev-label">Inference Task Mode (default: All 3 Models)</label>
            <div className="mode-pills-mini" style={{ marginBottom: "14px" }}>
              {TASK_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`mode-chip ${taskMode === opt.id ? "active" : ""}`}
                  onClick={() => {
                    setTaskMode(opt.id);
                    if (audioFile) runAnalysis(audioFile, opt.id);
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <pre className="dev-pre">{JSON.stringify(health, null, 2)}</pre>
          </section>
        )}
      </div>

      {/* MOBILE BOTTOM NAVIGATION */}
      <nav className="mobile-bottom-nav" aria-label="Mobile Navigation">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`mobile-nav-btn ${activeTab === item.id ? "active" : ""}`}
            onClick={() => setActiveTab(item.id)}
          >
            <NavIcon name={item.id} />
            <span>{item.label}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}

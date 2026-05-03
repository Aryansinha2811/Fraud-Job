import { useState, useRef, useEffect, useCallback } from 'react';
import logo from "./assets/icon.png";

// ── Types ─────────────────────────────────────────────────────────────────────
type AnalysisMode   = 'text' | 'csv';
type AnalysisStatus = 'idle' | 'processing' | 'done' | 'error';

interface TextPrediction {
  is_fraud:    boolean;
  confidence:  number;
  fraud_prob:  number;
  method:      'ml' | 'heuristic';
  flags:       string[];
  model_used:  string;
  rf_prob?:    number;
  gb_prob?:    number;
}

interface CsvResults {
  dataset:           { total: number; fraudulent: number; legitimate: number; fraud_rate: number };
  random_forest:     Record<string, number>;
  gradient_boosting: Record<string, number>;
  charts:            Record<string, string | null>;
}

interface PollStatus {
  status:        'idle' | 'running' | 'done' | 'error';
  progress:      number;
  step:          string;
  error:         string | null;
  model_trained: boolean;
}

const API = 'http://localhost:5000/api';

// ── Helpers ───────────────────────────────────────────────────────────────────
const pct = (n: number) => `${Math.round(n * 100)}%`;
const fmt = (n: number) => `${Math.round(n * 100)}%`;

// ── Gauge ─────────────────────────────────────────────────────────────────────
function ConfidenceGauge({ value, isFraud }: { value: number; isFraud: boolean }) {
  const r  = 54;
  const cx = 70, cy = 70;
  const circ = Math.PI * r;
  const fill = value * circ;

  return (
    <svg viewBox="0 0 140 80" className="w-full max-w-[180px] mx-auto">
      <path
        d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
        fill="none" stroke="#ffffff10" strokeWidth="10" strokeLinecap="round"
      />
      <path
        d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
        fill="none"
        stroke={isFraud ? '#ef4444' : '#BEF264'}
        strokeWidth="10"
        strokeLinecap="round"
        strokeDasharray={`${fill} ${circ}`}
        style={{ transition: 'stroke-dasharray 1s cubic-bezier(.4,0,.2,1)' }}
      />
      <text x={cx} y={cy - 6} textAnchor="middle" fill="white"
            fontSize="22" fontWeight="bold" fontFamily="monospace">
        {Math.round(value * 100)}%
      </text>
      <text x={cx} y={cy + 10} textAnchor="middle"
            fill={isFraud ? '#ef4444' : '#BEF264'} fontSize="9"
            fontWeight="bold" letterSpacing="2">
        {isFraud ? 'FRAUD SCORE' : 'SAFE SCORE'}
      </text>
    </svg>
  );
}

// ── Metric pill ───────────────────────────────────────────────────────────────
function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex flex-col items-center gap-0.5">
      <span className="text-[10px] font-black uppercase tracking-widest text-white/30">{label}</span>
      <span className="text-lg font-bold text-white font-mono">{fmt(value)}</span>
      <div className="w-full h-1 bg-white/10 rounded-full overflow-hidden mt-1">
        <div className="h-full bg-[#BEF264] rounded-full transition-all duration-700"
             style={{ width: `${value * 100}%` }} />
      </div>
    </div>
  );
}

// ── Progress bar ──────────────────────────────────────────────────────────────
function ProgressBar({ progress, step }: { progress: number; step: string }) {
  return (
    <div className="space-y-3">
      <div className="flex justify-between items-center text-xs font-bold">
        <span className="text-white/50 truncate max-w-[70%]">{step}</span>
        <span className="text-[#BEF264] font-mono">{progress}%</span>
      </div>
      <div className="w-full h-1.5 bg-white/10 rounded-full overflow-hidden">
        <div
          className="h-full bg-gradient-to-r from-[#BEF264] to-[#86efac] rounded-full transition-all duration-500"
          style={{ width: `${progress}%` }}
        />
      </div>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function App() {
  const [mode,        setMode]        = useState<AnalysisMode>('text');
  const [status,      setStatus]      = useState<AnalysisStatus>('idle');
  const [jobText,     setJobText]     = useState('');
  const [file,        setFile]        = useState<File | null>(null);
  const [textResult,  setTextResult]  = useState<TextPrediction | null>(null);
  const [csvResults,  setCsvResults]  = useState<CsvResults | null>(null);
  const [error,       setError]       = useState<string | null>(null);
  const [pollData,    setPollData]    = useState<PollStatus | null>(null);
  const [activeChart, setActiveChart] = useState<string>('class_dist');
  const [modelTrained, setModelTrained] = useState(false);
  const fileRef   = useRef<HTMLInputElement>(null);
  const pollRef   = useRef<ReturnType<typeof setInterval> | null>(null);

  // ── check backend model status on mount ──────────────────────────────────
  useEffect(() => {
    fetch(`${API}/status`)
      .then(r => r.json())
      .then((d: PollStatus) => setModelTrained(d.model_trained))
      .catch(() => {});
  }, []);

  // ── Stop polling ──────────────────────────────────────────────────────────
  const stopPoll = useCallback(() => {
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null; }
  }, []);

  // ── Poll CSV status ───────────────────────────────────────────────────────
  const startPoll = useCallback(() => {
    pollRef.current = setInterval(async () => {
      try {
        const res  = await fetch(`${API}/status`);
        const data: PollStatus = await res.json();
        setPollData(data);
        setModelTrained(data.model_trained);

        if (data.status === 'done') {
          stopPoll();
          const rRes = await fetch(`${API}/results`);
          const rData: CsvResults = await rRes.json();
          setCsvResults(rData);
          setStatus('done');
        } else if (data.status === 'error') {
          stopPoll();
          setError(data.error || 'Pipeline failed');
          setStatus('error');
        }
      } catch {
        stopPoll();
        setError('Lost connection to backend');
        setStatus('error');
      }
    }, 800);
  }, [stopPoll]);

  // ── Text (manual) scan ────────────────────────────────────────────────────
  const handleTextAnalysis = async () => {
    if (!jobText.trim()) return;
    setStatus('processing');
    setError(null);
    setTextResult(null);
    try {
      const res = await fetch(`${API}/predict`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ text: jobText }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || 'Prediction failed');
      }
      const data: TextPrediction = await res.json();
      setTextResult(data);
      setStatus('done');
    } catch (e: any) {
      setError(e.message || 'Unable to connect to analysis engine.');
      setStatus('error');
    }
  };

  // ── CSV batch upload ──────────────────────────────────────────────────────
  const handleCsvUpload = async () => {
    if (!file) return;
    setStatus('processing');
    setError(null);
    setCsvResults(null);
    setPollData(null);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await fetch(`${API}/upload`, { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || 'Upload failed');
      }
      startPoll();
    } catch (e: any) {
      setError(e.message || 'Upload failed');
      setStatus('error');
    }
  };

  const handleReset = async () => {
    stopPoll();
    await fetch(`${API}/reset`, { method: 'POST' }).catch(() => {});
    setStatus('idle');
    setTextResult(null);
    setCsvResults(null);
    setError(null);
    setPollData(null);
    setJobText('');
    setFile(null);
  };

  const switchMode = (m: AnalysisMode) => {
    handleReset();
    setMode(m);
  };

  // ── Render: results panel ─────────────────────────────────────────────────
  const renderResults = () => {
    if (status === 'idle') {
      return (
        <div className="flex-1 flex flex-col items-center justify-center text-center opacity-20 px-4">
          <div className="text-5xl mb-4">🔍</div>
          <p className="italic font-medium text-sm">Awaiting job data stream...</p>
          {!modelTrained && mode === 'text' && (
            <p className="text-[10px] mt-4 not-italic opacity-60">
              No CSV model trained yet — heuristic engine will be used
            </p>
          )}
        </div>
      );
    }

    if (status === 'error') {
      return (
        <div className="flex-1 flex flex-col items-center justify-center text-center px-4 space-y-4">
          <div className="text-4xl">⚠️</div>
          <p className="text-red-400 text-sm font-bold">Analysis Failed</p>
          <p className="text-white/30 text-xs leading-relaxed max-w-xs">{error}</p>
          <p className="text-white/20 text-[10px]">Is the Flask backend running on port 5000?</p>
        </div>
      );
    }

    // ── CSV processing ──
    if (mode === 'csv' && status === 'processing' && pollData) {
      return (
        <div className="flex-1 flex flex-col justify-center px-2 space-y-8">
          <ProgressBar progress={pollData.progress} step={pollData.step} />
          <div className="text-center opacity-30 text-xs font-mono animate-pulse">
            ML PIPELINE RUNNING
          </div>
        </div>
      );
    }

    // ── Text processing spinner ──
    if (status === 'processing') {
      return (
        <div className="flex-1 flex flex-col items-center justify-center gap-6">
          <div className="w-14 h-14 border-4 border-white/5 border-t-[#BEF264] rounded-full animate-spin" />
          <p className="text-xs font-black tracking-widest animate-pulse uppercase text-white/40">
            {modelTrained ? 'Running ML Ensemble...' : 'Running Heuristic Engine...'}
          </p>
        </div>
      );
    }

    // ── Text result ──
    if (mode === 'text' && status === 'done' && textResult) {
      const { is_fraud, confidence, fraud_prob, flags, model_used } = textResult;
      return (
        <div className="flex-1 flex flex-col justify-between space-y-6">
          <div className="space-y-5">
            {/* Verdict badge */}
            <div>
              <span className={`inline-block px-3 py-1 rounded-full text-[9px] font-black uppercase tracking-widest mb-3 ${
                is_fraud ? 'bg-red-500 text-white' : 'bg-[#BEF264] text-[#064E3B]'
              }`}>
                {is_fraud ? '⚠ Fraudulent' : '✓ Verified'}
              </span>
              <h4 className="text-4xl font-bold tracking-tighter">
                {is_fraud ? 'High Risk' : 'Low Risk'}
              </h4>
              <p className="text-white/30 text-xs mt-1 font-mono">
                fraud probability: {Math.round(fraud_prob * 100)}%
              </p>
            </div>

            {/* Gauge */}
            <ConfidenceGauge value={confidence} isFraud={is_fraud} />

            {/* Model used badge */}
            <div className="bg-white/5 border border-white/10 rounded-xl px-3 py-2">
              <p className="text-[9px] font-bold uppercase tracking-widest text-white/30 mb-0.5">
                Engine
              </p>
              <p className="text-xs text-white/60">{model_used}</p>
            </div>

            {/* Flags */}
            {flags.length > 0 && (
              <div className="space-y-2">
                <p className="text-[9px] font-bold uppercase tracking-widest text-white/30">
                  Detected Signals
                </p>
                <div className="space-y-1.5">
                  {flags.map((f, i) => (
                    <div key={i}
                         className="flex items-start gap-2 bg-red-500/10 border border-red-500/20 rounded-xl px-3 py-2">
                      <span className="text-red-400 text-xs mt-0.5">▸</span>
                      <span className="text-xs text-red-300/80">{f}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* RF / GB breakdown if available */}
            {textResult.rf_prob !== undefined && (
              <div className="grid grid-cols-2 gap-3">
                <div className="bg-white/5 border border-white/10 rounded-xl p-3">
                  <p className="text-[9px] uppercase tracking-widest text-white/30 font-bold mb-1">Random Forest</p>
                  <p className="text-lg font-bold font-mono text-[#3b82f6]">{Math.round(textResult.rf_prob! * 100)}%</p>
                </div>
                <div className="bg-white/5 border border-white/10 rounded-xl p-3">
                  <p className="text-[9px] uppercase tracking-widest text-white/30 font-bold mb-1">Gradient Boost</p>
                  <p className="text-lg font-bold font-mono text-[#f97316]">{Math.round(textResult.gb_prob! * 100)}%</p>
                </div>
              </div>
            )}
          </div>

          <p className="text-xs text-white/25 leading-relaxed italic">
            Linguistic analysis indicates patterns consistent with{' '}
            {is_fraud
              ? 'automated recruitment fraud schemes.'
              : 'authentic corporate employment listings.'}
          </p>
        </div>
      );
    }

    // ── CSV result dashboard ──
    if (mode === 'csv' && status === 'done' && csvResults) {
      const { dataset, random_forest: rf, gradient_boosting: gb, charts } = csvResults;
      const chartLabels: Record<string, string> = {
        class_dist:  'Distribution',
        confusion:   'Confusion',
        comparison:  'Metrics',
        roc:         'ROC Curve',
        feature_imp: 'Features',
        shap:        'SHAP',
      };

      return (
        <div className="flex-1 flex flex-col space-y-6 overflow-auto">
          {/* Dataset stats */}
          <div className="grid grid-cols-3 gap-2">
            {[
              { label: 'Total',     value: dataset.total.toLocaleString() },
              { label: 'Fraudulent', value: dataset.fraudulent.toLocaleString() },
              { label: 'Fraud Rate', value: `${dataset.fraud_rate}%` },
            ].map(({ label, value }) => (
              <div key={label} className="bg-white/5 border border-white/10 rounded-2xl p-3 text-center">
                <p className="text-[8px] font-black uppercase tracking-widest text-white/30">{label}</p>
                <p className="text-base font-bold font-mono mt-0.5">{value}</p>
              </div>
            ))}
          </div>

          {/* Model metrics */}
          <div className="grid grid-cols-2 gap-3">
            {[['RF', rf, '#3b82f6'], ['GB', gb, '#f97316']].map(([name, m, color]) => (
              <div key={name as string}
                   className="bg-white/5 border border-white/10 rounded-2xl p-4 space-y-3">
                <p className="text-[9px] font-black uppercase tracking-widest"
                   style={{ color: color as string }}>
                  {name === 'RF' ? 'Random Forest' : 'Gradient Boost'}
                </p>
                {(['accuracy', 'f1', 'auc'] as const).map(k => (
                  <Metric key={k} label={k.toUpperCase()} value={(m as Record<string, number>)[k]} />
                ))}
              </div>
            ))}
          </div>

          {/* Chart tabs */}
          <div>
            <div className="flex flex-wrap gap-1.5 mb-3">
              {Object.entries(chartLabels).map(([key, label]) =>
                charts[key] ? (
                  <button
                    key={key}
                    onClick={() => setActiveChart(key)}
                    className={`px-2.5 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest transition-all ${
                      activeChart === key
                        ? 'bg-[#BEF264] text-[#064E3B]'
                        : 'bg-white/5 text-white/40 hover:text-white/70'
                    }`}
                  >
                    {label}
                  </button>
                ) : null
              )}
            </div>
            {charts[activeChart] && (
              <div className="rounded-2xl overflow-hidden border border-white/10">
                <img
                  src={`data:image/png;base64,${charts[activeChart]}`}
                  alt={activeChart}
                  className="w-full object-contain"
                />
              </div>
            )}
          </div>
        </div>
      );
    }

    return null;
  };

  // ── UI ────────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen w-full bg-[#f8fafc] relative font-sans text-[#1E293B] selection:bg-[#BEF264]/40">

      {/* Grid bg */}
      <div className="absolute inset-0 z-0" style={{
        backgroundImage: `
          linear-gradient(to right, #e2e8f0 1px, transparent 1px),
          linear-gradient(to bottom, #e2e8f0 1px, transparent 1px)`,
        backgroundSize: '20px 30px',
        WebkitMaskImage: 'radial-gradient(ellipse 70% 60% at 50% 0%, #000 60%, transparent 100%)',
        maskImage:       'radial-gradient(ellipse 70% 60% at 50% 0%, #000 60%, transparent 100%)',
      }} />

      {/* Top banner */}
      <div className="relative z-10 bg-[#064E3B] text-white text-[11px] py-2 px-6 flex justify-between items-center tracking-wide">
        <p>System utilizing EMSCAD dataset · Manual scan uses {modelTrained ? 'ML ensemble' : 'heuristic engine'}</p>
        <span className="opacity-80 uppercase font-bold tracking-tighter">v2.5.0 Integrated</span>
      </div>

      {/* Nav */}
      <nav className="z-10 sticky top-0 flex justify-between items-center px-10 py-6 bg-white/40 backdrop-blur-md border-b border-gray-200/50">
        <div className="flex items-center gap-2">
          
          <img 
          className="w-8 h-8"
          src={logo} alt="FraudScan Logo" />
          <span className="text-2xl font-bold tracking-tight text-[#0F172A]">FraudScan</span>
        </div>
        <div className="flex items-center gap-3">
          <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-bold uppercase tracking-widest border ${
            modelTrained
              ? 'border-green-300 bg-green-50 text-green-700'
              : 'border-amber-300 bg-amber-50 text-amber-700'
          }`}>
            <div className={`w-1.5 h-1.5 rounded-full ${modelTrained ? 'bg-green-500 animate-pulse' : 'bg-amber-500'}`} />
            {modelTrained ? 'ML Model Active' : 'Heuristic Mode'}
          </div>
          <a href="https://github.com/Aryansinha2811" target="_blank" rel="noopener noreferrer"
             className="flex items-center gap-2 px-5 py-2 rounded-full border border-gray-300 bg-white hover:bg-white/50 transition-all text-sm font-bold">
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
              <path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/>
            </svg>
            GitHub
          </a>
        </div>
      </nav>

      {/* Hero */}
      <header className="relative z-10 py-20 px-6 text-center">
        <div className="max-w-4xl mx-auto">
          <h1 className="text-6xl md:text-7xl font-bold tracking-tight text-[#0F172A] leading-[1.1] mb-8">
            Identify <span className="bg-[#BEF264] px-4 py-1 rounded-xl">the Perfect</span> <br />
            legitimate career path
          </h1>
          <p className="text-gray-500 text-lg max-w-2xl mx-auto mb-10 leading-relaxed font-medium">
            Eliminate recruitment uncertainty. Our AI-driven engine analyzes job postings
            in real-time to detect fraudulent patterns and protect your professional journey.
          </p>
        </div>
      </header>

      {/* Tool */}
      <main className="relative z-10 max-w-7xl mx-auto px-6 pb-32">
        <div className="bg-white/30 backdrop-blur-xl rounded-[2.5rem] border border-white/50 shadow-2xl p-10 grid grid-cols-1 lg:grid-cols-12 gap-12">

          {/* Input column */}
          <div className="lg:col-span-7">
            <div className="flex bg-gray-200/50 backdrop-blur-md p-1.5 rounded-2xl mb-8 w-fit border border-white/40">
              {(['text', 'csv'] as AnalysisMode[]).map(m => (
                <button key={m} onClick={() => switchMode(m)}
                  className={`px-8 py-2.5 rounded-xl text-sm font-bold transition-all ${
                    mode === m ? 'bg-white shadow-sm text-[#0F172A]' : 'text-gray-500 hover:text-[#0F172A]'
                  }`}>
                  {m === 'text' ? 'Manual Scan' : 'CSV Batch'}
                </button>
              ))}
            </div>

            {mode === 'text' ? (
              <div className="space-y-6">
                <div>
                  <h2 className="text-2xl font-bold text-[#0F172A]">Job Description Analysis</h2>
                  {!modelTrained && (
                    <p className="text-xs text-amber-600 mt-1 font-medium">
                      💡 Upload a CSV first to train the ML model for higher accuracy
                    </p>
                  )}
                </div>
                <textarea
                  className="w-full bg-white/50 backdrop-blur-sm border border-white/80 rounded-3xl p-8 text-sm focus:outline-none focus:ring-4 focus:ring-[#BEF264]/30 focus:border-[#BEF264] transition-all resize-none h-[320px] shadow-inner"
                  placeholder="Paste the full job posting text here to initiate AI verification..."
                  value={jobText}
                  onChange={e => setJobText(e.target.value)}
                />
                <button
                  onClick={handleTextAnalysis}
                  disabled={status === 'processing' || !jobText.trim()}
                  className="w-full bg-[#0F172A] text-white font-bold py-5 rounded-3xl hover:bg-[#1E293B] disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-3 shadow-xl shadow-black/10 active:scale-[0.98]">
                  {status === 'processing' ? (
                    <>
                      <div className="w-4 h-4 border-2 border-white/20 border-t-white rounded-full animate-spin" />
                      Analyzing...
                    </>
                  ) : 'Initiate Analysis'}
                </button>
              </div>
            ) : (
              <div className="space-y-6">
                <h2 className="text-2xl font-bold text-[#0F172A]">CSV Batch Analysis</h2>
                <div
                  className="h-[380px] flex flex-col items-center justify-center border-2 border-dashed border-gray-300 rounded-3xl bg-white/40 group cursor-pointer hover:bg-white/60 transition-all"
                  onClick={() => fileRef.current?.click()}
                >
                  <input
                    type="file" ref={fileRef} className="hidden" accept=".csv"
                    onChange={e => setFile(e.target.files?.[0] || null)}
                  />
                  <div className="w-16 h-16 bg-white/80 rounded-2xl shadow-sm flex items-center justify-center text-2xl mb-4 group-hover:scale-110 transition-transform border border-white">
                    📄
                  </div>
                  <p className="font-bold text-[#0F172A]">{file ? file.name : 'Drop dataset here'}</p>
                  <p className="text-xs text-gray-500 mt-1 uppercase tracking-widest font-bold">Supported format: .csv</p>
                  {file && (
                    <p className="text-xs text-gray-400 mt-2">
                      {(file.size / 1024).toFixed(1)} KB
                    </p>
                  )}
                </div>
                <button
                  onClick={handleCsvUpload}
                  disabled={!file || status === 'processing'}
                  className="w-full bg-[#0F172A] text-white font-bold py-5 rounded-3xl hover:bg-[#1E293B] disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-3 shadow-xl shadow-black/10 active:scale-[0.98]">
                  {status === 'processing' ? (
                    <>
                      <div className="w-4 h-4 border-2 border-white/20 border-t-white rounded-full animate-spin" />
                      {pollData ? `${pollData.progress}% — ${pollData.step}` : 'Starting...'}
                    </>
                  ) : 'Run ML Pipeline'}
                </button>
              </div>
            )}
          </div>

          {/* Results column */}
          <div className="lg:col-span-5">
            <div className="h-full bg-[#121212] rounded-[2rem] p-8 text-white flex flex-col shadow-2xl relative overflow-hidden border border-white/5 min-h-[500px]">
              <div className="absolute top-[-10%] right-[-10%] w-32 h-32 bg-[#BEF264]/10 blur-3xl rounded-full pointer-events-none" />

              <div className="relative z-10 flex flex-col h-full">
                <h3 className="text-[10px] font-bold uppercase tracking-[0.2em] text-white/30 mb-6">
                  Verification Report
                </h3>

                {renderResults()}
              </div>

              <div className="pt-6 border-t border-white/5 mt-6">
                <div className="flex justify-between items-center text-[10px] font-bold uppercase text-white/20 tracking-widest">
                  <span>Aryan Sinha // 2026</span>
                  <button onClick={handleReset} className="hover:text-white/60 transition-colors">
                    Reset System
                  </button>
                </div>
              </div>
            </div>
          </div>

        </div>
      </main>

      {/* Footer */}
      <footer className="relative z-10 py-16 text-center">
        <div className="flex items-center justify-center gap-2 mb-4">
          <div className="w-8 h-8 bg-[#0F172A] rounded-lg flex items-center justify-center text-[#BEF264] font-black text-sm">F</div>
          <span className="text-lg font-bold tracking-tight">FraudScan</span>
        </div>
        <p className="text-gray-400 text-[10px] font-black uppercase tracking-[0.3em]">Neural Job Posting Detector</p>
      </footer>
    </div>
  );
}
import React, { useState, useRef } from 'react';

// --- Types ---
type AnalysisMode = 'text' | 'csv';
type AnalysisStatus = 'idle' | 'processing' | 'done' | 'error';

interface PredictionResult {
  is_fraud?: boolean;
  confidence?: number;
}

export default function App() {
  const [mode, setMode] = useState<AnalysisMode>('text');
  const [status, setStatus] = useState<AnalysisStatus>('idle');
  const [jobText, setJobText] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [results, setResults] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const handleTextAnalysis = async () => {
    if (!jobText.trim()) return;
    setStatus('processing');
    setError(null);
    try {
      // Logic for your Python backend connection
      setTimeout(() => {
        setResults({ is_fraud: Math.random() > 0.5, confidence: 0.92 });
        setStatus('done');
      }, 1500);
    } catch (e) {
      setError("Unable to connect to analysis engine.");
      setStatus('error');
    }
  };

  return (
    <div className="min-h-screen w-full bg-[#f8fafc] relative font-sans text-[#1E293B] selection:bg-[#BEF264]/40">
      {/* ── GLOBAL BACKGROUND GRID ── */}
      <div
        className="absolute inset-0 z-0"
        style={{
          backgroundImage: `
            linear-gradient(to right, #e2e8f0 1px, transparent 1px),
            linear-gradient(to bottom, #e2e8f0 1px, transparent 1px)
          `,
          backgroundSize: "20px 30px",
          WebkitMaskImage:
            "radial-gradient(ellipse 70% 60% at 50% 0%, #000 60%, transparent 100%)",
          maskImage:
            "radial-gradient(ellipse 70% 60% at 50% 0%, #000 60%, transparent 100%)",
        }}
      />

      {/* ── TOP BANNER ── */}
      <div className="relative z-10 bg-[#064E3B] text-white text-[11px] py-2 px-6 flex justify-between items-center tracking-wide">
        <p>The system is currently utilizing the EMSCAD dataset for enhanced detection accuracy.</p>
        <div className="flex gap-4 opacity-80 uppercase font-bold tracking-tighter">
          v2.4.0 Stable
        </div>
      </div>

      {/* ── NAVIGATION ── */}
      <nav className="relative z-10 flex justify-between items-center px-10 py-6 bg-white/40 backdrop-blur-md border-b border-gray-200/50 sticky top-0">
        <div className="flex items-center gap-2">
          <img
            src="/src/assets/icon.png"
            alt="FraudScan Logo"
            className="w-8 h-8 object-contain"
          />
          <span className="text-2xl font-bold tracking-tight text-[#0F172A]">FraudScan</span>
        </div>

        <a
          href="https://github.com/Aryansinha2811"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-2 px-5 py-2 rounded-full border border-gray-300 bg-white hover:bg-white/50 transition-all text-sm font-bold"
        >
          <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z" /></svg>
          GitHub
        </a>
      </nav>

      {/* ── HERO SECTION ── */}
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

      {/* ── TOOL SECTION ── */}
      <main className="relative z-10 max-w-7xl mx-auto px-6 pb-32">
        <div className="bg-white/30 backdrop-blur-xl rounded-[2.5rem] border border-white/50 shadow-2xl p-10 grid grid-cols-1 lg:grid-cols-12 gap-12">

          {/* INPUT COLUMN */}
          <div className="lg:col-span-7">
            <div className="flex bg-gray-200/50 backdrop-blur-md p-1.5 rounded-2xl mb-8 w-fit border border-white/40">
              <button
                onClick={() => { setMode('text'); setResults(null); setStatus('idle'); }}
                className={`px-8 py-2.5 rounded-xl text-sm font-bold transition-all ${mode === 'text' ? 'bg-white shadow-sm text-[#0F172A]' : 'text-gray-500 hover:text-[#0F172A]'}`}>
                Manual Scan
              </button>
              <button
                onClick={() => { setMode('csv'); setResults(null); setStatus('idle'); }}
                className={`px-8 py-2.5 rounded-xl text-sm font-bold transition-all ${mode === 'csv' ? 'bg-white shadow-sm text-[#0F172A]' : 'text-gray-500 hover:text-[#0F172A]'}`}>
                CSV Batch
              </button>
            </div>

            {mode === 'text' ? (
              <div className="space-y-6">
                <h2 className="text-2xl font-bold text-[#0F172A]">Job Description Analysis</h2>
                <textarea
                  className="w-full bg-white/50 backdrop-blur-sm border border-white/80 rounded-3xl p-8 text-sm focus:outline-none focus:ring-4 focus:ring-[#BEF264]/30 focus:border-[#BEF264] transition-all resize-none h-[320px] shadow-inner"
                  placeholder="Paste the full job posting text here to initiate AI verification..."
                  value={jobText}
                  onChange={(e) => setJobText(e.target.value)}
                />
                <button
                  onClick={handleTextAnalysis}
                  className="w-full bg-[#0F172A] text-white font-bold py-5 rounded-3xl hover:bg-[#1E293B] transition-all flex items-center justify-center gap-3 shadow-xl shadow-black/10 active:scale-[0.98]">
                  {status === 'processing' ? 'Running NLP Pipeline...' : 'Initiate Analysis'}
                </button>
              </div>
            ) : (
              <div className="h-[450px] flex flex-col items-center justify-center border-2 border-dashed border-gray-300 rounded-3xl bg-white/40 group cursor-pointer hover:bg-white/60 transition-all"
                onClick={() => fileRef.current?.click()}>
                <input type="file" ref={fileRef} className="hidden" onChange={(e) => setFile(e.target.files?.[0] || null)} />
                <div className="w-16 h-16 bg-white/80 rounded-2xl shadow-sm flex items-center justify-center text-2xl mb-4 group-hover:scale-110 transition-transform border border-white">📄</div>
                <p className="font-bold text-[#0F172A]">{file ? file.name : "Drop dataset here"}</p>
                <p className="text-xs text-gray-500 mt-1 uppercase tracking-widest font-bold">Supported format: .csv</p>
              </div>
            )}
          </div>

          {/* RESULTS COLUMN */}
          <div className="lg:col-span-5">
            <div className="h-full bg-[#121212] rounded-[2rem] p-10 text-white flex flex-col justify-between shadow-2xl relative overflow-hidden border border-white/5">
              <div className="absolute top-[-10%] right-[-10%] w-32 h-32 bg-[#BEF264]/10 blur-3xl rounded-full" />

              <div className="relative z-10">
                <h3 className="text-xs font-bold uppercase tracking-[0.2em] text-white/30 mb-10">Verification Report</h3>

                {status === 'idle' && (
                  <div className="py-24 text-center opacity-20 italic font-medium">
                    Awaiting job data stream...
                  </div>
                )}

                {status === 'processing' && (
                  <div className="py-24 text-center">
                    <div className="w-12 h-12 border-4 border-white/5 border-t-[#BEF264] rounded-full animate-spin mx-auto mb-6" />
                    <p className="text-xs font-bold tracking-widest animate-pulse uppercase">Extracting NLP Vectors</p>
                  </div>
                )}

                {status === 'done' && results && (
                  <div className="space-y-10 animate-in fade-in slide-in-from-right-4 duration-500">
                    <div>
                      <div className={`inline-block px-4 py-1 rounded-full text-[10px] font-black uppercase tracking-widest mb-4 ${results.is_fraud ? 'bg-red-500' : 'bg-[#BEF264] text-[#064E3B]'}`}>
                        {results.is_fraud ? 'Fraudulent' : 'Verified'}
                      </div>
                      <h4 className="text-5xl font-bold tracking-tighter">
                        {results.is_fraud ? 'High Risk' : 'Low Risk'}
                      </h4>
                    </div>

                    <div className="bg-white/5 border border-white/10 rounded-2xl p-6 shadow-inner">
                      <div className="flex justify-between items-center mb-2">
                        <span className="text-[10px] font-bold uppercase text-white/40">Confidence Score</span>
                        <span className="text-xl font-bold text-[#BEF264]">{(results.confidence || 0 * 100).toFixed(0)}%</span>
                      </div>
                      <div className="w-full h-1.5 bg-white/10 rounded-full overflow-hidden">
                        <div className="h-full bg-[#BEF264] transition-all duration-1000" style={{ width: `${(results.confidence || 0) * 100}%` }} />
                      </div>
                    </div>

                    <p className="text-sm text-white/40 leading-relaxed italic">
                      Linguistic analysis indicates patterns consistent with
                      {results.is_fraud ? ' automated recruitment fraud schemes.' : ' authentic corporate employment listings.'}
                    </p>
                  </div>
                )}
              </div>

              <div className="pt-10 border-t border-white/5 mt-10">
                <div className="flex justify-between items-center text-[10px] font-bold uppercase text-white/20 tracking-widest">
                  <span>Aryan Sinha // 2026</span>
                  <button onClick={() => setStatus('idle')} className="hover:text-white/60 transition-colors">Reset System</button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>

      {/* FOOTER */}
      <footer className="relative z-10 py-16 text-center">
        <div className="flex items-center justify-center gap-2 mb-4">
          <img
            src="/src/assets/icon.png"
            alt="FraudScan Logo"
            className="w-8 h-8 object-contain"
          />
          <span className="text-lg font-bold tracking-tight">FraudScan</span>
        </div>
        <p className="text-gray-400 text-[10px] font-black uppercase tracking-[0.3em]">Neural Job Posting Detector</p>
      </footer>
    </div>
  );
}
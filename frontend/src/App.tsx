import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  Eye,
  FileCode,
  HeartPulse,
  Layers,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Stethoscope,
  Upload,
  Wind,
  X,
} from 'lucide-react';

type DiseaseClass = 'Emphysema' | 'Fibrosis' | 'Normal' | 'Pneumonia';
type ViewLayer = 'gradcamCls' | 'gradcamSev' | 'preprocessed' | 'denoised' | 'original';

interface CohortItem {
  filename: string;
  relativePath: string;
  patientId: string;
  label: DiseaseClass;
  thumbUrl: string;
}

interface DiseaseFeature {
  label: string;
  value: number;
  description: string;
}

interface PredictionResult {
  fileName: string;
  disease: DiseaseClass;
  confidence: number;
  posteriorProbabilities: Record<string, number>;
  severityScore: number | null;
  severityGrade: 'None' | 'Mild' | 'Moderate' | 'Severe';
  rawSeverityHead: number;
  hasSeverityGt: boolean;
  affectedZones: string[];
  diseaseFeatures: DiseaseFeature[];
  clinicalSummary: string;
  inferenceTimeMs: number;
  meta: {
    format?: string;
    orig_width?: number;
    orig_height?: number;
    patient_id?: string | null;
  };
  images: {
    original: string;
    denoised: string;
    preprocessed: string;
    gradcamCls: string;
    gradcamSev: string;
  };
}

interface OverviewPayload {
  audit: any;
  trainingSummary: any;
  evaluation: any;
  bestHparams: any;
  comparison: any[];
  showcaseGraphs: { name: string; filename: string; url: string }[];
  coreFigures: { name: string; url: string }[];
}

const CLASSES: DiseaseClass[] = ['Emphysema', 'Fibrosis', 'Normal', 'Pneumonia'];

function getDiseaseTheme(disease: string) {
  switch (disease) {
    case 'Normal':
      return {
        badgeText: 'NORMAL (NO DISEASE)',
        textColor: 'text-emerald-400',
        borderColor: 'border-emerald-500/40',
        bgColor: 'bg-emerald-950/35',
        accentBar: 'bg-gradient-to-r from-emerald-500 to-teal-400',
        barColor: 'bg-emerald-400',
        icon: <CheckCircle2 className="w-5 h-5 text-emerald-400" />,
      };
    case 'Pneumonia':
      return {
        badgeText: 'PNEUMONIA DETECTED',
        textColor: 'text-amber-400',
        borderColor: 'border-amber-500/40',
        bgColor: 'bg-amber-950/35',
        accentBar: 'bg-gradient-to-r from-amber-500 to-orange-400',
        barColor: 'bg-amber-400',
        icon: <AlertTriangle className="w-5 h-5 text-amber-400" />,
      };
    case 'Fibrosis':
      return {
        badgeText: 'PULMONARY FIBROSIS DETECTED',
        textColor: 'text-rose-400',
        borderColor: 'border-rose-500/40',
        bgColor: 'bg-rose-950/35',
        accentBar: 'bg-gradient-to-r from-rose-500 to-pink-500',
        barColor: 'bg-rose-400',
        icon: <Activity className="w-5 h-5 text-rose-400" />,
      };
    default:
      return {
        badgeText: 'EMPHYSEMA DETECTED',
        textColor: 'text-sky-400',
        borderColor: 'border-sky-500/40',
        bgColor: 'bg-sky-950/35',
        accentBar: 'bg-gradient-to-r from-sky-500 to-cyan-400',
        barColor: 'bg-sky-400',
        icon: <Wind className="w-5 h-5 text-sky-400" />,
      };
  }
}

export default function App() {
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [viewLayer, setViewLayer] = useState<ViewLayer>('gradcamCls');
  const [denoiser, setDenoiser] = useState('bilateral');
  const [enhancement, setEnhancement] = useState('clahe');

  const [cohort, setCohort] = useState<Record<string, CohortItem[]>>({});
  const [activeTab, setActiveTab] = useState<DiseaseClass>('Emphysema');
  const [overview, setOverview] = useState<OverviewPayload | null>(null);

  const [isGraphsOpen, setIsGraphsOpen] = useState(false);
  const [isArchOpen, setIsArchOpen] = useState(false);
  const [zoomImg, setZoomImg] = useState<{ name: string; url: string } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetch('/api/overview')
      .then((r) => r.json())
      .then((d) => setOverview(d))
      .catch(() => {});
    fetch('/api/test-cohort')
      .then((r) => r.json())
      .then((d) => setCohort(d.cohort || {}))
      .catch(() => {});
  }, []);

  const runPredict = async (payload: Record<string, any>) => {
    setIsAnalyzing(true);
    setErrorMsg(null);
    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...payload, denoiser, enhancement }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.success) {
        throw new Error(data.error || 'Prediction failed');
      }
      setResult({
        ...data.result,
        inferenceTimeMs: data.inference_time_ms,
      });
      setViewLayer('gradcamCls');
    } catch (err: any) {
      setErrorMsg(err.message || 'Inference request failed');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      runPredict({
        image: reader.result as string,
        fileName: file.name,
      });
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) handleFile(f);
  };

  const evalMetrics = overview?.evaluation?.metrics;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-900/85 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 cursor-pointer" onClick={() => { setResult(null); setErrorMsg(null); }}>
            <div className="w-10 h-10 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center shadow-lg shadow-cyan-950/50">
              <HeartPulse className="w-6 h-6 text-cyan-400" />
            </div>
            <div>
              <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white">
                Lung Disease &amp; Severity Analyzer
              </h1>
              <p className="text-xs text-slate-400">
                DenseNet121 + Spatial &amp; Channel Dual-Head Attention • Classification &amp; Severity Grading
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setIsGraphsOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/40 transition cursor-pointer shadow-sm"
            >
              <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
              <span>Performance &amp; Graphs</span>
              <span className="text-[10px] px-1.5 py-0.2 rounded bg-cyan-500/20 text-cyan-200 font-mono font-bold">
                {overview?.showcaseGraphs?.length || 15}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setIsArchOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700/80 transition cursor-pointer shadow-sm"
            >
              <FileCode className="w-3.5 h-3.5 text-cyan-400" />
              <span>Methodology</span>
            </button>

            {result && (
              <button
                type="button"
                onClick={() => { setResult(null); setErrorMsg(null); }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/40 transition cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5 text-emerald-400" />
                <span>Upload Another</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-8 flex flex-col justify-center">
        {errorMsg && (
          <div className="mb-6 p-4 rounded-xl bg-rose-950/40 border border-rose-500/40 text-rose-300 text-sm flex items-center justify-between">
            <span>Error: {errorMsg}</span>
            <button onClick={() => setErrorMsg(null)} className="text-rose-200 hover:text-white cursor-pointer">
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {isAnalyzing && (
          <div className="my-20 flex flex-col items-center justify-center space-y-4 text-center">
            <div className="relative w-20 h-20">
              <div className="absolute inset-0 rounded-full border-4 border-slate-800 border-t-cyan-500 animate-spin" />
              <div className="absolute inset-3 rounded-full bg-slate-900 flex items-center justify-center">
                <Activity className="w-6 h-6 text-cyan-400 animate-pulse" />
              </div>
            </div>
            <div>
              <h3 className="text-lg font-bold text-white">Running Dual-Attention Inference...</h3>
              <p className="text-xs text-slate-400 mt-1">
                Preprocessing ({denoiser} + {enhancement.toUpperCase()}) → DenseNet121 → Spatial/Channel Attention → Grad-CAM
              </p>
            </div>
          </div>
        )}

        {/* 1. UPLOAD & UNSEEN TEST COHORT SCREEN */}
        {!result && !isAnalyzing && (
          <div className="space-y-8 max-w-4xl mx-auto w-full">
            <div className="text-center space-y-2">
              <h2 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
                Upload Chest X-Ray Radiograph
              </h2>
              <p className="text-sm text-slate-400 max-w-2xl mx-auto">
                Evaluates DICOM, PNG, or JPG chest scans using your trained DenseNet121 Dual-Attention model with real-time Grad-CAM explainability.
              </p>
            </div>

            {/* Real Model Snapshot Bar */}
            {evalMetrics && (
              <div
                onClick={() => setIsGraphsOpen(true)}
                className="p-3.5 bg-gradient-to-r from-cyan-950/40 via-slate-900 to-slate-900 rounded-xl border border-cyan-500/30 hover:border-cyan-500/60 transition cursor-pointer flex flex-wrap items-center justify-between gap-3 shadow-md"
              >
                <div className="flex items-center gap-3">
                  <div className="w-9 h-9 rounded-lg bg-cyan-500/15 text-cyan-400 flex items-center justify-center shrink-0">
                    <Cpu className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-bold text-white">
                        Unseen Test Evaluation ({overview.evaluation.test_sample_count} Scans)
                      </span>
                      <span className="text-[10px] font-mono text-emerald-300 px-1.5 py-0.5 rounded bg-emerald-500/20 font-bold">
                        Acc {(evalMetrics.accuracy * 100).toFixed(1)}%
                      </span>
                      <span className="text-[10px] font-mono text-cyan-300 px-1.5 py-0.5 rounded bg-cyan-500/20 font-bold">
                        AUC {evalMetrics.roc_auc_ovr_macro?.toFixed(3)}
                      </span>
                      <span className="text-[10px] font-mono text-amber-300 px-1.5 py-0.5 rounded bg-amber-500/20 font-bold">
                        Macro F1 {evalMetrics.f1_macro?.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Checkpoint: outputs/training/best_model.pt (Epoch {overview.evaluation.checkpoint_epoch}) • Optuna HPA + Zero Patient Leakage
                    </p>
                  </div>
                </div>
                <span className="text-xs font-semibold text-cyan-400 font-mono">
                  View All {overview.showcaseGraphs?.length || 15} Graphs &rarr;
                </span>
              </div>
            )}

            {/* Preprocessing Controls */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 bg-slate-900/80 border border-slate-800 rounded-xl p-3.5">
              <div className="flex items-center justify-between gap-3">
                <span className="text-xs font-semibold text-slate-300">Denoising Filter:</span>
                <select
                  value={denoiser}
                  onChange={(e) => setDenoiser(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-cyan-300 font-mono"
                >
                  <option value="bilateral">bilateral (default)</option>
                  <option value="nlm">nlm</option>
                  <option value="gaussian">gaussian</option>
                  <option value="median">median</option>
                  <option value="none">none</option>
                </select>
              </div>
              <div className="flex items-center justify-between gap-3">
                <span className="text-xs font-semibold text-slate-300">Contrast Enhancement:</span>
                <select
                  value={enhancement}
                  onChange={(e) => setEnhancement(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-cyan-300 font-mono"
                >
                  <option value="clahe">clahe (default)</option>
                  <option value="hist_eq">hist_eq</option>
                  <option value="none">none</option>
                </select>
              </div>
            </div>

            {/* Drag & Drop Upload Zone */}
            <div
              onDrop={handleDrop}
              onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={() => setIsDragging(false)}
              onClick={() => fileInputRef.current?.click()}
              className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-10 text-center transition-all duration-200 ${
                isDragging
                  ? 'border-cyan-400 bg-cyan-950/30 scale-[1.01]'
                  : 'border-slate-700/80 bg-slate-900/60 hover:border-cyan-500 hover:bg-slate-900/90'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*,.dcm,.dicom"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                }}
                className="hidden"
              />
              <div className="flex flex-col items-center justify-center space-y-4">
                <div className="w-16 h-16 rounded-2xl bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center shadow-xl shadow-cyan-950/40">
                  <Upload className="w-8 h-8 text-cyan-400" />
                </div>
                <div className="space-y-1">
                  <p className="text-base font-semibold text-white">
                    Drag &amp; drop your chest X-ray here, or{' '}
                    <span className="text-cyan-400 underline underline-offset-4 font-bold">browse file</span>
                  </p>
                  <p className="text-xs text-slate-400">
                    Supports PNG, JPG, JPEG, and DICOM (.dcm / .dicom) scans
                  </p>
                </div>
              </div>
            </div>

            {/* Unseen Test Cohort Selector */}
            <div className="space-y-4 pt-4 border-t border-slate-800/80">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-slate-900/90 border border-slate-800 p-4 rounded-2xl shadow-xl">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center text-cyan-400 shrink-0">
                    <Stethoscope className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <span>Unseen Test Split Radiographs</span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono font-bold">
                        Zero Patient Leakage
                      </span>
                    </h3>
                    <p className="text-xs text-slate-400">
                      Click any held-out test scan below to run live inference with `best_model.pt`
                    </p>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 p-1.5 rounded-xl bg-slate-900/90 border border-slate-800">
                {CLASSES.map((tab) => {
                  const active = activeTab === tab;
                  return (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setActiveTab(tab)}
                      className={`flex-1 min-w-[120px] py-2 px-3 rounded-lg text-xs font-bold transition cursor-pointer ${
                        active
                          ? tab === 'Emphysema'
                            ? 'bg-sky-500/20 text-sky-300 border border-sky-500/50'
                            : tab === 'Pneumonia'
                            ? 'bg-amber-500/20 text-amber-300 border border-amber-500/50'
                            : tab === 'Fibrosis'
                            ? 'bg-rose-500/20 text-rose-300 border border-rose-500/50'
                            : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50'
                          : 'text-slate-400 hover:text-white hover:bg-slate-800/60 border border-transparent'
                      }`}
                    >
                      {tab} ({cohort[tab]?.length || 0})
                    </button>
                  );
                })}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                {(cohort[activeTab] || []).map((item) => (
                  <button
                    key={item.relativePath}
                    type="button"
                    onClick={() => runPredict({ relative_path: item.relativePath })}
                    className="group bg-slate-900/90 hover:bg-slate-800 border border-slate-800 hover:border-cyan-500/50 rounded-xl p-2 text-left transition cursor-pointer flex flex-col gap-2"
                  >
                    <div className="aspect-square w-full bg-black rounded-lg overflow-hidden border border-slate-800">
                      <img
                        src={item.thumbUrl}
                        alt={item.filename}
                        className="w-full h-full object-cover group-hover:scale-105 transition duration-300"
                        loading="lazy"
                      />
                    </div>
                    <div className="px-0.5">
                      <div className="text-[11px] font-mono text-slate-200 truncate">{item.filename}</div>
                      <div className="text-[10px] text-slate-500 font-mono truncate">{item.patientId}</div>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* 2. RESULTS SCREEN */}
        {result && !isAnalyzing && (
          <div className="space-y-6">
            {(() => {
              const theme = getDiseaseTheme(result.disease);
              return (
                <div className={`p-4 rounded-2xl border ${theme.borderColor} ${theme.bgColor} flex flex-wrap items-center justify-between gap-4 shadow-lg`}>
                  <div className="flex items-center gap-3">
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      {theme.icon}
                    </div>
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className={`text-base font-extrabold tracking-wide uppercase ${theme.textColor}`}>
                          {theme.badgeText}
                        </span>
                        <span className="text-xs px-2 py-0.5 rounded-full bg-slate-950 text-white font-mono font-bold border border-slate-700">
                          {(result.confidence * 100).toFixed(1)}% Confidence
                        </span>
                        <span className="text-[11px] px-2 py-0.5 rounded-full bg-slate-900 text-cyan-300 font-mono border border-slate-700">
                          {result.inferenceTimeMs} ms
                        </span>
                      </div>
                      <p className="text-xs text-slate-300 mt-0.5">
                        {result.disease === 'Normal'
                          ? 'Zero pathological opacity detected. Clear bilateral lung fields.'
                          : `Severity: ${result.severityGrade} Stage (${result.severityScore !== null ? (result.severityScore * 100).toFixed(0) + '% Involvement' : '0%'})`}
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setViewLayer(viewLayer === 'gradcamCls' ? 'preprocessed' : 'gradcamCls')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition cursor-pointer ${
                        viewLayer === 'gradcamCls' || viewLayer === 'gradcamSev'
                          ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                          : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                      }`}
                    >
                      <Eye className="w-3.5 h-3.5 text-cyan-400" />
                      {viewLayer === 'gradcamCls' ? 'Showing Grad-CAM' : 'Show Attention Heatmap'}
                    </button>

                    <button
                      type="button"
                      onClick={() => setResult(null)}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition cursor-pointer"
                    >
                      <RefreshCw className="w-3 h-3 text-cyan-400" />
                      New Upload
                    </button>
                  </div>
                </div>
              );
            })()}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Radiograph & Preprocessing / Grad-CAM Viewer */}
              <div className="lg:col-span-5 bg-slate-900/90 border border-slate-800 rounded-2xl p-4 flex flex-col items-center shadow-xl space-y-3">
                <div className="relative w-full aspect-square max-w-[390px] bg-black rounded-xl overflow-hidden border border-slate-800 shadow-2xl flex items-center justify-center">
                  <img
                    src={result.images[viewLayer]}
                    alt={viewLayer}
                    className="w-full h-full object-contain"
                  />
                  <div className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/80 text-[10px] font-mono text-slate-300 border border-white/10">
                    {result.meta?.format || 'IMAGE'} • 224×224
                  </div>
                  <div className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-cyan-950/90 text-[10px] font-mono text-cyan-300 border border-cyan-800/60">
                    {viewLayer === 'gradcamCls'
                      ? 'Grad-CAM (Classification)'
                      : viewLayer === 'gradcamSev'
                      ? 'Grad-CAM (Severity Head)'
                      : viewLayer === 'preprocessed'
                      ? `${denoiser} + ${enhancement.toUpperCase()}`
                      : viewLayer === 'denoised'
                      ? `Denoised (${denoiser})`
                      : 'Resized Original'}
                  </div>
                </div>

                {/* Layer Switcher Pills */}
                <div className="w-full flex flex-wrap gap-1.5 justify-center">
                  {(
                    [
                      ['gradcamCls', 'Grad-CAM (Cls)'],
                      ['gradcamSev', 'Grad-CAM (Sev)'],
                      ['preprocessed', 'CLAHE Final'],
                      ['denoised', 'Denoised'],
                      ['original', 'Original'],
                    ] as [ViewLayer, string][]
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setViewLayer(key)}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-mono transition cursor-pointer border ${
                        viewLayer === key
                          ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50 font-bold'
                          : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-white'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center justify-between w-full px-1 text-[11px] text-slate-400">
                  <span className="font-mono truncate max-w-[200px]">{result.fileName}</span>
                  <span className="text-cyan-400/80 font-mono">DenseNet121 + Dual Attention</span>
                </div>
              </div>

              {/* Right Column: Disease & Severity Cards */}
              <div className="lg:col-span-7 space-y-5">
                {/* 1. Primary Predicted Disease Card */}
                <div className="bg-slate-900/90 border border-slate-800 rounded-2xl p-6 relative overflow-hidden shadow-xl">
                  <div className={`absolute top-0 left-0 right-0 h-1.5 ${getDiseaseTheme(result.disease).accentBar}`} />

                  <div className="flex items-start justify-between gap-4 mb-4">
                    <div>
                      <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 font-mono">
                        1. Predicted Disease Class
                      </span>
                      <h2 className="text-3xl font-extrabold text-white tracking-tight mt-1">
                        {result.disease}
                      </h2>
                    </div>
                    <div className="text-right">
                      <span className="text-[11px] font-mono uppercase text-slate-400">Classification Confidence</span>
                      <div className={`text-3xl font-black font-mono ${getDiseaseTheme(result.disease).textColor}`}>
                        {(result.confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>

                  <div className="mt-4 pt-4 border-t border-slate-800 space-y-2.5">
                    <div className="flex items-center justify-between text-[11px] font-semibold uppercase text-slate-400">
                      <span>Multi-Class Posterior Probabilities:</span>
                      <span className="font-normal normal-case text-slate-500">Softmax Normalized</span>
                    </div>

                    {Object.entries(result.posteriorProbabilities).map(([cls, prob]) => {
                      const isPred = cls === result.disease;
                      const barCol =
                        cls === 'Normal'
                          ? 'bg-emerald-400'
                          : cls === 'Pneumonia'
                          ? 'bg-amber-400'
                          : cls === 'Fibrosis'
                          ? 'bg-rose-400'
                          : 'bg-sky-400';
                      return (
                        <div key={cls} className="space-y-1">
                          <div className="flex justify-between text-xs font-mono">
                            <span className={isPred ? 'text-white font-bold flex items-center gap-1.5' : 'text-slate-400'}>
                              {cls}
                              {isPred && (
                                <span className="text-[10px] px-1.5 py-0.2 rounded bg-cyan-500/20 text-cyan-300 font-normal">
                                  Predicted
                                </span>
                              )}
                            </span>
                            <span className={isPred ? 'text-cyan-400 font-bold' : 'text-slate-500'}>
                              {(prob * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all duration-500 ${isPred ? barCol : 'bg-slate-700'}`}
                              style={{ width: `${Math.min(100, Math.max(3, prob * 100))}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-[11px] text-slate-400 font-mono">
                    <span className="flex items-center gap-1.5 text-emerald-400 font-semibold">
                      <ShieldCheck className="w-3.5 h-3.5" />
                      Powered by PROJECT/outputs/training/best_model.pt
                    </span>
                    <span>Post-Attention Grad-CAM</span>
                  </div>
                </div>

                {/* 2. DISEASE SEVERITY EVALUATION CARD */}
                <div className="bg-slate-900/90 border border-slate-800 rounded-2xl p-6 shadow-xl">
                  <div className="flex items-start justify-between gap-4 mb-4">
                    <div>
                      <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 font-mono">
                        2. Disease Severity Evaluation
                      </span>
                      <div className="flex items-center gap-2.5 mt-1">
                        <span
                          className={`text-2xl font-black tracking-tight ${
                            result.severityGrade === 'None'
                              ? 'text-emerald-400'
                              : result.severityGrade === 'Mild'
                              ? 'text-sky-400'
                              : result.severityGrade === 'Moderate'
                              ? 'text-amber-400'
                              : 'text-rose-400'
                          }`}
                        >
                          {result.severityGrade === 'None' ? 'None (Healthy Baseline)' : `${result.severityGrade} Severity`}
                        </span>

                        <span
                          className={`px-2 py-0.5 rounded text-xs font-bold font-mono uppercase border ${
                            result.severityGrade === 'None'
                              ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                              : result.severityGrade === 'Mild'
                              ? 'bg-sky-500/15 text-sky-400 border-sky-500/30'
                              : result.severityGrade === 'Moderate'
                              ? 'bg-amber-500/15 text-amber-400 border-amber-500/30'
                              : 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                          }`}
                        >
                          {result.severityGrade === 'None'
                            ? 'Grade 0'
                            : result.severityGrade === 'Mild'
                            ? 'Grade 1'
                            : result.severityGrade === 'Moderate'
                            ? 'Grade 2'
                            : 'Grade 3'}
                        </span>
                      </div>
                    </div>

                    <div className="text-right">
                      <span className="text-[11px] font-mono uppercase text-slate-400">Radiographic Burden</span>
                      <div className="text-2xl font-black text-white font-mono">
                        {result.severityScore !== null ? result.severityScore.toFixed(2) : '0.00'}{' '}
                        <span className="text-xs text-slate-400 font-normal">/ 1.00</span>
                      </div>
                      <span className="text-[10px] text-cyan-400 font-mono font-bold">
                        {result.severityScore !== null ? `${(result.severityScore * 100).toFixed(0)}% Burden` : '0% (Normal Baseline)'}
                      </span>
                    </div>
                  </div>

                  {/* Continuous Severity Calibration */}
                  {result.disease !== 'Normal' && (
                    <div className="mb-4 p-3 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400 font-mono flex items-center gap-1.5">
                          <Sliders className="w-3 h-3 text-cyan-400" />
                          Continuous Severity Head Calibration
                        </span>
                        <span className="text-[10px] text-slate-500 font-mono">Masked Smooth L1 Loss</span>
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        {(['Mild', 'Moderate', 'Severe'] as const).map((grade) => (
                          <div
                            key={grade}
                            className={`px-2.5 py-1.5 rounded-lg text-xs font-bold border flex flex-col items-center gap-0.5 ${
                              result.severityGrade === grade
                                ? grade === 'Mild'
                                  ? 'bg-sky-500/20 text-sky-300 border-sky-500/60 shadow-md shadow-sky-950'
                                  : grade === 'Moderate'
                                  ? 'bg-amber-500/20 text-amber-300 border-amber-500/60 shadow-md shadow-amber-950'
                                  : 'bg-rose-500/20 text-rose-300 border-rose-500/60 shadow-md shadow-rose-950'
                                : 'bg-slate-900/60 text-slate-500 border-slate-800/80 opacity-60'
                            }`}
                          >
                            <span className="flex items-center gap-1">
                              {grade}
                              {result.severityGrade === grade && (
                                <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse" />
                              )}
                            </span>
                            <span className="text-[10px] opacity-75 font-mono">
                              {grade === 'Mild' ? '[0.01 – 0.35]' : grade === 'Moderate' ? '[0.35 – 0.70]' : '[0.70 – 1.00]'}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Visual 3-Stage Continuous Severity Bar */}
                  <div className="space-y-1.5 my-3">
                    <div className="flex justify-between text-[11px] font-mono text-slate-400">
                      <span className="text-sky-400">Mild [0.00 - 0.35]</span>
                      <span className="text-amber-400">Moderate [0.35 - 0.70]</span>
                      <span className="text-rose-400">Severe [0.70 - 1.00]</span>
                    </div>

                    <div className="relative h-4 w-full bg-slate-800 rounded-full overflow-hidden p-0.5 shadow-inner">
                      <div className="h-full w-full rounded-full bg-gradient-to-r from-sky-500 via-amber-500 to-rose-500 opacity-85" />
                      <div
                        className="absolute top-0 bottom-0 w-3.5 bg-white rounded-full shadow-xl border-2 border-slate-950 transform -translate-x-1/2 transition-all duration-700"
                        style={{
                          left: `${result.severityScore !== null ? Math.max(3, Math.min(97, result.severityScore * 100)) : 2}%`,
                        }}
                      />
                    </div>
                  </div>

                  {/* Pathological Biomarker Breakdown */}
                  {result.diseaseFeatures && result.diseaseFeatures.length > 0 && (
                    <div className="mt-4 pt-3 border-t border-slate-800 space-y-2">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 font-mono block">
                        Pathological Biomarker Breakdown:
                      </span>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        {result.diseaseFeatures.map((feat, idx) => (
                          <div key={idx} className="p-2.5 rounded-lg bg-slate-950/70 border border-slate-800/80 space-y-1">
                            <div className="flex justify-between text-[11px] font-mono">
                              <span className="text-slate-300 truncate">{feat.label}</span>
                              <span className="text-cyan-400 font-bold">{(feat.value * 100).toFixed(0)}%</span>
                            </div>
                            <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                              <div
                                className="h-full bg-cyan-400 rounded-full transition-all duration-500"
                                style={{ width: `${feat.value * 100}%` }}
                              />
                            </div>
                            <p className="text-[10px] text-slate-500 truncate">{feat.description}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Clinical Findings & Affected Lung Zones */}
                  <div className="mt-4 pt-4 border-t border-slate-800 space-y-3">
                    <div>
                      <span className="text-xs font-semibold text-slate-300 block mb-1">
                        Radiological Findings &amp; Pathology Description:
                      </span>
                      <p className="text-xs text-slate-300 leading-relaxed bg-slate-950/80 p-3.5 rounded-xl border border-slate-800">
                        {result.clinicalSummary}
                      </p>
                    </div>

                    {result.affectedZones && result.affectedZones.length > 0 && (
                      <div>
                        <span className="text-xs font-semibold text-slate-300 block mb-1.5">
                          Affected Anatomical Lung Zones:
                        </span>
                        <div className="flex flex-wrap gap-1.5">
                          {result.affectedZones.map((zone, idx) => (
                            <span
                              key={idx}
                              className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-slate-800 text-slate-300 border border-slate-700"
                            >
                              {zone}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/60 bg-slate-950 py-4 text-center text-xs text-slate-500">
        <div className="max-w-6xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <HeartPulse className="w-3.5 h-3.5 text-cyan-400" />
            <span className="font-semibold text-slate-400">PROJECT — Multihead Dual-Attention CXR</span>
            <span>• DenseNet121 + Spatial &amp; Channel Attention</span>
          </div>
          <div className="flex items-center gap-4">
            <button onClick={() => setIsGraphsOpen(true)} className="text-[11px] text-cyan-400 hover:text-cyan-300 cursor-pointer">
              View All Showcase Graphs
            </button>
          </div>
        </div>
      </footer>

      {/* Performance & All Showcase Graphs Modal */}
      {isGraphsOpen && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-2xl max-w-6xl w-full max-h-[90vh] flex flex-col shadow-2xl">
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <BarChart3 className="w-5 h-5 text-cyan-400" />
                <div>
                  <h3 className="text-base font-bold text-white">Model Performance, Optuna HPA &amp; Showcase Graphs</h3>
                  <p className="text-xs text-slate-400">Generated strictly from your Colab training &amp; evaluation outputs</p>
                </div>
              </div>
              <button onClick={() => setIsGraphsOpen(false)} className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer">
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="p-6 overflow-y-auto space-y-6">
              {evalMetrics && (
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                  {[
                    ['Test Accuracy', `${(evalMetrics.accuracy * 100).toFixed(2)}%`],
                    ['Macro Precision', `${(evalMetrics.precision_macro * 100).toFixed(2)}%`],
                    ['Macro Recall', `${(evalMetrics.recall_macro * 100).toFixed(2)}%`],
                    ['Macro F1', evalMetrics.f1_macro.toFixed(4)],
                    ['Macro ROC-AUC', evalMetrics.roc_auc_ovr_macro?.toFixed(4) ?? 'N/A'],
                  ].map(([k, v]) => (
                    <div key={k} className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                      <div className="text-[11px] text-slate-400 font-mono">{k}</div>
                      <div className="text-xl font-extrabold text-cyan-300 font-mono mt-0.5">{v}</div>
                    </div>
                  ))}
                </div>
              )}

              {overview?.comparison && overview.comparison.length > 0 && (
                <div className="overflow-x-auto bg-slate-950 border border-slate-800 rounded-xl p-4">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 mb-3">
                    4-Way Attention Ablation Table (Unseen Test Split)
                  </h4>
                  <table className="w-full text-xs text-left font-mono">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800">
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 px-2">Best Ep</th>
                        <th className="py-2 px-2">Test Acc</th>
                        <th className="py-2 px-2">Precision</th>
                        <th className="py-2 px-2">Recall</th>
                        <th className="py-2 px-2">Macro F1</th>
                        <th className="py-2 px-2">ROC-AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {overview.comparison.map((row: any) => (
                        <tr key={row.attention_type} className="border-b border-slate-800/60 text-slate-200">
                          <td className="py-2 pr-3 font-sans font-semibold">{row.model}</td>
                          <td className="py-2 px-2">{row.best_epoch}</td>
                          <td className="py-2 px-2 text-cyan-300">{Number(row.test_accuracy).toFixed(4)}</td>
                          <td className="py-2 px-2">{Number(row.test_precision_macro).toFixed(4)}</td>
                          <td className="py-2 px-2">{Number(row.test_recall_macro).toFixed(4)}</td>
                          <td className="py-2 px-2 text-emerald-300">{Number(row.test_f1_macro).toFixed(4)}</td>
                          <td className="py-2 px-2">{Number(row.test_roc_auc).toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {[...(overview?.showcaseGraphs || []), ...(overview?.coreFigures || [])].map((g) => (
                  <div
                    key={g.url}
                    onClick={() => setZoomImg(g)}
                    className="bg-slate-950 border border-slate-800 hover:border-cyan-500/60 rounded-xl p-3 cursor-pointer transition space-y-2"
                  >
                    <div className="text-xs font-semibold text-slate-200 flex items-center justify-between">
                      <span>{g.name}</span>
                      <span className="text-[10px] text-cyan-400 font-mono">Click to zoom</span>
                    </div>
                    <img src={g.url} alt={g.name} className="w-full rounded-lg bg-white" loading="lazy" />
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Zoom Lightbox */}
      {zoomImg && (
        <div
          className="fixed inset-0 z-[60] bg-black/90 flex items-center justify-center p-6"
          onClick={() => setZoomImg(null)}
        >
          <div className="max-w-6xl w-full bg-slate-900 border border-slate-700 rounded-2xl p-4 space-y-3" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-bold text-white">{zoomImg.name}</h4>
              <button onClick={() => setZoomImg(null)} className="text-slate-400 hover:text-white cursor-pointer">
                <X className="w-5 h-5" />
              </button>
            </div>
            <img src={zoomImg.url} alt={zoomImg.name} className="w-full max-h-[80vh] object-contain rounded-lg bg-white" />
          </div>
        </div>
      )}

      {/* Methodology Modal */}
      {isArchOpen && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-2xl max-w-2xl w-full p-6 space-y-4 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <Layers className="w-5 h-5 text-cyan-400" />
                <h3 className="text-base font-bold text-white">Proposed Methodology (PROJECT Pipeline)</h3>
              </div>
              <button onClick={() => setIsArchOpen(false)} className="text-slate-400 hover:text-white cursor-pointer">
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="space-y-3 text-xs text-slate-300 leading-relaxed">
              <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 font-mono text-cyan-300">
                INPUT (DICOM / PNG / JPG) → PREPROCESSING (224×224 Resize, Bilateral Denoise, CLAHE, ImageNet Norm) → DENSENET121 BACKBONE → SPATIAL &amp; CHANNEL ATTENTION (DUAL-HEAD) → CLASSIFICATION HEAD + SEVERITY REGRESSION HEAD → OPTUNA HPA → UNSEEN TEST EVALUATION + GRAD-CAM
              </div>
              <p>
                <strong>1. Dataset Integrity:</strong> 4,953 deduplicated scans across 3,479 unique patients with 0 patient leakage across Train (70%), Val (15%), and Test (15%).
              </p>
              <p>
                <strong>2. Dual Attention Fusion:</strong> Parallel residual fusion combining AvgPool+MaxPool Channel Attention and 7×7 Spatial Attention on DenseNet121&apos;s 1024-channel feature maps.
              </p>
              <p>
                <strong>3. Hyperparameter Optimization:</strong> Tuned on validation split via Optuna (`AdamW`, `lr=4.5e-4`, `batch_size=64`, `dropout=0.4`) without touching the unseen test set.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

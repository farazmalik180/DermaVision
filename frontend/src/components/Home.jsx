import React, { useState, useRef, useEffect } from 'react';
import {
  Upload,
  Image as ImageIcon,
  Camera,
  AlertCircle,
  Sparkles,
  Database,
  ExternalLink,
  Loader2
} from 'lucide-react';
import { HF_BENCHMARK_MANIFEST_URL, FALLBACK_BENCHMARK_SAMPLES } from '../browserInference';

export default function Home({ onUpload, onError }) {
  const [isDragActive, setIsDragActive] = useState(false);
  const [samples, setSamples] = useState(FALLBACK_BENCHMARK_SAMPLES);
  const [loadingSampleId, setLoadingSampleId] = useState(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    fetch(HF_BENCHMARK_MANIFEST_URL)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.samples && data.samples.length > 0) {
          setSamples(data.samples);
        }
      })
      .catch(() => {});
  }, []);

  const processFile = (file) => {
    if (!file) return;

    const allowedTypes = ['image/jpeg', 'image/png', 'image/jpg'];
    if (!allowedTypes.includes(file.type)) {
      onError('Unsupported file format. Please upload a high-quality JPEG or PNG image.');
      return;
    }

    onUpload(file);
  };

  const handleLoadBenchmarkSample = async (sample) => {
    setLoadingSampleId(sample.sample_id);
    try {
      const resp = await fetch(sample.image_url, { mode: 'cors' });
      if (!resp.ok) throw new Error(`Failed to fetch sample from Hugging Face Datasets Hub (${resp.status})`);
      const blob = await resp.blob();
      const file = new File([blob], `${sample.sample_id}.jpg`, { type: 'image/jpeg' });
      onUpload(file);
    } catch (err) {
      onError(err.message || 'Could not load benchmark sample from Hugging Face Hub.');
    } finally {
      setLoadingSampleId(null);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragActive(true);
  };

  const handleDragLeave = () => {
    setIsDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const triggerFileSelect = () => {
    fileInputRef.current.click();
  };

  return (
    <div className="max-w-2xl mx-auto px-4 py-6">
      {/* Visual Header */}
      <div className="text-center mb-8">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 bg-teal-50 border border-teal-100 rounded-full text-teal-700 text-xs font-semibold mb-3">
          <Sparkles className="h-3 w-3" />
          Powered by Deep Learning AI • Hugging Face + AWS Cloud MLOps
        </div>
        <h1 className="text-3xl md:text-4xl font-extrabold text-slate-800 tracking-tight">
          DermaVision
        </h1>
        <p className="text-slate-500 mt-2 text-base md:text-lg">
          Early detection saves lives. Analysing lesion morphology with precision.
        </p>
      </div>

      {/* Upload Drag & Drop Area */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={triggerFileSelect}
        className={`relative border-2 border-dashed rounded-2xl p-8 md:p-10 text-center cursor-pointer transition-all duration-300 flex flex-col items-center justify-center min-h-[260px] ${
          isDragActive
            ? 'border-teal-500 bg-teal-50/50 scale-[1.01] shadow-lg shadow-teal-500/5'
            : 'border-slate-200 bg-white hover:border-teal-400 hover:shadow-md hover:shadow-slate-100'
        }`}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          accept=".jpg,.jpeg,.png"
          className="hidden"
        />

        <div className="h-14 w-14 rounded-full bg-teal-50 border border-teal-100 flex items-center justify-center text-teal-600 mb-4 transition duration-300 group-hover:scale-105">
          <Upload className="h-6 w-6" />
        </div>

        <h3 className="font-bold text-slate-700 text-lg md:text-xl">
          Upload Dermoscopy Photo
        </h3>

        <p className="text-slate-400 text-sm mt-2 max-w-sm leading-relaxed">
          Drag and drop your image file here, or <span className="text-teal-600 font-semibold underline decoration-2">browse files</span> from your device.
        </p>

        <div className="flex gap-4 mt-5 text-xs text-slate-500 font-semibold">
          <span className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-50 rounded-lg">
            <ImageIcon className="h-3.5 w-3.5 text-slate-400" /> JPG / PNG
          </span>
          <span className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-50 rounded-lg">
            <Camera className="h-3.5 w-3.5 text-slate-400" /> Close-up
          </span>
        </div>
      </div>

      {/* 1-Click Hugging Face Datasets Clinical Benchmark Gallery */}
      <div className="mt-6 bg-white border border-slate-100 rounded-2xl p-5 shadow-xs space-y-3.5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h4 className="font-bold text-slate-800 text-sm flex items-center gap-2">
              <Database className="h-4 w-4 text-teal-600" />
              1-Click Clinical Benchmark Samples (Hugging Face Datasets Hub)
            </h4>
            <p className="text-xs text-slate-500 mt-0.5">
              Don't have a dermoscopy photo handy? Click any curated HAM10000 clinical sample streamed live from our Hugging Face Dataset:
            </p>
          </div>
          <a
            href="https://huggingface.co/datasets/MF180/DermaVision-HAM10000-Benchmark"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-bold text-teal-600 hover:text-teal-700 hover:underline shrink-0"
          >
            HF Dataset Card <ExternalLink className="h-3 w-3" />
          </a>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {samples.slice(0, 4).map((sample) => {
            const isHigh = sample.risk_level === 'High';
            const isMod = sample.risk_level === 'Moderate';
            const isThisLoading = loadingSampleId === sample.sample_id;

            return (
              <button
                key={sample.sample_id}
                type="button"
                disabled={Boolean(loadingSampleId)}
                onClick={() => handleLoadBenchmarkSample(sample)}
                className="group text-left border border-slate-100 hover:border-teal-400 rounded-xl p-2 bg-slate-50/50 hover:bg-white transition cursor-pointer flex flex-col gap-1.5 relative overflow-hidden"
              >
                <div className="aspect-video w-full rounded-lg bg-slate-100 overflow-hidden relative">
                  <img
                    src={sample.image_url}
                    alt={sample.class_name}
                    crossOrigin="anonymous"
                    className="w-full h-full object-cover group-hover:scale-105 transition duration-300"
                  />
                  {isThisLoading && (
                    <div className="absolute inset-0 bg-slate-900/50 flex items-center justify-center text-white">
                      <Loader2 className="h-4 w-4 animate-spin" />
                    </div>
                  )}
                </div>
                <div className="min-w-0">
                  <div className="font-bold text-xs text-slate-800 truncate">
                    {sample.class_name}
                  </div>
                  <div className="flex items-center justify-between mt-0.5">
                    <span
                      className={`text-[10px] font-bold px-1.5 py-0.2 rounded ${
                        isHigh
                          ? 'bg-red-50 text-red-700'
                          : isMod
                          ? 'bg-amber-50 text-amber-700'
                          : 'bg-emerald-50 text-emerald-700'
                      }`}
                    >
                      {sample.risk_level} Risk
                    </span>
                    <span className="text-[10px] font-mono text-slate-400">
                      {sample.sample_id}
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Guidelines Card */}
      <div className="mt-6 bg-slate-50/50 border border-slate-100 rounded-2xl p-5">
        <h4 className="font-bold text-slate-700 text-sm flex items-center gap-2 mb-3">
          <AlertCircle className="h-4.5 w-4.5 text-teal-600" />
          For best results:
        </h4>
        <ul className="text-xs text-slate-500 space-y-2 leading-relaxed list-disc list-inside">
          <li>Ensure the skin lesion is in the center of the frame.</li>
          <li>Ensure the camera lens is clean and focused (not blurry).</li>
          <li>Use adequate, natural light or macro-flash without glare/reflection.</li>
          <li>Avoid photos with heavy skin markings, hair blocks, or marker ink borders.</li>
        </ul>
      </div>
    </div>
  );
}

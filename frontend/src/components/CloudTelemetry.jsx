import React, { useState, useEffect } from 'react';
import {
  Activity,
  Cloud,
  Database,
  ShieldCheck,
  AlertTriangle,
  RefreshCw,
  Cpu,
  Clock,
  BarChart3,
  Lock
} from 'lucide-react';
import { AWS_CLOUD_URL } from '../browserInference';

export default function CloudTelemetry() {
  const [telemetry, setTelemetry] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchTelemetry = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch(`${AWS_CLOUD_URL}/api/telemetry`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      setTelemetry(data);
    } catch (err) {
      setError(err.message || 'Failed to connect to AWS Lambda telemetry service.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchTelemetry();
  }, []);

  return (
    <div className="max-w-5xl mx-auto px-2 py-4 space-y-6">
      {/* Header Banner */}
      <div className="bg-white rounded-2xl border border-slate-100 shadow-sm p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-teal-50 border border-teal-100 text-teal-700 text-xs font-bold">
            <Cloud className="h-3.5 w-3.5" />
            AWS Always-Free Stack ($0.00/mo) • us-east-1
          </div>
          <h1 className="text-2xl md:text-3xl font-extrabold text-slate-800 tracking-tight">
            Cloud MLOps Telemetry & Concept Drift Monitor
          </h1>
          <p className="text-slate-500 text-sm">
            Real-time edge inference observability, HAM10000 population distribution drift tracking, and AWS CloudWatch custom metrics.
          </p>
        </div>

        <button
          onClick={fetchTelemetry}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold rounded-xl transition cursor-pointer self-start md:self-auto"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh Live Metrics
        </button>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl p-4 text-sm">
          <strong>AWS Telemetry Connection Error:</strong> {error}
        </div>
      )}

      {telemetry && (
        <>
          {/* KPI Metric Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-100 rounded-2xl p-5 shadow-sm">
              <div className="flex items-center justify-between text-slate-400 text-xs font-bold uppercase">
                <span>Total Cloud Scans</span>
                <Activity className="h-4 w-4 text-teal-600" />
              </div>
              <div className="text-3xl font-extrabold text-slate-800 mt-2">
                {telemetry.total_scans}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                Persisted in DynamoDB <code className="text-teal-700 font-semibold">DermaVisionStore</code>
              </div>
            </div>

            <div className="bg-white border border-slate-100 rounded-2xl p-5 shadow-sm">
              <div className="flex items-center justify-between text-slate-400 text-xs font-bold uppercase">
                <span>Avg Edge Latency</span>
                <Clock className="h-4 w-4 text-blue-600" />
              </div>
              <div className="text-3xl font-extrabold text-slate-800 mt-2">
                {telemetry.avg_latency_ms} <span className="text-base font-semibold text-slate-400">ms</span>
              </div>
              <div className="text-xs text-slate-500 mt-1">
                ONNX Runtime Web + CloudWatch metric
              </div>
            </div>

            <div className="bg-white border border-slate-100 rounded-2xl p-5 shadow-sm">
              <div className="flex items-center justify-between text-slate-400 text-xs font-bold uppercase">
                <span>High-Risk Flag Rate</span>
                <AlertTriangle className="h-4 w-4 text-rose-600" />
              </div>
              <div className="text-3xl font-extrabold text-rose-600 mt-2">
                {telemetry.total_scans > 0
                  ? `${((telemetry.high_risk_scans / telemetry.total_scans) * 100).toFixed(1)}%`
                  : '0.0%'}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                {telemetry.high_risk_scans} high-risk lesions flagged (20% Melanoma threshold)
              </div>
            </div>

            <div className="bg-white border border-slate-100 rounded-2xl p-5 shadow-sm">
              <div className="flex items-center justify-between text-slate-400 text-xs font-bold uppercase">
                <span>Mean Confidence</span>
                <ShieldCheck className="h-4 w-4 text-emerald-600" />
              </div>
              <div className="text-3xl font-extrabold text-slate-800 mt-2">
                {telemetry.avg_confidence_pct}%
              </div>
              <div className="text-xs text-slate-500 mt-1">
                TV Drift Score: <strong className="text-slate-700">{telemetry.tv_drift_score}%</strong>
              </div>
            </div>
          </div>

          {/* Concept Drift Comparison: Live Production vs HAM10000 Training Distribution */}
          <div className="bg-white border border-slate-100 rounded-2xl p-6 shadow-sm space-y-5">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-2 border-b border-slate-100 pb-4">
              <div>
                <h2 className="text-lg font-bold text-slate-800 flex items-center gap-2">
                  <BarChart3 className="h-5 w-5 text-teal-600" />
                  Production Prediction Drift vs. HAM10000 Training Baseline
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Monitors distribution shift between the 10,015-image HAM10000 clinical baseline and live inference traffic.
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-50 text-emerald-700 border border-emerald-200 self-start md:self-auto">
                <ShieldCheck className="h-3.5 w-3.5" />
                {telemetry.drift_status}
              </span>
            </div>

            <div className="space-y-3">
              {telemetry.drift_comparison?.map((item) => {
                const deltaPositive = item.delta_pct > 0;
                return (
                  <div key={item.class_name} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-slate-700">
                        {item.class_name}{' '}
                        <span className="text-slate-400 font-normal">({item.count} scans)</span>
                      </span>
                      <div className="flex items-center gap-3">
                        <span className="text-slate-500">
                          HAM10000 Baseline: <strong>{item.baseline_pct}%</strong>
                        </span>
                        <span className="text-slate-800 font-bold">
                          Live: {item.live_pct}%
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded font-mono text-[11px] font-bold ${
                            Math.abs(item.delta_pct) > 15
                              ? 'bg-amber-50 text-amber-700'
                              : 'bg-slate-100 text-slate-600'
                          }`}
                        >
                          {deltaPositive ? `+${item.delta_pct}%` : `${item.delta_pct}%`}
                        </span>
                      </div>
                    </div>

                    <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden flex">
                      <div
                        className="bg-teal-600 h-full rounded-full transition-all duration-500"
                        style={{ width: `${Math.min(100, Math.max(2, item.live_pct))}%` }}
                        title={`Live: ${item.live_pct}%`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Two-Column Bottom Row: Recent DynamoDB Telemetry Stream & AWS Architecture Specs */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 bg-white border border-slate-100 rounded-2xl p-6 shadow-sm space-y-4">
              <h3 className="text-base font-bold text-slate-800 flex items-center gap-2">
                <Database className="h-4.5 w-4.5 text-teal-600" />
                Live DynamoDB Inference Stream (Last 10 Scans)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-100 text-slate-400 uppercase">
                      <th className="py-2 pr-3">Lesion Class</th>
                      <th className="py-2 px-3">Risk</th>
                      <th className="py-2 px-3">Confidence</th>
                      <th className="py-2 px-3">Latency</th>
                      <th className="py-2 pl-3">Blur Var.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-50 text-slate-700">
                    {telemetry.recent_events?.map((ev, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/70">
                        <td className="py-2.5 pr-3 font-semibold text-slate-800">{ev.label}</td>
                        <td className="py-2.5 px-3">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                              ev.risk_level === 'High'
                                ? 'bg-red-50 text-red-700 border border-red-200'
                                : ev.risk_level === 'Moderate'
                                ? 'bg-amber-50 text-amber-700 border border-amber-200'
                                : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                            }`}
                          >
                            {ev.risk_level}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 font-mono font-semibold">
                          {(Number(ev.confidence) * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono text-slate-500">{ev.latency_ms} ms</td>
                        <td className="py-2.5 pl-3 font-mono text-slate-500">{ev.blur_variance}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-slate-900 text-slate-100 rounded-2xl p-6 shadow-sm space-y-4">
              <div className="flex items-center gap-2 text-teal-400 text-xs font-bold uppercase tracking-wider">
                <Cpu className="h-4 w-4" />
                AWS Serverless Architecture
              </div>
              <h3 className="text-lg font-bold text-white">
                Zero-Cost Cloud Stack
              </h3>
              <ul className="space-y-3 text-xs text-slate-300 leading-relaxed">
                <li className="flex items-start gap-2">
                  <span className="text-teal-400 font-bold">•</span>
                  <span>
                    <strong className="text-white">AWS Lambda Function URL:</strong> Python 3.12 serverless API with native HTTPS CORS (1M free requests/mo).
                  </span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="text-teal-400 font-bold">•</span>
                  <span>
                    <strong className="text-white">Amazon DynamoDB:</strong> Single-table design (<code className="text-teal-300">DermaVisionStore</code>) provisioned at 5 RCU / 5 WCU (25 GB Always-Free) with 30-day TTL.
                  </span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="text-teal-400 font-bold">•</span>
                  <span>
                    <strong className="text-white">AWS SSM Parameter Store:</strong> SecureString storage for <code className="text-teal-300">/dermavision/prod/groq_api_key</code> + sliding-window IP rate limiter.
                  </span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="text-teal-400 font-bold">•</span>
                  <span>
                    <strong className="text-white">Amazon CloudWatch:</strong> Custom zero-dimension metrics under <code className="text-teal-300">DermaVision/MLOps</code>.
                  </span>
                </li>
              </ul>
              <div className="pt-2 border-t border-slate-800 flex items-center gap-2 text-[11px] text-teal-300 font-semibold">
                <Lock className="h-3.5 w-3.5" />
                Zero PHI Stored • HIPAA-Safe Telemetry
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

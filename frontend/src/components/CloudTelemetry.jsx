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
  Lock,
  GitBranch,
  BellRing,
  CheckCircle2,
  XCircle,
  Clock3
} from 'lucide-react';
import { AWS_CLOUD_URL } from '../browserInference';

export default function CloudTelemetry() {
  const [telemetry, setTelemetry] = useState(null);
  const [registry, setRegistry] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [snsEmail, setSnsEmail] = useState('');
  const [snsSubscribeMsg, setSnsSubscribeMsg] = useState('');

  const fetchAllCloudData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [telResp, regResp] = await Promise.all([
        fetch(`${AWS_CLOUD_URL}/api/telemetry`),
        fetch(`${AWS_CLOUD_URL}/api/model-registry`)
      ]);
      if (!telResp.ok) throw new Error(`Telemetry HTTP ${telResp.status}`);
      const telData = await telResp.json();
      setTelemetry(telData);

      if (regResp.ok) {
        const regData = await regResp.json();
        setRegistry(regData);
      }
    } catch (err) {
      setError(err.message || 'Failed to connect to AWS Lambda telemetry service.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAllCloudData();
  }, []);

  const handleSubscribeSns = async (e) => {
    e.preventDefault();
    if (!snsEmail.trim()) return;
    setSnsSubscribeMsg('Subscribing via Amazon SNS...');
    try {
      const resp = await fetch(`${AWS_CLOUD_URL}/api/alerts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'subscribe', email: snsEmail.trim() })
      });
      const data = await resp.json();
      if (resp.ok) {
        setSnsSubscribeMsg(data.message || 'Check your inbox to confirm AWS SNS subscription.');
        setSnsEmail('');
      } else {
        setSnsSubscribeMsg(data.detail || 'Subscription failed.');
      }
    } catch {
      setSnsSubscribeMsg('Could not reach AWS SNS endpoint.');
    }
  };

  return (
    <div className="max-w-5xl mx-auto px-2 py-4 space-y-6">
      {/* Header Banner */}
      <div className="bg-white rounded-2xl border border-slate-100 shadow-sm p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-teal-50 border border-teal-100 text-teal-700 text-xs font-bold">
            <Cloud className="h-3.5 w-3.5" />
            AWS Always-Free Stack ($0.00/mo) • SageMaker Registry + DynamoDB + Polly + SNS + S3
          </div>
          <h1 className="text-2xl md:text-3xl font-extrabold text-slate-800 tracking-tight">
            AWS Cloud MLOps, SageMaker Model Registry & Drift Monitor
          </h1>
          <p className="text-slate-500 text-sm">
            Live model governance from Amazon SageMaker Model Registry, HAM10000 population drift tracking, and AWS CloudWatch custom metrics.
          </p>
        </div>

        <button
          onClick={fetchAllCloudData}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold rounded-xl transition cursor-pointer self-start md:self-auto"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh Live AWS State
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

          {/* Amazon SageMaker Model Registry & Version Lineage Table */}
          {registry && (
            <div className="bg-white border border-slate-100 rounded-2xl p-6 shadow-sm space-y-4">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-2 border-b border-slate-100 pb-4">
                <div>
                  <h2 className="text-lg font-bold text-slate-800 flex items-center gap-2">
                    <GitBranch className="h-5 w-5 text-teal-600" />
                    Amazon SageMaker Model Registry Lineage ({registry.group_name})
                  </h2>
                  <p className="text-xs text-slate-500 font-mono mt-0.5 break-all">
                    ARN: {registry.group_arn}
                  </p>
                </div>
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-teal-50 text-teal-700 border border-teal-200 self-start md:self-auto">
                  Active Production Package: v3 (Approved)
                </span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {registry.models?.map((m) => {
                  const isApproved = m.status === 'Approved';
                  const isRejected = m.status === 'Rejected';
                  return (
                    <div
                      key={m.version}
                      className={`rounded-xl border p-4 space-y-3 ${
                        isApproved
                          ? 'border-teal-500 bg-teal-50/30 shadow-xs'
                          : 'border-slate-200 bg-slate-50/40'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-extrabold text-sm text-slate-800">
                          Package Version v{m.version}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-bold ${
                            isApproved
                              ? 'bg-emerald-100 text-emerald-800'
                              : isRejected
                              ? 'bg-red-100 text-red-700'
                              : 'bg-amber-100 text-amber-800'
                          }`}
                        >
                          {isApproved ? (
                            <CheckCircle2 className="h-3 w-3" />
                          ) : isRejected ? (
                            <XCircle className="h-3 w-3" />
                          ) : (
                            <Clock3 className="h-3 w-3" />
                          )}
                          {m.status}
                        </span>
                      </div>

                      <p className="text-xs text-slate-600 font-medium leading-relaxed">
                        {m.description}
                      </p>

                      <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-200/60 text-xs">
                        <div>
                          <span className="text-slate-400 block text-[10px] uppercase font-bold">Val AUC-ROC</span>
                          <span className="font-mono font-bold text-slate-800">{m.metrics?.auc_roc}</span>
                        </div>
                        <div>
                          <span className="text-slate-400 block text-[10px] uppercase font-bold">Melanoma Sens.</span>
                          <span className="font-mono font-bold text-teal-700">
                            {(Number(m.metrics?.melanoma_sensitivity || 0) * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div>
                          <span className="text-slate-400 block text-[10px] uppercase font-bold">Specificity</span>
                          <span className="font-mono font-semibold text-slate-700">
                            {(Number(m.metrics?.macro_specificity || 0) * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div>
                          <span className="text-slate-400 block text-[10px] uppercase font-bold">Resolution</span>
                          <span className="font-mono text-[11px] text-slate-600 truncate block">
                            {m.metrics?.resolution}
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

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

          {/* Amazon SNS Clinical & MLOps Drift Alert Subscription Card */}
          <div className="bg-white border border-slate-100 rounded-2xl p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1">
              <h3 className="text-base font-bold text-slate-800 flex items-center gap-2">
                <BellRing className="h-4.5 w-4.5 text-rose-600" />
                Amazon SNS Clinical & MLOps Drift Alert Subscriptions
              </h3>
              <p className="text-xs text-slate-500">
                Subscribe to <code className="text-slate-700 font-semibold">arn:aws:sns:us-east-1:706999906997:DermaVisionClinicalAlerts</code> to receive real-time email alerts when High-Risk Melanoma or distribution drift is flagged.
              </p>
              {snsSubscribeMsg && (
                <p className="text-xs font-bold text-teal-700 pt-1">{snsSubscribeMsg}</p>
              )}
            </div>

            <form onSubmit={handleSubscribeSns} className="flex items-center gap-2 w-full md:w-auto">
              <input
                type="email"
                required
                value={snsEmail}
                onChange={(e) => setSnsEmail(e.target.value)}
                placeholder="clinician@hospital.org"
                className="text-xs border border-slate-200 rounded-xl px-3.5 py-2.5 outline-none focus:border-teal-500 w-full md:w-60"
              />
              <button
                type="submit"
                className="px-4 py-2.5 bg-rose-600 hover:bg-rose-700 text-white text-xs font-bold rounded-xl transition cursor-pointer shrink-0"
              >
                Subscribe (AWS SNS)
              </button>
            </form>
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
                7-Service AWS Stack
              </div>
              <h3 className="text-lg font-bold text-white">
                Zero-Cost Cloud Architecture
              </h3>
              <ul className="space-y-2.5 text-xs text-slate-300 leading-relaxed">
                <li>• <strong className="text-white">Amazon SageMaker Model Registry:</strong> Tracks <code className="text-teal-300">DermaVision-EfficientNetV2-S</code> v1–v3 governance & metrics.</li>
                <li>• <strong className="text-white">Amazon Polly:</strong> Synthesizes spoken audio diagnostic reports (<code className="text-teal-300">Joanna</code> neural/medical voice).</li>
                <li>• <strong className="text-white">Amazon SNS:</strong> Dispatches real-time clinical high-risk & drift alerts (<code className="text-teal-300">DermaVisionClinicalAlerts</code>).</li>
                <li>• <strong className="text-white">Amazon S3 Presigned URLs:</strong> Archives AES-256 encrypted JSON audit bundles.</li>
                <li>• <strong className="text-white">Amazon DynamoDB:</strong> Single-table store (<code className="text-teal-300">DermaVisionStore</code>, 5 RCU / 5 WCU Always-Free).</li>
                <li>• <strong className="text-white">AWS SSM & CloudWatch:</strong> Encrypted Groq key + custom MLOps metrics.</li>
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

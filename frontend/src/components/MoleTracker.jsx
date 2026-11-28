import React, { useState, useEffect } from 'react';
import {
  Plus,
  Trash2,
  Folder,
  Clock,
  Cloud,
  TrendingUp,
  AlertTriangle,
  ShieldCheck,
  RefreshCw
} from 'lucide-react';
import { getProfiles, createProfile, deleteProfile, getScansForProfile } from '../db';
import { AWS_CLOUD_URL, getClientId } from '../browserInference';

export default function MoleTracker() {
  const [profiles, setProfiles] = useState([]);
  const [selectedProfile, setSelectedProfile] = useState(null);
  const [scans, setScans] = useState([]);
  const [evolution, setEvolution] = useState(null);
  const [newProfileName, setNewProfileName] = useState('');
  const [anatomicalSite, setAnatomicalSite] = useState('Upper Extremity / Shoulder');
  const [cloudSynced, setCloudSynced] = useState(true);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadProfiles();
  }, []);

  const loadProfiles = async () => {
    setLoading(true);
    try {
      // Fetch cloud profiles from AWS DynamoDB (includes demo-clinician longitudinal case)
      const clientId = getClientId();
      const [userResp, demoResp, localProfs] = await Promise.all([
        fetch(`${AWS_CLOUD_URL}/api/profiles`, {
          headers: { 'X-Client-Id': clientId }
        }).then(r => (r.ok ? r.json() : { profiles: [] })).catch(() => ({ profiles: [] })),
        clientId !== 'demo-clinician'
          ? fetch(`${AWS_CLOUD_URL}/api/profiles`, {
              headers: { 'X-Client-Id': 'demo-clinician' }
            }).then(r => (r.ok ? r.json() : { profiles: [] })).catch(() => ({ profiles: [] }))
          : Promise.resolve({ profiles: [] }),
        getProfiles().catch(() => [])
      ]);

      const mergedMap = new Map();

      (demoResp.profiles || []).forEach(p => {
        mergedMap.set(p.profile_id, {
          id: p.profile_id,
          name: p.name,
          anatomical_site: p.anatomical_site || 'Clinical Demo',
          owner_id: 'demo-clinician',
          is_cloud: true
        });
      });

      (userResp.profiles || []).forEach(p => {
        mergedMap.set(p.profile_id, {
          id: p.profile_id,
          name: p.name,
          anatomical_site: p.anatomical_site || 'General',
          owner_id: clientId,
          is_cloud: true
        });
      });

      (localProfs || []).forEach(p => {
        if (!mergedMap.has(p.id)) {
          mergedMap.set(p.id, { ...p, owner_id: clientId, is_cloud: false });
        }
      });

      const list = Array.from(mergedMap.values());
      setProfiles(list);
      setCloudSynced(true);

      if (!selectedProfile && list.length > 0) {
        handleSelectProfile(list[0]);
      }
    } catch {
      const p = await getProfiles();
      setProfiles(p);
      setCloudSynced(false);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateProfile = async (e) => {
    e.preventDefault();
    if (!newProfileName.trim()) return;
    const name = newProfileName.trim();
    setNewProfileName('');

    // Save locally and in AWS DynamoDB
    const localP = await createProfile(name);
    try {
      await fetch(`${AWS_CLOUD_URL}/api/profiles`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Client-Id': getClientId()
        },
        body: JSON.stringify({
          action: 'create_profile',
          profile_id: localP.id,
          name,
          anatomical_site: anatomicalSite
        })
      });
    } catch {
      // fallback to local
    }
    await loadProfiles();
  };

  const handleDeleteProfile = async (profile, e) => {
    e.stopPropagation();
    await deleteProfile(profile.id);
    try {
      await fetch(`${AWS_CLOUD_URL}/api/profiles?profile_id=${encodeURIComponent(profile.id)}`, {
        method: 'DELETE',
        headers: { 'X-Client-Id': profile.owner_id || getClientId() }
      });
    } catch {
      // ignore
    }
    if (selectedProfile?.id === profile.id) {
      setSelectedProfile(null);
      setScans([]);
      setEvolution(null);
    }
    loadProfiles();
  };

  const handleSelectProfile = async (profile) => {
    setSelectedProfile(profile);
    setLoading(true);
    try {
      const ownerId = profile.owner_id || getClientId();
      const resp = await fetch(
        `${AWS_CLOUD_URL}/api/profiles?profile_id=${encodeURIComponent(profile.id)}`,
        { headers: { 'X-Client-Id': ownerId } }
      );
      if (resp.ok) {
        const data = await resp.json();
        const cloudScans = (data.scans || []).map(s => ({
          id: s.scan_id,
          date: Number(s.created_at) * 1000,
          imageBase64: s.thumbnail_base64 || null,
          notes: s.notes || '',
          result: {
            label: s.label,
            confidence: Number(s.confidence),
            risk_level: s.risk_level
          }
        }));
        setScans(cloudScans);
        setEvolution(data.evolution || null);
        setLoading(false);
        return;
      }
    } catch {
      // fallback to local IndexedDB scans
    }

    const localScans = await getScansForProfile(profile.id);
    setScans(localScans);
    setEvolution(null);
    setLoading(false);
  };

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-slate-100 p-6 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-100 pb-4">
        <div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-100 text-xs font-bold mb-1.5">
            <Cloud className="h-3.5 w-3.5" />
            {cloudSynced ? 'AWS DynamoDB Cloud-Synced' : 'Local IndexedDB Mode'}
          </div>
          <h2 className="text-2xl font-bold flex items-center gap-2 text-slate-800">
            <Folder className="text-teal-600" />
            Longitudinal Mole Tracker & ABCDE Evolution Engine
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            Tracks individual lesions over time in Amazon DynamoDB and automatically evaluates the <strong>"E" (Evolving)</strong> criterion of the dermatological ABCDE rule.
          </p>
        </div>

        <button
          onClick={loadProfiles}
          className="inline-flex items-center gap-1.5 px-3 py-2 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-xl text-xs font-bold transition cursor-pointer self-start"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Sync Cloud Profiles
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Profiles List */}
        <div className="md:col-span-1 border-r border-slate-100 md:pr-4 space-y-4">
          <form onSubmit={handleCreateProfile} className="space-y-2 bg-slate-50 p-3.5 rounded-xl border border-slate-100">
            <label className="block text-xs font-bold text-slate-600">Create New Lesion Profile</label>
            <input
              type="text"
              placeholder="E.g., Left Forearm Nevus"
              value={newProfileName}
              onChange={(e) => setNewProfileName(e.target.value)}
              className="w-full text-sm rounded-lg border border-slate-200 bg-white px-3 py-2 outline-none focus:border-teal-500"
            />
            <input
              type="text"
              placeholder="Anatomical Site (e.g., Forearm)"
              value={anatomicalSite}
              onChange={(e) => setAnatomicalSite(e.target.value)}
              className="w-full text-xs rounded-lg border border-slate-200 bg-white px-3 py-1.5 outline-none focus:border-teal-500 text-slate-600"
            />
            <button
              type="submit"
              className="w-full bg-teal-600 text-white py-2 rounded-lg hover:bg-teal-700 transition text-xs font-bold flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Plus className="h-4 w-4" />
              Add Cloud Profile
            </button>
          </form>

          <div className="space-y-2 max-h-[500px] overflow-y-auto pr-1">
            {profiles.length === 0 ? (
              <p className="text-sm text-slate-500 text-center py-4">No profiles created yet.</p>
            ) : (
              profiles.map(p => (
                <div
                  key={p.id}
                  onClick={() => handleSelectProfile(p)}
                  className={`p-3 rounded-xl border cursor-pointer flex justify-between items-center transition ${
                    selectedProfile?.id === p.id
                      ? 'border-teal-500 bg-teal-50/70'
                      : 'border-slate-100 hover:border-teal-300'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="font-semibold text-slate-800 text-sm truncate">{p.name}</div>
                    <div className="text-[11px] text-slate-400 truncate">
                      {p.anatomical_site || 'Cloud Profile'}
                    </div>
                  </div>
                  {p.owner_id !== 'demo-clinician' && (
                    <button
                      onClick={(e) => handleDeleteProfile(p, e)}
                      className="text-slate-400 hover:text-red-500 shrink-0 cursor-pointer"
                      title="Delete profile"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  )}
                </div>
              ))
            )}
          </div>
        </div>

        {/* Selected Profile Details & Longitudinal Evolution Card */}
        <div className="md:col-span-2 md:pl-2 space-y-5">
          {selectedProfile ? (
            <div>
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
                <div>
                  <h3 className="text-xl font-bold text-slate-800">{selectedProfile.name}</h3>
                  <p className="text-xs text-slate-500">
                    Anatomical Site: <strong>{selectedProfile.anatomical_site || 'Not specified'}</strong> • {scans.length} Longitudinal Scan(s)
                  </p>
                </div>
              </div>

              {/* AWS Longitudinal Evolution Analysis Banner */}
              {evolution && (
                <div
                  className={`mb-5 p-4 rounded-2xl border flex items-start gap-3.5 ${
                    evolution.risk_escalated
                      ? 'bg-red-50 border-red-200 text-red-900'
                      : evolution.is_evolving
                      ? 'bg-amber-50 border-amber-200 text-amber-900'
                      : 'bg-emerald-50 border-emerald-200 text-emerald-900'
                  }`}
                >
                  <div className="mt-0.5 shrink-0">
                    {evolution.risk_escalated ? (
                      <AlertTriangle className="h-5 w-5 text-red-600" />
                    ) : evolution.is_evolving ? (
                      <TrendingUp className="h-5 w-5 text-amber-600" />
                    ) : (
                      <ShieldCheck className="h-5 w-5 text-emerald-600" />
                    )}
                  </div>
                  <div className="space-y-1 text-xs leading-relaxed">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-extrabold text-sm">{evolution.status}</span>
                      <span className="px-2 py-0.5 rounded-full bg-white/80 font-mono font-bold text-[11px]">
                        Delta: {evolution.confidence_delta_pct >= 0 ? `+${evolution.confidence_delta_pct}%` : `${evolution.confidence_delta_pct}%`}
                      </span>
                    </div>
                    <p>{evolution.summary}</p>
                  </div>
                </div>
              )}

              {scans.length === 0 ? (
                <p className="text-sm text-slate-500 bg-slate-50 p-6 rounded-xl text-center">
                  No scans saved to this profile yet. Run a scan on the Scan tab and click <strong>"Save"</strong> to track longitudinal evolution in AWS DynamoDB.
                </p>
              ) : (
                <div className="space-y-3 max-h-[540px] overflow-y-auto pr-1">
                  {scans.map((scan, index) => {
                    const risk = scan.result?.risk_level || 'Low';
                    const isHigh = risk === 'High' || risk === 'High Risk';
                    const isMod = risk === 'Moderate' || risk === 'Moderate Risk';

                    return (
                      <div
                        key={scan.id || index}
                        className="border border-slate-100 rounded-xl p-4 flex flex-col sm:flex-row gap-4 items-start hover:shadow-sm transition bg-slate-50/50"
                      >
                        {scan.imageBase64 ? (
                          <img
                            src={scan.imageBase64}
                            alt="Scan"
                            className="w-full sm:w-24 h-24 object-cover rounded-lg shadow-xs shrink-0"
                          />
                        ) : (
                          <div className="w-full sm:w-24 h-24 rounded-lg bg-teal-50 border border-teal-100 flex flex-col items-center justify-center text-teal-700 text-xs font-bold shrink-0">
                            <span>Scan #{scans.length - index}</span>
                            <span className="text-[10px] font-normal text-teal-600 mt-0.5">Cloud Record</span>
                          </div>
                        )}
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center justify-between gap-2 mb-1">
                            <div className="flex items-center gap-1.5">
                              <Clock className="h-3.5 w-3.5 text-slate-400" />
                              <span className="text-xs text-slate-500 font-medium">
                                {new Date(scan.date).toLocaleString()}
                              </span>
                            </div>
                            <span className="text-[11px] font-mono text-slate-400">
                              Timepoint #{scans.length - index}
                            </span>
                          </div>

                          <h4 className="font-bold text-base text-slate-800">{scan.result?.label}</h4>

                          {scan.notes && (
                            <p className="text-xs text-slate-600 mt-1 leading-relaxed">{scan.notes}</p>
                          )}

                          <div className="flex flex-wrap items-center gap-2 mt-2.5">
                            <span
                              className={`text-xs font-bold px-2.5 py-0.5 rounded-full ${
                                isHigh
                                  ? 'bg-red-100 text-red-700'
                                  : isMod
                                  ? 'bg-amber-100 text-amber-700'
                                  : 'bg-emerald-100 text-emerald-700'
                              }`}
                            >
                              {risk.includes('Risk') ? risk : `${risk} Risk`}
                            </span>
                            <span className="text-xs font-semibold text-slate-600 bg-white border border-slate-200 px-2.5 py-0.5 rounded-full">
                              Confidence: {((scan.result?.confidence || 0) * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center h-full text-slate-400 py-12">
              <Folder className="h-12 w-12 mb-3 opacity-20" />
              <p>Select a profile to view its longitudinal evolution timeline</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

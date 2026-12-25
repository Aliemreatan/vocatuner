import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { EMOTIONS, INLINE_TAGS, TEXT, type Lang } from "../i18n";
import type { ClipItem, Diagnostics } from "../types";

interface Props {
  lang: Lang;
  datasetId: string | null;
  refreshToken: number;
  onJobStarted: (jobId: string, label: string) => void;
  onStatus: (msg: string, tone?: "info" | "warn" | "err") => void;
}

export const Step2Prepare: React.FC<Props> = ({ lang, datasetId, refreshToken, onJobStarted, onStatus }) => {
  const t = TEXT[lang];
  const [clips, setClips] = useState<ClipItem[]>([]);
  const [diag, setDiag] = useState<Diagnostics | null>(null);
  const [skipWhisper, setSkipWhisper] = useState(false);
  const [speakerFilter, setSpeakerFilter] = useState("all");

  const load = async () => {
    if (!datasetId) return;
    try {
      const res = await api.clips(datasetId);
      setClips(res.clips);
      setDiag(res.diagnostics);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  useEffect(() => {
    load();
  }, [datasetId, refreshToken]);

  const startPreprocess = async () => {
    if (!datasetId) return;
    try {
      const res = await api.preprocess(datasetId, skipWhisper);
      onJobStarted(res.job_id, "Preprocess");
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const updateClipLocal = (clipId: string, patch: Partial<ClipItem>) => {
    setClips((prev) => prev.map((c) => (c.id === clipId ? { ...c, ...patch } : c)));
  };

  const updateClip = async (clipId: string, patch: Record<string, any>) => {
    if (!datasetId) return;
    try {
      const updated = await api.patchClip(datasetId, clipId, patch);
      setClips((prev) => prev.map((c) => (c.id === clipId ? updated : c)));
      const refreshed = await api.clips(datasetId);
      setDiag(refreshed.diagnostics);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const speakers = diag ? Object.keys(diag.speakers) : [];
  const visibleClips = speakerFilter === "all" ? clips : clips.filter((c) => c.speaker === speakerFilter);

  if (!datasetId) {
    return (
      <section className="card">
        <h2>{t.step2Title}</h2>
        <p className="muted">{t.noDataset}</p>
      </section>
    );
  }

  const palette = ["#22d3ee", "#f59e0b", "#34d399", "#818cf8", "#fb7185"];

  return (
    <div>
      <section className="card">
        <div className="between">
          <div>
            <h2>{t.step2Title}</h2>
            <p className="muted">{t.step2Desc}</p>
          </div>
          <div className="row">
            <label className="row" style={{ fontSize: "0.84rem" }}>
              <input type="checkbox" checked={skipWhisper} onChange={(e) => setSkipWhisper(e.target.checked)} />
              <span>{t.skipWhisper}</span>
            </label>
            <button type="button" className="primary" onClick={startPreprocess}>{t.autoPrep}</button>
          </div>
        </div>

        {diag && (
          <div className="grid-2" style={{ marginTop: 12 }}>
            <div>
              <div className="between" style={{ fontSize: "0.84rem" }}>
                <strong>{t.langBalance}</strong>
                <span className="muted" style={{ margin: 0 }}>
                  {diag.enabled_clips}/{diag.total_clips} clips · {(diag.total_duration_sec / 60).toFixed(2)} min
                </span>
              </div>
              <div className="balance-bar">
                {Object.entries(diag.languages).map(([code, st], idx) => (
                  <div
                    key={code}
                    style={{ width: `${Math.max(st.share * 100, st.count > 0 ? 4 : 0)}%`, background: palette[idx % palette.length] }}
                    title={`${code}: ${st.count} clips`}
                  />
                ))}
              </div>
              <div className="badges">
                {Object.entries(diag.languages).map(([code, st]) => (
                  <span key={code} className={`pill ${st.warning ? "amber" : "cyan"}`}>
                    {code.toUpperCase()}: {st.count} ({st.minutes}m){st.warning ? " !" : ""}
                  </span>
                ))}
              </div>
              {Object.values(diag.languages).some((s) => s.warning) && (
                <p style={{ color: "#fcd34d", fontSize: "0.78rem", marginTop: 6 }}>{t.lowShareWarn}</p>
              )}
            </div>

            <div>
              <div className="between" style={{ fontSize: "0.84rem" }}>
                <strong>{t.spkBalance}</strong>
                {speakers.length > 1 && (
                  <select value={speakerFilter} onChange={(e) => setSpeakerFilter(e.target.value)}>
                    <option value="all">{lang === "tr" ? "Tümü" : "All speakers"}</option>
                    {speakers.map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                )}
              </div>
              <div className="badges" style={{ marginTop: 10 }}>
                {Object.entries(diag.speakers).map(([spk, st]) => (
                  <span key={spk} className="pill">
                    {spk}: {st.count} ({st.minutes}m)
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      <section className="card">
        {visibleClips.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            {lang === "tr" ? "Henüz klip yok. Adım 1'den veri ekleyip Otomatik Temizle butonuna basın." : "No clips yet. Add audio in Step 1 and run Auto-Clean & Prepare."}
          </p>
        ) : (
          visibleClips.map((clip) => (
            <div key={clip.id} className="clip-row" style={{ opacity: clip.enabled ? 1 : 0.55 }}>
              <div className="between">
                <div className="row">
                  <input
                    type="checkbox"
                    checked={clip.enabled}
                    onChange={(e) => updateClip(clip.id, { enabled: e.target.checked })}
                    aria-label={`Enable ${clip.id}`}
                  />
                  <strong>{clip.id}</strong>
                  <span className="pill">{clip.duration_sec}s</span>
                  {clip.quality_flags.map((fl) => (
                    <span key={fl} className="pill danger">{fl}</span>
                  ))}
                </div>
                <audio controls preload="none" src={`/api/v1/datasets/${datasetId}/clips/${clip.id}/audio`} style={{ height: 32 }} />
              </div>

              <div className="grid-3">
                <label className="field">
                  <span>Language</span>
                  <input
                    type="text"
                    value={clip.language}
                    onChange={(e) => updateClipLocal(clip.id, { language: e.target.value })}
                    onBlur={(e) => updateClip(clip.id, { language: e.target.value })}
                  />
                </label>
                <label className="field">
                  <span>Emotion</span>
                  <select value={clip.emotion} onChange={(e) => updateClip(clip.id, { emotion: e.target.value })}>
                    {EMOTIONS.map((em) => (
                      <option key={em} value={em}>{em}</option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  <span>Speaker</span>
                  <input
                    type="text"
                    value={clip.speaker}
                    onChange={(e) => updateClipLocal(clip.id, { speaker: e.target.value })}
                    onBlur={(e) => updateClip(clip.id, { speaker: e.target.value })}
                  />
                </label>
              </div>

              <textarea
                rows={2}
                value={clip.text}
                onChange={(e) => updateClipLocal(clip.id, { text: e.target.value })}
                onBlur={(e) => updateClip(clip.id, { text: e.target.value })}
              />
              <div className="row">
                {INLINE_TAGS.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    className="chip"
                    onClick={() => {
                      const nextText = `${clip.text} ${tag}`.trim();
                      updateClipLocal(clip.id, { text: nextText });
                      updateClip(clip.id, { text: nextText });
                    }}
                  >
                    + {tag}
                  </button>
                ))}
              </div>
            </div>
          ))
        )}
      </section>
    </div>
  );
};

import React, { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { TEXT, type Lang } from "../i18n";
import type { JobEvent, ModelItem } from "../types";

interface Props {
  lang: Lang;
  datasetId: string | null;
  models: ModelItem[];
  selectedModelId: string;
  onSelectModel: (id: string) => void;
  onModelsChanged: () => Promise<void>;
  activeJobId: string | null;
  jobEvents: JobEvent[];
  onJobStarted: (jobId: string, label: string) => void;
  onCancelJob: () => void;
  onStatus: (msg: string, tone?: "info" | "warn" | "err") => void;
}

export const Step3Train: React.FC<Props> = ({
  lang,
  datasetId,
  models,
  selectedModelId,
  onSelectModel,
  onModelsChanged,
  activeJobId,
  jobEvents,
  onJobStarted,
  onCancelJob,
  onStatus,
}) => {
  const t = TEXT[lang];
  const [commercialOnly, setCommercialOnly] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [preset, setPreset] = useState("quick");
  const [baseOverride, setBaseOverride] = useState("");
  const [selectedSpeaker, setSelectedSpeaker] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [totalSteps, setTotalSteps] = useState(20);
  const [saveEvery, setSaveEvery] = useState(10);
  const [lr, setLr] = useState(0.0001);
  const [loraRank, setLoraRank] = useState(16);
  const [bilingualBalance, setBilingualBalance] = useState(true);

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [cmId, setCmId] = useState("my_custom_tts");
  const [cmName, setCmName] = useState("My Custom TTS");
  const [cmRepo, setCmRepo] = useState("org/custom-tts-checkpoint");
  const [cmType, setCmType] = useState<"hf_peft" | "command_template">("hf_peft");
  const [cmLicense, setCmLicense] = useState("Apache-2.0");
  const [cmCommercial, setCmCommercial] = useState(true);
  const [cmLangs, setCmLangs] = useState("tr, en");

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const outside = (e: PointerEvent) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      const down = (e: PointerEvent) => { pressedOutside = outside(e); };
      const up = (e: PointerEvent) => { if (pressedOutside && outside(e)) dlg.close(); };
      dlg.addEventListener("pointerdown", down);
      dlg.addEventListener("pointerup", up);
      return () => {
        dlg.removeEventListener("pointerdown", down);
        dlg.removeEventListener("pointerup", up);
      };
    }
  }, []);

  const filtered = models.filter((m) => {
    if (commercialOnly && !m.commercial_ok) return false;
    if (categoryFilter !== "all" && m.category !== categoryFilter) return false;
    return true;
  });

  const activeModel = models.find((m) => m.id === selectedModelId) || models[0];
  const metrics = jobEvents.filter((e) => e.type === "metric" && typeof e.loss === "number");
  const latestMetric = metrics[metrics.length - 1];

  const handleInstall = async (modelId: string) => {
    try {
      const res = await api.installModel(modelId);
      onJobStarted(res.job_id, `Install ${modelId}`);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const handleTrain = async () => {
    if (!datasetId) {
      onStatus(lang === "tr" ? "Önce Adım 1'de bir veri seti oluşturun." : "Create a dataset in Step 1 first.", "warn");
      return;
    }
    try {
      const res = await api.startTrain({
        dataset_id: datasetId,
        model_id: selectedModelId,
        preset,
        base_model_override: baseOverride.trim() || null,
        selected_speaker: selectedSpeaker.trim() || null,
        advanced_config: {
          total_steps: totalSteps,
          save_every: saveEvery,
          learning_rate: lr,
          lora_rank: loraRank,
          bilingual_balance: bilingualBalance,
        },
      });
      onJobStarted(res.job_id, `Train ${selectedModelId}`);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const handleAddCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.createCustomModel({
        id: cmId.trim(),
        display_name: cmName.trim(),
        base_repo: cmRepo.trim(),
        adapter_type: cmType,
        license: cmLicense.trim(),
        commercial_ok: cmCommercial,
        languages: cmLangs.split(",").map((s) => s.trim()).filter(Boolean),
      });
      await onModelsChanged();
      dialogRef.current?.close();
      onSelectModel(cmId.trim());
      onStatus(lang === "tr" ? "Özel model eklendi." : "Custom model registered.");
    } catch (err: any) {
      onStatus(err.message, "err");
    }
  };

  const svgPoints = (() => {
    if (metrics.length < 2) return "";
    const maxLoss = Math.max(...metrics.map((m) => m.loss || 0), 0.1);
    const minLoss = Math.min(...metrics.map((m) => m.loss || 0), 0);
    const span = Math.max(maxLoss - minLoss, 0.05);
    return metrics
      .map((m, idx) => {
        const x = (idx / Math.max(metrics.length - 1, 1)) * 560 + 20;
        const y = 135 - (((m.loss || 0) - minLoss) / span) * 115;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  })();

  return (
    <div>
      <section className="card">
        <div className="between">
          <div>
            <h2>{t.step3Title}</h2>
            <p className="muted">{t.step3Desc}</p>
          </div>
          <button
            type="button"
            className="secondary"
            onClick={() => dialogRef.current?.showModal()}
          >
            {t.addCustom}
          </button>
        </div>

        <div className="between" style={{ marginBottom: 14 }}>
          <div className="row">
            <select value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)}>
              <option value="all">{lang === "tr" ? "Tüm Kategoriler" : "All Categories"}</option>
              <option value="modern_expressive">{lang === "tr" ? "Yeni Nesil Duygulu" : "Modern Expressive"}</option>
              <option value="classic_lightweight">{lang === "tr" ? "Eski / Klasik & Hafif" : "Classic / Lightweight"}</option>
              <option value="simulator">{lang === "tr" ? "Simülatör (CPU)" : "Simulator (CPU)"}</option>
              <option value="custom">{lang === "tr" ? "Özel Modeller" : "Custom Models"}</option>
            </select>
            <label className="row" style={{ fontSize: "0.85rem" }}>
              <input type="checkbox" checked={commercialOnly} onChange={(e) => setCommercialOnly(e.target.checked)} />
              <span>{t.commercialOnly}</span>
            </label>
          </div>
        </div>

        <div className="models-grid">
          {filtered.map((m) => (
            <div
              key={m.id}
              className={`model-card ${selectedModelId === m.id ? "selected" : ""}`}
              onClick={() => onSelectModel(m.id)}
            >
              <div className="between">
                <h3>{m.display_name}</h3>
                {m.installed ? <span className="pill ok">{t.envReady}</span> : <span className="pill">On-Demand</span>}
              </div>
              <p className="muted" style={{ margin: 0, fontSize: "0.81rem" }}>
                {lang === "tr" ? m.description_tr : m.description_en}
              </p>
              <div className="badges">
                <span className={`pill ${m.commercial_ok ? "ok" : "amber"}`}>{m.license}</span>
                <span className={`pill ${m.t4_compatible ? "cyan" : "amber"}`}>
                  {m.min_vram_gb === 0 ? "CPU" : `${m.min_vram_gb} GB+`}
                </span>
                <span className="pill">{m.windows_support === "native" ? "Win Native" : "Win Fallback"}</span>
                {!m.supports_multi_speaker && <span className="pill amber">Single-Spk</span>}
              </div>
              {!m.installed && (
                <button
                  type="button"
                  className="secondary"
                  style={{ marginTop: 4 }}
                  onClick={(e) => {
                    e.stopPropagation();
                    handleInstall(m.id);
                  }}
                >
                  {t.prepareEnv}
                </button>
              )}
            </div>
          ))}
        </div>
      </section>

      {activeModel && (
        <section className="card">
          <div className="between">
            <div>
              <h2>{activeModel.display_name}</h2>
              <p className="muted" style={{ margin: 0 }}>
                {activeModel.train_method} · {activeModel.sample_rate / 1000} kHz · {activeModel.default_base_checkpoint}
              </p>
            </div>
            <div className="row">
              <button type="button" className="secondary" onClick={() => setShowAdvanced((v) => !v)}>
                {t.advanced}
              </button>
              {activeJobId ? (
                <button type="button" className="danger" onClick={onCancelJob}>{t.stopTrain}</button>
              ) : (
                <button type="button" className="primary" onClick={handleTrain}>{t.startTrain}</button>
              )}
            </div>
          </div>

          {activeModel.turkish_note && (
            <div className="notice warn" style={{ marginTop: 12 }}>{activeModel.turkish_note}</div>
          )}

          <div className="grid-3" style={{ marginTop: 14 }}>
            <label className="field">
              <span>Preset</span>
              <select value={preset} onChange={(e) => setPreset(e.target.value)}>
                <option value="quick">Quick</option>
                <option value="quality">Quality</option>
              </select>
            </label>
            <label className="field">
              <span>{t.overrideLabel}</span>
              <input type="text" placeholder={activeModel.default_base_checkpoint} value={baseOverride} onChange={(e) => setBaseOverride(e.target.value)} />
            </label>
            {!activeModel.supports_multi_speaker && (
              <label className="field">
                <span>{t.selectedSpeakerPiper}</span>
                <input type="text" placeholder="speaker_1" value={selectedSpeaker} onChange={(e) => setSelectedSpeaker(e.target.value)} />
              </label>
            )}
          </div>

          {showAdvanced && (
            <div className="grid-3" style={{ marginTop: 14, paddingTop: 14, borderTop: "1px solid var(--border)" }}>
              <label className="field">
                <span>Total Steps</span>
                <input type="number" min={1} max={10000} value={totalSteps} onChange={(e) => setTotalSteps(Number(e.target.value))} />
              </label>
              <label className="field">
                <span>Save Every</span>
                <input type="number" min={1} max={2000} value={saveEvery} onChange={(e) => setSaveEvery(Number(e.target.value))} />
              </label>
              <label className="field">
                <span>Learning Rate</span>
                <input type="number" step="0.00001" value={lr} onChange={(e) => setLr(Number(e.target.value))} />
              </label>
              <label className="field">
                <span>LoRA Rank</span>
                <input type="number" min={4} max={128} value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))} />
              </label>
              <label className="row" style={{ alignSelf: "end", fontSize: "0.85rem" }}>
                <input type="checkbox" checked={bilingualBalance} onChange={(e) => setBilingualBalance(e.target.checked)} />
                <span>Bilingual Balance (2x cap)</span>
              </label>
            </div>
          )}

          <div className="grid-2" style={{ marginTop: 16 }}>
            <div style={{ background: "#060a12", border: "1px solid var(--border)", borderRadius: 10, padding: 12 }}>
              <div className="between" style={{ fontSize: "0.82rem", marginBottom: 6 }}>
                <strong>Loss Curve</strong>
                {latestMetric && (
                  <span className="pill cyan">
                    Step {latestMetric.step}/{latestMetric.total_steps} · Loss {latestMetric.loss} · {latestMetric.vram_mb || 0} MB
                  </span>
                )}
              </div>
              <svg viewBox="0 0 600 155" style={{ width: "100%", height: 155 }}>
                <line x1="20" y1="135" x2="580" y2="135" stroke="#25344d" strokeWidth="1" />
                {svgPoints ? (
                  <polyline fill="none" stroke="#22d3ee" strokeWidth="2.5" points={svgPoints} />
                ) : (
                  <text x="300" y="80" textAnchor="middle" fill="#64748b" fontSize="13">
                    {lang === "tr" ? "Eğitim metrikleri burada canlı çizilecek" : "Live training loss will render here"}
                  </text>
                )}
              </svg>
            </div>
            <div className="log-box">
              {jobEvents.length === 0 ? (
                <div style={{ color: "#64748b" }}>{lang === "tr" ? "Henüz canlı log yok." : "No live logs yet."}</div>
              ) : (
                jobEvents.slice(-25).map((ev, i) => (
                  <div key={i}>
                    [{ev.type}] {ev.message || (ev.step ? `step=${ev.step} loss=${ev.loss}` : ev.path || "")}
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      )}

      <dialog
        ref={dialogRef}
        aria-labelledby="custom-model-title"
        onClose={() => {
          if (dialogRef.current) dialogRef.current.returnValue = "";
        }}
      >
        <h1 id="custom-model-title" style={{ marginTop: 0, fontSize: "1.15rem" }}>{t.addCustom}</h1>
        <form onSubmit={handleAddCustom} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <label className="field">
            <span>Model ID</span>
            <input type="text" required value={cmId} onChange={(e) => setCmId(e.target.value)} autoFocus />
          </label>
          <label className="field">
            <span>Display Name</span>
            <input type="text" required value={cmName} onChange={(e) => setCmName(e.target.value)} />
          </label>
          <label className="field">
            <span>Hugging Face Repo / Base Path</span>
            <input type="text" required value={cmRepo} onChange={(e) => setCmRepo(e.target.value)} />
          </label>
          <div className="grid-2">
            <label className="field">
              <span>Adapter Type</span>
              <select value={cmType} onChange={(e) => setCmType(e.target.value as any)}>
                <option value="hf_peft">HF PEFT LoRA</option>
                <option value="command_template">CLI Command Template</option>
              </select>
            </label>
            <label className="field">
              <span>License</span>
              <input type="text" value={cmLicense} onChange={(e) => setCmLicense(e.target.value)} />
            </label>
          </div>
          <label className="field">
            <span>Languages (comma-separated)</span>
            <input type="text" value={cmLangs} onChange={(e) => setCmLangs(e.target.value)} />
          </label>
          <label className="row" style={{ fontSize: "0.86rem" }}>
            <input type="checkbox" checked={cmCommercial} onChange={(e) => setCmCommercial(e.target.checked)} />
            <span>Commercial use allowed</span>
          </label>
          <div className="row" style={{ justifyContent: "flex-end", marginTop: 8 }}>
            <button type="button" className="secondary" onClick={() => dialogRef.current?.close()}>
              {lang === "tr" ? "Vazgeç" : "Cancel"}
            </button>
            <button type="submit" className="primary">{lang === "tr" ? "Kaydet" : "Save"}</button>
          </div>
        </form>
      </dialog>
    </div>
  );
};

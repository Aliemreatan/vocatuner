import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { INLINE_TAGS, TEXT, type Lang } from "../i18n";
import type { CheckpointItem, ModelItem } from "../types";

interface Props {
  lang: Lang;
  models: ModelItem[];
  selectedModelId: string;
  onStatus: (msg: string, tone?: "info" | "warn" | "err") => void;
}

export const Step4Playground: React.FC<Props> = ({ lang, models, selectedModelId, onStatus }) => {
  const t = TEXT[lang];
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [modelId, setModelId] = useState(selectedModelId);
  const [checkpointId, setCheckpointId] = useState("");
  const [synthText, setSynthText] = useState("Merhaba, bu VocaTuner ile oluşturulan bir ses klonlama testidir <laugh>.");
  const [targetLang, setTargetLang] = useState("tr");
  const [speakerId, setSpeakerId] = useState("");
  const [loraScale, setLoraScale] = useState(0.35);
  const [happiness, setHappiness] = useState(0.4);
  const [baseAudio, setBaseAudio] = useState<{ url: string; latency: number } | null>(null);
  const [ftAudio, setFtAudio] = useState<{ url: string; latency: number } | null>(null);
  const [hfRepo, setHfRepo] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [hfPrivate, setHfPrivate] = useState(true);

  const loadCheckpoints = () => {
    api.checkpoints().then((r) => {
      setCheckpoints(r.checkpoints);
      if (!checkpointId && r.checkpoints[0]) setCheckpointId(r.checkpoints[0].id);
    }).catch(() => {});
  };

  useEffect(() => {
    loadCheckpoints();
  }, []);

  useEffect(() => {
    setModelId(selectedModelId);
  }, [selectedModelId]);

  const activeCkpt = checkpoints.find((c) => c.id === checkpointId);

  const runCompare = async () => {
    try {
      const baseRes = await api.synthesize({
        model_id: modelId,
        checkpoint_id: null,
        text: synthText,
        language: targetLang,
        speaker_id: speakerId || null,
        lora_scale: loraScale,
        emotion_controls: { happiness },
      });
      setBaseAudio({ url: baseRes.audio_url, latency: baseRes.latency_ms });
      if (checkpointId) {
        const ftRes = await api.synthesize({
          model_id: modelId,
          checkpoint_id: checkpointId,
          text: synthText,
          language: targetLang,
          speaker_id: speakerId || null,
          lora_scale: loraScale,
          emotion_controls: { happiness },
        });
        setFtAudio({ url: ftRes.audio_url, latency: ftRes.latency_ms });
      }
      onStatus(lang === "tr" ? "Ses örnekleri üretildi." : "Audio samples synthesized.");
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const handleImportZip = async (file: File | null) => {
    if (!file) return;
    try {
      await api.importCheckpoint(file, modelId, file.name.replace(/\.zip$/i, ""));
      loadCheckpoints();
      onStatus(lang === "tr" ? "Checkpoint ZIP içe aktarıldı." : "Checkpoint ZIP imported.");
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const handlePushHF = async () => {
    if (!checkpointId || !hfRepo.trim() || !hfToken.trim()) return;
    try {
      const res = await api.pushHF(checkpointId, { repo_id: hfRepo.trim(), hf_token: hfToken.trim(), private: hfPrivate });
      setHfToken("");
      onStatus(`Uploaded (${res.private ? "private" : "public"}): ${res.repo_url}`);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  return (
    <div>
      <section className="card">
        <h2>{t.step4Title}</h2>
        <p className="muted">{t.step4Desc}</p>

        <div className="grid-3">
          <label className="field">
            <span>Model</span>
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
            </select>
          </label>
          <label className="field">
            <span>Checkpoint</span>
            <select value={checkpointId} onChange={(e) => setCheckpointId(e.target.value)}>
              <option value="">{lang === "tr" ? "Sadece Taban Model" : "Base Model Only"}</option>
              {checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name} ({c.model_id})</option>)}
            </select>
          </label>
          <label className="field">
            <span>Language</span>
            <input type="text" value={targetLang} onChange={(e) => setTargetLang(e.target.value)} />
          </label>
        </div>

        <label className="field" style={{ marginTop: 12 }}>
          <span>{t.synthText}</span>
          <textarea rows={3} value={synthText} onChange={(e) => setSynthText(e.target.value)} />
        </label>
        <div className="row" style={{ marginTop: 8 }}>
          {INLINE_TAGS.map((tag) => (
            <button key={tag} type="button" className="chip" onClick={() => setSynthText((s) => `${s} ${tag}`)}>
              + {tag}
            </button>
          ))}
        </div>

        <div className="grid-3" style={{ marginTop: 14 }}>
          <label className="field">
            <span>Speaker ID (multi-speaker)</span>
            <select value={speakerId} onChange={(e) => setSpeakerId(e.target.value)}>
              <option value="">Default</option>
              {(activeCkpt?.speakers || []).map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          <label className="field">
            <span>LoRA Scale: {loraScale.toFixed(2)}</span>
            <input type="range" min={0.1} max={1.0} step={0.05} value={loraScale} onChange={(e) => setLoraScale(Number(e.target.value))} />
          </label>
          <label className="field">
            <span>Emotion Intensity (Happy): {happiness.toFixed(2)}</span>
            <input type="range" min={0} max={1} step={0.05} value={happiness} onChange={(e) => setHappiness(Number(e.target.value))} />
          </label>
        </div>

        <div className="row" style={{ marginTop: 14 }}>
          <button type="button" className="primary" onClick={runCompare}>{t.compareAB}</button>
        </div>

        <div className="grid-2" style={{ marginTop: 16 }}>
          <div className="clip-row">
            <div className="between">
              <strong>A · {t.baseModel}</strong>
              {baseAudio && <span className="pill">{baseAudio.latency} ms</span>}
            </div>
            {baseAudio ? (
              <div className="between">
                <audio controls src={baseAudio.url} style={{ flex: 1 }} />
                <a className="secondary" href={baseAudio.url} download="base.wav" style={{ textDecoration: "none" }}>WAV</a>
              </div>
            ) : (
              <span className="muted" style={{ margin: 0 }}>—</span>
            )}
          </div>
          <div className="clip-row">
            <div className="between">
              <strong>B · {t.finetunedModel}</strong>
              {ftAudio && <span className="pill cyan">{ftAudio.latency} ms</span>}
            </div>
            {ftAudio ? (
              <div className="between">
                <audio controls src={ftAudio.url} style={{ flex: 1 }} />
                <a className="secondary" href={ftAudio.url} download="finetuned.wav" style={{ textDecoration: "none" }}>WAV</a>
              </div>
            ) : (
              <span className="muted" style={{ margin: 0 }}>—</span>
            )}
          </div>
        </div>
      </section>

      <section className="card">
        <h2>{lang === "tr" ? "Dışa Aktarma ve Hugging Face Hub" : "Export & Hugging Face Hub"}</h2>
        <div className="row" style={{ marginBottom: 14 }}>
          {checkpointId && (
            <a className="primary" href={`/api/v1/checkpoints/${checkpointId}/download`} style={{ textDecoration: "none" }}>
              {t.downloadZip}
            </a>
          )}
          <label className="secondary" style={{ cursor: "pointer" }}>
            <span>{t.importZip}</span>
            <input type="file" accept=".zip" style={{ display: "none" }} onChange={(e) => handleImportZip(e.target.files?.[0] || null)} />
          </label>
        </div>

        <div className="grid-3">
          <label className="field">
            <span>Target HF Repo ID</span>
            <input type="text" placeholder="username/my-voice-lora" value={hfRepo} onChange={(e) => setHfRepo(e.target.value)} />
          </label>
          <label className="field">
            <span>Write Token (never saved)</span>
            <input type="password" placeholder="hf_..." value={hfToken} onChange={(e) => setHfToken(e.target.value)} />
          </label>
          <div className="row" style={{ alignSelf: "end" }}>
            <label className="row" style={{ fontSize: "0.84rem" }}>
              <input type="checkbox" checked={hfPrivate} onChange={(e) => setHfPrivate(e.target.checked)} />
              <span>{t.privateRepo}</span>
            </label>
            <button type="button" className="secondary" onClick={handlePushHF}>{t.pushHf}</button>
          </div>
        </div>
      </section>
    </div>
  );
};

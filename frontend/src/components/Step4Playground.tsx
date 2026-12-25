import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { INLINE_TAGS, TEXT, type Lang } from "../i18n";
import type { CheckpointItem, ClipItem, ModelItem } from "../types";

interface Props {
  lang: Lang;
  models: ModelItem[];
  activeDatasetId: string | null;
  selectedModelId: string;
  onStatus: (msg: string, tone?: "info" | "warn" | "err") => void;
}

export const Step4Playground: React.FC<Props> = ({ lang, models, activeDatasetId, selectedModelId, onStatus }) => {
  const t = TEXT[lang];
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [clips, setClips] = useState<ClipItem[]>([]);
  const [modelId, setModelId] = useState(selectedModelId);
  const [checkpointId, setCheckpointId] = useState("");
  const [refClipId, setRefClipId] = useState("");
  const [synthText, setSynthText] = useState("Merhaba, bu VocaTuner ile oluşturulan bir ses klonlama testidir.");
  const [targetLang, setTargetLang] = useState("tr");
  const [speakerId, setSpeakerId] = useState("");
  const [loraScale, setLoraScale] = useState(0.35);
  const [emotionValues, setEmotionValues] = useState<Record<string, number>>({
    happiness: 0.4,
    sadness: 0,
    anger: 0,
    fear: 0,
    neutral: 0.6,
  });
  const [pitchStd, setPitchStd] = useState(20);
  const [speakingRate, setSpeakingRate] = useState(15);
  const [temperature, setTemperature] = useState(0.75);
  const [speed, setSpeed] = useState(1.0);
  const [lengthScale, setLengthScale] = useState(1.0);
  const [noiseScale, setNoiseScale] = useState(0.667);
  const [styleInstruction, setStyleInstruction] = useState("");
  const [baseAudio, setBaseAudio] = useState<{ url: string; latency: number } | null>(null);
  const [ftAudio, setFtAudio] = useState<{ url: string; latency: number } | null>(null);
  const [hfRepo, setHfRepo] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [hfPrivate, setHfPrivate] = useState(true);

  const loadCheckpoints = () => {
    api.checkpoints().then((r) => {
      setCheckpoints(r.checkpoints);
    }).catch((e: any) => {
      onStatus(e.message || "Failed to load checkpoints.", "err");
    });
  };

  useEffect(() => {
    loadCheckpoints();
  }, []);

  useEffect(() => {
    if (!activeDatasetId) {
      setClips([]);
      return;
    }
    api.clips(activeDatasetId).then((r) => setClips(r.clips)).catch(() => setClips([]));
  }, [activeDatasetId]);

  useEffect(() => {
    setModelId(selectedModelId);
  }, [selectedModelId]);

  const modelCheckpoints = checkpoints.filter((c) => c.model_id === modelId);
  useEffect(() => {
    if (checkpointId && !modelCheckpoints.some((c) => c.id === checkpointId)) {
      setCheckpointId("");
    }
  }, [modelId, checkpoints]);

  const activeModel = models.find((m) => m.id === modelId);
  const schema = (activeModel?.emotion_controls_schema || {}) as Record<string, any>;
  const activeCkpt = modelCheckpoints.find((c) => c.id === checkpointId);

  const buildEmotionControls = () => {
    const out: Record<string, any> = { ...emotionValues };
    if (schema.pitch_std) out.pitch_std = pitchStd;
    if (schema.speaking_rate) out.speaking_rate = speakingRate;
    if (schema.temperature) out.temperature = temperature;
    if (schema.speed) out.speed = speed;
    if (schema.length_scale) out.length_scale = lengthScale;
    if (schema.noise_scale) out.noise_scale = noiseScale;
    if (schema.style_instruction && styleInstruction.trim()) out.style_instruction = styleInstruction.trim();
    return out;
  };

  const runCompare = async () => {
    const payloadBase = {
      model_id: modelId,
      text: synthText,
      language: targetLang,
      speaker_id: speakerId || null,
      ref_clip_id: refClipId || null,
      lora_scale: loraScale,
      emotion_controls: buildEmotionControls(),
    };
    try {
      const baseRes = await api.synthesize({ ...payloadBase, checkpoint_id: null });
      setBaseAudio({ url: baseRes.audio_url, latency: baseRes.latency_ms });
      if (checkpointId) {
        const ftRes = await api.synthesize({ ...payloadBase, checkpoint_id: checkpointId });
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
              {modelCheckpoints.map((c) => <option key={c.id} value={c.id}>{c.name} (step {c.step})</option>)}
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
        {activeModel?.supports_inline_tags && (
          <div className="row" style={{ marginTop: 8 }}>
            {INLINE_TAGS.map((tag) => (
              <button key={tag} type="button" className="chip" onClick={() => setSynthText((s) => `${s} ${tag}`)}>
                + {tag}
              </button>
            ))}
          </div>
        )}

        <div className="grid-3" style={{ marginTop: 14 }}>
          <label className="field">
            <span>{lang === "tr" ? "Referans Ses Klibi" : "Reference Audio Clip"}</span>
            <select value={refClipId} onChange={(e) => setRefClipId(e.target.value)}>
              <option value="">{lang === "tr" ? "Seçilmedi" : "None"}</option>
              {clips.map((c) => (
                <option key={c.id} value={c.id}>{c.id} ({c.speaker} · {c.duration_sec}s)</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Speaker ID (multi-speaker)</span>
            <select value={speakerId} onChange={(e) => setSpeakerId(e.target.value)}>
              <option value="">Default</option>
              {(activeCkpt?.speakers || []).map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          {schema.lora_scale && (
            <label className="field">
              <span>LoRA Scale: {loraScale.toFixed(2)}</span>
              <input type="range" min={0.1} max={1.0} step={0.05} value={loraScale} onChange={(e) => setLoraScale(Number(e.target.value))} />
            </label>
          )}
          {schema.temperature && (
            <label className="field">
              <span>Temperature: {temperature.toFixed(2)}</span>
              <input type="range" min={0.1} max={1.2} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
            </label>
          )}
          {schema.speed && (
            <label className="field">
              <span>Speed: {speed.toFixed(2)}</span>
              <input type="range" min={0.5} max={2.0} step={0.05} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
            </label>
          )}
          {schema.length_scale && (
            <label className="field">
              <span>Length Scale: {lengthScale.toFixed(2)}</span>
              <input type="range" min={0.5} max={2.0} step={0.05} value={lengthScale} onChange={(e) => setLengthScale(Number(e.target.value))} />
            </label>
          )}
          {schema.noise_scale && (
            <label className="field">
              <span>Noise Scale: {noiseScale.toFixed(3)}</span>
              <input type="range" min={0.1} max={1.2} step={0.05} value={noiseScale} onChange={(e) => setNoiseScale(Number(e.target.value))} />
            </label>
          )}
          {schema.pitch_std && (
            <label className="field">
              <span>Pitch Std: {pitchStd}</span>
              <input type="range" min={5} max={80} step={1} value={pitchStd} onChange={(e) => setPitchStd(Number(e.target.value))} />
            </label>
          )}
          {schema.speaking_rate && (
            <label className="field">
              <span>Speaking Rate: {speakingRate}</span>
              <input type="range" min={5} max={30} step={1} value={speakingRate} onChange={(e) => setSpeakingRate(Number(e.target.value))} />
            </label>
          )}
          {schema.style_instruction && (
            <label className="field">
              <span>Style Instruction</span>
              <input type="text" placeholder="warm and calm" value={styleInstruction} onChange={(e) => setStyleInstruction(e.target.value)} />
            </label>
          )}
          {Array.isArray(schema.sliders) && schema.sliders.map((sl: string) => (
            <label key={sl} className="field">
              <span>{sl}: {(emotionValues[sl] ?? 0).toFixed(2)}</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={emotionValues[sl] ?? 0}
                onChange={(e) => setEmotionValues((prev) => ({ ...prev, [sl]: Number(e.target.value) }))}
              />
            </label>
          ))}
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

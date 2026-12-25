import React, { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { TEXT, type Lang } from "../i18n";
import type { DatasetItem, HFPreset, PromptItem } from "../types";

interface Props {
  lang: Lang;
  datasets: DatasetItem[];
  activeDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  onDatasetsChanged: () => Promise<void>;
  onJobStarted: (jobId: string, label: string) => void;
  onStatus: (msg: string, tone?: "info" | "warn" | "err") => void;
}

export const Step1Sources: React.FC<Props> = ({
  lang,
  datasets,
  activeDatasetId,
  onSelectDataset,
  onDatasetsChanged,
  onJobStarted,
  onStatus,
}) => {
  const t = TEXT[lang];
  const [sourceTab, setSourceTab] = useState<"mic" | "upload" | "hf" | "url">("hf");
  const [name, setName] = useState("my-voice-dataset");
  const [languageMode, setLanguageMode] = useState<"monolingual" | "bilingual" | "multilingual">("bilingual");
  const [speakerMode, setSpeakerMode] = useState<"single" | "multi">("single");
  const [targetLangs, setTargetLangs] = useState("tr, en");
  const [consent, setConsent] = useState(false);

  const [prompts, setPrompts] = useState<Record<string, PromptItem[]>>({});
  const [promptDeck, setPromptDeck] = useState<"tr" | "en" | "bilingual">("tr");
  const [promptIdx, setPromptIdx] = useState(0);
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [presets, setPresets] = useState<HFPreset[]>([]);
  const [hfRepo, setHfRepo] = useState("atasoglu/turkish-emotional-speech-11h");
  const [hfConfigName, setHfConfigName] = useState("");
  const [hfSplit, setHfSplit] = useState("train");
  const [hfAudioCol, setHfAudioCol] = useState("audio");
  const [hfTextCol, setHfTextCol] = useState("text");
  const [hfSpeakerCol, setHfSpeakerCol] = useState("");
  const [hfSpeakerValue, setHfSpeakerValue] = useState("");
  const [hfLangCol, setHfLangCol] = useState("");
  const [hfEmotionCol, setHfEmotionCol] = useState("");
  const [hfMaxClips, setHfMaxClips] = useState(200);
  const [hfMaxMin, setHfMaxMin] = useState(15);
  const [hfToken, setHfToken] = useState("");
  const [hfSchema, setHfSchema] = useState<Record<string, any> | null>(null);

  const [urlInput, setUrlInput] = useState("");

  useEffect(() => {
    api.prompts().then(setPrompts).catch(() => {});
    api.hfPresets().then((r) => setPresets(r.presets)).catch(() => {});
  }, []);

  const activeDs = datasets.find((d) => d.id === activeDatasetId);
  const currentDeck = prompts[promptDeck] || [];
  const currentPrompt = currentDeck[promptIdx % Math.max(currentDeck.length, 1)];

  const createDataset = async () => {
    try {
      const langs = targetLangs.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
      const ds = await api.createDataset({
        name,
        language_mode: languageMode,
        target_languages: langs.length ? langs : ["tr"],
        speaker_mode: speakerMode,
        consent_confirmed: consent,
      });
      await onDatasetsChanged();
      onSelectDataset(ds.id);
      onStatus(lang === "tr" ? `Veri seti oluşturuldu: ${ds.name}` : `Dataset created: ${ds.name}`);
    } catch (err: any) {
      onStatus(err.message, "err");
    }
  };

  const toggleRecording = async () => {
    if (!activeDatasetId) {
      onStatus(lang === "tr" ? "Önce bir veri seti oluşturun veya seçin." : "Create or select a dataset first.", "warn");
      return;
    }
    if (recording && recorderRef.current) {
      recorderRef.current.stop();
      setRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunksRef.current = [];
      const mr = new MediaRecorder(stream);
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        try {
          await api.recordClip(activeDatasetId, blob, {
            text: currentPrompt?.text || "",
            language: currentPrompt?.language === "tr-en" ? "tr" : currentPrompt?.language || "tr",
            emotion: currentPrompt?.emotion || "neutral",
            speaker: activeDs?.default_speaker || "speaker_1",
          });
          await onDatasetsChanged();
          setPromptIdx((i) => i + 1);
          onStatus(lang === "tr" ? "Mikrofon klibi kaydedildi." : "Recorded clip saved.");
        } catch (e: any) {
          onStatus(e.message, "err");
        }
      };
      recorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const handleUpload = async (files: FileList | null) => {
    if (!files || !activeDatasetId) return;
    try {
      const res = await api.uploadFiles(activeDatasetId, files);
      await onDatasetsChanged();
      onStatus(
        lang === "tr"
          ? `${res.saved_raw.length} ham dosya ve ${res.imported_clips} hazır klip eklendi.`
          : `Added ${res.saved_raw.length} raw files and ${res.imported_clips} ready clips.`
      );
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const inspectHF = async () => {
    try {
      const info = await api.hfInspect({
        repo_id: hfRepo,
        config_name: hfConfigName.trim() || null,
        split: hfSplit,
        hf_token: hfToken || null,
      });
      setHfSchema(info);
      const sug = info.suggested_columns || {};
      if (sug.audio_col) setHfAudioCol(sug.audio_col);
      if (sug.text_col) setHfTextCol(sug.text_col);
      if (sug.speaker_col) setHfSpeakerCol(sug.speaker_col);
      if (sug.lang_col) setHfLangCol(sug.lang_col);
      if (sug.emotion_col) setHfEmotionCol(sug.emotion_col);
      onStatus(lang === "tr" ? "Hugging Face şeması okundu." : "Hugging Face schema inspected.");
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const pullHF = async () => {
    if (!activeDatasetId) {
      onStatus(lang === "tr" ? "Önce bir veri seti oluşturun." : "Create a dataset first.", "warn");
      return;
    }
    const presetMatch = presets.find((p) => p.repo_id === hfRepo.trim());
    const defaultLang = presetMatch?.languages?.[0] || activeDs?.target_languages?.[0] || "tr";
    const defaultSpk = activeDs?.default_speaker || "speaker_1";
    try {
      const res = await api.importHF(activeDatasetId, {
        repo_id: hfRepo,
        config_name: hfConfigName.trim() || null,
        split: hfSplit,
        audio_col: hfAudioCol,
        text_col: hfTextCol,
        speaker_col: hfSpeakerCol || null,
        speaker_value: hfSpeakerValue || null,
        lang_col: hfLangCol || null,
        emotion_col: hfEmotionCol || null,
        default_language: defaultLang,
        default_speaker: defaultSpk,
        max_clips: hfMaxClips,
        max_minutes: hfMaxMin,
        hf_token: hfToken || null,
      });
      onJobStarted(res.job_id, `HF Import: ${hfRepo}`);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  const pullURL = async () => {
    if (!activeDatasetId) {
      onStatus(lang === "tr" ? "Önce bir veri seti oluşturun." : "Create a dataset first.", "warn");
      return;
    }
    try {
      const res = await api.importURL(activeDatasetId, { url: urlInput });
      onJobStarted(res.job_id, `URL Import`);
    } catch (e: any) {
      onStatus(e.message, "err");
    }
  };

  return (
    <div>
      <section className="card">
        <div className="between">
          <div>
            <h2>{t.step1Title}</h2>
            <p className="muted">{t.step1Desc}</p>
          </div>
          {datasets.length > 0 && (
            <label className="field">
              <span>{t.activeDataset}</span>
              <select value={activeDatasetId || ""} onChange={(e) => onSelectDataset(e.target.value)}>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.clip_count} clips · {d.language_mode})
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <div className="grid-3">
          <label className="field">
            <span>{t.dsName}</span>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field">
            <span>{t.langMode}</span>
            <select value={languageMode} onChange={(e) => setLanguageMode(e.target.value as any)}>
              <option value="monolingual">{lang === "tr" ? "Tek Dilli" : "Monolingual"}</option>
              <option value="bilingual">{lang === "tr" ? "İki Dilli (ör. TR + EN)" : "Bilingual (e.g. TR + EN)"}</option>
              <option value="multilingual">{lang === "tr" ? "Çok Dilli" : "Multilingual"}</option>
            </select>
          </label>
          <label className="field">
            <span>{t.speakerMode}</span>
            <select value={speakerMode} onChange={(e) => setSpeakerMode(e.target.value as any)}>
              <option value="single">{t.singleSpk}</option>
              <option value="multi">{t.multiSpk}</option>
            </select>
          </label>
        </div>

        <div className="between" style={{ marginTop: 14 }}>
          <label className="field" style={{ minWidth: 220 }}>
            <span>{t.targetLangs}</span>
            <input type="text" value={targetLangs} onChange={(e) => setTargetLangs(e.target.value)} />
          </label>
          <label className="row" style={{ fontSize: "0.86rem", cursor: "pointer" }}>
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            <span>{t.consentLabel}</span>
          </label>
          <button className="primary" type="button" disabled={!consent || !name.trim()} onClick={createDataset}>
            {t.createDs}
          </button>
        </div>
      </section>

      <section className="card">
        <div className="tabs">
          {(["hf", "mic", "upload", "url"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              className={`tab-btn ${sourceTab === tab ? "active" : ""}`}
              onClick={() => setSourceTab(tab)}
            >
              {t.tabs[tab]}
            </button>
          ))}
        </div>

        {sourceTab === "hf" && (
          <div>
            <div className="models-grid" style={{ marginBottom: 14 }}>
              {presets.map((p) => (
                <div
                  key={p.repo_id}
                  className={`model-card ${hfRepo === p.repo_id ? "selected" : ""}`}
                  onClick={() => setHfRepo(p.repo_id)}
                >
                  <h3>{p.title}</h3>
                  <div className="badges">
                    <span className="pill cyan">{p.languages.join(", ").toUpperCase()}</span>
                    <span className="pill">{p.style}</span>
                    <span className="pill amber">{p.speaker_mode}</span>
                  </div>
                  <div className="muted" style={{ margin: 0, fontSize: "0.78rem" }}>
                    {p.repo_id}
                  </div>
                </div>
              ))}
            </div>
            <div className="grid-3">
              <label className="field">
                <span>Hugging Face Repo ID</span>
                <input type="text" value={hfRepo} onChange={(e) => setHfRepo(e.target.value)} />
              </label>
              <label className="field">
                <span>{t.maxClips}</span>
                <input type="number" min={1} max={5000} value={hfMaxClips} onChange={(e) => setHfMaxClips(Number(e.target.value))} />
              </label>
              <label className="field">
                <span>{t.maxMin}</span>
                <input type="number" min={1} max={240} value={hfMaxMin} onChange={(e) => setHfMaxMin(Number(e.target.value))} />
              </label>
              <label className="field">
                <span>Audio Column</span>
                <input type="text" value={hfAudioCol} onChange={(e) => setHfAudioCol(e.target.value)} />
              </label>
              <label className="field">
                <span>Text Column</span>
                <input type="text" value={hfTextCol} onChange={(e) => setHfTextCol(e.target.value)} />
              </label>
              <label className="field">
                <span>Speaker Column / Filter</span>
                <div className="row">
                  <input type="text" placeholder="speaker_id" value={hfSpeakerCol} onChange={(e) => setHfSpeakerCol(e.target.value)} style={{ flex: 1 }} />
                  <input type="text" placeholder="value" value={hfSpeakerValue} onChange={(e) => setHfSpeakerValue(e.target.value)} style={{ width: 96 }} />
                </div>
              </label>
              <label className="field">
                <span>Split</span>
                <input type="text" value={hfSplit} onChange={(e) => setHfSplit(e.target.value)} />
              </label>
              <label className="field">
                <span>Config Name (optional)</span>
                <input type="text" placeholder="default" value={hfConfigName} onChange={(e) => setHfConfigName(e.target.value)} />
              </label>
              <label className="field">
                <span>Language Column</span>
                <input type="text" value={hfLangCol} onChange={(e) => setHfLangCol(e.target.value)} />
              </label>
              <label className="field">
                <span>Emotion Column</span>
                <input type="text" placeholder="emotion" value={hfEmotionCol} onChange={(e) => setHfEmotionCol(e.target.value)} />
              </label>
              <label className="field">
                <span>HF Token (optional, never saved)</span>
                <input type="password" value={hfToken} onChange={(e) => setHfToken(e.target.value)} placeholder="hf_..." />
              </label>
            </div>
            <div className="row" style={{ marginTop: 14 }}>
              <button className="secondary" type="button" onClick={inspectHF}>{t.hfInspect}</button>
              <button className="primary" type="button" onClick={pullHF}>{t.hfPull}</button>
            </div>
            {hfSchema && (
              <pre className="log-box" style={{ marginTop: 12 }}>
                {JSON.stringify(hfSchema.sample_rows, null, 2)}
              </pre>
            )}
          </div>
        )}

        {sourceTab === "mic" && (
          <div>
            <div className="row" style={{ marginBottom: 12 }}>
              {(["tr", "en", "bilingual"] as const).map((d) => (
                <button key={d} type="button" className={`tab-btn ${promptDeck === d ? "active" : ""}`} onClick={() => { setPromptDeck(d); setPromptIdx(0); }}>
                  {d.toUpperCase()}
                </button>
              ))}
            </div>
            <div className="notice" style={{ fontSize: "1rem" }}>
              <div className="badges" style={{ marginBottom: 6 }}>
                <span className="pill amber">{currentPrompt?.emotion || "neutral"}</span>
                <span className="pill cyan">{currentPrompt?.language || promptDeck}</span>
                <span className="pill">{promptIdx + 1} / {currentDeck.length || 1}</span>
              </div>
              {currentPrompt?.text || (lang === "tr" ? "Kayıt metni yükleniyor..." : "Loading prompt...")}
            </div>
            <div className="row">
              <button type="button" className={recording ? "danger" : "primary"} onClick={toggleRecording}>
                {recording ? t.stopRec : t.startRec}
              </button>
              <button type="button" className="secondary" onClick={() => setPromptIdx((i) => i + 1)}>
                {lang === "tr" ? "Sonraki Metin" : "Next Prompt"}
              </button>
            </div>
          </div>
        )}

        {sourceTab === "upload" && (
          <div>
            <p className="muted">
              {lang === "tr"
                ? "WAV, MP3, FLAC, OGG, M4A veya hazır LJSpeech (metadata.csv + wavs/) / manifest.jsonl ZIP yükleyebilirsiniz."
                : "Upload WAV, MP3, FLAC, OGG, M4A files or a pre-labeled LJSpeech / manifest.jsonl ZIP archive."}
            </p>
            <input
              type="file"
              multiple
              accept=".wav,.mp3,.flac,.ogg,.m4a,.zip"
              onChange={(e) => handleUpload(e.target.files)}
            />
          </div>
        )}

        {sourceTab === "url" && (
          <div className="row">
            <input
              type="url"
              placeholder="https://example.com/voice-dataset.zip"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              style={{ flex: 1, minWidth: 260 }}
            />
            <button type="button" className="primary" onClick={pullURL} disabled={!urlInput.trim()}>
              {t.urlPull}
            </button>
          </div>
        )}
      </section>
    </div>
  );
};

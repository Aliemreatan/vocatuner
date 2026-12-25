import React, { useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import { Step1Sources } from "./components/Step1Sources";
import { Step2Prepare } from "./components/Step2Prepare";
import { Step3Train } from "./components/Step3Train";
import { Step4Playground } from "./components/Step4Playground";
import { TEXT, type Lang } from "./i18n";
import type { DatasetItem, JobEvent, ModelItem, SystemStatus } from "./types";

export default function App() {
  const [lang, setLang] = useState<Lang>("tr");
  const [step, setStep] = useState<number>(0); // 0=Sources,1=Prepare,2=Train,3=Test
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [models, setModels] = useState<ModelItem[]>([]);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>("dry_run");
  const userPickedModelRef = useRef(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJobLabel, setActiveJobLabel] = useState<string>("");
  const [jobEvents, setJobEvents] = useState<JobEvent[]>([]);
  const [banner, setBanner] = useState<{ msg: string; tone: "info" | "warn" | "err" } | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);
  const unsubRef = useRef<(() => void) | null>(null);

  const t = TEXT[lang];

  const notify = (msg: string, tone: "info" | "warn" | "err" = "info") => setBanner({ msg, tone });

  const handleSelectModel = (id: string) => {
    userPickedModelRef.current = true;
    setSelectedModelId(id);
  };

  const refreshAll = async () => {
    try {
      const [st, m, ds] = await Promise.all([api.status(), api.models(), api.datasets()]);
      setStatus(st);
      setModels(m.models);
      setDatasets(ds.datasets);
      if (!activeDatasetId && ds.datasets[0]) {
        setActiveDatasetId(ds.datasets[0].id);
      }
      if (!userPickedModelRef.current && m.models.length > 0) {
        const preferred =
          st.tier === "cpu_only"
            ? "dry_run"
            : st.tier === "t4_16gb"
              ? "zonos3_mini"
              : "voxcpm2";
        if (m.models.some((x) => x.id === preferred)) {
          setSelectedModelId(preferred);
        }
      }
    } catch (e: any) {
      notify(e.message, "err");
    }
  };

  useEffect(() => {
    refreshAll();
    return () => unsubRef.current?.();
  }, []);

  const handleJobStarted = (jobId: string, label: string) => {
    unsubRef.current?.();
    setActiveJobId(jobId);
    setActiveJobLabel(label);
    setJobEvents([]);
    unsubRef.current = api.subscribeJob(
      jobId,
      (ev) => setJobEvents((prev) => [...prev.slice(-499), ev]),
      () => {
        setActiveJobId(null);
        setRefreshToken((n) => n + 1);
        refreshAll();
      }
    );
  };

  const handleCancelJob = async () => {
    if (!activeJobId) return;
    try {
      await api.cancelJob(activeJobId);
      notify(lang === "tr" ? "Durdurma isteği gönderildi." : "Cancellation requested.", "warn");
    } catch (e: any) {
      notify(e.message, "err");
    }
  };

  const hwBadge = status
    ? `${status.runtime_env.toUpperCase()} · ${status.os_name.toUpperCase()} · ${
        status.gpu_name ? `${status.gpu_name} (${Math.round((status.vram_total_mb || 0) / 1024)} GB)` : "CPU Mode"
      }`
    : "Detecting...";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <path d="M3 12H6L8.5 5L12 19L15 8L17.5 12H21" stroke="#22d3ee" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div>
            <h1>VocaTuner</h1>
            <p>{t.brandSub}</p>
          </div>
        </div>
        <div className="topbar-meta">
          <span className={`pill ${status?.tier === "cpu_only" ? "amber" : "cyan"}`}>{hwBadge}</span>
          {activeJobId && <span className="pill ok">Active: {activeJobLabel}</span>}
          <button
            type="button"
            className="secondary"
            onClick={() => setLang((prev) => (prev === "tr" ? "en" : "tr"))}
          >
            {lang === "tr" ? "EN" : "TR"}
          </button>
        </div>
      </header>

      <nav className="stepper" aria-label="Studio Workflow">
        {t.steps.map((label, idx) => (
          <button
            key={label}
            type="button"
            className={`step-btn ${step === idx ? "active" : ""}`}
            onClick={() => setStep(idx)}
          >
            {label}
          </button>
        ))}
      </nav>

      {banner && (
        <div className={`notice ${banner.tone === "warn" ? "warn" : banner.tone === "err" ? "err" : ""}`}>
          <div className="between">
            <span>{banner.msg}</span>
            <button type="button" className="chip" onClick={() => setBanner(null)}>x</button>
          </div>
        </div>
      )}

      {step === 0 && (
        <Step1Sources
          lang={lang}
          datasets={datasets}
          activeDatasetId={activeDatasetId}
          onSelectDataset={setActiveDatasetId}
          onDatasetsChanged={refreshAll}
          onJobStarted={handleJobStarted}
          onStatus={notify}
        />
      )}
      {step === 1 && (
        <Step2Prepare
          lang={lang}
          datasetId={activeDatasetId}
          refreshToken={refreshToken}
          onJobStarted={handleJobStarted}
          onStatus={notify}
        />
      )}
      {step === 2 && (
        <Step3Train
          lang={lang}
          datasetId={activeDatasetId}
          models={models}
          selectedModelId={selectedModelId}
          onSelectModel={handleSelectModel}
          onModelsChanged={refreshAll}
          activeJobId={activeJobId}
          jobEvents={jobEvents}
          onJobStarted={handleJobStarted}
          onCancelJob={handleCancelJob}
          onStatus={notify}
        />
      )}
      {step === 3 && (
        <Step4Playground
          lang={lang}
          models={models}
          activeDatasetId={activeDatasetId}
          selectedModelId={selectedModelId}
          onStatus={notify}
        />
      )}
    </div>
  );
}

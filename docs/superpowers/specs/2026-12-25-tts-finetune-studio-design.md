# TTS Fine-Tune Studio — Tasarım Dokümanı

**Tarih:** 2026-12-25  
**Proje Adı:** `VocaTuner` (`vocatuner`, GitHub: `Aliemreatan/vocatuner`)  
**Seçilen Mimari:** Yaklaşım A — Modüler FastAPI Çekirdeği + Önceden Derlenmiş Web Stüdyosu + İzole Model Runner Ortamları  
**Durum:** Onaylandı (2026-12-25)

---

## 1. Amaç ve Kapsam

**TTS Fine-Tune Studio** (`tts-finetune-studio`), hem **eski/klasik ve hafif** hem de **yeni nesil duygulu ve ifadeli** açık kaynak Text-to-Speech (TTS) modellerini küçük ses verileriyle fine-tune ederek insanların kendi seslerini veya izinli başka sesleri klonlamasını sağlayan, taşınabilir ve kendi kendine yeten bir web uygulamasıdır.

### Temel Kullanım Senaryosu ve Taşınabilirlik
Kullanıcılar uygulamayı aynı kod tabanıyla ve ek yapılandırma karmaşası olmadan şu ortamlarda başlatabilmelidir:
- **Birincil Platform — Google Colab** (ücretsiz T4 16 GB, L4 24 GB, A100 40/80 GB)
- **Birincil Platform — Yerel Windows 10/11 (Native Python / PowerShell + NVIDIA GPU)** *(WSL2 / Docker Desktop gerekmeden doğrudan çalışır)*
- **Linux / RunPod / Vast.ai / Kaggle Notebooks** veya WSL2 + Docker GPU sunucuları
- **CPU-only ortamlar** (Piper çıkarımı, veri hazırlama ve uçtan uca `dry_run` önizleme/testi)

Uygulama açıldığı anda donanım (GPU, VRAM, CPU, RAM, disk), işletim sistemi ve çalışma ortamını (`colab`, `kaggle`, `runpod`, `local`) algılar; donanıma ve işletim sistemine uygun model ve eğitim profillerini otomatik olarak öne çıkarır.

### Dil Desteği
- **Model ve veri tarafında:** Tek dilli (`monolingual`), **iki dilli (`bilingual`, ör. Türkçe + İngilizce)** ve **çok dilli / diller arası (`multilingual` / cross-lingual)** ses klonlama ve fine-tune desteği birinci sınıf bir özelliktir.
- **Arayüz tarafında:** Varsayılan **Türkçe**, üst çubukta tek tıkla **İngilizce** geçiş.

---

## 2. Hedefler, Kapsam Dışı (Non-Goals) ve Kaçınılacaklar (Anti-Goals)

### Hedefler (v1)
1. **Tek komut / tek Colab hücresi ile başlatma:** Çalışma zamanında (runtime) Node.js gerektirmez. FastAPI, önceden derlenmiş statik React arayüzünü tek portta (`7860`) sunar. Colab başlatıcısı arayüzü yerel Colab port proxy (`serve_kernel_port_as_window`) veya isteğe bağlı `cloudflared` tüneliyle açar ve Google Drive kalıcılığı sunar.
2. **Hibrit kullanıcı deneyimi (Seçenek 3):**
   - Varsayılan akış 4 adımlı sade stüdyo sihirbazıdır: **1. Veri Kaynağı → 2. Hazırlık & Etiket → 3. Küçük Fine-Tune → 4. Test & Dışa Aktar**.
   - İsteyen kullanıcılar tek tuşla **Gelişmiş Ayarlar** çekmecesini açarak LoRA rank/alpha, learning rate, epoch/step, batch/grad accumulation, iki dilli dengeleme oranı, resume checkpoint ve Drive/Hugging Face Hub dışa aktarım ayarlarını düzenleyebilir veya hazır etiketli veri yükleyebilir.
3. **4 Veri Toplama Kaynağı:**
   - **Kılavuzlu mikrofon kaydı:** Tarayıcıdan doğrudan kayıt; Türkçe, İngilizce ve iki dilli/duygulu hazır okuma metinleri.
   - **Yerel dosya / hazır veri yükleme:** Ham ses dosyaları (`WAV`, `MP3`, `M4A`, `FLAC`, `OGG`) veya transkriptli hazır LJSpeech (`metadata.csv` + `wavs/`) / `manifest.jsonl` arşivi.
   - **Hugging Face tek tıkla çekme (zorunlu streaming modu):** Hazır Türkçe/İngilizce/duygulu veri seti önerileri (`atasoglu/turkish-emotional-speech-11h`, `serdarcaglar/turkish-tts-audiobooks`, `MrDragonFox/Elise`, `keithito/lj_speech`) ve özel Hugging Face `repo_id` ile şema önizleme (`inspect`), konuşmacı/dil filtresi ve `max_clips` / `max_minutes` sınırı.
   - **Harici URL / arşiv indirme:** Doğrudan herkese açık ses dosyası URL'leri ve `.zip` / `.tar.gz` arşivleri (boyut sınırı, MIME/magic-byte kontrolü, zip-slip ve SSRF koruması ile).
4. **Otomatik çok dilli veri hazırlama hattı:** `ffmpeg`/`soundfile` normalizasyonu (mono, sessizlik kırpma, ses seviyesi dengeleme), VAD bölme (2–12 sn), `faster-whisper` ile otomatik yazıya dökme ve klip bazında dil algılama, etkileşimli ses oynatıcı + transkript/dil/duygu etiketi düzenleyici, kanonik `manifest.jsonl` ve iki dilli dağılım teşhisi.
5. **Birleşik çoklu model kataloğu ve izole ortamlar:** 7 gerçek açık kaynak TTS modeli + GPU'suz/CI doğrulama için 1 dahili `dry_run` simülatör adaptörü. Her model kartında açık lisans ve VRAM uyumluluk rozetleri; bağımlılık çakışmalarını önlemek için model başına **tembel (lazy) kurulan izole `uv`/venv ortamları**.
6. **Canlı eğitim izleme ve A/B test stüdyosu:** SSE üzerinden canlı loss eğrisi, step/epoch/ETA, GPU VRAM kullanımı, log akışı, güvenli durdurma ve kaldığı yerden devam (resume). Test ekranında **Taban Model (Base Zero-Shot) vs Fine-Tune Checkpoint** yan yana A/B dinleme, modele özgü duygu kontrolleri, WAV/checkpoint indirme ve isteğe bağlı Hugging Face Hub yükleme.

### Kapsam Dışı (Non-Goals — v1)
- Kullanıcı hesapları, kimlik doğrulama, faturalandırma veya uzak GPU kümesi kiralama/provizyonlama içeren çok kiracılı (multi-tenant) SaaS altyapısı.
- Binlerce saatlik ham veriyle sıfırdan (from-scratch) temel TTS modeli eğitimi.
- Gerçek zamanlı WebRTC telefon/çağrı merkezi akış sunucusu.
- DRM korumalı içerik veya YouTube/video platformlarından veri kazıma (`yt-dlp` v1 dışında bırakıldı; harici URL özelliği yalnızca doğrudan ses dosyaları ve arşivleri kapsar).

### Kaçınılacaklar (Anti-Goals)
- 7 farklı TTS kütüphanesini tek bir paylaşımlı Python ortamına kurmak (paket/PyTorch çakışmaları garanti edilir).
- Hugging Face veri setlerini `max_clips` / `max_minutes` sınırı olmadan tamamen indirerek Colab diskini veya RAM'ini doldurmak.
- Ticari kullanıma kapalı (`XTTS-v2`, `F5-TTS`) veya copyleft (`Piper` GPL-3.0) lisanslarını gizlemek.
- Colab T4 (16 GB) üzerinde ön uyarı ve uyumlu preset olmadan sessiz CUDA OOM çökmelerine izin vermek.
- Colab veya RunPod kullanıcısını Node.js kurmaya veya birden fazla terminal açmaya zorlamak.

---

## 3. Değerlendirilen Yaklaşımlar (Approaches)

| Yaklaşım | Özet | Artıları | Eksileri | Karar |
| :--- | :--- | :--- | :--- | :--- |
| **Yaklaşım A: Modüler FastAPI + Derlenmiş Web Stüdyosu + İzole Runner'lar** | Tek portta FastAPI backend + önceden derlenmiş React/TS/Vite statik arayüz + her TTS modeli için ayrı `uv`/venv alt süreç adaptörü (JSONL protokolü). | Gerçek stüdyo UX (sihirbaz, satır içi etiket/transkript editörü, canlı grafik, A/B oynatıcı); sıfır bağımlılık çakışması; runtime'da Node.js gerekmez; yeni model eklemek kolaydır. | Saf Gradio'ya göre backend + frontend + runner protokolü olarak daha fazla katman içerir. | **Seçildi** (kullanıcı onayı ile) |
| **Yaklaşım B: Saf Python Gradio + İzole Alt Süreçler** | Tüm arayüz Gradio sekmeleriyle yazılır; eğitim izole alt süreçlerde koşar. | Kod tabanı daha küçüktür; Colab'da `share=True` yerleşik gelir. | 4 adımlı hibrit sihirbaz, satır içi transkript + duygu etiketi düzenleme, kılavuzlu mikrofon kaydı ve basit↔gelişmiş geçiş Gradio'da hızla karmaşık sekme yığınına dönüşür. | Reddedildi |
| **Yaklaşım C: Veri Hazırlama Arayüzü + Notebook/Script Üretici** | Web arayüzü yalnızca ses toplama/temizleme/etiketleme yapar ve seçilen model için `.ipynb` + eğitim paketi indirir. | En hafif yapı; GPU'suz bilgisayarda hazırlık yapıp eğitimi dışarı taşımaya uygundur. | Colab/RunPod üzerinde tek ekrandan canlı fine-tune izleme ve anında A/B ses klon testi bütünlüğünü bozar. | Reddedildi |

---

## 4. Kısıtlar, Donanım Algılama ve Taşınabilirlik

### Donanım Algılama (`hardware.py`)
Sunucu açılışında ve `GET /api/v1/system/status` çağrısında CUDA GPU adı, toplam/boş VRAM, CPU çekirdek sayısı, RAM, boş disk alanı ve `ffmpeg` / `uv` varlığı taranır. Donanım katmanları:
- `cpu_only`: CUDA GPU yok (veya VRAM < 8 GB) — yalnızca `dry_run`, veri hazırlama ve Piper CPU çıkarımı varsayılan açıktır.
- `t4_16gb`: 12–18 GB VRAM (ör. Colab T4 16 GB, Kaggle T4/P100) — T4 uyumlu küçük LoRA ve klasik modeller öne çıkarılır.
- `gpu_24gb`: 19–32 GB VRAM (ör. L4 24 GB, RTX 3090/4090) — tüm modeller tam desteklenir.
- `gpu_40gb_plus`: > 32 GB VRAM (ör. A100/H100) — yüksek batch/SFT profilleri açılır.

### Ortam Algılama (`config.py`)
- `colab`: `/content` dizini ve `google.colab` modülü/ortam değişkenleri mevcut.
- `kaggle`: `/kaggle` dizini mevcut.
- `runpod`: `RUNPOD_POD_ID` ortam değişkeni mevcut.
- `local`: yukarıdakilerin hiçbiri yoksa.

### Depolama Düzeni
Ana veri dizini `--data-dir` (veya `TTS_STUDIO_DATA_DIR`) ile yapılandırılır. Varsayılan olarak yerelde `~/.tts-finetune-studio`, Colab'da Google Drive bağlıysa `/content/drive/MyDrive/tts-finetune-studio` kullanılır:

```text
<data_dir>/
  studio.db                       # SQLite: datasets, clips, jobs, checkpoints, samples
  datasets/
    <dataset_id>/
      raw/                        # Ham yüklenen/indirilen/kaydedilen sesler
      clips/                      # Normalleştirilmiş/kesilmiş mono PCM WAV klipler
      manifest.jsonl              # Kanonik veri seti manifest dosyası
  jobs/
    <job_id>/
      config.json                 # Seçilen model, preset, gelişmiş ayarlar, dil dengesi
      prepared/                   # Modele özgü dönüştürülmüş eğitim verisi
      logs.jsonl                  # Alt süreç log kaydı
      metrics.jsonl               # Step/epoch/loss/VRAM/ETA zaman serisi
      checkpoints/                # Kaydedilen LoRA/model checkpoint'leri
  samples/
    <sample_id>.wav               # A/B test ve önizleme ses çıktıları
```

**İzole ortam dizini (`envs/`):** Model sanal ortamları (`--envs-dir` / `TTS_STUDIO_ENVS_DIR`) Colab'da Google Drive kotasını doldurmamak için varsayılan olarak hızlı yerel geçici diskte (`/tmp/tts-finetune-envs`), yerel/RunPod ortamlarda ise `<data_dir>/envs/<model_id>/` altında tutulur.

### Çapraz Platform ve Yerel Windows Desteği
- **Yol ve venv soyutlaması:** Tüm dosya yolları `pathlib.Path` ile yönetilir; izole venv çözücüsü Windows'ta `<venv>/Scripts/python.exe`, POSIX (Linux/Colab/macOS) ortamlarında `<venv>/bin/python` yolunu otomatik seçer.
- **Çapraz platform iş iptali (`cancel.flag` + işletim sistemi sinyalleri):** Her runner script'i adım sınırlarında `<job_dir>/cancel.flag` dosyasını kontrol ederek güvenli biçimde (son checkpoint'i kaydedip) kapanır; ek olarak Windows'ta `CREATE_NEW_PROCESS_GROUP` + `CTRL_BREAK_EVENT` (zaman aşımında `taskkill /T /F`), POSIX ortamlarında `start_new_session=True` + `SIGTERM` (zaman aşımında `SIGKILL`) uygulanır.
- **Tek tıkla yerel Windows başlatıcıları:** `scripts/start_windows.ps1` ve `scripts/start_windows.bat` dosyaları Python, CUDA GPU ve `ffmpeg` kurulumunu otomatik denetler; `ffmpeg` eksikse `winget install Gyan.FFmpeg` önerisini gösterir, sunucuyu başlatır ve erişim token'lı arayüz URL'ini varsayılan tarayıcıda açar.

### Başlatma, Erişim Güvenliği ve Paketleme
- **Ağ ve tek kullanıcılı erişim kontrolü:** Yerelde varsayılan olarak `127.0.0.1:7860` adresine bağlanır (`--host 0.0.0.0` ile açılabilir). Colab `cloudflared` tüneli veya RunPod gibi dışa açık ortamlarda başlangıçta otomatik üretilen (veya `TTS_STUDIO_TOKEN` ile verilen) tek kullanıcılı bir erişim belirteci zorunludur (`?token=...` girişinden `HttpOnly` çerez atanır; böylece tarayıcının `EventSource` SSE bağlantıları ek başlık olmadan çalışır). Yalnızca strictly-local kullanımda `--no-auth` bayrağıyla kapatılabilir.
- **Paketleme ve dağıtım:** Git reposu + `pyproject.toml` Python paketi (`pip install -e .` veya `pip install git+...`) olarak dağıtılır. Derlenmiş React arayüzü (`backend/tts_studio/static/`) Git deposuna dahil edilerek (commit edilerek) Colab/RunPod/Windows kurulumlarında gerçekten sıfır Node.js şartı sağlanır.
- `notebooks/colab_launcher.ipynb`:
  1. GPU kontrolü ve isteğe bağlı Google Drive bağlama (`mount`).
  2. Çekirdek paketi kurup FastAPI sunucusunu arka planda başlatma ve erişim token'lı URL'i yazdırma.
  3. `google.colab.output.serve_kernel_port_as_window(7860)` ile doğrudan pencere ve isteğe bağlı `cloudflared` quick tunnel URL'i sunma.
- `scripts/start_windows.ps1` ve `scripts/start_windows.bat`: Native Windows 10/11 tek tıkla başlatma.
- `docker/Dockerfile` ve `scripts/start_runpod.sh`: RunPod ve Linux/WSL2 Docker GPU (`--gpus all -p 7860:7860`) için hazır kurulum.

---

## 5. Desteklenen TTS Modelleri Kataloğu (Model Adapter Roster)

### Sıfır Ön-İndirme (On-Demand) Politikası
Katalogda **7 gerçek TTS modeli** (yeni nesil duygulu/çok dilli + eski/klasik/hafif) ve **1 dahili `dry_run` doğrulama adaptörü** hafif eklenti tanımları olarak yer alır. **Kurulum veya geliştirme sırasında hiçbir model ağırlığı ya da model sanal ortamı önceden indirilmez.** Sanal ortamlar ve model ağırlıkları yalnızca kullanıcı bir modeli seçip **“Ortamı Hazırla”** veya eğitim/çıkarım başlattığında indirilir. Yerel doğrulama ve CI testleri yalnızca `dry_run` adaptörünü ve çok küçük sentetik test seslerini kullanır.

### Kullanıcı Tarafından Model / Checkpoint Ekleme
Kullanıcılar kaynak koduna dokunmadan iki farklı yolla katalog dışından model ekleyebilir:
1. **Taban checkpoint geçersiz kılma (`base_model_override`):** Mevcut herhangi bir adaptörde (ör. `orpheus_3b`, `voxcpm2`, `piper_vits`, `qwen3_tts`, `f5_tts`, `xtts_v2`) topluluk tarafından eğitilmiş bir Hugging Face repo ID'si (ör. Türkçe ince ayarlı bir base model) doğrudan girilebilir.
2. **Özel model kaydı (`POST /api/v1/models/custom`):** Arayüzdeki **“+ Kendi Modelini / Checkpoint'ini Ekle”** penceresinden yeni bir model kartı (`studio.db` içine) eklenebilir; bu kayıt genel Hugging Face/PEFT LoRA şablonu veya özel CLI komut şablonu adaptörüyle çalıştırılır.

| Model ID | Görünen Ad | Kategori | Kaynak Paket / Repo | Varsayılan Base Checkpoint & v1 Eğitim Yöntemi | Lisans ve Ticari Durum | Hedef Örnekleme Hızı | Min / Önerilen VRAM | Windows Desteği (`windows_support`) | Konuşmacı Modu | Diller | Duygu / Stil Kontrolü |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `voxcpm2` | VoxCPM 2 | Yeni Nesil Duygulu | `voxcpm` (`OpenBMB/VoxCPM`) + `peft` | `openbmb/VoxCPM2` — **Yalnızca LoRA** (Full SFT v2'ye bırakıldı) | **Apache-2.0** (Ticari OK) | 48 kHz | 20 GB / 24 GB | `native` | Tek & Çoklu | 30 dil: **TR (#1)** ve EN dahil | Referans klip prompt / voice design prompt / promptsuz LoRA |
| `zonos3_mini` | ZONOS3-Mini (0.8B) | Yeni Nesil Duygulu | `git+https://github.com/Zyphra/Zonos.git` | `Zyphra/ZONOS3-Mini` — **Konuşmacı koşullandırma + LoRA desteklenirse opsiyonel** | **Apache-2.0** (Ticari OK) | 44.1 kHz | 12 GB / 16 GB *(T4 Uyumlu)* | `native_fallback` *(saf PyTorch transformer; Linux/Colab'da hibrit kernel)* | Tek & Çoklu | 22 dil: **TR (#2)** ve EN dahil | Doğrudan duygu kaydırıcıları (`happy`, `sad`, `angry`, `fear`, `neutral`), perde (pitch), hız |
| `orpheus_3b` | Orpheus TTS 3B | Yeni Nesil Duygulu | `unsloth` + `snac` + `transformers` (`canopyai/Orpheus-TTS`) | `canopyai/orpheus-3b-0.1-pretrained` — **VRAM'e göre otomatik LoRA** (Linux/Colab'da Unsloth 4-bit/16-bit; Windows'ta `transformers + peft + bitsandbytes`) | **Apache-2.0** (Ticari OK) | 24 kHz (SNAC) | **14 GB** / 24 GB *(4-bit T4 Uyumlu)* | `native_fallback` *(Windows'ta Unsloth/Triton yerine `transformers+peft+bitsandbytes`)* | Tek & Çoklu | EN + çok dilli / TR fine-tune edilebilir | Metin içi etiketler (`<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`) |
| `qwen3_tts` | Qwen3-TTS 1.7B Base | Yeni Nesil Duygulu | `qwen-tts` (`QwenLM/Qwen3-TTS`) + `peft` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` — **PEFT LoRA** (çıkarımda `lora_scale` 0.3–0.35) | **Apache-2.0** (Ticari OK) | 24 kHz (12.5 Hz codec) | 16 GB / 24 GB | `native` | Tek & Çoklu | 10 temel dil (EN, DE, FR, ES, IT, PT, RU, ZH, JA, KO); **TR adaptasyon uyarısı** | Doğal dil stil talimatı + 3 sn ref klip + `lora_scale` |
| `f5_tts` | F5-TTS (v1 Base) | Yeni Nesil Duygulu | `f5-tts` (`SWivid/F5-TTS`) + `peft` | `SWivid/F5-TTS` (`F5TTS_v1_Base`) — **Resmi `finetune_cli` + küçük veri adaptasyonu** | **MIT kod / CC-BY-NC ağırlık** (Ticari Değil) | 24 kHz | **12 GB** / 24 GB *(T4 Uyumlu)* | `native` | Tek & Çoklu | EN, ZH + diller arası/iki dilli | Referans ses tonu ve prosodi transferi |
| `xtts_v2` | Coqui XTTS-v2 | Eski / Klasik | `coqui-tts` (`idiap/coqui-ai-TTS` fork) | `tts_models/multilingual/multi-dataset/xtts_v2` — **GPT encoder SFT** | **Coqui Public License** (Ticari Değil) | 22.05 kHz | **12 GB** / 16 GB *(T4 Uyumlu)* | `native` | Tek & Çoklu | 17 yerleşik dil: **TR & EN** dahil | Referans klip duygusu + `temperature` / `speed` |
| `piper_vits` | Piper (VITS) | Eski / Hafif | `piper-tts` / `OHF-Voice/piper1-gpl` + `espeak-ng` | Dil başına eşlenen temel VITS checkpoint (TR/EN seçilebilir veya özel yol) — **Fine-tune + `.onnx`/`.onnx.json` CPU dışa aktarımı** | **GPL-3.0** (Copyleft) | 22.05 kHz | **8 GB GPU eğitim / CPU çıkarım** | `native` | **Yalnızca Tek** *(çok konuşmacılı veride 1 konuşmacı seçilir)* | `espeak-ng` ile çok dil: **TR & EN** dahil | `length_scale`, `noise_scale` (hız / vurgu varyansı) |
| `dry_run` | Demo / Dry-Run Simülatör | Geliştirme & CPU Doğrulama | Dahili Python (ek bağımlılık yok) | Dahili — Simüle edilmiş fine-tune döngüsü | Dahili | 24 kHz | **CPU only** | `native` | Tek & Çoklu | Tümü (`tr`, `en`, iki dilli) | Etiket/kaydırıcı bilgisini işler ve doğrulanabilir sentetik WAV üretir |

### Colab T4 (16 GB), Windows ve Çoklu Konuşmacı Uyumluluk Politikası
- Arayüzde `orpheus_3b` (4-bit LoRA), `zonos3_mini`, `f5_tts`, `xtts_v2` ve `piper_vits` modelleri **“Colab T4 Uyumlu”** rozetiyle öne çıkarılır; `voxcpm2` ve `qwen3_tts` için T4 sınıfı GPU'larda **“24 GB+ GPU Önerilir”** uyarısı gösterilir (Gelişmiş modda kullanıcı onay vererek deneyebilir).
- Windows üzerinde çalışırken her kart `native` veya `native_fallback` rozetini gösterir; `orpheus_3b` ve `zonos3_mini` adaptörleri Windows'ta ek kullanıcı müdahalesi gerektirmeden uyumlu yola geçer.
- `qwen3_tts` Türkçe seçildiğinde ve `f5_tts`/`xtts_v2` seçildiğinde lisans/dil uyarıları hem model kartında hem de eğitim başlatma özetinde açıkça yer alır.
- `piper_vits` dışındaki 6 gerçek model ve `dry_run` hem tek konuşmacılı hem çok konuşmacılı veri setlerini destekler. `piper_vits` çok konuşmacılı bir veri setiyle seçilirse arayüz kullanıcıdan 1 hedef konuşmacı seçmesini ister.

*(Not: Chatterbox Ağustos 2026'da bakımdan kaldırıldığı ve görünmez filigran eklediği için v1 kataloğuna alınmamıştır; kullanıcılar isterse özel model ekleme penceresinden veya gelecekte yeni adaptör olarak ekleyebilir.)*

---

## 6. İzole Ortam ve Alt Süreç Protokolü

### Çekirdek Ortam (Core Env)
İnce Python 3.10–3.12 ortamı: `fastapi`, `uvicorn`, `pydantic`, `aiosqlite`, `httpx`, `soundfile`, `numpy`, `faster-whisper`, `datasets`, `huggingface_hub`, `python-multipart`, `sse-starlette`.  
Sistem aracı: `ffmpeg` (açılışta kontrol edilir; yoksa kurulum ipucu gösterilir) ve isteğe bağlı `espeak-ng` (Piper için) / `uv` (hızlı venv kurulumu için).

### Model Bazlı Venv Yöneticisi (`env_manager.py`)
- `uv` kuruluysa `uv venv` + `uv pip install` kullanılır (Colab'da hızlı kurulum); yoksa `python -m venv` + `pip` yedek olarak devreye girer.
- Her modelin ortamı yalnızca kullanıcı **“Ortamı Hazırla”** butonuna bastığında veya o modelle eğitim/çıkarım başlattığında (tembel kurulum) kurulur.
- Kurulum çıktıları SSE üzerinden canlı akar. Başarılı kurulum sonrasında sabit paket sürümlerini kaydeden `.ready.json` oluşturulur; sonraki açılışlarda kurulum kontrolü anında yapılır.

### Standart Adaptör Arayüzü (`models/base.py`)
Her adaptör şu sözleşmeyi uygular:
- `spec`: `ModelSpec` (kimlik, ad, kategori, lisans, VRAM eşikleri, diller, duygu mekanizması, desteklenen preset'ler, gelişmiş ayar şeması).
- `install_packages()`: izole venv içine kurulacak paket listesi ve isteğe bağlı sistem bağımlılık kontrolü.
- `prepare_dataset(canonical_manifest_path, output_dir, config)`: kanonik `manifest.jsonl`'i modelin beklediği formata (ör. VoxCPM JSONL, Orpheus SNAC/CSV, XTTS LJSpeech metadata, Piper formatı) dönüştürür ve iki dilli dengelemeyi uygular.
- `build_train_command(venv_python, job_dir, config)`: eğitim alt sürecini başlatan komut dizisi.
- `build_infer_command(venv_python, checkpoint_dir, request, out_wav_path)`: taban veya fine-tune edilmiş checkpoint ile sentez alt sürecini başlatan komut dizisi.

### Alt Süreç JSONL Protokolü
Eğitim ve çıkarım runner script'leri `stdout` üzerinden satır başına 1 geçerli JSON nesnesi üretir:

```json
{"type": "status", "stage": "preparing|loading|training|saving|done", "message": "..."}
{"type": "metric", "step": 10, "total_steps": 200, "epoch": 1.0, "loss": 1.42, "lr": 0.0001, "vram_mb": 11200, "eta_sec": 180}
{"type": "checkpoint", "step": 100, "path": ".../checkpoints/ckpt-100"}
{"type": "log", "level": "info|warn|error", "message": "..."}
{"type": "error", "code": "OOM|DATASET_INVALID|DEPENDENCY_MISSING|UNKNOWN", "message": "...", "hint": "..."}
```

### İki Şeritli İş Kuyruğu (`jobs/manager.py`)
- **GPU Şeridi (`gpu_lane` — tek aktif iş):** `train`, GPU kullanan `preprocess` (`faster-whisper`) ve GPU `synthesize` işleri aynı anda yalnızca **1** adet çalışır.
  - `train` ve `preprocess` istekleri şerit doluysa FIFO `queued` durumuna alınır (`202 Accepted`, sıra numarası arayüzde gösterilir).
  - `POST /api/v1/inference/synthesize` senkron döner; bir `train` işi GPU'yu tutuyorsa (CPU'da çalışan `piper_vits` / `dry_run` hariç) beklemeden `409 Conflict` ve açık bir mesaj (*“Eğitim sürerken GPU testi çalıştırılamaz”*) döner. Başka bir kısa `synthesize` işi sürüyorsa kısa süreliğine (varsayılan 30 sn) sırayı bekler.
- **I/O ve Kurulum Şeridi (`io_lane` — en fazla 2 eşzamanlı iş):** `model_install`, `import_hf` ve `import_url` işleri GPU eğitimini bekletmeden çalışabilir (aynı model için eşzamanlı çift kurulum engellenir).
- İptal isteğinde (`POST /api/v1/jobs/{job_id}/cancel`) önce `<job_dir>/cancel.flag` oluşturulur ve çapraz platform süreç sinyali gönderilir (Windows'ta `CTRL_BREAK_EVENT` / zaman aşımında `taskkill /T /F`; POSIX'te `SIGTERM` / zaman aşımında `SIGKILL`). Runner varsa son güvenli checkpoint'i diske yazıp kapanır.
- Kaldığı yerden devam (`resume_from_checkpoint`) desteklenir; son checkpoint yolu veritabanında saklanır.

---

## 7. Veri Toplama, Çok Dilli Ön İşleme ve Standart Format

### İzin Onayı (Consent Gate)
Her yeni veri seti oluşturulurken veya içe aktarılırken kullanıcının açık onay kutusunu işaretlemesi zorunludur (*“Bu sesin sahibiyim veya eğitim/klonlama için iznim var”*). Onay `consent_confirmed=true` olarak veri seti kaydına yazılır.

### 4 Veri Kaynağı Akışı
1. **Mikrofon Kaydı:** Tarayıcıdaki `MediaRecorder` / Web Audio ile kaydedilen parçalar backend'e yüklenir ve `ffmpeg` ile WAV'a çevrilir. İçerikte yerleşik okuma desteleri bulunur:
   - **Türkçe** (nötr + duygulu vurgu cümleleri)
   - **İngilizce** (nötr + duygulu cümleler)
   - **İki Dilli TR+EN Karışık** (her biri ~20–40 fonetik açıdan zengin cümle)
2. **Dosya / Hazır Veri Yükleme:** Çoklu ham ses yükleme (`WAV`, `MP3`, `M4A`, `FLAC`, `OGG`) veya transkripti hazır LJSpeech (`metadata.csv` + `wavs/`) / `manifest.jsonl` + ZIP arşivi. Transkript mevcutsa `faster-whisper` adımı isteğe bağlı atlanabilir.
3. **Hugging Face Tek Tıkla Çekme (`ingest_hf.py`):**
   - Hazır preset kartları:
     - `atasoglu/turkish-emotional-speech-11h` *(Türkçe · Duygulu)*
     - `serdarcaglar/turkish-tts-audiobooks` *(Türkçe · Uzun Okuma)*
     - `MrDragonFox/Elise` *(İngilizce · `<laugh>`/`<sigh>` Duygu Etiketli)*
     - `keithito/lj_speech` *(İngilizce · Klasik Tek Konuşmacı)*
   - Özel repo formu: `repo_id`, `config_name`, `split`, `audio_col`, `text_col`, `speaker_col` + isteğe bağlı `speaker_value`, `lang_col`, `max_clips` (varsayılan `200`), `max_minutes` (varsayılan `15`), isteğe bağlı `hf_token` (gated veri setleri için; diske kalıcı kaydedilmez).
   - **Zorunlu streaming:** `datasets.load_dataset(..., streaming=True)` kullanılır; `max_clips` veya `max_minutes` sınırına ulaşıldığı anda akış kesilir. İndirme öncesinde `POST /api/v1/datasets/hf/inspect` ucu ilk 3 satırı okuyarak ses/metin/konuşmacı/dil sütunlarını otomatik önerir.
4. **Harici URL / Arşiv İndirme (`ingest_url.py`):**
   - Doğrudan HTTP(S) `.wav`, `.mp3`, `.flac`, `.ogg`, `.zip`, `.tar.gz` bağlantılarını kabul eder.
   - Yapılandırılabilir maksimum boyut sınırı (varsayılan `500 MB`), MIME/magic-byte doğrulaması, arşiv açarken path traversal (`..` / mutlak yol / symlink) engeli (zip-slip koruması) ve uzak çalışma modunda özel/loopback IP aralıklarına yönelik SSRF engeli (yerel geliştirme için bayrakla ayarlanabilir) uygulanır.

### Ön İşleme Hattı (`preprocess.py`)
1. `ffmpeg` ile mono PCM WAV'a dönüştürme, baş/son sessizlik kırpma ve ses seviyesi normalizasyonu (`-20 LUFS` / `-1 dB` peak).
2. Uzun kayıtları enerji/Silero VAD ile yaklaşık `2–12 sn` arası parçalara bölme.
3. `faster-whisper` (GPU'da varsayılan `small`, CPU'da `base`; Gelişmiş modda `large-v3-turbo` seçilebilir) ile otomatik transkripsiyon ve klip bazlı dil tespiti (`tr`, `en` vb.). *(Ek ağır duygu/olay sınıflandırıcı ML modeli v1'e dahil değildir; duygular içe aktarılan metadata'dan gelir veya Adım 2'de etkileşimli olarak etiketlenir.)*
4. Kalite bayrakları (`quality_flags`) üretme: `too_short` (< 1.0 sn), `too_long` (> 15.0 sn), `empty_text`, `too_quiet` (RMS < -45 dBFS). İşaretli klipler arayüzde uyarı rozetiyle gösterilir ve tek tıkla devre dışı bırakılabilir veya düzeltilebilir.

### Kanonik Manifest Formatı (`manifest.jsonl`) ve Duygu / Etiket Sözleşmesi
- **Kanonik `emotion` değerleri:** `["neutral", "happy", "sad", "angry", "fear", "surprised", "excited", "whisper"]`
- **Model bazlı etiket işleme (`prepare_dataset`):** Metin içi paralinguistik etiketler (`<laugh>`, `<sigh>` vb.) yalnızca bunları yerel olarak anlayan adaptörde (`orpheus_3b`) korunur; diğer modellerde (`xtts_v2`, `piper_vits`, `f5_tts`, `qwen3_tts`, `voxcpm2`) modelin köşeli parantezleri sesli okumaması için temizlenir. Klip düzeyindeki `emotion` etiketi, uygun modellerde (`zonos3_mini` duygu vektörü, `qwen3_tts` stil talimatı) modele özgü biçime dönüştürülür.

Her satır bir ses klibini temsil eder:

```json
{
  "id": "clip_0001",
  "audio_path": "clips/clip_0001.wav",
  "duration_sec": 4.82,
  "sample_rate": 48000,
  "text": "Bugün hava gerçekten çok güzel <laugh> değil mi?",
  "language": "tr",
  "emotion": "happy",
  "speaker": "user_voice",
  "enabled": true,
  "quality_flags": []
}
```

### İki Dilli ve Çok Dilli Yönetim
- Veri seti modu: `monolingual`, `bilingual` veya `multilingual` + hedef diller listesi (ör. `["tr", "en"]`).
- Arayüzde dil dağılım çubuğu (dil başına klip sayısı ve dakika) gösterilir. Herhangi bir hedef dil toplam sürenin `%15`'inin veya `1.5` dakikanın altındaysa uyarı verilir.
- `prepare_dataset` aşamasında `bilingual_balance=true` ise (Gelişmiş ayarlardan açılıp kapatılabilir; iki dilli dengesizlik `2:1`'i aştığında varsayılan açıktır), azınlık dildeki klipler yapılandırılabilir bir üst sınıra kadar (varsayılan `2x`) dengelenir ve seçilen modelin beklediği dil etiketi/metadata alanı eklenir (`xtts_v2` dil kodu, `zonos3_mini` dil kodu, `voxcpm2` / `orpheus_3b` karışık metin).

### Tek Konuşmacı ve Çoklu Konuşmacı (`speaker_mode`)
- Her veri seti `speaker_mode: "single" | "multi"` alanını taşır.
- **`single` (tek konuşmacı) modu:** Tüm klipler varsayılan olarak 1 konuşmacı kimliğine atanır. Çok konuşmacılı bir Hugging Face veri seti çekilirken kullanıcı ister tek bir `speaker_value` seçip tek konuşmacı modunda kalabilir, ister tek tıkla `multi` moda geçebilir.
- **`multi` (çoklu konuşmacı) modu:** Adım 2'de dil dağılım çubuğunun yanında **konuşmacı dağılımı** (klip sayısı ve süre) gösterilir ve her klibin `speaker` etiketi satır içi olarak düzenlenebilir/yeniden adlandırılabilir.
- `prepare_dataset()` konuşmacı etiketlerini ve koşullandırma bilgisini seçilen adaptöre uygun biçimde aktarır (`voxcpm2`, `zonos3_mini`, `orpheus_3b`, `qwen3_tts`, `f5_tts`, `xtts_v2`, `dry_run` çok konuşmacılıyı destekler). Yalnızca tek konuşmacılı çalışan `piper_vits` birden fazla etkin konuşmacı içeren bir veri seti alırsa arayüz kullanıcıdan eğitim için **1 konuşmacı seçmesini** ister.

---

## 8. API Sözleşmesi ve Hibrit Stüdyo Arayüzü

### REST ve SSE Uç Noktaları (`/api/v1/...`)
- **Sistem ve Modeller:**
  - `GET /api/v1/system/status` — donanım katmanı, işletim sistemi, GPU/VRAM, CPU/RAM/disk, ortam (`colab`/`kaggle`/`runpod`/`local`), `ffmpeg`/`uv`/`espeak-ng` durumu.
  - `GET /api/v1/models` — adaptör kataloğu (yerleşik + kullanıcı tarafından eklenen özel modeller), lisans/VRAM/`windows_support`/çoklu konuşmacı uyumluluk bilgileri ve kurulu venv durumu.
  - `POST /api/v1/models/{model_id}/install` — modelin izole venv kurulumunu başlatır (`job_id` döner; hiçbir şey önceden indirilmez).
  - `POST /api/v1/models/custom` — kullanıcının kendi Hugging Face/PEFT LoRA veya komut şablonlu model/checkpoint kaydını `studio.db`'ye eklemesi.
  - `DELETE /api/v1/models/custom/{model_id}` — kullanıcı tarafından eklenen özel model kaydını kaldırma.
- **Veri Setleri ve Klipler:**
  - `GET /api/v1/datasets`, `POST /api/v1/datasets` (`speaker_mode: "single" | "multi"`, `language_mode`, `target_languages`), `PATCH /api/v1/datasets/{id}`, `DELETE /api/v1/datasets/{id}`.
  - `POST /api/v1/datasets/{id}/upload` — ham ses veya hazır veri ZIP yükleme.
  - `POST /api/v1/datasets/{id}/record-clip` — tarayıcı mikrofon kaydı ekleme.
  - `POST /api/v1/datasets/hf/inspect` — streaming ile ilk 3 satırı okuyup şema önizleme.
  - `POST /api/v1/datasets/{id}/import-hf` — streaming HF veri çekme (`job_id` döner).
  - `POST /api/v1/datasets/{id}/import-url` — harici URL/arşiv indirme (`job_id` döner).
  - `POST /api/v1/datasets/{id}/preprocess` — normalizasyon + VAD + Faster-Whisper (`job_id` döner).
  - `GET /api/v1/datasets/{id}/clips`, `PATCH /api/v1/datasets/{id}/clips/{clip_id}` (metin, dil, duygu, `speaker`, `enabled`), `GET /api/v1/datasets/{id}/clips/{clip_id}/audio`.
- **İşler ve Eğitim:**
  - `POST /api/v1/jobs/train` — fine-tune işi başlatma (`dataset_id`, `model_id`, `base_model_override`, `preset`, `selected_speaker` [yalnızca tek konuşmacılı model + çok konuşmacılı veri], `advanced_config`, `resume_from_checkpoint`).
  - `GET /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `POST /api/v1/jobs/{job_id}/cancel`.
  - `GET /api/v1/jobs/{job_id}/events` — SSE canlı olay akışı (status, metric, checkpoint, log, error).
- **Checkpoint ve Çıkarım:**
  - `GET /api/v1/checkpoints`, `GET /api/v1/checkpoints/{id}/download` (varsayılan: kompakt çıkarım paketi — LoRA ağırlıkları veya Piper `.onnx`/`.onnx.json` + otomatik `MODEL_CARD.md`; optimizer/scheduler durumu yalnızca yerel/Drive `resume` için saklanır), `POST /api/v1/checkpoints/import` (daha önce dışa aktarılan çıkarım ZIP'ini yeni oturuma yükleme), `POST /api/v1/checkpoints/{id}/push-hf` (`hf_token` istek başına alınır ve diske kaydedilmez; hedef repo varsayılan olarak **`private=true`** oluşturulur).
  - `POST /api/v1/inference/synthesize` — ses üretimi (`model_id`, `checkpoint_id | null`, `text`, `language`, `speaker_id | null`, `ref_clip_id`, `emotion_controls`, `lora_scale`) → `sample_id`, ses URL'i ve gecikme süresi (`latency_ms`).
  - `GET /api/v1/samples/{sample_id}/audio` — üretilen test sesini akışla sunma.

### Hibrit 4 Adımlı Web Arayüzü (React + TypeScript + Vite → `backend/tts_studio/static`)
- **Üst Çubuk:** Uygulama başlığı, canlı donanım ve işletim sistemi rozeti (ör. `Colab · T4 16 GB`, `Windows · RTX 4070` veya `CPU Dry-Run`), TR/EN dil değiştirici, aktif iş göstergesi.
- **Yatay 4 Adımlı Sihirbaz Çubuğu:** **1. Veri Kaynağı → 2. Hazırlık & Etiket → 3. Küçük Fine-Tune → 4. Test & Dışa Aktar** (hazır herhangi bir adıma serbest geçiş).
- **Adım 1 — Veri Kaynağı:** Dil modu (`Tek Dilli / İki Dilli / Çok Dilli`), konuşmacı modu (`Tek Konuşmacı / Çoklu Konuşmacı`), izin onay kutusu ve 4 kaynak sekmesi (Mikrofon + Kılavuz Metinler | Dosya/Hazır Veri | Hugging Face Tek Tık + Özel Repo | Harici URL/ZIP).
- **Adım 2 — Hazırlık & Etiket:** Tek tıkla “Otomatik Temizle & Yazıya Dök”, dil dağılım çubuğu ve eksik dil uyarısı, `multi` modda **konuşmacı dağılımı ve konuşmacı filtresi/yeniden adlandırma**, etkileşimli klip listesi (oynatıcı, satır içi metin düzenleme, `speaker` etiketi düzenleme, tıklanabilir duygu etiketi çipleri `<laugh>`/`<sigh>` vb., duygu açılır menüsü, kalite bayrağı rozetleri, aktif/pasif anahtarı).
- **Adım 3 — Küçük Fine-Tune:** Filtrelenebilir model kartları (Yeni Nesil Duygulu / Eski Klasik / Lisans filtresi / Colab T4 & Windows uyumluluk rozeti), **“+ Kendi Modelini / Checkpoint'ini Ekle”** penceresi, isteğe bağlı `base_model_override` alanı, tek tıkla güvenli preset özeti, açılır/kapanır **Gelişmiş Ayarlar** çekmecesi (LoRA rank/alpha, LR, step/epoch, batch/grad_accum, iki dilli dengeleme, Drive kayıt yolu, resume checkpoint), canlı loss eğrisi + VRAM göstergesi + log akışı + durdurma butonu.
- **Adım 4 — Test & Dışa Aktar:** Metin girişi, hedef dil seçimi, çok konuşmacılı checkpoint'lerde **Konuşmacı (Speaker) açılır menüsü**, referans klip seçimi, modele özgü duygu/stil kontrolleri (Orpheus etiket çipleri, ZONOS3 duygu kaydırıcıları, Qwen3 `lora_scale`, XTTS `temperature`/`speed`, Piper `length_scale`/`noise_scale`), yan yana **Taban Model vs Fine-Tune A/B Oynatıcı**, WAV indirme, Checkpoint ZIP indirme (lisans bilgisi içeren otomatik `MODEL_CARD.md` ile), Checkpoint ZIP içe aktarma ve isteğe bağlı Hugging Face Hub yükleme.

---

## 9. Tasarım Kararları (Varsayımlar ve Kullanıcı Onayına Açık Noktalar)

1. **Sıfır ön-indirme politikası:** Geliştirme ve kurulum sırasında hiçbir model ağırlığı ya da sanal ortam önceden indirilmez. Tüm adaptörler hafif eklenti tanımları olarak gelir; indirmeler yalnızca kullanıcı seçtiğinde başlar. Yerel/CI testleri yalnızca `dry_run` ve küçük sentetik seslerle çalışır.
2. **Kullanıcıdan model ekleme:** Yerleşik 7 modele ek olarak kullanıcılar `base_model_override` ile topluluk checkpoint'leri kullanabilir veya **“+ Kendi Modelini / Checkpoint'ini Ekle”** penceresiyle özel HF/PEFT ya da CLI şablonlu model kaydedebilir.
3. **Hem tek hem çoklu konuşmacı:** Veri setleri `single` ve `multi` modlarını destekler; `piper_vits` dışındaki tüm adaptörler çok konuşmacılı eğitimi kabul eder (`piper_vits` seçildiğinde arayüz tek bir hedef konuşmacı seçtirir).
4. **Birincil platformlar (Colab + Native Windows):** Google Colab ve yerel Windows 10/11 (PowerShell/BAT başlatıcıları, `Scripts/python.exe`, `cancel.flag` + `CTRL_BREAK_EVENT`) birinci sınıf desteklenir; `orpheus_3b` ve `zonos3_mini` Windows'ta otomatik uyumlu fallback (`transformers+peft+bitsandbytes` / saf PyTorch transformer) kullanır.
5. **Harici URL kapsamı:** v1'de yalnızca doğrudan herkese açık ses dosyaları ve `.zip`/`.tar.gz` arşiv URL'leri desteklenecektir (`yt-dlp` ile YouTube/video indirme telif ve kırılganlık riski nedeniyle kapsam dışı bırakılmıştır).
6. **İzole venv konumu (Colab):** Google Drive kotasını doldurmamak için Colab'da model sanal ortamları yerel geçici diskte (`/tmp/tts-finetune-envs`), veri setleri ve checkpoint'ler ise isteğe bağlı Google Drive klasöründe saklanacaktır.
7. **Lisans politikası:** Hem ticari açık (`Apache-2.0`) hem de ticari dışı (`XTTS-v2`, `F5-TTS`) ve copyleft (`Piper` GPL-3.0) modeller kataloğa dahil edilmiştir. Her kartta ve dışa aktarılan checkpoint'te lisans rozeti/notu ile tek tıkla **“Yalnızca Ticari Açık Modeller”** filtresi yer alacaktır.
8. **Varsayılan arayüz dili:** Türkçe varsayılandır; üst çubuktan tek tıkla İngilizceye geçilebilir.
9. **İki şeritli iş zamanlama:** GPU şeridinde tek aktif iş çalışır (`train` ve GPU `preprocess` FIFO kuyruğuna girer; `train` sürerken GPU `synthesize` `409 Conflict` döner); kurulum ve veri indirme (`model_install`, `import_hf`, `import_url`) ayrı I/O şeridinde en fazla 2 eşzamanlı işle yürür.
10. **Tek kullanıcılı erişim güvenliği ve HF gizliliği:** Yerelde varsayılan `127.0.0.1`; dışa açık (Colab tüneli / RunPod) ortamlarda otomatik token + `HttpOnly` çerez koruması (`--no-auth` ile kapatılabilir). `push-hf` token'ı asla kaydedilmez ve yüklenen modeller varsayılan olarak **`private=true`** açılır.
11. **Derlenmiş arayüzün dağıtımı:** Git reposunda `backend/tts_studio/static/` derlenmiş olarak tutulur; böylece `git clone` / `pip install git+...` kurulumlarında Node.js gerekmez.
12. **Duygu etiketleme kapsamı:** `preprocess` aşamasında ek ağır duygu/olay sınıflandırıcı ML modeli çalıştırılmaz; duygular metadata'dan alınır veya Adım 2'de etiketlenir. `<laugh>` gibi satır içi etiketler yalnızca yerel destekli `orpheus_3b` adaptöründe korunur, diğerlerinde sesli okunmaması için temizlenir.
13. **Model varsayılanları ve checkpoint paketi:** `voxcpm2` yalnızca `VoxCPM2` (48 kHz) LoRA; `zonos3_mini` konuşmacı koşullandırma (+ desteklenirse opsiyonel LoRA); `orpheus_3b` `canopyai/orpheus-3b-0.1-pretrained` ve donanıma göre otomatik 4-bit/16-bit LoRA; `f5_tts` `finetune_cli`; `piper_vits` dil başına temel checkpoint + `.onnx`/`.onnx.json` CPU dışa aktarımı. İndirilen/HF'ye yüklenen ZIP varsayılan olarak yalnızca kompakt çıkarım ağırlıklarını ve `MODEL_CARD.md` dosyasını içerir; optimizer durumu yalnızca yerel/Drive `resume` için saklanır.
14. **Açık kaynak GitHub yayını ve görseller:** Proje MIT lisansı ile açık kaynak GitHub deposu olarak yayınlanacaktır; depo görsel kimliği (kapak görseli ve canlı arayüz önizlemesi) ve kapsamlı `README.md` dokümantasyonu hazırlanacak, tüm GitHub açıklamaları ve `README.md` kesinlikle **emoji içermeyecektir**.

---

## 10. Uygulayıcıya Bırakılanlar

- Kesin CSS/Tailwind tasarım belirteçleri ve bileşen kütüphanesi seçimleri (duyarlı koyu stüdyo estetiği ve çalışma zamanında Node.js gerektirmeme şartı korunmalıdır).
- Birim/entegrasyon test dosyalarının ayrıntılı bölünmesi ve mock fixture yapısı (zorunlu kapsam: donanım algılama, HF streaming sınırı, URL zip-slip/SSRF koruması, kanonik manifest ve iki dilli dengeleme, izole runner JSONL protokolü, SSE iş yaşam döngüsü ve `dry_run` uçtan uca testi).
- Uygulama sırasında test edilerek sabitlenecek her adaptörün kesin Python paket sürümleri (Bölüm 5'teki doğrulanmış kaynak paketler çerçevesinde).

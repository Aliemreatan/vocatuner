"""Built-in Turkish, English, and bilingual guided microphone recording prompt decks."""

from __future__ import annotations

_TR_PROMPTS: list[tuple[str, str]] = [
    ("neutral", "Bugün sabah erken kalktım ve pencereden dışarıdaki sakin havayı izledim."),
    ("neutral", "İstanbul sokaklarında yürürken tarih ile modern yaşamın uyumunu hissedebilirsiniz."),
    ("neutral", "Bu kayıt, doğal ses tonumu ve konuşma ritmimi net biçimde yakalamak için hazırlanmıştır."),
    ("neutral", "Akşam saat sekizde toplantıyı başlatacağız; lütfen tüm notlarınızı yanınıza alın."),
    ("neutral", "Kütüphanedeki eski kitapların kokusu bana her zaman çocukluk yıllarımı hatırlatır."),
    ("happy", "Harika bir haberim var, beklediğimiz proje sonunda tam istediğimiz gibi onaylandı!"),
    ("happy", "Yıllar sonra bütün arkadaşlarla aynı masada buluşmak gerçekten çok güzel <laugh> değil mi?"),
    ("happy", "Güneşli bir hafta sonu deniz kenarında yürümekten daha keyifli bir şey olamaz."),
    ("excited", "İnanamıyorum, biletleri tam zamanında yakaladık ve yarın sabah yola çıkıyoruz!"),
    ("excited", "Bu sonuç beklediğimizin bile çok üzerinde, gerçekten müthiş bir başarı elde ettik!"),
    ("sad", "Maalesef o eski evi boşaltmak zorunda kaldık; orada çok fazla anımız vardı <sigh>."),
    ("sad", "Bazen her şey yolunda gitmez ve insanın biraz sessizce dinlenmeye ihtiyacı olur."),
    ("angry", "Sana kaç kez söyledim, bu dosyaları yedeklemeden silmemen gerekiyordu!"),
    ("angry", "Aynı hatanın üçüncü kez tekrarlanması gerçekten kabul edilebilir değil."),
    ("fear", "Karanlık koridordan gelen o ani sesi duyunca yerimde donakaldım <gasp>."),
    ("fear", "Rüzgar öyle sert esiyor ki kapının her an açılacağından endişeleniyorum."),
    ("surprised", "Gerçekten mi? Sen bu şehre taşındığını bana hiç söylememiştin!"),
    ("surprised", "Aaa, paketin bu kadar hızlı geleceğini hiç tahmin etmemiştim!"),
    ("whisper", "Şşş, herkes uyuyor; mutfaktan sessizce bir bardak su alıp gelelim."),
    ("neutral", "Üç yüz kırk iki virgül beş sayısı ölçüm cihazında sabit olarak görünüyor."),
    ("happy", "Kahveni taze demledim, istersen balkonda biraz sohbet edelim <chuckle>."),
    ("neutral", "Türkçede ince ve kalın ünlülerin doğru telaffuzu ses klonlama kalitesini belirgin şekilde artırır."),
]

_EN_PROMPTS: list[tuple[str, str]] = [
    ("neutral", "I woke up early this morning and watched the quiet fog drift across the river."),
    ("neutral", "Clear pronunciation and natural pacing help the model capture your true speaking voice."),
    ("neutral", "The conference begins at nine thirty sharp, so please check your microphone levels first."),
    ("neutral", "Small, well-labeled recordings often outperform huge noisy datasets during fine-tuning."),
    ("neutral", "She placed the ceramic cup on the wooden desk and opened her notebook."),
    ("happy", "That was such a wonderful surprise <laugh>, I honestly could not stop smiling all afternoon!"),
    ("happy", "Spending a sunny weekend by the coast with close friends feels so refreshing."),
    ("happy", "Good news everyone, the latest audio checkpoint sounds remarkably clear and natural!"),
    ("excited", "We actually pulled it off! Everything worked on the very first run!"),
    ("excited", "Wait until you hear this comparison, the emotional range improved dramatically!"),
    ("sad", "It was hard to say goodbye to the neighborhood after living there for ten years <sigh>."),
    ("sad", "Sometimes the quiet evenings feel a little heavier than expected."),
    ("angry", "I specifically asked you to keep a backup before overwriting the final recording!"),
    ("angry", "We cannot keep ignoring the same glitch over and over again."),
    ("fear", "Did you hear that footsteps sound coming from the hallway <gasp>?"),
    ("fear", "The storm knocked out every streetlight outside before midnight."),
    ("surprised", "No way, you learned how to fine-tune the entire model in just one evening?"),
    ("surprised", "Oh, I completely forgot that the deadline was moved up to Friday!"),
    ("whisper", "Keep your voice down for a second, the baby just fell asleep upstairs."),
    ("neutral", "Please read numbers like two thousand twenty-six and percentages like forty-five smoothly."),
    ("happy", "Fresh coffee and a clean condenser mic <chuckle>, that is my kind of studio setup."),
    ("neutral", "Balanced vowels, crisp consonants, and relaxed breathing create lifelike synthetic speech."),
]

_BILINGUAL_PROMPTS: list[tuple[str, str]] = [
    ("neutral", "Bugün yeni bir fine-tune denemesi yapıyoruz and the initial audio output sounds very clean."),
    ("neutral", "Dataset kalitesi her şeyden önemlidir, especially when training a bilingual voice model."),
    ("happy", "Gerçekten harika oldu <laugh>, it sounds just like me in both Turkish and English!"),
    ("happy", "Kahvemi aldım, studio session starts right now, başlayalım bakalım."),
    ("excited", "Sonunda başardık! Both languages switch smoothly without losing my natural tone!"),
    ("neutral", "Lütfen mikrofon mesafesini sabit tutun and avoid clipping on loud syllables."),
    ("sad", "Ne yazık ki bu kayıt biraz gürültülü olmuş <sigh>, we should probably re-record it."),
    ("surprised", "Seriously, tek bir dataset ile iki farklı dilde bu kadar net mi okuyor?"),
    ("whisper", "Bir dakika sessiz olalım, let us check the background noise floor carefully."),
    ("neutral", "Turkish uses agglutinative suffixes while English relies heavily on word order."),
    ("neutral", "Sabah toplantısını erteledik because the server migration took an extra hour."),
    ("happy", "Teşekkür ederim <chuckle>, that feedback makes the whole project much better."),
    ("angry", "Bu ayarları tekrar değiştirme lütfen, it breaks the checkpoint export pipeline!"),
    ("fear", "Bağlantı koparsa ne olacak <gasp>? Don't worry, checkpoints are saved every few steps."),
    ("neutral", "İkinci aşamada automatic transcription çalışır, then you can review every single clip."),
    ("excited", "Open-source araçlarla kendi sesini eğitmek is honestly so empowering!"),
    ("neutral", "Veri setini Hugging Face üzerinden streaming mode ile hızlıca çekebilirsin."),
    ("sad", "Bazen uzun eğitim oturumları yorucu olabiliyor, so taking short breaks really helps."),
    ("surprised", "Bekle, bu model gerçekten CPU üzerinde bile real-time mı çalışıyor?"),
    ("neutral", "A balanced mix of Turkish and English sentences prevents accent drift in either language."),
    ("happy", "Her şey hazır görünüyor; press start whenever you are comfortable and have fun."),
]


def _pack(prefix: str, items: list[tuple[str, str]], default_lang: str) -> list[dict[str, str]]:
    return [
        {"id": f"{prefix}_{idx:02d}", "emotion": emotion, "language": default_lang, "text": text}
        for idx, (emotion, text) in enumerate(items, start=1)
    ]


def get_prompt_decks() -> dict[str, list[dict[str, str]]]:
    """Return built-in recording prompt decks for Turkish, English, and bilingual sessions."""
    return {
        "tr": _pack("tr", _TR_PROMPTS, "tr"),
        "en": _pack("en", _EN_PROMPTS, "en"),
        "bilingual": _pack("bi", _BILINGUAL_PROMPTS, "tr-en"),
    }

# Yazılım Ekibi E-posta Asistanı

Geçmiş yazılım ekibi e-postalarında çözüm arar, hataları özetler ve gönderilmeyen yanıt taslağı hazırlar. Örnekler sentetiktir; gerçek e-posta gönderilmez.

## Akış

```mermaid
flowchart LR
    U[Kullanıcı] --> S[Supervisor]
    S --> M[E-posta Hafızası Agent'ı]
    S --> T[Triage Agent'ı]
    S --> N[Not Agent'ı]
    M --> R[Hibrit arama]
    R --> D[emails.json + memory/*.md]
    T --> U
    N --> D
```

Supervisor LangGraph ile isteği yönlendirir. Hafıza Agent'ı e-postaları ve Markdown notlarını arar. Triage Agent'ı hata mailini sınıflandırır; yanıt taslağı kanıtlanmış çözümden basit Python şablonuyla oluşturulur. Not Agent'ı yeni çözümü Markdown'a kaydeder.

## Kurulum

Python 3.10+ ve Ollama gerekir:

```powershell
python -m pip install -r requirements.txt
ollama pull llama3.1:latest
ollama pull all-minilm:latest
$env:OLLAMA_MODEL = "llama3.1:latest"
python main.py
```

`all-minilm:latest` yoksa arama anahtar kelime modunda devam eder. Ollama adresi varsayılan olarak `http://localhost:11434`; gerekirse `OLLAMA_HOST` ile değiştirin.

## Örnek İstekler

- `En son gelen mailleri listele.`
- `CI'da pytest_mock import hatası neden oluyor? Geçmiş çözümü kaynakla.`
- `E-003 mailini analiz et ve geçmiş CI çözümünden gönderilmeyen taslak hazırla.`
- `Staging order-api neden 503 dönüyor?`
- `Trial hesapta API key neden 5 ile sınırlı?`
- `Yeni çözüm kaydet: Başlık 'CI runner notu', konu 'ci-pipeline', çözüm 'Disk kotası artırıldı.'`

## Proje Dosyaları

- `main.py`: CLI ve oturum kimliği.
- `agents.py`: Supervisor, Hafıza, Triage ve Not agent'ları.
- `tools.py`: Mail arama, Markdown notları ve RAG araçları.
- `rag.py`: Anahtar kelime + Ollama embedding benzerliği.
- `emails.json`: 11 sentetik yazılım ekibi e-postası.
- `memory/*.md`: Kalıcı, insan tarafından okunabilir çözüm notları.
- `test_agent.py`: Ollama gerektirmeyen birim testleri.
- `evaluate.py`: Ollama ile 8 canlı regresyon senaryosu.
- `demo-cli.svg`: Temsili CLI önizlemesi; gerçek ekran görüntüsü değildir.

## Test

Ollama gerektirmeyen testler:

```powershell
python -m unittest -v
```

Canlı model değerlendirmesi:

```powershell
python evaluate.py
```

Canlı testler sabit sentetik örnekleri kontrol eder; genel doğruluk veya tüm prompt injection türlerine karşı güvenlik garantisi değildir.

## Bilinen Sınırlar

- Gerçek Outlook/IMAP bağlantısı, ek işleme ve otomatik gönderim yoktur.
- Konuşma hafızası süreç içindedir; çözüm notları `memory/*.md` içinde kalıcıdır.
- Injection filtresi bilinen bazı ifadeleri yakalayan basit bir önlemdir; insan incelemesi gerekir.

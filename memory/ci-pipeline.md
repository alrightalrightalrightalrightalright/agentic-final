---
title: CI test bağımlılığı
topic: ci-pipeline
source_id: E-002
updated: 2026-12-22
---

# CI test bağımlılığı

Belirti: GitHub Actions pytest_mock modülünü bulamıyor, lokal testler geçiyor.

Doğrulanmış çözüm: Python imajını sabitle; pytest-mock paketini requirements-dev.txt dosyasına ekle ve CI imajını yeniden oluştur.

Kaynak: E-002

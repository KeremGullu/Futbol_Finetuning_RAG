---
title: Futbol Kuralları Sorgulama Sistemi
emoji: ⚽
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# ⚽ Futbol Kuralları Sorgulama Sistemi

RAG (Retrieval-Augmented Generation) ve Fine-Tuning ile futbol kuralları hakkında sorulara cevap veren akıllı bir sistem.

## 🎯 Özellikler

- **RAG Sistemi**: Dokümanlardan en ilgili bilgileri bulur
- **Fine-Tuning**: Özel eğitilmiş model kullanır
- **Hibrit Yaklaşım**: Her iki yöntemi birlikte kullanır
- **Web Arayüzü**: Gradio ile modern ve kullanıcı dostu arayüz

## 🔧 Kullanılan Teknolojiler

- **Model**: DistilGPT-2 (Open source)
- **Embedding**: Sentence Transformers (Türkçe destekli)
- **Vektör Veritabanı**: FAISS
- **Arayüz**: Gradio

## 📝 Kullanım

1. Soru yazın
2. Yöntem seçin (RAG, Fine-Tuned, veya Hibrit)
3. "Soru Sor" butonuna tıklayın
4. Cevap ve kullanılan kaynaklar görünecek

## 📚 Veri Seti

15 futbol kuralları dokümanı ve QA çiftleri notebook içinde tanımlanmıştır.


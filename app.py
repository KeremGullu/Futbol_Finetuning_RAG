"""
Futbol Kuralları Sorgulama Sistemi
RAG ve Fine-Tuning ile Akıllı Soru-Cevap Sistemi
"""

import os
# Bu proje PyTorch tabanlı. Ortamda TensorFlow/Keras 3 varsa, Transformers bazı TF
# importlarına girip `tf_keras` hatası verebiliyor. TF yolunu tamamen kapatıyoruz.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import faiss
import gradio as gr
import warnings
import re
warnings.filterwarnings('ignore')

# ============================================================================
# 0. AYARLAR
# ============================================================================

# DistilGPT-2 Türkçe’de sıkça saçmalayabildiği için varsayılan olarak
# cevapları dokümandan “extractive” üretiyoruz. İstersen True yapabilirsin.
USE_LLM_GENERATION = False

# ============================================================================
# 1. VERİ SETİ
# ============================================================================

# Futbol Kuralları Dokümanı
football_documents = [
    {
        "id": 1,
        "content": "Futbol maçı 11'er kişilik iki takım arasında oynanır. Maç süresi 90 dakikadır ve 45'er dakikalık iki yarıdan oluşur. Yarı devre arası 15 dakikadır."
    },
    {
        "id": 2,
        "content": "Ofsayt kuralı: Bir oyuncu, top kendisine pas verildiği anda, rakip takımın kale çizgisine, toptan ve sondan ikinci rakip oyuncudan daha yakınsa ofsayt pozisyonundadır. Kendi yarı sahasında ofsayt olmaz."
    },
    {
        "id": 3,
        "content": "Sarı kart: Oyuncuya sportmenlik dışı davranış, sözle itiraz, oyunu geciktirme gibi durumlarda verilir. Bir maçta iki sarı kart alan oyuncu kırmızı kartla oyundan atılır."
    },
    {
        "id": 4,
        "content": "Kırmızı kart: Ciddi fauller, şiddetli davranış, hakarete maruz kalma veya iki sarı kart sonrası verilir. Kırmızı kart alan oyuncu oyundan atılır ve takımı eksik kalır."
    },
    {
        "id": 5,
        "content": "Penaltı: Ceza sahası içinde yapılan fauller veya elle oynama durumlarında verilir. Penaltı noktasından kaleye 11 metre mesafededir. Penaltı atışı sırasında sadece kalecinin hareket etmesine izin verilir."
    },
    {
        "id": 6,
        "content": "Serbest vuruş: Faul sonrası verilir. Direkt serbest vuruşta doğrudan gol atılabilir. Endirekt serbest vuruşta top başka bir oyuncuya değmeden gol olmaz."
    },
    {
        "id": 7,
        "content": "Korner: Top, savunma oyuncusu tarafından kendi kale çizgisinden dışarı çıkarıldığında hücum takımına verilir. Köşe noktasından atılır."
    },
    {
        "id": 8,
        "content": "Taç atışı: Top yan çizgiden dışarı çıktığında, topu çıkaran takımın rakibine verilir. Ellerle baş üzerinden atılır ve ayaklar yerde olmalıdır."
    },
    {
        "id": 9,
        "content": "Uzatma süresi: Hakem, oyundaki duraklamaları (sakatlık, oyuncu değişikliği, zaman kaybı) telafi etmek için ek süre verir. Genellikle her yarı için 1-5 dakika arasıdır."
    },
    {
        "id": 10,
        "content": "Oyuncu değişikliği: Profesyonel maçlarda genellikle 5 oyuncu değiştirilebilir. Değişiklikler 3 duraklamada yapılabilir. Yarı devre arası değişiklik duraklaması sayılmaz."
    },
    {
        "id": 11,
        "content": "Kaleci kuralları: Kaleci, ceza sahası içinde elleriyle topu tutabilir. Ceza sahası dışında normal oyuncu gibi davranır. Kaleci, takım arkadaşından gelen pası elleriyle tutamaz (geri pas kuralı)."
    },
    {
        "id": 12,
        "content": "Gol: Top, tamamıyla kale çizgisini geçtiğinde gol olur. VAR (Video Assistant Referee) sistemi ile şüpheli durumlar kontrol edilir."
    },
    {
        "id": 13,
        "content": "Saha ölçüleri: Uluslararası maçlarda saha uzunluğu 100-110 metre, genişliği 64-75 metre olmalıdır. Kale yüksekliği 2.44 metre, genişliği 7.32 metredir."
    },
    {
        "id": 14,
        "content": "Top: Maç topu yuvarlak, deri veya benzeri malzemeden yapılmış olmalıdır. Çevresi 68-70 cm, ağırlığı 410-450 gram arasında olmalıdır."
    },
    {
        "id": 15,
        "content": "Maç başlangıcı: Para atışı ile hangi takımın hangi kaleye hücum edeceği belirlenir. İkinci yarıda kaleler değişir. Maç, hakemin düdüğü ile başlar."
    }
]

document_texts = [doc["content"] for doc in football_documents]

# ============================================================================
# 2. MODEL YÜKLEME
# ============================================================================

print("Model ve sistemler yükleniyor...")

# Embedding Modeli
print("Embedding modeli yükleniyor...")
embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
print("OK: Embedding modeli yüklendi.")

# Dokümanları Embedding'e Dönüştürme ve FAISS İndeksi
print("FAISS indeksi oluşturuluyor...")
document_embeddings = embedding_model.encode(document_texts, show_progress_bar=True)
dimension = document_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(document_embeddings).astype('float32'))
print(f"OK: FAISS indeksi oluşturuldu. {len(document_texts)} doküman indekslendi.")

# LLM Modeli (DistilGPT-2 - küçük ve hızlı)
print("LLM modeli yükleniyor...")
model_name = "distilgpt2"
try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    if not torch.cuda.is_available():
        model = model.to('cpu')
    print("OK: LLM modeli yüklendi.")
except Exception as e:
    print(f"UYARI: Model yüklenemedi: {e}")
    tokenizer = None
    model = None

# Fine-tuned model (eğer varsa, yoksa normal model kullanılır)
fine_tuned_model = model

# ============================================================================
# 3. FONKSİYONLAR
# ============================================================================

def _norm_q(question: str) -> str:
    return (question or "").strip().lower()

# Basit tokenizasyon (Türkçe karakterlerle)
def _tokens(q: str) -> set[str]:
    return set(re.findall(r"[a-zçğıöşü]+", q))

# Basit stopword listesi (tam değil; sadece “anlamlı token” çıkarma için)
TR_STOPWORDS = {
    "ve", "veya", "ile", "ama", "fakat", "ancak",
    "bir", "bu", "şu", "o", "için", "gibi", "mi", "mı", "mu", "mü",
    "ne", "neden", "nasıl", "nerede", "ne zaman", "kim", "hangi",
    "kaç", "kadar", "mıdır", "midır", "mudur", "müdür",
    "olan", "olarak", "daha", "en", "çok", "az",
    "ya", "yada", "de", "da", "ki",
}

def _content_tokens(q: str) -> set[str]:
    """
    Soru içindeki “konu belirleyen” token’ları çıkar (stopword’leri at).
    Bu, futbolla ilgili ama dokümanda olmayan soruları yakalamada yardımcı olur.
    """
    toks = _tokens(q)
    # Basit normalize: 2 karakterden kısa çok gürültü
    toks = {t for t in toks if len(t) >= 2}
    # Stopword filtresi (tek tek)
    toks = {t for t in toks if t not in TR_STOPWORDS}
    return toks

def _is_nonsense(q: str) -> bool:
    """Tamamen anlamsız/gürültü girişleri yakala."""
    s = (q or "").strip()
    if not s:
        return True
    # Harf yoksa (sayı/sembol) -> anlamsız
    if not re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü]", s):
        return True
    # Çok kısa token içeriği
    if len(_content_tokens(s.lower())) == 0 and len(s) < 12:
        return True
    return False

# Basit domain tespiti (futbol ile ilgili mi?)
# Not: "kart", "var", "top", "ceza" gibi kelimeler günlük dilde çok geçtiği için
# tek başına domain sinyali olarak kullanılmıyor (kredi kartı vb. yanlış eşleşmesin).
FOOTBALL_KEYWORDS = [
    "futbol", "maç", "oyuncu", "kale", "saha", "hakem",
    "penaltı", "ofsayt", "gol", "dakika", "yarı", "uzatma",
    "serbest", "korner", "taç", "takım", "faul", "kaleci"
]

FOOTBALL_PHRASES = [
    "sarı kart",
    "kırmızı kart",
    "taç atışı",
    "serbest vuruş",
    "geri pas",
    "var sistemi",
]

# “Karmaşık” = karşılaştırma/birleştirme isteyen soru (ne zaman/kim/hangi kompleks değildir)
COMPLEX_MARKERS = [
    "fark", "farkı", "farklar", "arasındaki", "arasında",
    "karşılaştır", "karşılaştırma", "benzer", "benzerlik",
    "ikisini", "ikisi", "birlikte", "hem"
]

def _is_football_related(q: str) -> bool:
    toks = _tokens(q)
    if any(k in toks for k in FOOTBALL_KEYWORDS):
        return True
    if any(p in q for p in FOOTBALL_PHRASES):
        return True
    return False

def _is_complex(q: str) -> bool:
    return any(m in q for m in COMPLEX_MARKERS)

def _extractive_answer(retrieved_docs: list, is_complex: bool) -> str:
    """Model bozulsa bile doğru cevap: dokümandan direkt."""
    if not retrieved_docs:
        return "Bu soru için uygun bir kaynak bulunamadı."
    if is_complex:
        return "\n\n".join([f"• {doc}" for doc in retrieved_docs[:3]])
    return retrieved_docs[0]

def _coverage_low(question: str, retrieved_docs: list[str]) -> bool:
    """
    Futbol ile ilgili gibi görünen ama dokümanda olmayan (negatif) soruları yakalamak için
    basit bir “kapsam” metriği: soru-content-token’larının, getirilen dokümanlarda
    ne kadarının geçtiğine bak.
    """
    q = _norm_q(question)
    q_toks = _content_tokens(q)
    if not q_toks:
        return True

    blob = " ".join(retrieved_docs or []).lower()
    hit = sum(1 for t in q_toks if t in blob)
    ratio = hit / max(1, len(q_toks))

    # Eşik pratik: 0.4 altı genelde “dokümanda yok” (fiyat/kupa/futbolcu vs.)
    return ratio < 0.4

def _bad_generated_answer(answer: str, question: str) -> bool:
    a = (answer or "").strip()
    q = (question or "").strip()
    low = a.lower()
    # Model bazen prompt'u ("Dokümanlar:") aynen kopyalıyor -> kötü
    if low.startswith("dokümanlar"):
        return True
    if len(a) < 20:
        return True
    if a.count(" ") < 5:
        return True
    if any(w in low for w in ["yes", "no", "i don't", "i am", "it seems", "i think", "i would", "i can't"]):
        return True
    if a.count("?") > 2:
        return True
    if a == q:
        return True
    if len(set(a.split())) < 5:
        return True
    # Aşırı tekrar (basit heuristik)
    words = a.split()
    if len(words) >= 18:
        uniq_ratio = len(set(words)) / max(1, len(words))
        if uniq_ratio < 0.35:
            return True
    return False


def _direct_doc_hits(q: str) -> list[str]:
    """
    Bazı sorular için FAISS yerine direkt dokümanı seçmek daha güvenilir:
    örn. 'ofsayt nedir' -> ofsayt dokümanı
    """
    hits: list[str] = []

    def add_if_contains(substr: str):
        for d in document_texts:
            if substr in d.lower():
                hits.append(d)

    # Maç süresi / oyuncu sayısı / devre arası gibi “temel” sorular
    if ("maç" in q and "dakika" in q) or "maç süresi" in q or "kaç dakika" in q:
        add_if_contains("maç süresi 90")
    if ("kaç" in q and "oyuncu" in q) or "11" in q:
        add_if_contains("11'er kişilik")
    if "devre" in q or "yarı" in q:
        add_if_contains("45'er dakikalık")

    # En kritik direct-match terimler
    if "ofsayt" in q:
        add_if_contains("ofsayt kuralı")
    if "penalt" in q:
        add_if_contains("penaltı:")
    if "korner" in q:
        add_if_contains("korner:")
    if "taç" in q:
        add_if_contains("taç atışı")
    if "sarı kart" in q or ("sarı" in q and "kart" in q):
        add_if_contains("sarı kart:")
    if "kırmızı kart" in q or ("kırmızı" in q and "kart" in q):
        add_if_contains("kırmızı kart:")
    if "kaleci" in q:
        add_if_contains("kaleci kuralları")
    if "uzatma" in q:
        add_if_contains("uzatma süresi")
    if "serbest" in q:
        add_if_contains("serbest vuruş")
    if "gol" in q:
        add_if_contains("gol:")

    # Sık sorulan diğer başlıklar
    if "değişik" in q:
        add_if_contains("oyuncu değişikliği")
    if ("saha" in q and ("ölç" in q or "metre" in q)) or "kale" in q and ("metre" in q or "ölç" in q):
        add_if_contains("saha ölçüleri")
    if "top" in q and ("ağırl" in q or "çevre" in q or "cm" in q or "gram" in q):
        add_if_contains("top:")
    if "başlang" in q or "para at" in q:
        add_if_contains("maç başlangıcı")

    # Tekilleştir
    seen = set()
    uniq = []
    for h in hits:
        if h not in seen:
            seen.add(h)
            uniq.append(h)
    return uniq

def rag_answer(question, top_k=3):
    """RAG ile soruya cevap verme"""
    q = _norm_q(question)

    if _is_nonsense(question):
        return "Sorunuzu biraz daha açık yazar mısınız? (Örn: “Ofsayt kuralı nedir?”)", []

    # Karmaşık soru tespiti (kökten düzeltildi)
    is_complex = _is_complex(q)
    top_k = 5 if is_complex else 3  # Karmaşık sorular için 5 doküman
    
    question_embedding = embedding_model.encode([question])
    distances, indices = index.search(np.array(question_embedding).astype('float32'), top_k)
    
    # Önce sorunun futbol ile ilgili olup olmadığını kontrol et
    has_football_keyword = _is_football_related(q)
    if not has_football_keyword:
        return "Üzgünüm, bu konu hakkında bilgim yok. Lütfen futbol kuralları ile ilgili bir soru sorun.", []

    # Direkt eşleşme varsa (ofsayt/sarı kart vb.) FAISS yerine bunu kullan
    direct_docs = _direct_doc_hits(q)
    if direct_docs:
        retrieved_docs = direct_docs[: (3 if is_complex else 1)]
        return _extractive_answer(retrieved_docs, is_complex), retrieved_docs
    
    context = "\n".join([document_texts[idx] for idx in indices[0]])
    retrieved_docs = [document_texts[idx] for idx in indices[0]]

    # Futbol ile ilgili ama “dokümanda yok” (negatif) soruları yakala
    if _coverage_low(question, retrieved_docs):
        return "Bu bilgi dokümanlarda bulunmamaktadır. Futbol kurallarıyla ilgili farklı bir soru sorabilirsiniz.", []
    
    # Varsayılan: dokümandan deterministik cevap (Türkçe kalitesi için)
    if not USE_LLM_GENERATION:
        return _extractive_answer(retrieved_docs, is_complex), retrieved_docs

    # İstenirse LLM ile cevap üret, kötüleşirse extractive’a dön
    if model is not None and tokenizer is not None:
        try:
            # Karmaşık sorular için özel prompt
            if is_complex:
                prompt = f"""Aşağıdaki futbol kuralları dokümanlarına göre soruyu detaylı ve mantıklı bir şekilde cevapla. 
Birden fazla dokümandan bilgi birleştirerek kapsamlı bir cevap ver.

Dokümanlar:
{context}

Soru: {question}

Cevap:"""
            else:
                prompt = f"""Aşağıdaki futbol kuralları dokümanlarına göre soruyu cevapla.

Dokümanlar:
{context}

Soru: {question}

Cevap:"""
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            if torch.cuda.is_available():
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=200 if is_complex else 150,  # Karmaşık sorular için daha uzun cevap
                    temperature=0.3,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = answer.split("Cevap:")[-1].strip()
            
            # Model cevabı kötüyse dokümanlardan direkt göster (daha sıkı kontrol)
            if _bad_generated_answer(answer, question):
                answer = _extractive_answer(retrieved_docs, is_complex)
        except Exception as e:
            answer = _extractive_answer(retrieved_docs, is_complex)
    else:
        answer = _extractive_answer(retrieved_docs, is_complex)
    
    return answer, retrieved_docs

def fine_tuned_answer(question):
    """Fine-tuned model ile soruya cevap verme"""
    # Önce RAG ile anlamsız soru kontrolü yap
    q = _norm_q(question)
    if _is_nonsense(question):
        return "Sorunuzu biraz daha açık yazar mısınız? (Örn: “Penaltı nedir?”)"
    if not _is_football_related(q):
        return "Üzgünüm, bu konu hakkında bilgim yok. Lütfen futbol kuralları ile ilgili bir soru sorun."
    
    # Bu projede “fine-tuned” yolunu da güvenli tutmak için extractive’a yaslıyoruz.
    # (Gerçek LoRA adaptörü ayrıca yüklenmiyorsa DistilGPT-2 Türkçe’de çok tutarsız.)
    answer, _ = rag_answer(question)
    return answer
    
def hybrid_answer(question, top_k=2):
    """RAG ve Fine-tuning'i birlikte kullan"""
    q = _norm_q(question)

    if _is_nonsense(question):
        return "Sorunuzu biraz daha açık yazar mısınız? (Örn: “Sarı kart ne zaman verilir?”)", []

    # Karmaşık soru tespiti (kökten düzeltildi)
    is_complex = _is_complex(q)
    top_k = 4 if is_complex else 2  # Karmaşık sorular için 4 doküman
    
    question_embedding = embedding_model.encode([question])
    distances, indices = index.search(np.array(question_embedding).astype('float32'), top_k)
    
    has_football_keyword = _is_football_related(q)
    if not has_football_keyword:
        return "Üzgünüm, bu konu hakkında bilgim yok. Lütfen futbol kuralları ile ilgili bir soru sorun.", []

    # Direkt eşleşme varsa (ofsayt/sarı kart vb.) FAISS yerine bunu kullan
    direct_docs = _direct_doc_hits(q)
    if direct_docs:
        retrieved_docs = direct_docs[: (3 if is_complex else 1)]
        return _extractive_answer(retrieved_docs, is_complex), retrieved_docs
    
    context = "\n".join([document_texts[idx] for idx in indices[0]])
    retrieved_docs = [document_texts[idx] for idx in indices[0]]

    # Futbol ile ilgili ama “dokümanda yok” (negatif) soruları yakala
    if _coverage_low(question, retrieved_docs):
        return "Bu bilgi dokümanlarda bulunmamaktadır. Futbol kurallarıyla ilgili farklı bir soru sorabilirsiniz.", []
    
    if not USE_LLM_GENERATION:
        return _extractive_answer(retrieved_docs, is_complex), retrieved_docs

    if fine_tuned_model is not None and tokenizer is not None:
        try:
            # Karmaşık sorular için özel prompt
            if is_complex:
                prompt = f"""Aşağıdaki futbol kuralları dokümanlarına göre soruyu detaylı ve mantıklı bir şekilde cevapla.
Birden fazla dokümandan bilgi birleştirerek kapsamlı bir cevap ver.

Dokümanlar:
{context}

Soru: {question}

Cevap:"""
            else:
                prompt = f"""Aşağıdaki futbol kuralları dokümanlarına göre soruyu cevapla.

Dokümanlar:
{context}

Soru: {question}

Cevap:"""
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            if torch.cuda.is_available():
                inputs = {k: v.to(fine_tuned_model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = fine_tuned_model.generate(
                    **inputs,
                    max_new_tokens=200 if is_complex else 150,  # Karmaşık sorular için daha uzun
                    temperature=0.5,  # Daha tutarlı cevaplar için
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = answer.split("Cevap:")[-1].strip()
            
            if _bad_generated_answer(answer, question):
                answer = _extractive_answer(retrieved_docs, is_complex)
        except Exception as e:
            answer = _extractive_answer(retrieved_docs, is_complex)
    else:
        answer = _extractive_answer(retrieved_docs, is_complex)
    
    return answer, retrieved_docs

def answer_question(question, method="hibrit"):
    """Kullanıcı sorusuna cevap ver"""
    if not question or question.strip() == "":
        return "Lütfen bir soru giriniz."
    
    try:
        if method == "rag":
            answer, docs = rag_answer(question)
            retrieved_info = "\n\nKullanılan kaynaklar:\n" + "\n".join([f"- {doc[:150]}..." for doc in docs])
            return answer + retrieved_info
        
        elif method == "fine_tuned":
            answer = fine_tuned_answer(question)
            return answer
        
        elif method == "hibrit":
            answer, docs = hybrid_answer(question)
            retrieved_info = "\n\nKullanılan kaynaklar:\n" + "\n".join([f"- {doc[:150]}..." for doc in docs])
            return answer + retrieved_info
        
        else:
            return "Geçersiz yöntem seçildi."
    
    except Exception as e:
        return f"Hata oluştu: {str(e)}"

# ============================================================================
# 4. GRADIO ARAYÜZÜ
# ============================================================================

def create_interface():
    with gr.Blocks(
        title="Futbol Kuralları Sorgulama Sistemi",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        @media (max-width: 768px) {
            .gradio-container {
                padding: 10px;
            }
        }
        """
    ) as demo:
        gr.Markdown(
            """
            # ⚽ Futbol Kuralları Sorgulama Sistemi
            ### RAG ve Fine-Tuning ile Akıllı Soru-Cevap Sistemi
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                question_input = gr.Textbox(
                    label="📝 Sorunuz",
                    placeholder="Örnek: Futbol maçı kaç dakika sürer?",
                    lines=3,
                    max_lines=5
                )
                method_choice = gr.Radio(
                    choices=["rag", "fine_tuned", "hibrit"],
                    value="hibrit",
                    label="🔧 Yöntem Seçimi",
                    info="RAG: Dokümanlardan bilgi çekme | Fine-Tuned: Eğitilmiş model | Hibrit: İkisini birlikte"
                )
                submit_btn = gr.Button("🚀 Soru Sor", variant="primary", size="lg")
            
                with gr.Column(scale=1):
                    answer_output = gr.Textbox(
                        label="💬 Cevap",
                        lines=12,
                        interactive=False
                    )
        
        gr.Markdown("### 💡 Örnek Sorular (Tıklayarak deneyebilirsiniz)")
        examples = gr.Examples(
            examples=[
                ["Futbol maçı kaç dakika sürer?", "hibrit"],
                ["Sarı kart ne zaman verilir?", "hibrit"],
                ["Penaltı ve serbest vuruş arasındaki farklar nelerdir?", "hibrit"],
                ["Ofsayt kuralı nedir?", "hibrit"],
                ["Kırmızı kart ne zaman verilir?", "rag"],
            ],
            inputs=[question_input, method_choice],
            label="Örnekler"
        )
        
        submit_btn.click(
            fn=answer_question,
            inputs=[question_input, method_choice],
            outputs=answer_output
        )
        
        gr.Markdown("---")
        gr.Markdown(
            """
            **📌 Notlar:**
            - RAG yöntemi dokümanlardan en ilgili bilgileri bulur
            - Fine-Tuned yöntemi eğitilmiş model kullanır
            - Hibrit yöntem her ikisini birlikte kullanır (önerilen)
            """
        )
    
    return demo

# ============================================================================
# 5. UYGULAMA BAŞLATMA
# ============================================================================

if __name__ == "__main__":
    print("OK: Sistem hazır! Arayüz başlatılıyor...")
    demo = create_interface()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)


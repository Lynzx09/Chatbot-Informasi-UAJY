# 🎓 Chatbot Informasi UAJY

Aplikasi demo Streamlit untuk menjelajahi dataset fine-tuning LLM chatbot informasi **Universitas Atma Jaya Yogyakarta (UAJY)**. Dibangun menggunakan model **Qwen/Qwen2.5-0.5B-Instruct** yang di-fine-tune dengan metode **LoRA (Low-Rank Adaptation)**.

---

## ✨ Fitur

| Mode | Deskripsi |
|---|---|
| 💬 **Chat Demo** | Tanya jawab interaktif menggunakan dataset CSV atau model LLM |
| 📚 **Jelajah FAQ** | Filter dan telusuri dataset berdasarkan kategori |
| ✨ **Random Insight** | Tampilkan contoh data secara acak + statistik kategori |
| 📈 **Training Stats** | Visualisasi kurva training loss, grad norm, dan learning rate |

---

## 📁 Struktur Folder

```
chatbot-uajy/
├── streamlit_uajy_app.py       # Aplikasi utama Streamlit
├── requirements.txt            # Dependensi Python
├── README.md                   # Dokumentasi ini
│
├── uajy_all.csv                # Dataset lengkap (5.000 baris)
├── uajy_train.jsonl            # Data training (4.000 baris)
├── uajy_val.jsonl              # Data validasi (500 baris)
├── uajy_test.jsonl             # Data testing (500 baris)
│
└── final_lora/
    ├── final_adapter/          # Adapter LoRA final (digunakan untuk inferensi)
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   ├── tokenizer.json
    │   ├── tokenizer_config.json
    │   ├── vocab.json
    │   ├── merges.txt
    │   ├── added_tokens.json
    │   └── special_tokens_map.json
    │
    └── checkpoint-500/         # Checkpoint training step ke-500
        ├── adapter_config.json
        ├── adapter_model.safetensors
        ├── trainer_state.json  # Log training (loss, grad norm, LR)
        ├── training_args.bin
        ├── optimizer.pt
        ├── scheduler.pt
        └── rng_state.pth
```

---

## 🚀 Cara Menjalankan

### 1. Clone Repository

```bash
git clone https://github.com/<username>/<repo-name>.git
cd <repo-name>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> Untuk inferensi model LLM (opsional), pastikan RAM minimal **2–4 GB** tersedia.

### 3. Jalankan Aplikasi

```bash
streamlit run streamlit_uajy_app.py
```

Buka browser di `http://localhost:8501`

---

## 📦 Dataset

Dataset terdiri dari **5.000 pasang tanya-jawab** seputar informasi kampus UAJY dalam Bahasa Indonesia.

| Split | Jumlah |
|---|---|
| Train | 4.000 |
| Validation | 500 |
| Test | 500 |
| **Total** | **5.000** |

### Kategori

| Kategori | Jumlah | Deskripsi |
|---|---|---|
| `prodi_detail` | 2.240 | Detail lengkap program studi |
| `prodi` | 1.397 | Informasi umum program studi |
| `conversation` | 349 | Percakapan umum seputar kampus |
| `campus_life` | 327 | Kehidupan kampus & fasilitas |
| `general` | 301 | Informasi umum UAJY |
| `dynamic` | 300 | Pertanyaan dinamis/variatif |
| `recommendation` | 86 | Rekomendasi program studi |

### Format Data

**CSV (`uajy_all.csv`)**
```
split,user,assistant,category
train,Menurutmu jurusan Sistem Informasi di UAJY bagaimana?,Jurusan Sistem Informasi di UAJY berada di Fakultas Teknologi Industri...,recommendation
```

**JSONL (`uajy_train.jsonl`)**
```json
{
  "messages": [
    {"role": "system", "content": "Kamu bertugas membantu calon mahasiswa dan mahasiswa UAJY..."},
    {"role": "user",   "content": "Info tentang prodi Hukum di UAJY dong."},
    {"role": "assistant", "content": "UAJY memiliki jurusan Hukum di Fakultas Hukum..."}
  ]
}
```

---

## 🤖 Model

### Konfigurasi LoRA

| Parameter | Nilai |
|---|---|
| Base Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Method | LoRA (Low-Rank Adaptation) |
| Rank (`r`) | 8 |
| Alpha (`lora_alpha`) | 16 |
| Dropout | 0.05 |
| Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Task Type | `CAUSAL_LM` |
| PEFT Version | 0.13.2 |

### Hasil Training

| Metrik | Nilai |
|---|---|
| Total Steps | 500 |
| Epochs | 1 |
| Final Train Loss | 0.0928 |
| Eval Loss | 0.1012 |

---

## 🛠️ Teknologi

- **[Streamlit](https://streamlit.io/)** — UI framework
- **[Hugging Face Transformers](https://huggingface.co/docs/transformers)** — Model base
- **[PEFT](https://huggingface.co/docs/peft)** — LoRA fine-tuning
- **[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)** — Base LLM
- **Pandas** — Pengelolaan dataset

---

## 📋 Requirements

```
streamlit>=1.32.0
pandas>=2.0.0
torch>=2.0.0
transformers>=4.40.0
peft>=0.13.0
accelerate>=0.28.0
safetensors>=0.4.0
```

---

## 📌 Catatan

- **Tanpa model LLM**: Aplikasi tetap berjalan menggunakan pencarian berbasis keyword dari `uajy_all.csv`.
- **Dengan model LLM**: Aktifkan toggle di mode Chat Demo. Membutuhkan RAM ≥ 2GB dan koneksi internet untuk mengunduh base model Qwen2.5 dari Hugging Face.
- Folder `final_lora/` berisi adapter berukuran kecil (~20MB total) sehingga **tidak perlu Git LFS**.

---

## 👤 Author

Dibuat untuk keperluan tugas/proyek **Fine-Tuning LLM Deep Learning** dengan dataset informasi UAJY.# Chatbot-Informasi-UAJY

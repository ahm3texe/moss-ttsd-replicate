# MOSS-TTSD Replicate

MOSS-TTSD (Long-Form Dialogue Specialist), OpenMOSS tarafından geliştirilen çoklu konuşmacılı ve uzun metin odaklı metinden sese (TTS) modelidir. Bu repo, modelin Replicate ve Cog kullanılarak API olarak sunulmasını sağlar.

## Yenilikler (MOSS-TTS vs MOSS-TTSD)
- **Çoklu Konuşmacı Desteği (Multi-Speaker):** Girdi metninde `[S1]`, `[S2]` gibi belirteçlerle doğal diyaloglar yaratılabilir.
- **Continual Workflow:** Referans ses ve o referans sesin metni sağlanarak kesintisiz klonlama gerçekleştirilir.
- **Hafifletilmiş İmaj Yapısı:** Model dosyaları (`OpenMOSS-Team/MOSS-TTSD-v1.0`) docker imajına gömülmez, ilk istekte `pget` ile milisaniyeler içerisinde süper hızlı indirilir (~15GB cache).

## Replicate Kullanımı
API, diyalog simülasyonları için özel olarak tasarlanmıştır.

```python
import replicate

output = replicate.run(
    "voiser-ai/moss-ttsd:latest",
    input={
        "text_to_generate": "[S1] Merhaba Ali, nasılsın? [S2] İyiyim Ayşe, proje nasıl gidiyor? [S1] Mükemmel, testleri bitirmek üzereyim.",
        "s1_reference_audio": open("ayse_sesi.wav", "rb"),
        "s1_transcript": "[S1] Merhaba, benim adım Ayşe.",
        "s2_reference_audio": open("ali_sesi.wav", "rb"),
        "s2_transcript": "[S2] Selam, ben de Ali.",
        "audio_temperature": 1.1,
        "audio_top_p": 0.9,
        "audio_top_k": 50
    }
)

with open("output_dialogue.wav", "wb") as f:
    f.write(output.read())
```

## API Parametreleri

| Parametre | Tip | Varsayılan | Açıklama |
|:----------|:---:|:---:|:---------|
| `text_to_generate` | String | *Örnek Metin* | Üretilecek ana diyalog. Konuşmacı belirteçlerini (`[S1]`, `[S2]`) kullanın. |
| `s1_reference_audio` | File | `None` | 1. Konuşmacı için referans ses dosyası (3-10 sn). **(Zorunlu)** |
| `s1_transcript` | String | `None` | 1. Konuşmacı referans metni. Başına `[S1]` koyarak yazın. **(Zorunlu)** |
| `s2_reference_audio` | File | `None` | 2. Konuşmacı için referans ses dosyası. |
| `s2_transcript` | String | `None` | 2. Konuşmacı referans metni. Başına `[S2]` koyarak yazın. |
| `s3_reference_audio` | File | `None` | 3. Konuşmacı için referans ses dosyası. |
| `s3_transcript` | String | `None` | 3. Konuşmacı referans metni. Başına `[S3]` koyarak yazın. |
| `audio_temperature` | Float | `1.1` | Ses sıcaklığı. MOSS-TTSD için 1.1 önerilir. |
| `audio_top_p` | Float | `0.9` | Nucleus sampling. MOSS-TTSD için 0.9 önerilir. |
| `audio_top_k` | Int | `50` | Top-K sampling. MOSS-TTSD için 50 önerilir. |
| `audio_repetition_penalty`| Float | `1.1` | Tekrarlama cezası. MOSS-TTSD için 1.1 önerilir. |

## Proje Yapısı
- `predict.py`: Model yükleme, prompt oluşturma ve Cog API çıkarımı.
- `cog.yaml`: CUDA 12.1 ve Python 3.12 gereksinimlerini belirler.
- `.github/workflows`: `main` dalına pushlandığında otomatik olarak `voiser-ai/moss-ttsd` konumuna deploy eder.

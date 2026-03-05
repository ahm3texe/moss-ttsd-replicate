import os
import time
import subprocess
import uuid
import torch
import torchaudio
import soundfile as sf
import requests
from cog import BasePredictor, Input, Path
from transformers import AutoModel, AutoProcessor


def download_hf_model(repo_id, local_dir):
    """HuggingFace modelini pget (hızlı) veya requests (yedek) ile indir."""
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    
    print(f"  Dosya listesi alınıyor: {api_url}")
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    
    files = [s["rfilename"] for s in resp.json().get("siblings", [])]
    print(f"  Toplam {len(files)} dosya bulundu.")
    
    os.makedirs(local_dir, exist_ok=True)
    
    has_pget = subprocess.run(["which", "pget"], capture_output=True).returncode == 0
    if has_pget:
        print("  ⚡ pget bulundu! Paralel hızlı indirme aktif.")
    else:
        print("  ℹ️ pget bulunamadı, requests ile indiriliyor (lokal geliştirme modu).")
    
    for i, filename in enumerate(files, 1):
        filepath = os.path.join(local_dir, filename)
        
        file_dir = os.path.dirname(filepath)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)
        
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            print(f"  [{i}/{len(files)}] {filename} - zaten mevcut, atlandı.")
            continue
        
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        print(f"  [{i}/{len(files)}] İndiriliyor: {filename}...")
        
        if has_pget:
            try:
                subprocess.run(["pget", url, filepath, "-f"], check=True, timeout=600)
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"  [{i}/{len(files)}] ✓ {filename} ({size_mb:.1f} MB)")
            except Exception as e:
                print(f"  [{i}/{len(files)}] pget başarısız, requests'e düşülüyor: {e}")
                if os.path.exists(filepath):
                    os.remove(filepath)
                _download_with_requests(url, filepath, i, len(files), filename)
        else:
            _download_with_requests(url, filepath, i, len(files), filename)

def _download_with_requests(url, filepath, idx, total, filename):
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=600, allow_redirects=True) as r:
                r.raise_for_status()
                downloaded = 0
                with open(filepath, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                        downloaded += len(chunk)
                mb = downloaded / (1024 * 1024)
                print(f"  [{idx}/{total}] ✓ {filename} ({mb:.1f} MB)")
            break
        except Exception as e:
            print(f"  [{idx}/{total}] Deneme {attempt+1}/3 başarısız: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
            else:
                raise

class Predictor(BasePredictor):
    def setup(self):
        """Modeli belleğe yükle (Sadece bir kez çalışır)"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = "OpenMOSS-Team/MOSS-TTSD-v1.0"
        self.audio_tokenizer_name = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
        self.local_dir = "./moss_ttsd_model_cache"
        self.audio_tokenizer_dir = "./moss_audio_tokenizer_cache"
        
        print(f"[{self.model_name}] indirme başlatılıyor (requests/urllib3)...")
        if not os.path.exists(self.local_dir) or not os.listdir(self.local_dir):
            download_hf_model(self.model_name, self.local_dir)
            print("MOSS-TTSD dosyaları başarıyla indirildi!")
        else:
            print("MOSS-TTSD diskte mevcut, atlandı.")
        
        print(f"[{self.audio_tokenizer_name}] indirme başlatılıyor...")
        if not os.path.exists(self.audio_tokenizer_dir) or not os.listdir(self.audio_tokenizer_dir):
            download_hf_model(self.audio_tokenizer_name, self.audio_tokenizer_dir)
            print("MOSS-Audio-Tokenizer dosyaları başarıyla indirildi!")
        else:
            print("MOSS-Audio-Tokenizer diskte mevcut, atlandı.")
        
        # Offline çalışabilmesi için ağ isteklerini tamamen kapatıyoruz.
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
            
        print("Model RAM'e yükleniyor...")
        
        # soundfile uyarısını göz ardı etmek için codec yolunu native kullan
        abs_audio_tokenizer = os.path.abspath(self.audio_tokenizer_dir)
        
        self.processor = AutoProcessor.from_pretrained(
            self.local_dir, 
            trust_remote_code=True,
            codec_path=abs_audio_tokenizer
        )
        self.processor.audio_tokenizer = self.processor.audio_tokenizer.to(self.device)
        self.processor.audio_tokenizer.eval()
        
        self.model = AutoModel.from_pretrained(
            self.local_dir, 
            trust_remote_code=True,
            attn_implementation="sdpa", # user excluded flash_attention
            torch_dtype=torch.bfloat16
        ).to(self.device)
        self.model.eval()
        print("Model ve işlemci başarıyla RAM'e yüklendi, API isteklere hazır!")

    def predict(
        self,
        text_to_generate: str = Input(
            description="Üretilecek diyalog metni. Konuşmacı etiketlerini kullanın (örn: '[S1] Nasılsın? [S2] İyiyim, sen?').",
            default="[S1] Start printing, please. [S2] Printing has started. The document will be ready soon."
        ),
        s1_reference_audio: Path = Input(
            description="[S1] konuşmacısı için referans ses (WAV/MP3). Klonlama için 3-10 saniyelik temiz bir ses önerilir.",
            default=None
        ),
        s1_transcript: str = Input(
            description="[S1] konuşmacısının referans sesindeki metni (Transcript). Başına [S1] ekleyerek yazın (örn: '[S1] Merhaba benim adım Ahmet.').",
            default=None
        ),
        s2_reference_audio: Path = Input(
            description="[S2] konuşmacısı için referans ses.",
            default=None
        ),
        s2_transcript: str = Input(
            description="[S2] konuşmacısının referans sesindeki metni (Transcript). Başına [S2] ekleyerek yazın.",
            default=None
        ),
        s3_reference_audio: Path = Input(
            description="[S3] konuşmacısı için referans ses.",
            default=None
        ),
        s3_transcript: str = Input(
            description="[S3] konuşmacısının referans sesindeki metni (Transcript). Başına [S3] ekleyerek yazın.",
            default=None
        ),
        audio_temperature: float = Input(
            description="Ses üretimi sıcaklığı. Düşük değerler daha kararlı ve tekdüze, yüksek değerler daha çeşitli ve dinamik sonuç verir. MOSS-TTSD için 1.1 önerilir.",
            default=1.1,
            ge=0.0,
            le=3.0
        ),
        audio_top_p: float = Input(
            description="Nucleus Sampling eşiği. MOSS-TTSD için 0.9 önerilir.",
            default=0.9,
            ge=0.0,
            le=1.0
        ),
        audio_top_k: int = Input(
            description="Top-K Sampling. MOSS-TTSD için 50 önerilir.",
            default=50,
            ge=1,
            le=200
        ),
        audio_repetition_penalty: float = Input(
            description="Ses tekrar cezası. MOSS-TTSD için 1.1 önerilir.",
            default=1.1,
            ge=0.5,
            le=3.0
        ),
        max_new_tokens: int = Input(
            description="Üretilebilecek maksimum token sayısı. Çıktı ses uzunluğunu kontrol eder. 1 saniye ≈ 12.5 token.",
            default=2000,
            ge=64,
            le=8192
        ),
    ) -> Path:
        """MOSS-TTSD ile çoklu konuşmacılı uzun diyalog üret."""
        print(f"Diyalog üretimi başlıyor... Metin: {text_to_generate[:100]}...")
        
        inputs = []
        target_sr = int(getattr(self.processor.model_config, 'sampling_rate', getattr(self.model.config, 'sampling_rate', 24000)))
        
        # Kullanılabilir referansları topla
        ref_audios = []
        full_transcripts = []
        
        if s1_reference_audio and s1_transcript:
            audio, sr = sf.read(str(s1_reference_audio), dtype="float32", always_2d=True)
            wav = torch.from_numpy(audio).transpose(0, 1).contiguous()
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            if sr != target_sr: wav = torchaudio.functional.resample(wav, sr, target_sr)
            ref_audios.append(wav)
            t = s1_transcript.strip()
            if not t.startswith("[S1]"): t = f"[S1]{t}"
            full_transcripts.append(t)
            
        if s2_reference_audio and s2_transcript:
            audio, sr = sf.read(str(s2_reference_audio), dtype="float32", always_2d=True)
            wav = torch.from_numpy(audio).transpose(0, 1).contiguous()
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            if sr != target_sr: wav = torchaudio.functional.resample(wav, sr, target_sr)
            ref_audios.append(wav)
            t = s2_transcript.strip()
            if not t.startswith("[S2]"): t = f"[S2]{t}"
            full_transcripts.append(t)
            
        if s3_reference_audio and s3_transcript:
            audio, sr = sf.read(str(s3_reference_audio), dtype="float32", always_2d=True)
            wav = torch.from_numpy(audio).transpose(0, 1).contiguous()
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            if sr != target_sr: wav = torchaudio.functional.resample(wav, sr, target_sr)
            ref_audios.append(wav)
            t = s3_transcript.strip()
            if not t.startswith("[S3]"): t = f"[S3]{t}"
            full_transcripts.append(t)
            
        if not ref_audios:
            raise ValueError("En az bir adet referans ses ve transkript sağlanması zorunludur. Örneğin: [S1] sesini ve transkriptini girin.")
            
        print(f"Toplam {len(ref_audios)} referans konuşmacı tespit edildi.")
        
        # Sesleri encode et
        reference_audio_codes = self.processor.encode_audios_from_wav(ref_audios, sampling_rate=target_sr)
        concat_prompt_wav = torch.cat(ref_audios, dim=-1)
        prompt_audio = self.processor.encode_audios_from_wav([concat_prompt_wav], sampling_rate=target_sr)[0]
        
        # Promt metinlerini metne dahil et
        prompts_str = " ".join(full_transcripts)
        final_text = f"{prompts_str} {text_to_generate.strip()}"
        
        conversations = [
            [
                self.processor.build_user_message(
                    text=final_text,
                    reference=reference_audio_codes,
                ),
                self.processor.build_assistant_message(
                    audio_codes_list=[prompt_audio]
                ),
            ],
        ]
        
        batch = self.processor(conversations, mode="continuation")
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)

        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            audio_temperature=audio_temperature,
            audio_top_p=audio_top_p,
            audio_top_k=audio_top_k,
            audio_repetition_penalty=audio_repetition_penalty,
        )

        output_path = Path(f"/tmp/output_{uuid.uuid4().hex}.wav")
        if output_path.exists():
            os.remove(output_path)
            
        decoded_segments = []
        decoded = self.processor.decode(outputs)
        print(f"Model {len(decoded)} adet mesaj döndürdü.")
        
        # Tüm segmentleri birleştirme
        for m_idx, message in enumerate(decoded):
            if hasattr(message, 'audio_codes_list') and message.audio_codes_list:
                print(f"Mesaj {m_idx} içerisinde {len(message.audio_codes_list)} adet ses segmenti bulundu.")
                for s_idx, audio_tensor in enumerate(message.audio_codes_list):
                    t_size = audio_tensor.shape[-1] / target_sr
                    print(f"  Segment {s_idx} ekleniyor (Uzunluk: {t_size:.2f} sn)")
                    decoded_segments.append(audio_tensor.detach().cpu())
        
        if not decoded_segments:
            raise Exception("Ses üretilemedi. Model veya girdilerle ilgili bir sorun oluştu.")
            
        # Tüm parçaları uca uca ekle (concatenate)
        final_audio = torch.cat(decoded_segments, dim=-1)
        
        # float32'ye zorla (bfloat16 kaydetme sorunlarını önlemek için)
        final_audio = final_audio.to(torch.float32)
        
        # Replicate için torchaudio formatında kaydet ve tek dosya Path döndür
        torchaudio.save(str(output_path), final_audio.unsqueeze(0), target_sr)
        print(f"Final ses dosyası oluşturuldu: {output_path}")
        return output_path

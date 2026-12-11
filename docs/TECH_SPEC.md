# coverstamp — Tech Spec

Versi 1.0 · 10 Des 2026 · Pemilik: Hafidz

Dokumen ini adalah sumber kebenaran proyek. Kalau kode dan dokumen ini berbeda, dokumen ini yang benar, kecuali Hafidz bilang lain. Angka di sini adalah nilai default; yang bisa diatur ada di `config.toml` (bagian 15).

---

## 1. Ringkasan

`coverstamp` adalah aplikasi desktop Python yang meniru tren TouchDesigner "album cover stamp":

1. Webcam laptop menyala dan preview-nya di-mirror kayak kaca.
2. Dua tangan membentuk **kotak hijau** yang ikut gerak tangan.
3. Pada momen tertentu (timer atau pinch), sebuah **cover album di-stamp** seukuran kotak itu lalu dibekukan di posisinya.
4. Isi cover itu **live**: kamu muncul di dalam cover dengan gaya yang meniru cover aslinya (siluet, stiker di wajah, lampu merah, dll.).
5. Delapan cover bertumpuk satu per satu. Hasilnya direkam jadi mp4 16:9 untuk sosial media.

## 2. Tujuan, non-goal, anti-goal

**Tujuan**
- Konten sosial media yang seru: tiap cover terlihat semirip mungkin dengan cover aslinya, dan yang muncul di dalamnya adalah kamu secara live.
- Jalan lancar di laptop Windows pakai webcam bawaan, tanpa GPU khusus.
- Sekali rekam langsung jadi mp4 yang siap diupload. Lagu ditambahkan belakangan di app sosmed.

**Non-goal (v1)**
- Mode render offline dari file rekaman HP.
- Sistem template tanpa ngoding. Cover baru ditambahkan lewat kode di `covers/spec.py`.
- Sinkron ketukan lagu dan merekam audio.
- Output 9:16 atau 4:5.

**Anti-goal (dianggap gagal walaupun "jalan")**
- Wajah atau badan artis asli masih kelihatan di belakang kamu.
- Label parental advisory atau tulisan judul jadi gepeng atau melar.
- Video hasil rekaman jadi cepat atau lambat karena fps proses turun.
- Kotak hijau getar terus atau loncat-loncat waktu tangan diam.

## 3. Keputusan

| Topik | Keputusan | Sumber |
|---|---|---|
| Kamera | Webcam laptop, live preview | Hafidz |
| OS | Windows | Hafidz |
| Rasio output | 16:9, 1280×720, 30 fps | Hafidz (rasio) / Claude (resolusi) |
| Pemicu stamp | Timer **atau** pinch, dipilih per sesi (tombol `M`) | Hafidz |
| Interval timer | 4,0 detik | Hafidz |
| Bentuk cover | Ikut kotak hijau (melar/gepeng), kecuali overlay label & judul yang rasionya tetap | Hafidz + Claude |
| Kotak hijau | Ikut terekam | Hafidz |
| Setelah 8 cover | Stamp berhenti sampai reset (`R`) | Hafidz |
| Efek muncul | Hard cut / punch / flash, dipilih di config, default punch (dipilih setelah mencoba ketiganya) | Hafidz |
| Rekam | Satu tombol mulai/stop (`Spasi`), video bisu | Hafidz |
| Latar bersih | Otomatis dibuat sekali, bisa ditimpa file manual | Hafidz |
| Urutan cover | Warna selang-seling: c1, c2, c4, c8, c3, c5, c6, c7 | Hafidz (aturan) / Claude (urutan) |
| Efek per cover | Lihat bagian 10 | Hafidz |
| Sudut kotak | Titik tengah ujung jempol & ujung telunjuk tiap tangan | Claude |
| Pinch | Tangan mana saja, ditahan ≥ 0,10 s (diukur dari rekaman Hafidz), cooldown 1,0 s | Claude + Hafidz |
| Tooling | `uv`, Python 3.12, `pytest`, `ruff` | Claude |
| Bahasa | Dokumen Indonesia, kode & identifier Inggris | Claude |

### Pendekatan yang dipertimbangkan

1. **TouchDesigner** (alat asli tren ini): visual paling cepat, tapi kamu minta Python. Ditolak.
2. **Python live** (dipilih): satu loop real-time, apa yang kamu lihat itulah yang terekam.
3. **Python live + render offline**: kualitas lebih tinggi, tapi butuh dua alur. Ditunda (non-goal), karena kamu cuma pakai webcam laptop.

Untuk latar bersih, pilihannya: edit manual 8 gambar, atau otomatis (segmentasi + isi ulang). Dipilih otomatis + file override, karena hasil tes awal bagus untuk latar gradasi dan cuma butuh override di cover yang latarnya rumit.

## 4. Fakta dari video referensi

- Rekaman layar TouchDesigner, 1080×690, 30 fps, 12,6 detik.
- Cover di-stamp di detik 1,87 · 4,23 · 6,53 · 8,97 (±2,3–2,4 s). Tidak ada gesture yang terlihat, dan waktunya tidak pas dengan ketukan lagu (±160 BPM). Kemungkinan besar pakai timer.
- Cover muncul dengan hard cut. Ukurannya sama dengan kotak hijau saat itu, lalu diam di tempat.
- Ada dua cara isi cover ditampilkan: **window** (cover jadi lubang ke kamera di posisi layar yang sama) dan **mini-TV** (seluruh frame kamera diperkecil masuk ke area foto).
- Garis kotak hijau neon tipis (±2 px) dan selalu digambar paling atas.

## 5. Batasan teknis

- Windows 10/11, PowerShell. Pakai `pathlib` untuk semua path.
- Python **3.12** lewat `uv`. Paket MediaPipe terbaru (diuji 1.3.0) **tidak punya** `mp.solutions` lagi. Wajib pakai **Tasks API** (`mediapipe.tasks.python.vision`) dengan file model `.task`/`.tflite`.
- Anggap MediaPipe jalan di CPU saja di Windows.
- Kamera dibuka dengan `cv2.VideoCapture(index, cv2.CAP_DSHOW)`, minta MJPG 1280×720 @ 30. Urutan set-nya: ukuran → fps → FOURCC MJPG **paling akhir**. Kalau FOURCC di-set duluan, DSHOW kembali ke YUY2 mentah, dan 720p YUY2 cuma muat sekitar 10 fps lewat USB 2.0 (terukur di webcam Hafidz: 10 fps vs 30 fps). Kalau gagal, coba `cv2.CAP_MSMF`, lalu tampilkan pesan error yang jelas: cek index kamera, cek izin kamera Windows (Settings → Privacy & security → Camera → izinkan desktop apps), dan tutup aplikasi lain yang memakai kamera.
- Dependency runtime: `mediapipe`, `opencv-python`, `numpy`, `imageio-ffmpeg`. Dependency dev: `pytest`, `ruff`. Jangan tambah dependency lain tanpa persetujuan.
- `imageio-ffmpeg` sudah membawa binary ffmpeg sendiri, jadi tidak perlu install ffmpeg manual.

## 6. Alur per frame

```
capture frame N → flip horizontal
       → TrackingPipeline.push(N): Trackers (HandTracker ∥ PersonSegmenter ∥ FaceTracker) mulai di thread latar
       → TrackingPipeline.pop(): ambil frame N−1 yang sudah selesai di-track
       → box_from_hands → OneEuro smoothing → PinchDetector → Trigger (timer|pinch) → CoverStack.stamp()
       → Renderer (cover yang kelihatan, paralel → tempel dari bawah ke atas → transisi → kotak hijau)
       → Recorder.push (CFR 30 fps)  → HUD di salinan preview → imshow
```

`Trackers` (`tracking/trackers.py`) menjalankan ketiga tracker sekaligus untuk frame yang sama, sebelum stamp. Karena itu segmentasi dan face tracker sudah jalan kalau cover yang tampil **atau cover berikutnya** (`CoverStack.upcoming_ids()`) membutuhkannya, supaya cover yang baru di-stamp langsung punya mask dan wajah di frame pertamanya.

`TrackingPipeline` (`tracking/pipeline.py`, `[perf] pipeline = true`): tracking frame N jalan di thread latar selama frame N−1 di-stamp, dirender, direkam, dan ditampilkan. Semua langkah setelah tracking memakai frame N−1 beserta waktunya sendiri (`t` saat frame itu ditangkap), jadi kotak, cover, dan rekaman tetap cocok satu sama lain dan durasi video tetap benar. Harganya: yang tampil tertinggal 1 frame dari kamera. Dengan `pipeline = false`, tracking dan render jalan bergantian di frame yang sama.

Waktu dihitung dengan `time.perf_counter()` dalam detik (float) sejak aplikasi mulai. Timestamp MediaPipe = `int(t * 1000)` dan harus selalu naik. Kalau sama dengan sebelumnya, tambah 1.

## 7. Struktur folder

```
coverstamp/
├─ README.md · AGENTS.md · CLAUDE.md · pyproject.toml · config.toml · .gitignore
├─ docs/TECH_SPEC.md · docs/PROMPTS.md
├─ assets/
│  ├─ covers/              c1.png … c8.jpg (gambar dari Hafidz, TIDAK di-commit)
│  │  ├─ README.md         tabel nama file (bagian 10.1)
│  │  └─ overrides/        file override manual opsional (bagian 11.3)
│  └─ cache/               hasil `coverstamp prepare` (di-ignore)
├─ models/                 file model MediaPipe (di-ignore)
├─ samples/                me.jpg, me.mp4 untuk tes (di-ignore)
├─ output/                 hasil rekaman & preview (di-ignore)
├─ src/coverstamp/
│  ├─ __main__.py · cli.py · config.py · app.py
│  ├─ geometry.py · smoothing.py · gestures.py · triggers.py · stack.py
│  ├─ render.py · transitions.py · recorder.py · hud.py · camera.py
│  ├─ tracking/ models.py · clock.py · hands.py · segmenter.py · face.py · trackers.py · pipeline.py
│  ├─ fx/ color.py · texture.py · compose.py · fill.py · warp.py · trail.py · mask.py · layout.py
│  └─ covers/ spec.py · prepare.py · assets.py · looks.py · preview.py
└─ tests/  test_*.py (satu file per modul logika)
```

### 7.1 Antarmuka inti

Nama dan tipe di bawah dipakai lintas modul. Jangan diubah tanpa memperbarui dokumen ini.

```python
@dataclass(frozen=True)
class Rect:  # geometry.py, piksel frame
    x: int
    y: int
    w: int
    h: int
    # .x1, .y1, .clip(frame_w, frame_h) -> Rect | None, .sub(box_norm) -> Rect


@dataclass(frozen=True)
class Region:  # covers/spec.py
    name: str
    box: tuple[float, float, float, float]  # dinormalisasi ke gambar cover


@dataclass(frozen=True)
class CoverSpec:  # covers/spec.py
    id: str
    file: str
    look: str
    content: Literal["window", "mini_tv"] = "window"
    plate: str = "fill"  # "fill" | "solid:#RRGGBB"
    keep: tuple[Region, ...] = ()
    elements: tuple[Region, ...] = ()
    photo: tuple[float, float, float, float] | None = None
    needs_segmentation: bool = True
    needs_face: bool = False
    face_anchors: tuple[tuple[float, float], ...] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


COVERS: dict[str, CoverSpec]  # 8 entri, id c1..c8


@dataclass
class CoverAssets:  # covers/assets.py, hasil load dari cache
    spec: CoverSpec
    size: tuple[int, int]  # (W, H) gambar asli
    plate: np.ndarray  # BGR uint8, ukuran asli
    overlays: dict[str, np.ndarray]  # nama region -> BGR(A)
    elements: dict[str, np.ndarray]  # nama -> RGBA (ukuran asli region)
    stats: dict[str, Any]
    face_points: np.ndarray | None  # (478, 2) piksel cover, atau (3, 2) anchor cadangan
    stickers: np.ndarray | None  # RGBA seukuran cover (c3)
    sticker_parts: list[StickerPart] | None  # tiap stiker utuh + anchor-nya (bagian 11.4)


@dataclass
class FaceLandmarks:  # tracking/face.py
    points: np.ndarray  # (478, 2) piksel frame


@dataclass
class LookContext:  # covers/looks.py
    frame: np.ndarray  # BGR mentah (sudah mirror), tanpa cover
    mask: np.ndarray | None  # float32 0..1 seukuran frame
    face: FaceLandmarks | None
    rect: Rect
    assets: CoverAssets
    state: dict[str, Any]  # milik StampedCover
    t: float


LookFn = Callable[[LookContext], np.ndarray]  # hasil BGR uint8 (rect.h, rect.w), tanpa overlay
LOOKS: dict[str, LookFn]


class Renderer:  # render.py
    def __init__(
        self, assets: dict[str, CoverAssets], cfg: AppConfig, workers: int = RENDER_WORKERS
    ) -> None: ...
    def render(
        self,
        frame: np.ndarray,
        t: float,
        stack: CoverStack,
        mask: np.ndarray | None,
        face: FaceLandmarks | None,
        box: Rect | None,
    ) -> np.ndarray: ...
    def close(self) -> None: ...  # hentikan thread render, dipanggil saat aplikasi keluar
```

Overlay ditempel oleh `Renderer`, bukan oleh look. Jadi tiap look cukup menghasilkan isi cover.

`.gitignore` wajib berisi: `.venv/`, `models/`, `assets/covers/*` (kecuali `README.md`), `assets/cache/`, `samples/`, `output/`, `__pycache__/`. Gambar cover adalah karya pihak lain, jadi jangan masuk repo, apalagi kalau repo-nya publik.

## 8. Kotak hijau

### 8.1 Antarmuka

- `Hand` (dataclass): `landmarks: np.ndarray` bentuk (21, 2) dalam piksel frame; `score: float`.
- `anchor_point(hand) -> tuple[float, float]`: titik tengah landmark 4 (ujung jempol) dan 8 (ujung telunjuk).
- `box_from_hands(hands, frame_w, frame_h, min_size_frac=0.06, min_aspect=0.5) -> Rect | None`
  - Butuh minimal 2 tangan. Ambil 2 dengan `score` tertinggi.
  - Sudut = `anchor_point` masing-masing. Rect = min/max x dan y, jadi tangan menyilang tetap valid.
  - Kalau rect terlalu pipih atau terlalu ramping, sisi pendeknya dipanjangkan dari titik tengah sampai minimal `min_aspect × sisi panjang`. Jadi dua tangan yang sejajar tetap membentuk kotak dan tidak harus diagonal. `min_aspect = 0` mematikan aturan ini.
  - Setelah dipanjangkan, hasilnya di-clip ke frame. Kalau lebar < `min_size_frac × frame_w` **atau** tinggi < `min_size_frac × frame_h`, kembalikan `None`.
  - Jangan pakai label handedness dari MediaPipe, karena bisa tertukar di gambar yang di-mirror.
- `HandTracker` memakai confidence 0,3 (detection, presence, tracking), lebih rendah dari default MediaPipe 0,5, supaya tangan yang sebagian keluar layar atau blur tetap ter-track.

### 8.2 Smoothing

`OneEuroFilter(min_cutoff=1.0, beta=0.01, d_cutoff=1.0)`, dengan `__call__(t, x) -> float` dan `reset()`. `BoxSmoother` memakai 4 filter (x0, y0, x1, y1). Filter di-reset kalau kotak hilang lebih dari 0,3 s, supaya kotak tidak "terbang" dari posisi lama.

`PointsSmoother(min_cutoff, beta, lost_reset_s)` dengan `update(t, points) -> np.ndarray | None` memakai satu `OneEuroFilter` untuk semua koordinat landmark sekaligus (elementwise). Main loop menghaluskan landmark wajah dengan `min_cutoff = 1.5`, `beta = 0.02`, dan reset setelah wajah hilang lebih dari `lost_reset_s`. Tanpa ini, stiker c3 dan elemen c4 ikut bergetar sekitar setengah piksel saat kepala diam.

`BoxHold(hold_s=lost_reset_s)` dengan `update(t, rect) -> Rect | None`: kalau deteksi putus sesaat, kotak terakhir tetap **ditampilkan** paling lama `hold_s`, supaya tidak kedip. Kotak tahanan ini hanya untuk gambar. Trigger dan stamp (bagian 9) tetap memakai kotak segar dari `BoxSmoother`.

### 8.3 Gambar

Warna `#39FF14` (BGR `(20, 255, 57)`), tebal `max(2, round(frame_w / 640))` px, tanpa isi, `cv2.LINE_AA`. Digambar paling atas, di atas semua cover. Ikut terekam.

## 9. Pemicu & tumpukan

### 9.1 Pinch

- `pinch_ratio(hand) = |L4 − L8| / |L0 − L9|`
- `PinchDetector(threshold=0.28, release=0.40, hold_s=0.10)` dengan `update(t, hands) -> bool` dan `consume()`:
  - Pinch jadi **siap** (True) ketika ada tangan dengan rasio < `threshold` selama ≥ `hold_s`. `hold_s` 0,10 s karena pinch cepat yang disengaja berlangsung ±0,2 s, atau cuma 3 frame di webcam 15 fps. Glitch landmark selalu cuma 1 frame, jadi tetap tersaring.
  - Status siap bertahan selama jari masih menempel, sampai `consume()` dipanggil saat stamp benar-benar terjadi. Jadi pinch tidak terbuang kalau kotak sedang tidak valid atau masih cooldown. Kalau jari dilepas sebelum stamp, pinch itu batal.
  - Frame tanpa tangan tidak mengubah status, karena deteksi yang putus sesaat bukan berarti jari dilepas.
  - Setelah dipakai, pinch berikutnya baru bisa siap kalau semua tangan dilepas dulu (rasio > `release`). Ini hysteresis, dan pinch panjang tetap dihitung 1 stamp.

### 9.2 Trigger

- `TriggerMode` (Enum): `TIMER`, `PINCH`. Ganti mode dengan tombol `M`, tapi hanya saat tidak merekam.
- `TimerTrigger(interval_s=4.0, first_delay_s=1.5)`:
  - `start(t)`: jatuh tempo pertama = `t + first_delay_s`.
  - `should_stamp(t, box_valid) -> bool`: True kalau `t ≥ due` dan `box_valid`. Kalau sudah jatuh tempo tapi kotak belum valid, status **pending**, dan stamp terjadi begitu kotak valid. Setelah stamp, `due = t_stamp + interval_s`.
  - `time_to_next(t) -> float | None` untuk HUD (`0.0` saat pending, `None` kalau berhenti).
  - `stop()`: dipanggil saat tumpukan penuh.
- `PinchTrigger(cooldown_s=1.0)`: `should_stamp(t, pinched, box_valid) -> bool` bernilai True kalau pinch menyala, kotak valid, dan sudah lewat cooldown sejak stamp terakhir.

### 9.3 Tumpukan

- `StampedCover` (dataclass): `cover_id: str`, `rect: Rect`, `stamped_at: float`, `state: dict` (cache layer statis + state efek seperti jejak).
- `CoverStack(order: list[str])`:
  - `stamp(rect, t) -> StampedCover | None`: mengembalikan None kalau sudah penuh.
  - `reset()`, `items`, `is_full`, `next_cover_id`.
  - `upcoming_ids() -> list[str]`: id cover yang sudah di-stamp plus `next_cover_id` (kalau ada). Dipakai untuk memutuskan tracker mana yang perlu jalan (bagian 6).
- Urutan default: `["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]`.
- Cover baru selalu digambar paling atas.
- Mulai rekam (`Spasi`) otomatis me-reset tumpukan dan timer, jadi tiap take mulai bersih. Saat tidak merekam (mode latihan), timer tetap jalan.

## 10. Spesifikasi 8 cover

### 10.1 File

Taruh di `assets/covers/` dengan nama berikut. Untuk file `.jpg`, akhiran `.jpeg` juga diterima (misal `c2.jpeg`). Kalau keduanya ada, `.jpg` yang dipakai.

| ID | Nama file | File asli dari Hafidz | Ukuran | Deskripsi singkat |
|---|---|---|---|---|
| c1 | `c1.png` | 1000476889.png | 319×319 | Pasfoto lama, latar merah |
| c2 | `c2.jpg` | 1000476890.jpg | 1200×1200 | Siluet blur, langit biru, PA kiri bawah |
| c3 | `c3.jpg` | 1000476892.jpg | 1200×1200 | Stiker di wajah, latar ungu, PA kanan bawah |
| c4 | `c4.jpg` | 1000476893.jpg | 1900×1900 | Kolase guntingan, latar putih, judul kanan atas |
| c5 | `c5.jpg` | 1000476894.jpg | 1900×1900 | Profil gelap, latar oranye–merah, ada jejak |
| c6 | `c6.jpg` | 1000476898.jpg | 736×736 | "blond", bingkai putih, foto di tengah |
| c7 | `c7.jpg` | 1000476899.jpg | 736×729 | Malam biru, figur putih berlari |
| c8 | `c8.jpg` | 1000476900.jpg | 736×736 | Wajah disorot lampu merah dari samping |

c1 resolusinya kecil (319 px). Kalau ada versi ≥ 1000 px, boleh diganti tanpa ubah apa pun, karena c1 tidak punya koordinat region. Untuk c2, c3, c4, dan c6, **jangan ganti gambar** kecuali koordinat di bawah diukur ulang.

### 10.2 Koordinat region

Semua koordinat dinormalisasi `(x0, y0, x1, y1)` terhadap ukuran gambar cover. Sudah diukur dari file aslinya dan dicek visual.

| Cover | Region | Koordinat | Peran |
|---|---|---|---|
| c2 | `pa` | (0.0417, 0.8417, 0.2283, 0.9608) | overlay |
| c3 | `pa` | (0.8675, 0.9133, 0.9808, 0.9842) | overlay |
| c4 | `title` | (0.7632, 0.0474, 0.9579, 0.1053) | overlay |
| c4 | `eye_strip` | (0.4463, 0.2068, 0.6042, 0.2737) | elemen wajah |
| c4 | `banana` | (0.4026, 0.2237, 0.4342, 0.2800) | elemen wajah |
| c4 | `heart` | (0.5516, 0.4658, 0.6447, 0.5947) | elemen wajah |
| c6 | `photo` | (0.2595, 0.1399, 0.7405, 0.8601) | area mini-TV |
| c6 | `title` | (0.3370, 0.0408, 0.6644, 0.1318) | overlay |
| c6 | `pa` | (0.4497, 0.8967, 0.5516, 0.9592) | overlay |

Waktu memotong overlay, tambahkan padding 0,6% dari sisi gambar ke tiap arah.

**Anchor wajah cadangan.** Dipakai kalau FaceLandmarker gagal mendeteksi wajah di gambar cover. Isinya pusat mata kiri-gambar, pusat mata kanan-gambar, dan dagu.
- c3: (0.429, 0.235), (0.513, 0.254), (0.492, 0.408). Ini perkiraan, cek ulang di preview.
- c4: (0.4947, 0.2421), (0.5658, 0.2421), (0.5184, 0.3421).

### 10.3 Resep tampilan

Istilah:
- **plate**: latar bersih cover (artis sudah dihapus).
- **subject stats**: statistik warna LAB (mean, std) dari area artis di cover asli.
- **mask**: mask orang dari kamera (float 0..1).
- Semua ukuran efek dinyatakan relatif terhadap lebar cover yang sedang tampil (`cw`), supaya tetap konsisten di cover besar maupun kecil.

| ID | Look | Isi | Segmentasi | Wajah | Plate |
|---|---|---|---|---|---|
| c1 | `passport_vintage` | window | ya | tidak | fill |
| c2 | `blur_silhouette` | window | ya | tidak | fill |
| c3 | `sticker_face` | window | ya | ya | fill |
| c4 | `paper_collage` | window | ya | ya | `solid:#FEFDF9` |
| c5 | `ghost_profile` | window | ya | tidak | fill (kemungkinan perlu override) |
| c6 | `mini_tv_warm` | mini-TV di `photo` | tidak | tidak | `solid:#FFFFFF` |
| c7 | `night_blue` | window | ya | tidak | fill (kemungkinan perlu override) |
| c8 | `red_sidelight` | window | ya | tidak | fill |

**c1 `passport_vintage`**: pasfoto lama, latar merah.
1. Layer orang = crop kamera di rect, di-`color_transfer` ke subject stats (strength 1.0), lalu `contrast` 1.5: L di-scale 1,5× di sekitar rata-rata L badan (a, b tidak berubah). Tidak ada desaturate atau lift tambahan, karena subject stats diukur dari cover yang memang sudah pudar; memudarkan lagi membuat wajah terlalu terang dan datar. Kontras dinaikkan karena penyamaan std dihitung untuk seluruh badan: di kamera wajah terang dan baju gelap, sedangkan badan di cover gelap merata, sehingga detail wajah ikut tertekan.
2. Proses di sisi terpanjang 320 px (param `process_long_side`, kira-kira resolusi asli c1), lalu upscale ke ukuran tampil pakai `INTER_LINEAR`. Ini sengaja, supaya kelembutannya sama dengan cover aslinya walaupun gambarnya nanti diganti versi beresolusi tinggi.
3. Blur σ 0.8 px (di resolusi asli), grain σ 3. Mask di-feather σ = 1.5% `cw`. Komposit di atas plate.

**c2 `blur_silhouette`**: persis cover, siluet hitam pinggiran blur.
1. Warna siluet = persentil 2% tergelap dari subject di cover. Fallback `#0B0A05`.
2. Alpha = `clip(feather(mask, σ = 2.5% cw) × 1.15, 0, 1)`. Komposit warna siluet di atas plate.
3. Grain σ 9, mono, hanya di area alpha > 0.02. Grain berganti tiap frame.
4. Overlay `pa`.

**c3 `sticker_face`**: latar ungu, stiker nempel di wajah.
1. Layer orang = crop kamera, `color_transfer` ke subject stats (strength 0.5). Feather σ 0.6% `cw`. Komposit di atas plate.
2. Stiker: tiap stiker dari `c3_stickers.png` (bagian 11.4) **ditempel utuh**: posisinya ikut titik wajahmu (barycentric di segitiga mesh wajah), sedangkan skala dan rotasinya satu similarity untuk semua stiker. Stiker disebar rata di wajah dengan jarak di antaranya (tidak menggerombol), tidak menutupi mata dan mulut, dan selalu berada di dalam kontur wajahmu, jadi menempel di kulit, tidak di rambut atau latar. Bentuk stiker tidak pernah gepeng atau melar, walaupun pose wajah di cover (menoleh) beda dengan wajahmu. Kalau wajah kamu tidak terdeteksi, stiker tidak digambar dan cover tetap tampil tanpa error. Kalau yang tidak terdeteksi wajah di gambar cover (saat prepare), stiker ditempel memakai similarity transform dari 3 anchor cadangan.
3. Huruf di lidah tidak ikut (`include_tongue_letters = false`). Area wajah untuk draft stiker diperbesar `face_expand` 1.4. Tata letak memakai `sticker_max_radius` 0.92, `sticker_gap` 0.03, dan `sticker_scale` 1.25 (lihat 11.4).
4. Overlay `pa`.

**c4 `paper_collage`**: kolase guntingan.
1. Plate putih `#FEFDF9`.
2. Pinggiran kertas: mask di-threshold 0.5, di-dilate 0.8% `cw`, lalu tepinya diberi noise (jagged) dan diisi `#FBF9F4`. Badanmu ditempel di atasnya, dipotong `body_inset_frac` 0.4% lebar frame ke dalam dari tepi mask. Kenapa: mask kamera melebar beberapa piksel melewati badan, dan potongan keras c4 memperlihatkan pinggiran itu sebagai garis tembok biru di sekeliling kepala.
3. Tekstur cetak di badan: noise warna σ 10, kontras +10%.
4. Elemen `eye_strip`, `banana`, `heart` (RGBA dari prepare) ditempatkan dengan **similarity transform** (`cv2.estimateAffinePartial2D`) dari 3 anchor wajah cover (pusat mata kiri, pusat mata kanan, dagu) ke 3 titik yang sama di wajah kamu. Transform yang sama berlaku untuk ketiga elemen, jadi hati ikut posisi wajah. Kalau wajah tidak terdeteksi, elemen tidak digambar.
5. Overlay `title`.

**c5 `ghost_profile`**: profil gelap kemerahan, ada jejak gerak.
1. Layer orang = `color_transfer` ke subject stats (strength 0.9), lalu dikali 0.75 supaya lebih gelap. Feather σ 0.8% `cw`.
2. Jejak: `GhostTrail(decay=0.90)`. Per frame `ghost = max(ghost × decay, mask)`. Area jejak = `clip(ghost − mask, 0, 1)`, di-motion-blur horizontal sepanjang 4% `cw`, diwarnai oranye terang (warna dari region kiri-tengah plate, diterangkan 20%), alpha maks 0.55.
3. Urutan komposit: plate → jejak → orang. State jejak disimpan di `StampedCover.state`.

**c6 `mini_tv_warm`**: blond.
1. Plate putih, overlay `title` dan `pa`.
2. Area `photo` diisi **seluruh frame kamera mentah** (sudah di-mirror, tanpa cover dan tanpa kotak hijau, bukan crop rect) dengan `cover_fit` (crop tengah sesuai rasio area), lalu `color_transfer` ke statistik warna area foto asli (strength 0.6).

**c7 `night_blue`**: malam biru, badan terang pucat.
1. Layer orang: luminance → `duotone(dark=#1B2A9E, light=#DCE6FF)`, kecerahan +25%.
2. Motion blur horizontal 2.5% `cw`. Lag: `layer = 0.65 × sekarang + 0.35 × layer_sebelumnya` (state per cover).
3. Komposit di atas plate (latar malam asli tanpa figur). Seluruh cover di-blur σ 1.2 px, lalu grain σ 8 di seluruh cover, berganti tiap frame.

**c8 `red_sidelight`**: lampu merah dari samping.
1. Layer orang: luminance diregangkan dulu per frame (persentil 5% dari area orang → hitam, persentil 95% → putih), dikali faktor cahaya samping, lalu `duotone(dark=#0B0909, light=#DE2127, gamma=1.4)`. Peregangan ini dibutuhkan karena wajah sering gelap di webcam (misal membelakangi jendela), dan tanpa itu hasilnya hampir hitam semua.
2. Cahaya samping: dalam bounding box **kepala** (35% bagian atas tinggi mask orang), faktor terang turun dari 1.0 di tepi kiri ke 0.15 di 65% lebar bbox (smoothstep), lalu tetap 0.15 sampai kanan. Kalau bbox diambil dari seluruh badan, bahu yang lebar membuat wajah masuk zona redup.
3. Feather σ 0.8% `cw`. Komposit di atas plate. Grain σ 2.5.

### 10.4 Aturan render umum

- **Plate** di-resize (stretch) ke ukuran rect cover. Disimpan di `state` saat stamp, karena rect tidak berubah.
- **Overlay** (`pa`, `title`) rasionya tetap. Dengan ukuran asli cover `(W, H)` dan ukuran tampil `(cw, ch)`: `s = min(cw/W, ch/H)`, ukuran overlay = ukuran region asli × `s`.
  - Posisi horizontal: kalau pusat region x < 0.4 → anchor kiri (`x = nx0·cw`); kalau > 0.6 → anchor kanan (`x = nx1·cw − w_overlay`); selain itu → tengah (`x = cx·cw − w_overlay/2`). Vertikal berlaku aturan yang sama.
  - Dengan aturan ini overlay selalu berada di dalam kotak region aslinya (yang sudah di-scale), jadi tidak menabrak area foto c6.
- **Window**: crop frame kamera dan mask di posisi rect yang sama.
- **Feather badan selalu ke dalam**: untuk layer badan (c1, c3, c5, c8), alpha = `clip(2·feather(mask, σ) − 1, 0, 1)`. Seluruh tepi halusnya jadi berada di dalam mask, sehingga latar belakang kamera (misal jendela terang) tidak muncul sebagai halo pucat di pinggir badan. c2 tetap memakai feather biasa, karena siluetnya warna rata dan pinggirannya memang harus melebar seperti cover aslinya.
- Rect dari `box_from_hands` selalu sudah berada di dalam frame. Kalau hasil render lebih besar dari frame (misal efek punch), `paste` meng-clip ke batas frame.
- Kalau segmentasi belum ada (frame pertama), mask = nol, dan cover tampil sebagai plate + overlay.
- **Mask orang selalu utuh** (`solid_person`, dipakai di `Trackers` dan preview, sebelum mask diperbesar). Model segmentasi sering ikut menandai benda di belakang sebagai orang (di rekaman: kipas dinding dan hiasan oranye), dan potongan-potongan itu muncul di c2, c4, c7, dan c8 sebagai bercak yang berkedip. Karena itu mask di-threshold 0.5 lalu dicari konturnya. Yang dipertahankan hanya bagian terbesar, ditambah bagian lain yang menyentuh tepi bawah frame dengan luas ≥ 5% bagian terbesar (lengan yang terpotong frame). Lubang di dalam badan yang luasnya ≤ 0,4% frame diisi penuh (noise, misal di baju hitam). Lubang yang lebih besar tetap terbuka, karena itu celah asli, misal antara lengan dan badan. Tepi halus mask dipertahankan sampai 1% lebar frame di sekitar bagian yang dipertahankan. Batasnya: kalau tanganmu tepat di depan benda itu, mask-nya menyambung dan benda itu ikut.

## 11. Persiapan aset (`coverstamp prepare`)

Dijalankan sekali, dan diulang tiap kali gambar atau override berubah. Hasilnya di `assets/cache/`.

### 11.1 Langkah per cover

1. Load gambar. Kalau file tidak ada, tampilkan daftar nama file yang diharapkan (tabel 10.1) lalu berhenti.
2. **Mask artis**: segmentasi cover pakai `selfie_segmenter_landscape` (mode IMAGE, 1 confidence mask = probabilitas orang), threshold 0.3, di-dilate 3% sisi gambar. Cover bisa memakai nilai sendiri lewat `params["artist_dilate_frac"]`; c2 memakai 6% karena pinggiran blur siluetnya lebar. Kalau ada `overrides/{id}_erase.png` (putih = hapus), pakai file itu.
   - Kenapa bukan `selfie_multiclass_256x256`: di tes nyata, multiclass menandai langit malam c7 sebagai orang dan bolong di kepala c2, sedangkan landscape bersih di c7, jauh lebih baik di c2, dan setara di cover lain.
3. **Mask isi ulang** = mask artis ∪ semua region `keep` (plus padding). Tujuannya supaya label dan judul juga hilang dari plate, karena keduanya ditempel ulang sebagai overlay.
4. **Plate**:
   - mode `fill`: `normalized_fill`, lalu blur σ 6 px hanya di area yang diisi, lalu grain yang levelnya sama dengan grain cover asli di area itu.
   - mode `solid:#hex`: warna rata.
   - Kalau ada `overrides/{id}_plate.png`, file itu yang dipakai.
5. **Statistik**: simpan ke `cache/{id}.json` dengan key tetap berikut:
   - `subject`: `{mean, std}` LAB area artis
   - `background`: `{mean, std}` LAB latar
   - `grain`: float, std high-pass σ 3 di area latar
   - `silhouette_hex`: c2, persentil 2% tergelap subject
   - `trail_hex`: c5, warna region kiri-tengah plate diterangkan 20%
   - `photo`: `{mean, std}` LAB area `photo` (c6)
6. **Overlay**: crop region `keep` (+padding) → `cache/{id}_{region}.png`.
7. **Wajah** (c3, c4): FaceLandmarker mode IMAGE → simpan 478 titik ke `cache/{id}_face.json`. Kalau gagal, pakai anchor cadangan (10.2) dan cetak peringatan.
8. **Elemen c4**:
   - `eye_strip`: crop persegi panjang, alpha penuh.
   - `banana`: mask warna kuning (HSV H 18–35, S > 150, V > 150) di dalam region.
   - `heart`: GrabCut dengan rect awal = region, 5 iterasi.
   - Kalau ada `overrides/c4_{nama}_mask.png`, file itu yang dipakai.
   - Simpan RGBA `cache/c4_{nama}.png` beserta koordinat pikselnya.
9. **Stiker c3**: lihat 11.4.
10. **Preview**: `cache/prepare_preview.png`, grid 8 baris: [asli | mask artis | plate | overlay]. Hafidz wajib mengecek file ini.

### 11.2 `normalized_fill`

Algoritma isi ulang multi-skala untuk latar yang halus:

```python
def normalized_fill(img, keep, sigmas=(8, 32, 96, 256)):
    out, filled = img.astype(np.float32), keep.astype(np.float32)
    for s in sigmas:
        num = cv2.GaussianBlur(img * keep[..., None], (0, 0), s)
        den = cv2.GaussianBlur(keep, (0, 0), s)[..., None]
        need = (filled < 0.5) & (den[..., 0] > 0.02)
        out[need] = (num / np.maximum(den, 1e-4))[need]
        filled[need] = 1
    return out
```

Hasil tes di c2: latar gradasi biru terisi mulus, asal mask artisnya cukup lebar sampai mencakup pinggiran yang blur. Di c5, jejak oranye milik figur asli sebagian masih tersisa, jadi kemungkinan perlu `c5_erase.png`. c7 juga kemungkinan perlu override, karena figurnya kecil dan blur sehingga segmentasi bisa meleset.

### 11.3 File override (semuanya opsional)

| File | Isi | Kapan dipakai |
|---|---|---|
| `overrides/{id}_erase.png` | Mask hitam-putih seukuran cover, putih = area artis | Mask otomatis kurang pas |
| `overrides/{id}_plate.png` | Plate jadi, seukuran cover | Hasil fill jelek, edit manual (misal Photopea atau AI image editor) |
| `overrides/c3_stickers_mask.png` | Mask putih = stiker | Hasil draft stiker belum bersih |
| `overrides/c4_{eye_strip,banana,heart}_mask.png` | Mask elemen seukuran cover | Potongan elemen kurang rapi |

Region `keep` (label `pa`, `title`) tetap ditambal otomatis di atas `{id}_plate.png`, jadi label yang ikut tersisa di plate buatan tangan atau AI tidak muncul dobel di samping overlay.

Override boleh beda ukuran asal perbandingan sisinya sama dengan cover (toleransi 2%). `prepare` mengubah ukurannya otomatis (Lanczos). Kalau perbandingannya beda, `prepare` berhenti dengan pesan yang menyebut nama file-nya. File di `overrides/` tidak pernah ditimpa.

### 11.4 Stiker c3

Draft otomatis memisahkan stiker dari kulit dengan model warna kulit wajah cover. Hasilnya biasanya sudah layak dipakai langsung, dan override tetap ada untuk koreksi. Alurnya:

1. Prepare membuat **draft** `cache/c3_stickers_draft.png`:
   - Area wajah = poligon kontur wajah dari landmark, diperbesar `face_expand` (1.4) dari pusat kontur. Barisan stiker teratas di dahi dan sebagian stiker di pipi kiri berada di luar kontur asli, jadi tanpa perbesaran stiker itu hilang.
   - Dikurangi poligon mata, alis, bibir, dan lubang hidung. Kalau `include_tongue_letters = false`, area bibir sampai dagu (hull titik bibir + kontur dagu) ikut dikurangi supaya huruf di lidah tidak masuk.
   - Area juga dikurangi bibir yang dilebarkan 7% lebar wajah, garis batang hidung (tebal 4% lebar wajah, supaya kilau hidung tidak terpilih), dan, kalau `include_tongue_letters = false`, semua yang lebih rendah dari 22% tinggi wajah di atas dagu (rahang dan leher).
   - Model kulit: Gaussian 3D di L\*a\*b\* dari piksel kontur wajah asli dikurangi mata, alis, lubang hidung, dan zona bibir–dagu. Rata-rata dan kovariansnya dihitung robust: 6 putaran, tiap putaran hanya memakai piksel dengan jarak Mahalanobis² < 7,81 (chi-square 3 derajat, 95%). Varians tiap sumbu ditambah 1 supaya tidak singular.
   - Kandidat stiker = piksel di area dengan jarak Mahalanobis > 4. Lalu open 3 + close 3.
   - Lubang di dalam kandidat diisi kalau luasnya ≤ 25 px atau rata-rata jarak kulitnya > 2,5, jadi celah kulit di antara stiker tetap terbuka.
   - Komponen < 30 px dibuang, begitu juga komponen yang titik tengahnya di luar kontur wajah yang diperbesar 1,15 (latar ungu di pinggir area).
2. Hafidz menyalin draft sebagai `overrides/c3_stickers_mask.png`, kalau perlu sambil membersihkannya dulu di editor gambar.
3. Prepare menjalankan ulang dan menghasilkan `cache/c3_stickers.png` (RGBA dari cover + mask).

**Penempatan stiker.** Titik warp = subset ±75 landmark (kontur wajah, alis, 4 titik per mata, 7 titik hidung, 8 titik bibir luar), dihitung dengan cara yang sama di wajah cover dan wajah kamera.
- Saat aset dimuat, alpha `c3_stickers.png` dipecah per stiker (`split_touching_parts`). Stiker yang saling menempel dipisah: mask dikikis 1,4% lebar wajah cover (±3 px di cover 1200 px), tiap sisa inti jadi bibit, lalu watershed di warna cover membagi piksel ke bibit terdekat di sepanjang tepi warna stiker. Stiker kecil yang hilang saat dikikis tetap jadi potongan sendiri. Potongan < 20 px, atau yang radius setaranya (√(luas/π)) < 2% lebar wajah, dibuang karena terlihat seperti kotoran, bukan stiker.
- **Tata letak di wajah frontal** (`frontal_points`). Wajah di cover menoleh dan miring, jadi kalau stiker dipetakan apa adanya, pipi yang menjauh (sempit di cover) jadi jarang dan pipi lain penuh sesak. Karena itu landmark cover dibuat frontal dulu: sumbu tengah wajah dicari dari 9 titik garis tengah (dahi, batang hidung, bibir, dagu) lalu ditegakkan. Tiap pasangan titik kiri–kanan (`MIRROR_PAIRS`: kontur, alis, mata, cuping hidung, sudut dan tepi bibir) diberi jarak rata-rata kedua sisi dari sumbu dan tinggi rata-rata, dan titik garis tengah diletakkan tepat di sumbu.
- Posisi awal tiap stiker = pusatnya di cover, dipindah ke wajah frontal dengan bobot barycentric yang sama.
- **Ruang stiker** = kontur wajah frontal yang diperkecil ke `sticker_max_radius` (0.92) dari pusatnya, dikurangi mata (hull 4 titik mata, dilebarkan 5% lebar wajah) dan mulut (hull 8 titik bibir luar, dilebarkan 7% lebar wajah). 0.92 menjaga barisan dahi tetap di kulit, tidak naik ke garis rambut.
- **Menyebar** (`spread_stickers`): 40 putaran Lloyd berbobot (power diagram, bobot = radius²): tiap stiker pindah ke titik berat sel ruangnya, jadi stiker besar dapat sel lebih luas dan semua stiker tersebar rata ke dahi, kedua pipi, hidung, dan dagu. Lalu stiker yang masih berdekatan didorong menjauh sampai jarak pusat ≥ radius₁ + radius₂ + `sticker_gap` (3% lebar wajah). Yang kecil bergeser lebih jauh. Setiap langkah, stiker yang ujung terluarnya (piksel terjauh dari pusatnya) keluar dari ruang didorong masuk lagi. Radius dan ujung terluar dihitung setelah dikali `sticker_scale`.
- Jangkar tiap stiker = posisi hasil sebaran, disimpan sebagai segitiga Delaunay titik warp frontal dan bobot barycentric-nya. Kenapa diubah: dulu tiap potongan memakai posisi aslinya di cover dan hanya ditarik masuk kalau keluar kontur. Di rekaman, stiker dahi dan pipi kanan menggerombol sampai tumpang tindih, sedangkan pipi kiri hampir kosong.
- `sticker_scale` 1.25: setelah tersebar dengan jarak, stiker ukuran asli terlihat terlalu kecil dan jarang. 1.4 sudah kembali terlihat sesak.
- Tiap potongan juga diberi pinggiran 5 px dan dirapikan: alpha dilembutkan ke luar (blur σ 0,7; bagian dalam stiker tetap utuh, warna stiker diteruskan ke pinggiran baru), lalu diberi bayangan jatuh tipis (geser (1, 2) px, blur σ 1,5, opasitas 0,35) supaya stiker terlihat menempel di kulit.
- Tiap frame: satu similarity least squares dari semua titik warp cover ke titik warp wajahmu memberi skala dan rotasi, lalu skalanya dikali `sticker_scale`. Pusat tiap potongan = bobot barycentric jangkarnya di segitiga wajahmu.
- Hasil skala dan putar tiap potongan (`warp_sprite`) disimpan di state cover dan dipakai ulang selama skala berubah < 2% dan putaran < 1,5°. Potongan ditempel di posisi piksel bulat dengan `paste`, jadi tiap frame cuma ada blending kecil per stiker.
- Kenapa bukan warp per segitiga: wajah di c3 menoleh, jadi warp per segitiga ke wajah yang menghadap depan membuat stiker di satu pipi gepeng dan di pipi lain melar sampai keluar wajah.

## 12. Transisi

`transition_params(kind, age_s) -> tuple[float, float]` mengembalikan `(scale, flash_alpha)`:
- `hardcut`: selalu `(1.0, 0.0)`.
- `punch`: 0,16 s; scale 1.08 → 1.00 (ease-out cubic), lalu `(1.0, 0.0)`.
- `flash`: 0,12 s; flash_alpha 0.8 → 0 linear di area cover.

Hanya cover terbaru (`stack.items[-1]`) yang kena transisi, dengan umur = `t − stamped_at`. Scale diterapkan dari pusat rect: konten (sudah termasuk overlay) diperbesar lalu ditempel terpusat dan terpotong di tepi frame. Flash = konten dicampur ke putih dengan bobot `flash_alpha`, hanya di area cover.

## 13. Rekaman

- `Recorder(path, size=(1280, 720), fps=30, crf=18, preset="veryfast")`:
  - Memakai `imageio_ffmpeg.write_frames` dengan `codec="libx264"`, `pix_fmt_in="bgr24"`, `pix_fmt_out="yuv420p"`, `quality=None`, `output_params=["-crf", "18", "-preset", "veryfast"]`.
  - Ditulis di thread terpisah dengan `queue.Queue(maxsize=90)`.
- **CFR**: fungsi murni `slots_to_write(t0, t, fps, written) -> int = max(0, floor((t − t0)·fps + 1e-9) + 1 − written)`. Epsilon-nya mencegah salah bulat floating point (misal 0.7·30 = 20.999…). Tiap `push(frame, t)` menulis frame itu sebanyak `slots_to_write` kali. Hasilnya, durasi video selalu sama dengan waktu nyata walaupun fps proses turun.
- Yang direkam adalah frame hasil render (cover + kotak hijau), **tanpa HUD**.
- Nama file: `output/coverstamp_YYYYmmdd_HHMMSS.mp4`. Path lengkapnya dicetak ke terminal saat stop.
- Video bisu, lagu ditambahkan di CapCut/IG/TikTok.

## 14. HUD & kontrol

HUD hanya muncul di preview, tidak ikut terekam.
- Kiri atas: `● REC 00:12` (merah, hanya saat merekam) · `TIMER 4.0s` / `PINCH` · `next 2.3s` / `pending` / `done` · `3/8` · `24 fps`.
- Kiri bawah: daftar tombol, bisa disembunyikan dengan `H`.
- Kanan atas (saat `D` aktif): waktu per tahap hands, seg, face, render, dan total dalam ms. Total = dari frame terbaca sampai rekaman di-push. Karena tracker jalan paralel, hands + seg + face bisa lebih besar daripada waktu tracking sebenarnya. Dengan pipeline, tracking jalan bersamaan dengan render, jadi total kira-kira sama dengan yang paling lambat di antara tracking dan render, bukan jumlah keduanya.
- Penanda jari di tiap `anchor_point`: lingkaran putih kosong = jari terbuka, bulatan oranye = jari menempel (rasio < `pinch_threshold`). Penanda ini membantu melihat posisi jari walaupun tertutup cover.

| Tombol | Aksi |
|---|---|
| `Spasi` | Mulai/stop rekam. Saat mulai, tumpukan dan timer di-reset |
| `M` | Ganti mode timer ↔ pinch (hanya saat tidak merekam) |
| `R` | Reset tumpukan dan timer |
| `T` | Stamp manual (debug) |
| `F` | Fullscreen on/off |
| `H` | Sembunyikan/tampilkan bantuan |
| `D` | Tampilkan/sembunyikan waktu per tahap |
| `Q` / `Esc` | Keluar. Kalau sedang merekam, file ditutup dengan benar dulu |

## 15. Konfigurasi (`config.toml`)

Dibaca dengan `tomllib` ke dataclass `AppConfig`. Key yang tidak ada di file memakai default di bawah. Key yang tidak dikenal memunculkan error yang jelas.

```toml
[camera]
index = 0
width = 1280
height = 720
fps = 30
mirror = true

[trigger]
mode = "timer"            # "timer" atau "pinch"
interval_s = 4.0
first_delay_s = 1.5
pinch_threshold = 0.28
pinch_release = 0.40
pinch_hold_s = 0.10
pinch_cooldown_s = 1.0

[box]
min_size_frac = 0.06
min_aspect = 0.5          # sisi pendek kotak minimal 0.5 × sisi panjang (0 = mati)
color = "#39FF14"
one_euro_min_cutoff = 1.0
one_euro_beta = 0.01
lost_reset_s = 0.3

[covers]
order = ["c1", "c2", "c4", "c8", "c3", "c5", "c6", "c7"]

[transition]
kind = "punch"            # "hardcut", "punch", atau "flash"

[output]
dir = "output"
fps = 30
crf = 18
preset = "veryfast"

[perf]
seg_model = "landscape"   # "landscape" (cepat) atau "multiclass" (lebih halus)
face_every = 1            # jalankan face tracker tiap N frame
hand_scale = 0.5          # hand tracking di frame yang diperkecil (1 = ukuran asli)
seg_scale = 0.5           # segmentasi di frame yang diperkecil, mask diperbesar lagi
pipeline = true           # tracking frame berikutnya jalan saat frame ini dirender (+1 frame delay)
```

## 16. Model MediaPipe

`coverstamp download-models` mengunduh ke `models/`:

| File | Dipakai untuk |
|---|---|
| `hand_landmarker.task` | tangan (live) |
| `face_landmarker.task` | wajah (live + prepare) |
| `selfie_segmenter_landscape.tflite` | orang (live default, dan prepare) |
| `selfie_multiclass_256x256.tflite` | orang (live kalau `seg_model = "multiclass"`) |

URL resmi ada di halaman MediaPipe Solutions (ai.google.dev/edge/mediapipe). Per Desember 2026 halaman itu menautkan ke Hugging Face dengan pola `https://huggingface.co/litert-community/<repo>/resolve/main/<file>` (pola lama `storage.googleapis.com/mediapipe-models/...` masih aktif dengan isi file yang sama, tapi tidak dipakai). Daftar URL-nya ada di `tracking/models.py`. **Agent wajib memverifikasi URL** dari dokumentasi resmi sebelum menuliskannya ke kode, lalu menguji downloadnya. Kalau model tidak ada saat `run` atau `prepare`, tampilkan pesan "jalankan `uv run coverstamp download-models`".

Semua tracker live memakai `RunningMode.VIDEO`. `PersonSegmenter` menghaluskan mask antar frame: `mask = 0.6·baru + 0.4·sebelumnya`. Setelah itu `Trackers` membersihkannya dengan `solid_person` (bagian 10.4). Model `multiclass` sudah dicoba untuk masalah benda di belakang, tapi butuh ±130 ms per frame (landscape ±7 ms), jadi tidak dipakai sebagai default. Cara membaca mask orang: cek jumlah confidence mask dari model. Kalau 1, itu probabilitas orang. Kalau ≥ 2, indeks 0 adalah background, jadi `person = 1 − mask[0]`.

## 17. Performa

- Target: preview ≥ 24 fps di 1280×720 dengan 8 cover tampil, di laptop Windows biasa (CPU).
- Segmentasi hanya jalan kalau ada cover yang butuh. Face tracker hanya jalan kalau c3 atau c4 sudah di-stamp atau jadi cover berikutnya (bagian 6).
- Semua yang statis disimpan di `StampedCover.state` saat stamp: plate yang sudah di-resize, overlay, posisi, dan mask region.
- Tidak boleh ada loop Python per piksel. Pakai operasi `cv2`/`numpy` yang tervektorisasi. `float32` hanya dipakai di bagian yang memang perlu.
- Ukur dengan overlay `D` (waktu per tahap). Optimasi yang dipakai (Fase 11), diukur satu per satu dengan `me.mp4` dan 8 cover:
  1. `face_every`: awalnya 2. Setelah tracker paralel (no. 5), face tracker tiap frame cuma menambah ±2 ms, sedangkan wajah yang ditahan membuat stiker c3 dan elemen c4 tertinggal sampai 20 px saat kepala bergerak cepat. Sekarang 1.
  2. Hand tracking di frame `hand_scale` 0.5× (koordinat dikali balik). Hematnya kecil (±2 ms), karena model tangan mengecilkan gambar sendiri.
  3. Grain memakai tekstur noise yang dibuat sekali lalu digeser acak tiap frame. `GrainTexture` juga menyimpan versi int16 3 channel yang sudah dikali sigma, jadi grain tanpa mask cukup satu `cv2.add` (±0,6 ms, sebelumnya 2–4 ms per cover 768×432).
  4. Segmentasi di frame `seg_scale` 0.5×, mask di-resize balik: 14 → 5 ms, beda mask rata-rata 0,5%.
  5. Hands, seg, dan face jalan paralel di thread pool (MediaPipe melepas GIL saat inferensi).
  6. Cover yang tertutup penuh oleh cover-cover di atasnya (`is_covered`) tidak dirender. Cover tidak pernah bergeser, jadi cover yang tertutup tidak akan terlihat lagi.
  7. Look dari cover yang kelihatan dihitung paralel di `RENDER_WORKERS = 4` thread, lalu ditempel berurutan dari bawah.
  8. Pipeline (bagian 6): tracking frame berikutnya jalan bersamaan dengan render frame sekarang. Diukur bergantian per blok 40 frame: 8 cover tersebar 160 → 106 ms per frame (+50% fps), 8 cover bertumpuk 105 → 81 ms (+30%), di laptop yang sedang tidak dicas.
  9. `solid_person` memakai kontur (`findContours` + `drawContours`), bukan label per piksel: ±2,3 ms per mask 640×360 dengan laptop tidak dicas (versi label 7–20 ms). Jalannya di thread segmentasi, jadi tidak menambah waktu render.
- Hasil di laptop pengembangan, sebelum pipeline (median, kondisi lambat dan cepat): 8 cover bertumpuk 5–8 fps → 15–30 fps; 8 cover tersebar 5–7 fps → 11–16 fps. Pipeline menambah ±50% untuk cover tersebar. Laptop yang tidak dicas bisa 2× lebih lambat, jadi rekam dengan charger terpasang.

## 18. Testing

- **Otomatis (`uv run pytest`)**: semua logika murni, yaitu geometry, smoothing, gestures (dengan landmark sintetis), triggers, stack, overlay anchor, transitions, `slots_to_write`, fungsi fx pada array sintetis, validasi `COVERS`, dan loader config. Bagian yang menyentuh MediaPipe atau kamera (`Trackers`, `open_source`, `run_app`) dites dengan tracker dan kamera palsu, termasuk pesan error untuk pengguna.
- **Preview gambar diam**: `uv run coverstamp preview --image samples/me.jpg [--cover c3]` merender ke-8 cover (rect = 60% frame, di tengah, tanpa transisi apa pun `kind`-nya) di atas foto lalu menyimpan `output/preview_grid.png` (grid 2×4). Segmentasi dan wajah di sini memakai mode IMAGE. Ini cara utama agent mengecek tampilan secara visual: buka PNG-nya dan lihat.
- **Video file**: `uv run coverstamp run --source samples/me.mp4` menjalankan alur penuh tanpa webcam.
- **Manual (Hafidz)**: tes live per fase, mengikuti daftar cek di `PROMPTS.md`.

## 19. Risiko

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Ruangan gelap atau tangan blur | Kotak hilang-hilangan | Lampu dari depan, smoothing, reset filter |
| FPS turun saat 8 cover tampil | Preview patah-patah | Cache statis, optimasi di 17. Video tetap real-time berkat CFR |
| Plate otomatis jelek (c5, c7) | Artis asli masih kelihatan | Cek `prepare_preview.png`, buat file override |
| Stiker c3 kotor | Kulit artis ikut tertempel | Draft + bersihkan manual |
| Landmark wajah gagal di cover kolase | Elemen c4 meleset | Anchor cadangan 10.2 |
| URL model berubah | Download gagal | Verifikasi dari dokumentasi resmi |
| Kamera tidak terbuka di Windows | Aplikasi tidak jalan | Fallback backend + pesan error jelas |
| Video di-mute sosmed | Konten turun | Video bisu, lagu dari library app |

## 20. Di luar v1 (ide nanti)

Mode render offline, output 9:16, sinkron beat, sistem template tanpa kode, rekam audio, cover acak.

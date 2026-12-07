# GPU-programozás (2026/27) – Teljes egyesített előadásjegyzet és fogalomtár

Ez a dokumentum a GPU-programozás kurzus hat előadásának (1–6. előadás) teljes, rendszerezett tananyagát tartalmazza egyetlen egységesített Markdown fájlban, kiegészítve a legfontosabb szakkifejezések magyar nyelvű fogalomtárával.

---

## Tartalomjegyzék

1. [1. előadás – Kurzusismertető, párhuzamossági alapok és CUDA modell](#1-előadás--kurzusismertető-párhuzamossági-alapok-és-cuda-modell)
2. [2. előadás – Python (Numba CUDA), fordítási lánc, mátrixszorzás és profilozás](#2-előadás--python-numba-cuda-fordítási-lánc-mátrixszorzás-és-profilozás)
3. [3. előadás – Shared Memory, atomikus műveletek, hisztogram és redukció](#3-előadás--shared-memory-atomikus-műveletek-hisztogram-és-redukció)
4. [4. előadás – Shared Memory elmélyítés, Numba hisztogram és hierarchikus redukció](#4-előadás--shared-memory-elmélyítés-numba-hisztogram-és-hierarchikus-redukció)
5. [5. előadás – Teljesítménymérés, Roofline modell, memóriakezelés, streamek és gráfok](#5-előadás--teljesítménymérés-roofline-modell-memóriakezelés-streamek-és-gráfok)
6. [6. előadás – NVIDIA könyvtárak (cuBLAS, cuFFT, cuRAND), RAPIDS, HPC és vizsgatematika](#6-előadás--nvidia-könyvtárak-cublas-cufft-curand-rapids-hpc-és-vizsgatematika)
7. [Magyar nyelvű szakkifejezés-fogalomtár (Glossary)](#magyar-nyelvű-szakkifejezés-fogalomtár-glossary)

---

## 1. előadás – Kurzusismertető, párhuzamossági alapok és CUDA modell

### 1.1. Kurzusismertető, követelmények és fejlesztői környezet
* **Tematika és szemlélet:** Mesterképzéses tárgyként nem a „mágikus”, automatizált fordítói megoldásokat, hanem a hardverközeli működést (memóriahierarchia, szálütemezés) helyezi előtérbe. A Pythonos GPU-keretrendszerek valójában a C++-os CUDA könyvtárakat csomagolják be egy új szintaxissal.
* **Számonkérés:**
  * *Aláírás feltétele:* Egy félév végi beadandó feladat elkészítése (választható témákkal, pl. egyszerűbb adattranszformációk vagy képfeldolgozó algoritmusok az AI- és adattudomány-irányultságú hallgatóknak).
  * *Vizsga:* Papíralapú, személyes jelenléti írásbeli vizsga, amely kizárólag elméleti és kifejtős kérdéseket tartalmaz (helyszíni kódolás nincs).
* **Fejlesztői környezet:** Mivel a kari gépekben nincs dedikált GPU, a gyakorlatok **Google Colab** környezetben futnak (Tesla T4 GPU-val). A helyi CUDA Toolkit telepítése saját driver-verziót hoz magával, ami driver-ütközéshez és akár képernyő nélküli rendszerhibához vezethet, így csak saját felelősségre ajánlott.
* **Ajánlott szakirodalom:**
  * *Shane Cook: CUDA Programming* (legfontosabb elméleti alapmű a vizsgához)
  * *CUDA by Example* (gyakorlati, tutoriál jellegű C++ példatár)
  * *GPU Computing Gems* (valós kutatói esettanulmányok)
  * *NVIDIA CUDA Programming Guide* (hivatalos online referencia, külön Pythonos bevezető résszel)

### 1.2. A párhuzamos számítás motivációja és fizikai korlátai
* **A klasszikus CPU működése és korlátai:** A CPU a *fetch–decode–execute–store* ciklust hajtja végre. Egy ponton túl az órajel-frekvencia már nem emelhető tovább, mert a keletkező hőt fizikailag lehetetlen elvezetni (hőelvezetési fal).
* **A Moore-törvény megtorpanása:** Az egységnyi felületre jutó tranzisztorok sűrítése elérte az atomi lépték fizikai határait. A teljesítménynövelés útja a párhuzamosítás és a speciális célhardverek (pl. **Tensor Core** mátrixszorzó egységek) integrálása lett (szemben a túl drága és bonyolult programozható **FPGA**-kkal).
* **Teljesítménymérés (FLOPS):** A számítási teljesítményt másodpercenkénti lebegőpontos műveletekben (**FLOPS**, jellemzően egy **FMA** – *Fused Multiply-Add*: $a \times b + c$) mérjük.
  * *Elméleti csúcsteljesítmény:* A hardveregységek számának és maximális sebességének szorzata.
  * *Gyakorlati (mért) teljesítmény:* Szintetikus terheléstesztekkel mért érték; valós programoknál már a tizenegynéhány százalékos hardverkihasználtság is kiváló eredmény.

### 1.3. Szuperszámítógépek és az Exascale korszak

| Rendszer / Kezdeményezés | Helyszín / Háttér | Teljesítmény és műszaki jellemzők |
| :--- | :--- | :--- |
| **Frontier** | USA (Oak Ridge) | Az első Exascale ($>10^{18}$ FLOPS) teljesítményű szuperszámítógép. |
| **El Capitan** | USA | Korábbi csúcstartó (~2,7 exaFLOPS elméleti csúcsteljesítmény). |
| **Sencseni Exascale gép** | Sencsen (Kína) | 2,2 exaFLOPS mért teljesítmény; 100%-ban saját tervezésű GPU-k, hálózati összeköttetések és operációs rendszer. |
| **JUPITER** | Jülich (Németország) | Európa első Exascale gépe (EuroHPC); AI, okosgyárak és *digital twin* projektek számára épült. |
| **Komondor** | Debrecen (Magyarország) | 5–6,1 petaFLOPS; HPE Cray EX kabinetek NVIDIA A100 GPU-kkal. |
| **Levente** | Budapest, KFKI (tervezett) | Előkészített infrastruktúrával rendelkező jövőbeli magyar rendszer. |

* **Exascale szűk keresztmetszet:** Míg ~10–15 petaFLOPS-ig a feladat egyszerű szétosztása jól skálázódik, Exascale szinten a több ezer GPU közötti hálózati kommunikációs késleltetés (a rengeteg switchen átfutó adatátvitel akkumulálódása) válik a fő szűk keresztmetszetté (*bottleneck*).

### 1.4. Párhuzamos végrehajtási modellek és paradigmák
* **SIMD (Single Instruction, Multiple Data):** Egyetlen utasítással egy vektor több elemén hajtunk végre ugyanazt a műveletet (pl. Intel CPU AVX utasításkészlet).
* **SIMT (Single Instruction, Multiple Threads):** A CUDA végrehajtási modellje, az SIMD szálalapú kiterjesztése (32 szálas csoportokban, **warp**-okban hajtja végre ugyanazt az utasítást).
* **MIMD (Multiple Instruction, Multiple Data):** Általános konkurens programozás, ahol különböző szálak eltérő feladatokat végeznek különböző adatokon (pl. `std::thread`), ami komoly szinkronizációs kihívásokat vet fel.
* **Pipelining (futószalagos feldolgozás):** Az egymást követő munkafázisok (adatbeolvasás, számítás, kiírás) időbeli átfedése eltérő hardveregységeken – a CUDA-ban a **streamek** alapja.
* **Szoftveres paradigmák:**
  * *OpenMP:* Közös memóriás (*shared memory*) többmagos CPU-khoz használt fordítói direktívák (`#pragma omp`).
  * *MPI (Message Passing Interface):* Elosztott memóriás (*distributed memory*) fürtökhöz használt üzenetküldési szabvány, ahol a csomópontok nem látják egymás memóriáját.
  * *OpenCL:* Heterogén rendszerek (CPU + GPU) egységes programozására szolgáló keretrendszer, de az automatizált fordítás teljesítményveszteséggel jár.

### 1.5. CPU vs. GPU architektúra és GPGPU
* **GPGPU (General-Purpose computing on GPU):** A GPU-kat eredetileg 3D-s csúcspontok (*vertexek*) transzformálására és képpontok árnyalására (*shading*, *blending*) tervezték. Mivel ezek mögött mátrix- és lineáris algebrai műveletek állnak, a grafikus futószalag „eltérítésével” (*hijacking*) tudományos számításokra is befoghatók.
* **Platformok:** Az NVIDIA megoldása a **CUDA**, az AMD kártyák ekvivalense pedig a **HIP** (szintaktikailag szinte azonos, csak a `cuda` előtagot `hip` váltja fel).

| Szempont | CPU (Host) | GPU (Device) |
| :--- | :--- | :--- |
| **Tervezési cél** | Alacsony késleltetés (*Low Latency*) – egyetlen feladat minél gyorsabb befejezése. | Magas áteresztőképesség (*High Throughput*) – minél több művelet egyidejű elvégzése. |
| **Chipfelület** | Kevés (4–16), rendkívül komplex mag, nagy vezérlőlogika és hatalmas gyorsítótár (*cache*). | Több száz/ezer egyszerűsített ALU (alapműveletekre optimalizálva), jóval kevesebb cache. |
| **Önállóság** | Önállóan vezérli saját működését (utasításmutatók, operációs rendszer). | Alárendelt célhardver, önálló működésre képtelen; a CPU vezérli a PCI Express buszon keresztül. |

* **Demonstrációs tanulságok (N-body, Mandelbrot, Argon plazma):**
  * *Alulterhelés és Latency Hiding:* Kisebb részecskeszámnál (4096) a GPU teljesítménye visszaesik (~300 GFLOPS), mert nincs elég párhuzamos munka az összes mag leterheléséhez. Nagyobb terhelésnél (16 000–65 000 részecske, 2,3–3+ TFLOPS) a hardver mindig talál futásra kész szálakat, így elrejti a kontextusváltás idejét (*latency hiding*).
  * *CUDA–OpenGL interoperabilitás:* A GPU közvetlenül a saját videómemóriájába számolja ki a pixeleket a CPU-ra való visszamásolás nélkül.
  * *KFKI Argon plazma szimuláció:* Egy hagyományos PC-n hónapokig futó szimuláció a Komondor szuperszámítógépen 8 GPU-val 2,5 órára rövidült.

### 1.6. A CUDA programozási modell alapjai és szintaxisa
* **A modell „2+1” pillére:**
  1. *Fizikai hardverarchitektúra:* Számítási mag (*CUDA Core / SP*) $\rightarrow$ *Streaming Multiprocessor (SM)* $\rightarrow$ *Teljes GPU*.
  2. *Szálkezelési hierarchia:* Szál (*Thread*) $\rightarrow$ Szálblokk (*Thread Block*, max. 1024 szál) $\rightarrow$ *Grid*.
  3. *Memóriahierarchia:* Regiszter (szál-privát) $\rightarrow$ *Shared Memory* (SM/blokk-szintű, fizikailag az L1 cache-sel közös területen) $\rightarrow$ *Global Memory* (DRAM/VRAM, az egész GPU-n látható).
* **Függvény- és változómódosítók:**
  * `__global__`: GPU-n futó kernel függvény (CPU-ról hívható, visszatérési értéke mindig `void`).
  * `__device__`: Csak GPU-n futó és csak GPU-ról hívható segédfüggvény.
  * `__host__`: CPU-n futó függvény (`__host__ __device__` kombinációval mindkét architektúrára lefordul).
  * `__shared__`: Az SM közös memóriájában létrejövő változó/tömb (használatakor blokkon belüli `__syncthreads()` szinkronizáció szükséges).
  * `__constant__`: Csak olvasható, dedikált gyorsítótárral (*constant cache*) rendelkező globális memória.
* **Globális szálindexelési képletek:**
  * *1D (vektorok):* `idx = blockIdx.x * blockDim.x + threadIdx.x`
  * *2D (mátrixok):* `x = blockIdx.x * blockDim.x + threadIdx.x`, `y = blockIdx.y * blockDim.y + threadIdx.y`, sorfolytonos lineáris index: `linear_idx = y * width + x`
* **CUDA C++ program életciklusa és indítás:**
  1. Memóriafoglalás: `cudaMalloc((void**)&d_a, size)` (érdemes `h_` és `d_` előtagokkal elkülöníteni a host és device pointereket).
  2. Másolás GPU-ra: `cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice)`
  3. Kernel indítása (aszinkron): `kernel<<<Dg, Db, Ns, S>>>(d_a, d_b);` ahol `Dg` a grid dimenzió, `Db` a block dimenzió, `Ns` a dinamikus shared memory mérete bájtban, `S` pedig a CUDA stream.
  4. Visszamásolás és felszabadítás: `cudaMemcpy(h_a, d_a, size, cudaMemcpyDeviceToHost)` és `cudaFree(d_a)`.

---

## 2. előadás – Python (Numba CUDA), fordítási lánc, mátrixszorzás és profilozás

### 2.1. Compute Capability és a kétágú CUDA fordítási folyamat
* **Compute Capability (`sm_xy`):** Nem azonos az architektúra nevével (pl. Maxwell: `5.2`, Volta: `7.0`, Tesla T4 / Turing: `7.5`, Ampere: `8.6`, Ada Lovelace: `8.9`, Hopper: `9.0`, Blackwell: `10+`), hanem a hardveres funkciókészlet és a PTX utasítások verziószáma. Meghatározza az elérhető hardveres utasításokat (pl. natív atomi műveletek) és a visszafelé kompatibilitást. Fordításkor az `-arch=sm_xy` kapcsolóval adható meg.
* **Kétágú fordítási lánc (`.cu` forrásból):**
  1. *Host ág:* A standard C++ kódot a host fordító (`gcc`/`MSVC`) tárgykóddá fordítja, a `<<<...>>>` kernelindításokat pedig host-oldali *stub* hívásokká alakítja.
  2. *Device ág:* A `cicc` komponens a GPU-kódot **PTX** (*Parallel Thread Execution*) köztes reprezentációra fordítja. A `ptxas` assembler ebből bináris `cubin` állományt készít, amelyet a rendszer egy **Fat Binary**-ba csomagol, majd a linker beágyazza a végső futtatható programba.

| Réteg | Teljes név | Szerepe és jellemzői |
| :--- | :--- | :--- |
| **PTX** | Parallel Thread Execution | Dokumentált, alacsony szintű virtuális utasításkészlet (*portability layer*). Biztosítja a hordozhatóságot újabb GPU-generációkra újrafordítás nélkül. |
| **SASS** | Streaming Assembly | Nem dokumentált, az adott GPU-architektúrára szabott natív gépi kód, amelyet a hardver ténylegesen végrehajt. |

* **C++ hibakezelés:** Minden CUDA Runtime hívás `cudaError_t` (enum) hibakóddal tér vissza, emellett a `cudaGetLastError()` kérdezi le az aktuális hibaállapotot.

### 2.2. A CUDA Python ökoszisztéma és az AXPY példa
* **Python szerepe:** Magas szintű wrapper réteg a C/C++ alapú CUDA fölé. Gyors prototípusgyártást tesz lehetővé, de a gyenge típusosság miatt fokozottan figyelni kell a tömbök pontos adattípusára (`np.float32`, `np.int32`).
* **Fő modulok:** `cuda.core` (CUDA Runtime Python burkoló), `cuda.compute` (előre optimalizált algoritmusok), `numba.cuda` (JIT fordító `@cuda.jit` dekorátorral, amely PTX-re fordítja a Python függvényt), `cupy` (NumPy GPU-megfelelője), `RAPIDS / cuDF` (Pandas GPU-n).
* **Szintaktikai eltérések C++ és Numba között:**
  * Kernel indítása: `kernel[blocks_per_grid, threads_per_block, stream, shared_mem_bytes](...)` (a stream és a shared memory sorrendje fel van cserélve a C++-hoz képest!).
  * Adatátvitel: `d_x = cuda.to_device(h_x)` (foglal és másol) és `h_x = d_x.copy_to_host()`.

```python
import math
import numpy as np
from numba import cuda

@cuda.jit
def axpy_kernel(a, x, y):
    # Globális 1D szálindex számítása
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    # Tömbhatár-ellenőrzés (nem egész blokkméretű tömbök védelmére)
    if i < x.shape[0]:
        x[i] = a * x[i] + y[i]

def kernel_test(n=7, block_size=4):
    a = np.float32(2.0)
    x = np.ones(n, dtype=np.float32)
    y = np.arange(n, dtype=np.float32)

    dx = cuda.to_device(x)
    dy = cuda.to_device(y)

    grid_size = int(math.ceil(n / block_size))
    axpy_kernel[grid_size, block_size](a, dx, dy)
    cuda.synchronize()
    return dx.copy_to_host()
```

### 2.3. Párhuzamos mátrixszorzás ($C = A \cdot B$) és az APOD ciklus
* **Naiv mátrixszorzás:** Az eredménymátrix ($C$) minden egyes $(i, j)$ elemét egy külön GPU-szál számolja ki az $A$ mátrix $i$-edik sorának és a $B$ mátrix $j$-edik oszlopának skaláris szorzataként.
  * 2D blokkméret max. $32 \times 32$ ($= 1024$ szál), grid mérete $\lceil N / \text{blockDim} \rceil$.
  * *Szűk keresztmetszet:* Redundáns globális memória-olvasások (minden szál külön tölti be a teljes sort és oszlopot). Megoldás: blokkosított/csempézett (*tiled*) szorzás shared memory használatával.
* **APOD fejlesztési ciklus:**
  1. **Assess (Kiértékelés):** Szűk keresztmetszetek (*hotspotok*) azonosítása.
  2. **Parallelize (Párhuzamosítás):** Független részfeladatok átültetése GPU-kernelekbe.
  3. **Optimize (Optimalizálás):** Profilozók alapján a memóriahozzáférések és allokációk finomhangolása.
  4. **Deploy (Telepítés):** A gyorsított megoldás élesítése.

### 2.4. NVIDIA profilozó eszközök

| Eszköz | Típus / Státusz | Fő funkció és erősség | Mikor használjuk? |
| :--- | :--- | :--- | :--- |
| **`nvprof`** | Parancssori, szöveges (*deprecated*) | Összegzi a CUDA API hívásokat (`cudaMalloc`, `cudaMemcpy`) és a GPU-aktivitást (`--print-gpu-trace`). | Régebbi környezetekben (pl. Google Colab gyors szöveges ellenőrzéshez). |
| **Nsight Systems (`nsys`)** | Rendszerszintű, vizuális idővonal (aktuális szabvány) | Az egész rendszert (CPU folyamatok + GPU hardversávok) egy közös idővonalon (`.nsys-rep`) ábrázolja; támogatja az NVTX markereket és több GPU mérését. | Munkaterhelés-elosztás, üresjáratok, ütemezési késleltetések és memóriaszünetek felderítésére. |
| **Nsight Compute (`ncu`)** | Kernel-szintű, mély hardveres elemző (aktuális szabvány) | *Replay* technológiával futtatja a kernelt; méri az L1/L2 cache és memóriaegységek áteresztőképességét, mutatja a Roofline modellt, a SASS kódot és a *warp stalling* okait. | Egy konkrét kernel belső számítási és memóriasávszélességi hatékonyságának optimalizálásához. |

* **Gyakorlati tanulságok:** A `cudaMalloc` rendkívül költséges művelet, ezért tilos ciklusokon belül hagyni; egyszer előre kell allokálni, és újrahasznosítani a puffereket. Emellett a *pinned* (lapozhatatlan) host memóriából induló másolás lényegesen gyorsabb a *pageable* (lapozható) memóriánál a közvetlen DMA-átvitel miatt.

---

## 3. előadás – Shared Memory, atomikus műveletek, hisztogram és redukció

### 3.1. A Shared Memory hardveres és programozási modellje
* **Hardveres elhelyezkedés:** On-chip memória, amely közvetlenül az SM számítási magjai mellett, az L1 adat-cache szintjén helyezkedik el (közös fizikai tárterületen osztoznak, pl. Ampere architektúrán 192 KB, amelynek aránya driverből állítható). Elérése mindössze néhány órajelciklust vesz igénybe.
* **Programozási modell és lokalitás:** Blokkszintű erőforrás: az adott blokk minden szála írhatja és olvashatja, más blokkok nem látják (kivétel a Hopper architektúrán megjelent *Thread Block Cluster*). Kihasználja az **időbeli lokalitást** (*temporal locality* – gyakran használt adatok helyben tartása) és a **térbeli lokalitást** (*spatial locality* – szomszédos adatok egyszeri betöltése csempékben).
* **Statikus és dinamikus foglalás:**
  * *Statikus:* `__shared__ float buf[64];` (C++) vagy `cuda.shared.array(64, dtype=...)` (Numba).
  * *Dinamikus:* `extern __shared__ float buf[];` + `<<<grid, block, bytes>>>` (C++), illetve `cuda.shared.array(0, dtype=...)` + `kernel[grid, block, 0, bytes]` (Numba). Egy kernelen belül egyetlen egybefüggő dinamikus puffer foglalható (több tömb esetén manuális *offset*-elés szükséges).
* **Szinkronizáció (`__syncthreads()`):** Megakadályozza a blokkon belüli *data race*-eket. **Kritikus szabály:** Tilos feltételes elágazás (`if`) egyik ágába helyezni, mert a másik ágra futó szálak kikerülik a korlátot, ami örökös elakadáshoz (*deadlock*) vezet.

### 3.2. Atomikus műveletek (`atomic*`)
* **Működés:** Hardveresen támogatott, oszthatatlan *Read-Modify-Write* utasítások (`atomicAdd`, `atomicSub`, `atomicExch`, `atomicMin`, `atomicMax`, `atomicCAS`, bitműveletek), amelyek versenyhelyzet nélkül módosítanak közös memóriacímet.
* **Hardveres támogatás:** Kepler architektúrától a globális memóriában, Maxwell architektúrától a shared memory-ban is hardveresen gyorsítottak.
* **Veszély (Warp Stalling):** Ha sok szál egyszerre ugyanazt a memóriacímet módosítja atomi művelettel, a szálak sorba állnak, és a végrehajtás szekvenciálissá válik.

### 3.3. Esettanulmány: Hisztogramszámítás (Privatizáció)
A bemeneti tömb elemeinek gyakorisági eloszlását számoljuk ki egy `bins` számlálótömbben (*embarrassingly parallel* feladat, minden elemhez 1 szál tartozik).
1. **Naiv globális memóriás verzió:** Minden szál közvetlenül a lassú globális memóriában növeli a számlálót (`atomicAdd(bins + bin_idx, 1)`). Nagy adathalmaz és kevés kosár (*bin*) esetén hatalmas atomi torlódás (*atomic contention*) lép fel.
2. **Shared Memory alapú verzió (Privatizáció):**
   * *1. fázis (Inicializálás):* A blokk első `num_bins` darab szála **lokális indexszel** (`threadIdx.x`) lenullázza a blokk saját `bins_shared` tömbjét, majd `__syncthreads()` következik.
   * *2. fázis (Lokális gyűjtés):* Minden szál a gyors shared memory-ban végzi az atomi növelést (`atomicAdd(bins_shared + bin_idx, 1)`), majd egy második `__syncthreads()` szinkronizál.
   * *3. fázis (Egyesítés / Merge):* Az első `num_bins` szál egy-egy globális `atomicAdd` művelettel visszaírja a blokk részeredményét a globális `bins` tömbbe.

### 3.4. Kollektív műveletek és párhuzamos redukció
* **Redukció fogalma:** Egy $N$ elemű tömb elemeinek egyetlen skalár értékké történő összevonása asszociatív bináris operátorral (összegzés, minimum, maximum). Szekvenciális futásideje $O(N)$, párhuzamos fa-alapú futásideje $O(\log_2 N)$.
* **Interleaved vs. Sequential Addressing:**
  * *Interleaved (szomszédos párosítás, `stride = 1, 2, 4...`):* Kedvezőtlen, mert memóriatöredezettséget, warp divergenciát és *shared memory bank conflict*-ot okoz.
  * *Sequential Addressing (felezős megközelítés, `stride = blockDim.x / 2` lefelé felezve `stride >>= 1`):* Optimális, mert az aktív szálak egybefüggő blokkban futnak, biztosítva a *coalesced memory access*-t.
* **Kétlépcsős hierarchikus redukció:** Mivel blokkok között nincs globális barrier, az 1. kernel blokkszintű részösszegeket állít elő (`d_out[blockIdx.x]`), a 2. kernel pedig 1 blokkal (`<<<1, grid>>>`) összegzi ezeket (kihasználva, hogy ugyanabban a streamben a kernelek szekvenciálisan futnak le).
* **További optimalizációk:** *First Add During Load* (első összeadás már a betöltéskor, feleakkora griddel) és *Warp-level Reduction* (az utolsó 32 elem összevonása szinkronizáció nélkül, pl. `__reduce_add_sync` vagy `cg::reduce` segítségével).

---

## 4. előadás – Shared Memory elmélyítés, Numba hisztogram és hierarchikus redukció

### 4.1. Numba CUDA hisztogram és dinamikus shared memory
* **Kritikus Numba szabályok:**
  * A `cuda.shared.array` és a `cuda.atomic.add` kizárólag `@cuda.jit` kernelen belül hívható meg.
  * A dinamikus shared memory deklarációja: `bins_local = cuda.shared.array(0, dtype=numba.int32)`, indításkor pedig a 4. paraméterben adjuk meg a méretet bájtokban: `histogram_shared_kernel[grid, block, 0, bins.size * 4](d_data, d_bins)`.
* **Gyakori programozási hibák elkerülése:**
  * A shared memory tömböt **mindig lokális szálindexszel** (`cuda.threadIdx.x`) kell inicializálni és visszaírni, soha nem globális indexszel (`cuda.grid(1)`), különben az 1. és magasabb sorszámú blokkok túlcímeznek a pufferen, vagy inicializálatlanul hagyják azt!
  * A globális memóriába történő visszaírás előtt kötelező a második `cuda.syncthreads()` hívás.

### 4.2. Szekvenciális címzésű redukció Pythonban és beépített absztrakciók

```python
import numba
from numba import cuda

@cuda.jit
def reduce_shared_kernel(array_in, array_out):
    idx = cuda.grid(1)
    tid = cuda.threadIdx.x
    shared = cuda.shared.array(0, dtype=numba.int32)

    # 1. Betöltés globális memóriából lokális indexszel
    shared[tid] = array_in[idx]
    cuda.syncthreads()

    # 2. Fa-redukció a shared memory-ban (KÖTELEZŐ az egész osztás: //)
    stride = cuda.blockDim.x // 2
    while stride > 0:
        if tid < stride:
            shared[tid] += shared[tid + stride]
        stride //= 2
        cuda.syncthreads()

    # 3. Blokk részösszegének kiírása globális memóriába
    if tid == 0:
        array_out[cuda.blockIdx.x] = shared[0]
```

* **Python-specifikus buktató:** A `stride //= 2` egész osztás használata kötelező; sima osztással (`/`) lebegőpontos szám keletkezne, ami végtelen ciklusba vinné a kernelt.
* **Magas szintű absztrakciók:**
  * *C++ Cooperative Groups (`cg::reduce`):* Rugalmas szálcsoportokon végez hardveresen gyorsított (`__shfl_sync`) redukciót.
  * *Numba `@cuda.reduce`:* Egy bináris függvényből (`def add(a, b): return a + b`) automatikusan teljes GPU-redukciót generál, de önálló hívásként nem építhető be *kernel fusion* láncokba.

---

## 5. előadás – Teljesítménymérés, Roofline modell, memóriakezelés, streamek és gráfok

### 5.1. Párhuzamos teljesítménymetrikák: Amdahl- és Gustafson-törvény
* **Gyorsulás (*Speedup*, $S_P$):** A szekvenciális ($T_{\text{seq}}$) és a $P$ egységen mért párhuzamos ($T_{\text{par}}$) futási idő hányadosa:
  $$S_P = \frac{T_{\text{seq}}}{T_{\text{par}}}$$
* **Amdahl-törvény (fix problémaméret):** Ha $\alpha \in [0, 1]$ a program eredendően szekvenciális hányada, akkor:
  $$T_{\text{par}} = \alpha \cdot T_{\text{seq}} + \frac{(1 - \alpha) \cdot T_{\text{seq}}}{P} \implies S_{\max} = \lim_{P \to \infty} S_P = \frac{1}{\alpha}$$
  A szekvenciális hányad tehát szigorúan behatárolja az elérhető maximális gyorsulást, sőt túlzott $P$ mellett a kommunikációs *overhead* miatt romolhat is a futásidő.
* **Gustafson-törvény (skálázódó problémaméret):** A valóságban $\alpha$ a problémaméret ($N$) függvénye: $\alpha(N)$. Nagy feladatméret esetén ($\lim_{N \to \infty} \alpha(N) = 0$) a párhuzamos munka dominál, így a gyorsulás megközelítheti az ideális $P$ értéket.

### 5.2. A Roofline teljesítménymodell
A Roofline modell log-log skálán veti össze az algoritmus igényeit a hardver korlátaival:
* **X-tengely – Aritmetikai intenzitás (*Operational Intensity*):** $\text{OI} = \frac{\text{FLOP}}{\text{Byte}}$ (hány lebegőpontos művelet jut egy mozgatott bájtnyi adatra).
* **Y-tengely – Elért számítási teljesítmény:** $\text{GFLOPS}$ / $\text{TFLOPS}$.
* **Régiók és célállapot:**
  * *Memory-bound (memóriakorlátos, bal oldali ferde egyenes):* A memóriasávszélesség korlátozza a sebességet (pl. egyszerű `copy` kernel).
  * *Compute-bound (számításkorlátos, jobb oldali vízszintes egyenes):* A hardver aritmetikai csúcsteljesítménye a plafon (külön vonal FP32-re és FP64-re).
  * *Töréspont (Ridge point):* Az ideális egyensúlyi pont a két korlát találkozásánál. A pont fizikailag soha nem lépheti át a tetővonalat.

### 5.3. Teljesítményt rontó tényezők és optimalizálási ajánlások
1. **Eredendően szekvenciális algoritmusok:** Például a tridiagonális rendszereket megoldó **Thomas-algoritmus**, ahol minden lépés az előzőre épül (*internal dependency*). GPU-n nagyobb műveletigényű, de párhuzamosítható algoritmust kell helyette választani.
2. **Branch / Warp Divergence:** Ha egy warpon belül `if-else` elágazás történik, a hardver aktív maszkokkal először az igaz, majd a hamis ágat hajtja végre (implicit szekvencializáció). Megoldás: *branchless programming* (0/1 szorzók használata).
3. **Memóriaelérési mintázatok:** A warp 128 bájtos tranzakciókban olvas (*coalesced memory access*). A shared memory 32 bankra oszlik; ha egy warp két szála ugyanazt a bankot éri el egyszerre, **bank conflict** lép fel.
4. **Optimalizálási ökölszabályok:** Host–device másolás minimalizálása; **Kernel Fusing** (több egymást követő kernel összevonása, hogy a köztes adatok regiszterekben/shared memory-ban maradjanak); szinkronizáció minimalizálása; ciklus-kihajtogatás (*loop unrolling*); **Pinned Memory** használata (közvetlen DMA-átvitel a CPU terhelése nélkül).

### 5.4. CUDA Streamek, Eventek és Gráfok
* **CUDA Stream:** Aszinkron munkavárólista (*work queue*), amelyen belül a műveletek szigorú FIFO sorrendben hajtódnak végre, de több független stream párhuzamosan futhat a GPU-n. Lehetővé teszi az adatátvitel (`cudaMemcpyAsync`) és a számítás átlapolását (*pipelining*), amihez kötelező a **pinned** host memória (`cudaMallocHost` / `cuda.pinned_array`).
* **Szinkronizáció és Eventek:**
  * *Implicit szinkronizáció:* A 0-s (*default*) stream műveletei, a szinkron `cudaMalloc`/`cudaMemcpy` és az L1/shared memory arányváltás globálisan megállítják a streameket.
  * *Explicit szinkronizáció:* `cudaDeviceSynchronize()`, `cudaStreamSynchronize()`, valamint stream-közi függőségekhez a **CUDA Eventek** (`cudaEventRecord` + `cudaStreamWaitEvent`), amelyek pontos GPU-időmérésre is alkalmasak.
* **CUDA Gráfok (CUDA Graphs):** Irányított aciklikus függőségi gráfba foglalják a kerneleket és memóriamásolásokat (létrehozható *Stream Capture* módszerrel vagy Pythonban a `cuda.core` `GraphBuilder` objektumával). A teljes gráf indítási késleltetése (*launch overhead*) egyetlen kernelével egyezik meg. A **feltételes csomópontok** (`if`, `switch`, `while`, `cudaGraphSetConditional`) lehetővé teszik iteratív algoritmusok (pl. multigrid Poisson-megoldó) konvergenciavizsgálatát közvetlenül a GPU-n, CPU-szinkronizáció nélkül.

---

## 6. előadás – NVIDIA könyvtárak (cuBLAS, cuFFT, cuRAND), RAPIDS, HPC és vizsgatematika

### 6.1. cuBLAS, cuFFT és cuRAND
* **cuBLAS:** A klasszikus Fortran 77 alapú BLAS könyvtár GPU-s megfelelője.
  * *Szintek:* Level 1 (vektor–vektor, pl. `AXPY`, `SCAL`), Level 2 (mátrix–vektor, pl. `GEMV`), Level 3 (mátrix–mátrix, pl. `GEMM` – kihasználja a **Tensor magokat** és támogatja a *batched* kötegelt szorzást).
  * *Adattípus-előtagok:* `S` (float), `D` (double), `C` (complex float), `Z` (complex double).
  * *Oszlopfolytonos (Column-major) tárolás:* A cuBLAS oszlopfolytonos elrendezést vár (szemben a C/NumPy sorfolytonos *row-major* tárolásával), ezért mindig figyelni kell a **leading dimension** (stride) paraméterre és a transzponálási jelzőkre (`CUBLAS_OP_N`, `CUBLAS_OP_T`).
* **cuFFT:** Az FFTW mintájára épülő gyors Fourier-transzformációs könyvtár ($O(n \log n)$ Cooley–Tukey algoritmus). Egy konfigurációs **Plan** objektum létrehozása után (`cufftPlanMany` támogatja a lépésközöket és kötegelést) hajtható végre (`cufftExecR2C`, `cufftExecC2C`, `cufftExecC2R`). A `cuBLASDx` és `cuFFTDx` kiterjesztésekkel közvetlenül saját kerneleken belülről is hívhatók.
* **cuRAND:** Párhuzamos pszeudo- és kvázi-véletlenszám-generátor könyvtár. Saját készítésű párhuzamos generátorok helyett kötelező a használata, mert a szálankénti független inicializálás (*seeding*) hiánya sűrűsödési pontokat és torzítást (pl. *numerical heating*-et a PIC-MCC plazmaszimulációkban) okoz. Mind host, mind device API-val (`curand_init`, `curand_uniform`) rendelkezik.

### 6.2. CUDA Python absztrakciós létra és RAPIDS
1. `cuda.bindings` / `cuda.core`: Alacsony szintű Driver és Runtime API Python bindingok (maximális kontroll, manuális pointerkezelés).
2. `nvmath-python`: Matematikai könyvtárak (`cuBLAS`, `cuFFT`) alacsony szintű Python burkolói (pl. `.data.ptr` átadása a `dgemm`-nek).
3. `Numba CUDA`: Beágyazott DSL saját kernelek írásához (`@cuda.jit`).
4. `CuPy`: NumPy és SciPy *drop-in replacement* (`import cupy as cp`), saját *memory pool* allokátorral.
5. `RAPIDS`: Adattudományi és gépi tanulási csomagok GPU-ra: **cuDF** (Pandas), **cuML** (scikit-learn), **cuGraph**. A `%load_ext cudf.pandas` és `%load_ext cuml.accel` Jupyter magic parancsokkal kódmódosítás nélkül gyorsíthatók a meglévő CPU-s szkriptek (automatikus CPU *fallback* mechanizmussal).

### 6.3. HPC kitekintés: A Komondor szuperszámítógép (nem vizsgaanyag)
* **Felépítés:** Debreceni Egyetemen működő HPE Cray EX rendszer (~6,1 PetaFLOPS), CPU-s, GPU-s (40 GB A100) és nagy memóriájú AI (80 GB A100) partíciókkal, háromszintű tárhellyel (Archive, Scratch, Project) és **HPE Slingshot** összeköttetéssel.
* **Topológia és kommunikáció:** Egy blade-en 2 node található, node-onként 4 db NVIDIA A100 GPU-val, amelyek csomóponton belül *all-to-all* **NVLink** hálón kommunikálnak. Több-GPU-s és több-node-os programozáshoz az **NCCL**, az **NVSHMEM** és a **GPU-aware MPI** (közvetlen DMA a host memória megkerülésével) használatos; a feladatokat a **Slurm** kötegelt ütemező kezeli.

### 6.4. Vizsgatematika és beadandó elvárások
* **Vizsga felépítése:** Személyes jelenléti írásbeli vizsga magyar nyelven, 5 kifejtős/tervezős kérdéssel (kérdésenként 5 pont, összesen 25 pont; kérdésenként 0,5–1 oldal terjedelem ábrákkal, folyamatábrákkal). A beadandó pontszáma hozzáadódik a vizsgapontszámhoz.
* **Beadandó elvárások:** A dokumentáció és a módszertani indoklás elsődleges a nyers gyorsulással szemben. Kötelező elemei: párhuzamosítási stratégia bemutatása, több bemeneti méreten és blokkméreten végzett *benchmarking* (pl. Nsight Systems riportokkal), a tesztkörnyezet pontos hardveres specifikálása, valamint reprodukálható forráskód (`.ipynb` vagy `.py` + `requirements.txt`, illetve C++ esetén `Makefile`). Kész könyvtári rutin önmagában nem elég; saját írású kernelt kell ráépíteni.

---

## Magyar nyelvű szakkifejezés-fogalomtár (Glossary)

* **Amdahl-törvény (Amdahl's Law):** Összefüggés, amely megadja egy fix méretű feladat párhuzamosításával elérhető elméleti maximális gyorsulást a program eredendően szekvenciális hányadának ($\alpha$) függvényében ($S_{\max} = 1/\alpha$).
* **APOD ciklus (Assess, Parallelize, Optimize, Deploy):** A szisztematikus, profilozásorientált GPU-alkalmazásfejlesztés négy lépése: kiértékelés, párhuzamosítás, optimalizálás és telepítés.
* **Aritmetikai intenzitás (Operational / Arithmetic Intensity):** A végrehajtott lebegőpontos műveletek (FLOP) és a memóriából mozgatott adatmennyiség (Byte) hányadosa ($\text{FLOP/Byte}$); a Roofline modell vízszintes tengelye.
* **Atomikus művelet (Atomic Operation):** Hardveresen támogatott, oszthatatlan *Read-Modify-Write* utasítás (pl. `atomicAdd`), amely versenyhelyzet nélkül módosít közös memóriacímet több párhuzamos szál egyidejű hozzáférése esetén.
* **Bank konfliktus (Bank Conflict):** Jelenség a 32 bankra osztott *shared memory*-ban, amikor egy warp két vagy több szála ugyanabban az órajelciklusban ugyanazt a memóriabankot próbálja elérni, ami a memória-hozzáférés sorba állításához (szerializációjához) vezet.
* **Branch / Warp Divergence (Elágazási divergencia):** Teljesítménycsökkenés, amely akkor lép fel, ha egy 32 szálas warpon belül egy feltételes elágazás (`if-else`) miatt a szálak különböző utasításágakra lépnek; ilyenkor a hardver aktív maszkokkal egymás után, szekvenciálisan hajtja végre az ágakat.
* **Coalesced Memory Access (Összevont memóriaelérés):** Optimális globális memóriaelérési mintázat, amelyben egy warp egymást követő szálai a memóriában is egymás mellett elhelyezkedő címeket olvasnak vagy írnak, lehetővé téve az adatok egyetlen 128 bájtos tranzakcióval történő átvitelét.
* **Compute Capability (`sm_xy`):** Az NVIDIA GPU-k hardveres funkciókészletét és a támogatott PTX utasításkészlet verzióját jelölő azonosítószám (pl. Tesla T4: `7.5`, A100: `8.0`).
* **Compute-bound (Számításkorlátos):** Olyan algoritmus vagy kernel, amelynek végrehajtási sebességét a GPU aritmetikai egységeinek maximális számítási kapacitása (FLOPS), nem pedig a memóriasávszélesség korlátozza.
* **Constant Memory (`__constant__`):** Csak olvasható, dedikált chipen belüli gyorsítótárral (*constant cache*) rendelkező memóriaterület, amely a teljes program futása alatt megőrzi a gyorsítótárazott konstans értékeket.
* **CUDA Core / SP (Streaming Processor):** A GPU legkisebb fizikai számolóegysége (aritmetikai-logikai egység, ALU), amely egyetlen logikai szál (*thread*) utasításait hajtja végre.
* **CUDA Event:** Egy CUDA streambe beütemezhető jelölő (*marker*), amely egyrészt különböző streamek közötti szinkronizációra (`cudaStreamWaitEvent`), másrészt nagy pontosságú GPU-időmérésre szolgál.
* **CUDA Graph (CUDA Gráf):** Irányított aciklikus függőségi gráf, amely egy teljes munkafolyamatot (kerneleket, memóriamásolásokat, feltételes algráfokat) foglal össze, csökkentve a többszörös kernelindítási késleltetést (*launch overhead*).
* **CUDA Stream:** Aszinkron műveleti várólista (*work queue*), amelyen belül a GPU-feladatok szigorú FIFO sorrendben futnak le, miközben több különálló stream párhuzamosan is végrehajtható a kártyán.
* **Data Race (Adatverseny / Versenyhelyzet):** Párhuzamos programozási hiba, amely akkor következik be, ha több szál megfelelő szinkronizáció nélkül, egyidejűleg ír és olvas ugyanazt a memóriacímet, és a végeredmény a szálak ütemezési sorrendjétől függ.
* **Device:** A heterogén rendszerben alárendelt gyorsítóként működő grafikus processzor (GPU) és annak saját dedikált memóriája.
* **DMA (Direct Memory Access):** Közvetlen memóriahozzáférési vezérlő, amely lehetővé teszi az adatok másolását a *pinned* host memória és a GPU memóriája között a CPU terhelése nélkül.
* **FLOPS (Floating-Point Operations Per Second):** A számítási teljesítmény mértékegysége (másodpercenként elvégzett lebegőpontos műveletek száma).
* **Global Memory:** A GPU kártyán található, nagy kapacitású, chipen kívüli (*off-chip*) DRAM/VRAM memória, amelyet a grid összes blokkja és szála elér, de elérése nagy késleltetéssel jár.
* **GPGPU (General-Purpose computing on Graphics Processing Units):** A grafikus processzorok általános célú, nem grafikai (pl. tudományos, mérnöki, AI) számításokra történő felhasználása.
* **Grid (Rács):** Egy kernelindításhoz tartozó összes szálblokk (*thread block*) 1D, 2D vagy 3D elrendezésű összessége.
* **Gustafson-törvény (Gustafson's Law):** Skálázódási törvény, amely kimondja, hogy a problémaméret ($N$) növelésével a szekvenciális hányad relatív aránya nullához tart, így nagy feladatoknál megközelíthető az ideális ($P$-szeres) gyorsulás.
* **Host:** A vezérlő szerepet betöltő központi processzor (CPU) és az alaplapi rendszermemória (RAM).
* **Kernel:** A GPU-n párhuzamosan, sok szálon egyszerre végrehajtódó függvény (`__global__` C++-ban, `@cuda.jit` Numba Pythonban), amely egyetlen szál műveleteit írja le.
* **Kernel Fusing / Merging (Kernelek összevonása):** Optimalizációs technika, amely több egymást követő kernelt egyetlen közös kernelbe olvaszt össze, hogy a köztes részeredmények a gyors regiszterekben és a *shared memory*-ban maradjanak a lassú globális memóriaelérések helyett.
* **Latency Hiding (Késleltetés-elrejtés):** A GPU azon képessége, hogy amikor egy szálcsoport (*warp*) vagy blokk lassú memóriaműveletre várakozik, a hardveres ütemező azonnal egy másik, számításra kész warpot tesz a helyére, elfedve a várakozási időt.
* **Leading Dimension (Stride):** Mátrixok memóriabeli tárolásánál a fő irányú elemcsoportok (sorfolytonos tárolásnál a sorok, oszlopfolytonosnál az oszlopok) közötti távolság elemekben mérve.
* **Locality (Lokalitás – időbeli és térbeli):** Memóriahasználati alapelv: az *időbeli lokalitás* a rövid időn belül többször használt adatok gyorsítótárban tartását, a *térbeli lokalitás* pedig a memóriában egymás mellett lévő adatok együttes betöltését jelenti.
* **Memory-bound (Memóriakorlátos):** Olyan kernel vagy algoritmus, amelynek sebességét a memóriabusz adatátviteli sávszélessége korlátozza, így a számítási egységek gyakran adatra várakoznak.
* **Pinned Memory (Page-locked / Lapozhatatlan memória):** A host oldalon lefoglalt olyan memóriaterület, amelyet az operációs rendszer nem lapozhat ki a lemezre; elengedhetetlen a gyors DMA-átvitelhez és az aszinkron streames másoláshoz.
* **PTX (Parallel Thread Execution):** Az NVIDIA dokumentált, köztes virtuális assembly utasításkészlete, amely biztosítja a CUDA-kód hordozhatóságát különböző GPU-generációk között.
* **Redukció (Reduction):** Kollektív művelet, amely egy tömb elemeit egyetlen skalár értékké vonja össze valamilyen asszociatív operátor (pl. összeadás, minimum, maximum) segítségével.
* **Roofline modell:** Vizuális teljesítményelemző modell, amely az aritmetikai intenzitás függvényében ábrázolja egy kernel elért FLOPS teljesítményét a memóriasávszélesség és a számítási csúcsteljesítmény korlátaihoz viszonyítva.
* **SASS (Streaming Assembly):** Az adott GPU fizikai architektúrájára szabott, nem dokumentált natív gépi kód, amelyre a PTX köztes reprezentáció lefordul.
* **Shared Memory (Megosztott memória):** Az SM-en belül (chipen) elhelyezkedő, L1 cache sebességű, programozható gyorsítótár, amelyet egy szálblokk összes szála közösen írhat és olvashat.
* **SIMT (Single Instruction, Multiple Threads):** A CUDA párhuzamos végrehajtási modellje, amelyben egy 32 szálas warp minden szála egyszerre, közös utasításszámlálóval ugyanazt az utasítást hajtja végre különböző adatokon.
* **Streaming Multiprocessor (SM):** A GPU alapvető hardveres végrehajtó és ütemező egysége, amely több CUDA magot, regiszterbankot, vezérlőegységet és *shared memory*-t foglal magában, és teljes szálblokkokat futtat.
* **Tensor Core (Tenzormag):** Modern NVIDIA GPU-kba épített dedikált hardveres egység, amely kisméretű mátrixok szorzását és összeadását hajtja végre rendkívül nagy sebességgel.
* **Thread (Szál):** A CUDA programozási modell legkisebb logikai végrehajtási egysége.
* **Thread Block (Szálblokk):** Egymással együttműködő szálak 1D, 2D vagy 3D csoportja (legfeljebb 1024 szál), amely egyetlen SM-en fut, közös *shared memory*-n osztozik, és `__syncthreads()` segítségével szinkronizálható.
* **Warp:** A GPU hardveres végrehajtásának elemi szálcsoportja, amely mindig 32 szálból (*lane*-ből) áll, és egyszerre hajtja végre ugyanazt a gépi utasítást.
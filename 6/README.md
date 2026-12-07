# GPU-programozás – 6. előadás

Forrás: [GPU202627 class6 – videó](https://www.youtube.com/watch?v=vkbeROr_qmE)  
Eredeti jegyzet: https://gemini.google.com/app/d077d8a64d4f289a

> A két forrás egyesített jegyzete, videós időbélyegek és ismétlődő kérdések nélkül. A forrás állításai és technikai részletei változatlan tartalommal szerepelnek; külön tényellenőrzés nem történt.

## cuBLAS – BLAS szintek, adattípusok és memóriaelrendezés

### BLAS és Level 1

Az előadás a cuBLAS könyvtár alapvető felépítéséről és a Level 1-es műveletekről szól:

* BLAS szintek (kategóriák):
   * Level 1: Vektor–vektor és vektor–skalár műveletek.
   * Level 2: Mátrix–vektor műveletek.
   * Level 3: Különböző mátrix–mátrix műveletek.
* Dokumentáció és Python API-k: Az oktató megjegyzi, hogy ezek a könyvtárak túl hatalmasak ahhoz, hogy minden függvényt és típust egyesével végigmagyarázzon (ehhez mellékelte a dokumentációt), a Pythonos verziók pedig rendkívül dinamikusan változnak, így az új API-khoz folyamatosan alkalmazkodni kell.
* Level 1 műveletek és adattípus-jelölések:
   * Példaként említi az AXPY műveletet (α⋅x+y), valamint a minimum/maximum keresést, a skaláris szorzatot és a skálázást (vektor szorzása skalárral).
   * A függvénynevek előtt álló kezdőbetűk (S, D, C, Z) jelölik a műveletek adattípusát (pl. egyszeres/dupla pontosságú valós vagy komplex számok).

### Level 2 és Level 3, Fortran-örökség

A következő rész a cuBLAS Level 2-es és Level 3-as műveleteket, valamint a Fortran-alapú nevezéktan eredetét mutatja be:

* Level 1 műveletek használati esete: A egyszerűbb vektoros műveleteket akkor érdemes cuBLAS-szal végezni, ha rendkívül nagy méretű vektorokkal és mátrixokkal dolgozunk, ahol egy saját írású kernel már kevésbé teljesítene jól.
* Level 2 műveletek (GEMV): Ide tartoznak a négyzetes (O(n2)) aszimptotikus futási idejű algoritmusok, például az általános mátrix–vektor szorzás (GEMV – General Matrix-Vector multiplication). A függvény paraméterezhető egy α és egy β skalárral, valamint megadható művelet (op), amellyel a mátrix transzponálható vagy komplex esetben konjugált transzponálható.
* Level 3 műveletek (GEMM): A legismertebb művelet az általános mátrix–mátrix szorzás (GEMM – General Matrix-Matrix multiplication), ahol mindkét bemeneti mátrixra külön-külön beállítható a transzponálás vagy a konjugált transzponálás.
* Kriptikus nevezéktan és a Fortran 77 öröksége: A rövid, tömör függvénynevek a régi Fortran 77 szabványra és a lyukkártyás korszakra vezethetők vissza, ahol a függvénynevek maximális hossza szigorúan korlátozott volt (a sor elején 7 karaktert a sorszámnak és a C kommentjelölőnek kellett fenntartani).

### Adattípusok, függvénynevek és column-major tárolás

Az előadás a cuBLAS adattípus-jelöléseit, a függvénynevek felépítését, valamint az oszlopfolytonos (column-major) tárolás bevezetését tárgyalja:

* Adattípus-előtagok a függvénynevekben: A cublas előtagot elhagyva a standard BLAS függvénynevek első karaktere határozza meg a számábrázolást:
   * S (Single): Egyszeres pontosságú valós szám (32 bites lebegőpontos – float).
   * D (Double): Dupla pontosságú valós szám (64 bites lebegőpontos – double).
   * C (Complex): Egyszeres pontosságú komplex szám (két darab 32 bites lebegőpontos érték).
   * Z (Double Complex): Dupla pontosságú komplex szám (két darab 64 bites lebegőpontos érték).
* Függvénynevek visszafejtése: A típusjelölő utáni rövidítések általában kikövetkeztethetők a matematikai műveletből (például a SCAL a skálázást, a HERK a hermitikus mátrix rank-k frissítését jelöli).
* Oszlopfolytonos (Column-major) adattárolás: A cuBLAS a Fortran-hagyományokat követve oszlopfolytonosan tárolja a tömböket a memóriában (ami komoly hibalehetőség a sorfolytonos rendszerekkel való összekötéskor). Ennek történelmi és gyakorlati oka, hogy a többcsatornás mérőműszerek (például egy 128 csatornás BioSemi EEG-készülék) mintavételezéskor egy időpillanatban az összes csatorna adatát egymás után írják a memóriába.

### Row-major, column-major és transzponálás

Az előadás az oszlopfolytonos (column-major) és sorfolytonos (row-major) adattárolás ütközésének gyakorlati következményeit, valamint a mátrixtranszponálás megoldásait mutatja be a cuBLAS-ban:

* Mérőműszerek adatfájljai: Folytatva a korábbi gondolatot, a 128 csatornás BioSemi készülék is oszlopfolytonos elrendezésű (például EDF vagy BDF formátumú) mérési adatfájlokat generál.
* Sorfolytonos rendszerekkel való kompatibilitási gondok: Ha a cuBLAS-t egy alapértelmezetten sorfolytonos környezettel (például C/C++ vagy Python/NumPy) kötjük össze odafigyelés nélkül, a mátrixszorzás eredménye transzponálva jelenik meg.
* Transzponálás az alap BLAS-ban: A szabványos BLAS-ban nincs önálló, dedikált függvény egy mátrix helyben történő transzponálására. Hagyományosan ez egy „üres” mátrix–mátrix szorzással (GEMM) oldható meg: a bemeneti mátrixot transzponált művelettel megszorozzuk egy egységmátrixszal, bár ez egy feleslegesen erőforrás-igényes (O(n3)) művelet.
* cuBLAS kiterjesztések (GEAM) és C++ makrók: A cuBLAS tartalmaz az eredeti BLAS-on túlmutató kiterjesztéseket is, amelyekkel a mátrix-összeadó függvény segítségével jóval hatékonyabban elvégezhető a transzponálás. Emellett a C++-os gyakorlatból ismert indexkonvertáló makrókkal is áthidalható a sor- és oszlopfolytonos címzés közötti különbség.

### Paging és GEMM-paraméterek

Az előadás a memórialapozás (paging) teljesítménybeli hatásait, valamint a cuBLAS függvények paraméterlistájának felépítését mutatja be:

* Memórialapozás és elrendezés: A makrókkal történő indexkonverzió nem mindig ideális teljesítmény szempontjából. Ha egy nagy, memórialapra (page) be nem férő mátrixot a tárolási irányával ellentétesen járunk be (például egy sorfolytonosan tárolt mátrixot oszloponként olvasunk), a rendszer folyamatosan lapozni kényszerül a memóriában, ami jelentősen rontja a hatékonyságot.
* Kódpéldák és a cublasSaxpy: A dián megjelenik egy egyszeres pontosságú vektor-összeadás (Saxpy) példakódja, amely jól szemlélteti, hogy már az egyszerűbb függvények is hosszú paraméterlistával rendelkeznek.
* A GEMM (mátrix–mátrix szorzás) paraméterei: A magasabb szintű műveleteknél a paraméterek száma tovább nő. A GEMM hívásához többek között az alábbiakat kell átadni:
   * A könyvtár kontextusát tároló cuBLAS handle.
   * Enum értékek, amelyek meghatározzák, hogy az A és B mátrixon kell-e transzponálást vagy konjugált transzponálást végezni.
   * A mátrixok nem közös és közös dimenziói (M,N,K).
   * Pointerként átadott skalár együtthatók (α,β), valamint maga a mátrixokhoz tartozó memóriaterület pointere.

### Leading dimension és slice-ok

Az előadás a leading dimension (stride) fogalmát, a tömbök memóriabeli folytonosságának ellenőrzését, valamint a mátrixszeletek (slice) címzését tárgyalja:

* Leading dimension (Stride): Minden mátrixhoz meg kell adni a leading dimension paramétert, amely a memóriában egymás után következő „fő irányú” elemcsoportok (két egymás alatti sor vagy egymás melletti oszlop) közötti távolságot (lépésközt) jelöli:
   * Sorfolytonos (C) tárolásnál: az oszlopok száma.
   * Oszlopfolytonos (Fortran) tárolásnál: a sorok száma.
* Folytonosság ellenőrzése Numba-ban (C_CONTIGUOUS vs. F_CONTIGUOUS): A Python/Numba tömbökön lekérdezhető attribútumokkal ellenőrizhető a memóriabeli elrendezés: a C_CONTIGUOUS igaz értéke sorfolytonos (C-stílusú), míg az F_CONTIGUOUS igaz értéke oszlopfolytonos (Fortran-stílusú) tárolást jelez.
* Mátrixszeletek (Slice) és memória-offset: A mátrixok pointerrel, méretekkel és leading dimension-nel történő leírása lényegében megegyezik egy memóriaszelet (slice) definiálásával. Ezzel tetszőleges részmátrix is megcímezhető: megadjuk a kezdőpointert, a szélességet és magasságot, a leading dimension pedig pontosan megmondja, mennyit kell hozzáadni a memória-offsethez ahhoz, hogy a lassabban növekvő index irányában a következő elemre lépjünk.

## cuBLAS memóriamásolás és cuFFT

### Memóriamásolás és FFT alapjai

Az előadás lezárja a cuBLAS-t a saját memóriamásoló függvényeinek ismertetésével, majd rátér a cuFFT könyvtárra és annak felhasználási területeire:

* cuBLAS memóriamásoló segédfüggvények: A könyvtár fejlesztői saját burkolófüggvényeket biztosítanak a GPU és a CPU közötti adatmozgatáshoz:
   * cublasSetVector / cublasSetMatrix: Host-to-Device (CPU-ról GPU-ra) memóriamásolást végez.
   * cublasGetVector / cublasGetMatrix: Device-to-Host (GPU-ról CPU-ra) memóriamásolást végez.
* A cuFFT könyvtár alapjai: A cuFFT gyors Fourier-transzformáció (FFT – Fast Fourier Transform) elvégzésére szolgál. Támogatja a komplex–komplex, valós–komplex (időtartományból frekvenciatartományba alakítás) és a komplex–valós (frekvenciatartományból valós jelbe történő visszaalakítás) transzformációkat.
* Optimalizáció és beadandó feladatok: A cuFFT-t az NVIDIA mérnökei rendkívüli mértékben optimalizálták, így egy saját FFT-implementáció fejlesztése házifeladatként értelmetlen és kivitelezhetetlen lenne. Emiatt a jelfeldolgozási jellegű beadandóknál (például Welch-periodogram vagy STFT számításakor) kifejezetten engedélyezett és javasolt a kész FFT-bindingok vagy a CuPy FFT-megoldásainak használata.

### Math DX, FFTW és Fourier-transzformáció

Az előadás a Device Extension (DX) könyvtárakat, a cuFFT és az FFTW kapcsolatát, valamint a Fourier-transzformáció elvi alapjait tárgyalja:

* NVIDIA Math DX (Device Extension) könyvtárak: A hagyományos cuBLAS és cuFFT függvények alapvetően a host (CPU) oldalról hívhatók. Az NVIDIA viszont készített hozzájuk olyan device-oldali kiterjesztéseket is (cuBLASDx, cuFFTDx), amelyekkel közvetlenül egy CUDA kernelen belülről indíthatók ezek a műveletek (így például a Welch-módszer is megvalósítható egyetlen kernelen belül).
* Az FFTW könyvtár mintája: A cuFFT tervezésekor az adat-elrendezés és az API felépítése szempontjából a népszerű, nagy sebességű párhuzamos CPU-s könyvtár, az FFTW (Fastest Fourier Transform in the West) funkcionalitásának GPU-ra történő portolása volt a cél.
* A Fourier-transzformáció lényege: Egy időtartománybeli jel (t függvénye) átalakítása frekvenciatartományba, ahol a jelet különböző frekvenciájú és együtthatókkal (Xk​) skálázott komplex bázisszinuszoidok összegére bontjuk fel.

### Wavelet és Cooley–Tukey algoritmus

Az előadás a Fourier-transzformáció gyakorlati felhasználási területeit, a Wavelet-transzformációt, valamint a Cooley–Tukey FFT algoritmus párhuzamos működését ismerteti:

* Felhasználási területek és a Wavelet-transzformáció: A frekvenciatartománybeli felbontást széles körben alkalmazzák a digitális jelfeldolgozásban, a képfeldolgozásban, a telekommunikációban és az agyi jelek (EEG) elemzésében. Ennek egy közeli rokona a Wavelet-transzformáció, amelynél a komplex bázisszinuszoidokat egy haranggörbével (ablakfüggvénnyel) szorozzák meg, így végtelen hullámok helyett lecsengő kis hullámcsomagokkal („tekercsekkel”) bontják fel a jelet.
* A Cooley–Tukey FFT algoritmus: Diszkrét esetben a transzformáció rendkívül gyorsan, O(nlogn) időkomplexitással végezhető el a Cooley–Tukey algoritmus segítségével, amely kiválóan párhuzamosítható GPU-n.
* Párhuzamos redukciós szerkezet: Az FFT pillangódiagramja (butterfly szerkezete) szerkezetileg nagyban hasonlít a korábbi órákon vett kollektív műveletekhez (redukcióhoz), mivel lényegében minden frekvenciapontra párhuzamosan végrehajtott összegzést jelent. (A pontos matematikai levezetést nem kérik számon a vizsgán, de az elvi működés ismerete hasznos.)

### Bitműveletek, Plan és batch

Az előadás a Cooley–Tukey algoritmus bináris indexelési trükkjeit zárja le, majd bemutatja a cuFFT Plan konfigurációt és a kötegelt (batch) memóriaszeletek kezelését:

* Bináris indexelési trükkök az FFT-ben: A pillangódiagram (butterfly) egyes szintjein a párosítandó elemek indexei egyszerű bináris műveletekkel – biteltolással (shift) és bitfordítással (bit-reversal) – meghatározhatók, ami nagyon hatékonnyá teszi a párhuzamos GPU-s végrehajtást.
* A Plan (kontextus) létrehozása: A cuBLAS handle-höz hasonlóan a cuFFT is egy implicit állapotgépként működik, ezért a számítás előtt létre kell hozni egy úgynevezett Plan-t. Ez egy olyan konfigurációs objektum, amely rögzíti a transzformáció paramétereit és az adatok memóriabeli elhelyezkedését.
* Több jel kötegelt transzformációja (Mátrixszeletek): A Plan segítségével megadhatjuk a tetszőleges méretű memóriaszeletek (slice-ok) elrendezését. Így ha például több sorfolytonosan tárolt időtartománybeli jelünk van egymás alatt a memóriában, egyetlen konfigurációval elérhető, hogy a frekvenciatartománybeli kimenetek is ugyanilyen sorfolytonos elrendezésben keletkezzenek.

### cuFFT végrehajtás és cufftPlanMany

Az előadás a cuFFT függvényhívások gyakorlati menetét és a rugalmas memóriacímzést (cufftPlanMany) ismerteti:

* Végrehajtási függvények (cufftExec*): A Plan konfigurálása és a bemeneti/kimeneti tömbök pointereinek megadása után a transzformáció irányától és adattípusától függő függvényekkel indítható a számítás:
   * cufftExecR2C (valós → komplex)
   * cufftExecC2C (komplex → komplex)
   * cufftExecC2R (komplex → valós)
* C++ fordítás és linkelés: C++ környezetben a fordításkor külön be kell linkelni a cufft könyvtárat (-lcufft).
* A cufftPlanMany és a lépésközök (stride) kezelése: Ez a sokoldalú függvény lehetővé teszi az adatok memóriabeli lépésközeinek finomhangolását. Segítségével nemcsak összefüggő tömbök, hanem akár minden második elem vagy átlós mintázatok is transzformálhatók. Ez különösen fontos lesz a magasabb szintű Python-könyvtáraknál, amelyek egy NumPy-tömb shape és stride metaadatai alapján automatikusan paraméterezik fel ezt a függvényt a háttérben.

## cuRAND – párhuzamos véletlenszám-generálás

### Python-integráció és PIC-MCC példa

Az előadás lezárja a cuFFT tárgyalását, majd bevezeti a cuRAND könyvtárat és a párhuzamos véletlenszám-generálás buktatóit:

* Pythonos könyvtárfejlesztés cufftPlanMany-vel: Az oktató rámutat, hogy a cufftPlanMany általános paraméterezhetősége miatt egy magasabb szintű Python-csomag (pl. CuPy vagy nvmath-python) képes egy NumPy-tömb pusztán a shape és stride metaadatai alapján mindenféle Fourier-transzformációt (eltérő dimenziójú vagy lépésközű szeleteket) lekezelni anélkül, hogy külön-külön kellene megírni minden esetet.
* A cuRAND könyvtár bemutatása: A cuRAND egy párhuzamos pszeudo- és kvázi-véletlenszám-generátor könyvtár, amely elengedhetetlen a sztochasztikus numerikus szimulációkhoz.
* Gyakorlati esettanulmány (PIC-MCC szimuláció): Saját kutatási példaként a PIC-MCC (Particle-In-Cell Monte Carlo Collisions) plazmaszimulációt említi, ahol a részecskék ütközését véletlenszámok alapján döntik el.
* A saját készítésű párhuzamos PRNG hibája: A kutatócsoport eredetileg a Numerical Recipes című könyvből átvett, biteltolásos (shift-based) generátort ültetett be egy CUDA kernelbe. Bár szálanként nézve a számok véletlenszerűnek tűntek, a 10 millió párhuzamos szálat nem tudták megfelelően egymástól függetlenül inicializálni (seedelni).

### Hibás párhuzamos PRNG és eloszlás

Az előadás a rosszul párhuzamosított véletlenszám-generátor okozta torzulásokat, valamint a cuRAND használatának szükségességét mutatja be:

* A szálfüggetlenség hiányának következményei: Bár a korábban említett saját generátor egy-egy szálon belül valóban véletlenszerűnek tűnő számokat adott, a több millió szál nem volt statisztikailag független egymástól, és nem biztosított valódi egyenletes eloszlást.
* Sűrűsödési pontok a szimulációban: A dián látható eloszlási ábrán (amely 0 és 1 200 000 között párhuzamosan generált számokat ábrázol) jól láthatók a nem kívánt sűrűsödési pontok. A módszertanilag hibás generátor így teljesen félrevitte a fizikai szimulációt.
* A cuRAND mint ipari szabvány: GPU-n futó szimulációknál ezért mindig a cuRAND könyvtárat kell választani, amely igazoltan jó minőségű, statisztikailag tesztelt és egymástól szigorúan független szálú párhuzamos eloszlásokat generál.
* A hiba felfedezése a meglévő kódbázisban: A hallgatói kérdésre válaszolva az oktató elmondja, hogy az eredeti kódot egy fizikai kutatócsoport készítette, és az eredmények első ránézésre elfogadhatónak tűntek – a hibára csak akkor derült fény, amikor célzottan megvizsgálták a véletlenszám-generátor viselkedését.

### Numerikus torzulások felismerése

Az előadás arra a hallgatói kérdésre válaszol, hogy miért nehéz észrevenni a véletlenszám-generátor hibájából fakadó numerikus torzulásokat a sztochasztikus szimulációkban:

* Konkrét tünetek hiánya sztochasztikus rendszereknél: Mivel egy sztochasztikus folyamatot modelleztek, nem volt egyetlen egyértelmű, azonnal szembetűnő hibaüzenet vagy összeomlás, és egy esetleges eltérés sok más forrásból is származhatott volna.
* Numerikus melegedés (numerical heating) és sűrűsödési pontok: Az alacsony energiás plazmaszimulációknál gyakori jelenség az úgynevezett numerical heating (numerikus melegedés), amikor numerikus pontatlanságok miatt mesterséges energia- vagy potenciálsűrűsödési pontok alakulnak ki a rendszerben.
* Mérési hibahatáron belüli eltérések: A hiba felismerését leginkább az nehezítette, hogy a torzított szimulációs eredmények még így is a fizikai mérőműszerek méréstartományán és a valódi kísérletek konfidenciaintervallumán belül maradtak.
* Célzott hibakeresés szélsőséges esetekkel (edge case-ekkel): Az ilyen rejtett hibákat jellemzően csak szélsőséges peremfeltételek (edge case-ek) vizsgálatakor lehet tetten érni – különösen akkor, ha a kutató előre sejti, hogy valahol probléma van, és célzottan keresi az erre utaló jeleket.

### Host és Device API

Az előadás lezárja a cuRAND könyvtár ismertetését annak Device és Host API-jain keresztül, majd átvezet a CUDA Python ökoszisztéma áttekintésébe:

* Device-oldali API (curand_init, curand_uniform stb.): A cuBLAS-szal és a cuFFT-vel ellentétben a cuRAND kezdettől fogva rendelkezett beépített device-oldali API-val, vagyis a véletlenszámok közvetlenül a saját CUDA kerneleken belülről generálhatók. Ehhez minden szálnak inicializálni (seedelni) kell a saját állapotát (random state kontextusát), amelyből aztán a kernel futása közben tetszőleges számú véletlen érték húzható ki.
* Host-oldali API: A könyvtár host (CPU) oldalról is hívható: ilyenkor egy előre lefoglalt GPU-memóriatömböt tölt fel párhuzamosan véletlenszámokkal.
* Miért előnyösebb a device-oldali hívás?: Ha a véletlenszám-generálást közvetlenül a kernelen belül végezzük, elkerülhető a külön host-oldali könyvtárhívásokból adódó kernelindítási többletköltség (overhead) és a globális GPU-szinkronizáció.
* Áttérés a CUDA Python ökoszisztémára: Az oktató elkezdi bemutatni, hogyan érhetők el ezek az alacsony szintű C/C++ könyvtárak Pythonból – egyrészt közvetlen nyelvi kötéseken (bindingokon), másrészt magasabb absztrakciós szintű könyvtárakon keresztül.

## CUDA Python ökoszisztéma és absztrakciós szintek

### Alacsony szintű Python API-k

Az előadás a CUDA Python ökoszisztéma absztrakciós rétegeinek áttekintését folytatja, az alacsony szintű C++-közeli felületektől elindulva a magas szintű csomagok felé:

* Sokféle megközelítés és API: A GPU-s matematikai műveletek elérésére Pythonban nincs egyetlen kizárólagos „helyes” megoldás: még egyetlen könyvtáron (pl. a cuFFT-n) belül is léteznek eltérő frontendek és megközelítések, hasonlóan a memóriakezeléshez. A cél az, hogy a hallgatók átlássák a teljes spektrumot, és tudják, melyik problémához milyen szintű eszközt érdemes keresni.
* Absztrakciós létra (alulról felfelé): Az áttekintés az alacsony szintű C++ irányából halad a legmagasabb absztrakciójú megoldások (például a PyTorch-szerű .to("cuda") szemlélet) felé:
   * cuda-bindings (cuda.bindings / cuda-python): A legalacsonyabb szintű réteg, amely a teljes CUDA Driver API-t és Runtime API-t teszi elérhetővé Pythonból, így gyakorlatilag minden elvégezhető vele, ami C++-ban is.
   * nvmath-python bindings: Ebben a rétegben jelennek meg a korábban ismertetett matematikai könyvtárak (cuBLAS, cuFFT stb.) alacsony szintű Python-burkolói. Itt még az eredeti C-s API-hoz hasonló paraméterezésre van szükség (például a cuFFT Plan beállításánál kézzel kell megadni a pointereket, offseteket és lépésközöket).

### CuPy és RAPIDS absztrakció

Az előadás a CUDA Python absztrakciós létra felső szintjeit – a CuPy és a RAPIDS keretrendszereket – mutatja be:

* Alacsony szintű pointerkezelés nehézsége Pythonban: Folytatva az előző gondolatot, az nvmath bindings rétegben azért körülményes a munka, mert a Python egy magas szintű futtatókörnyezeten (runtime-on) futó interpretált nyelv, amely alapértelmezetten nem teszi közvetlenül elérhetővé a nyers memóriapointereket a programozó számára.
* CuPy (NumPy/SciPy helyettesítő): Egy szinttel feljebb lépve a CuPy gyakorlatilag a NumPy és a SciPy GPU-ra írt megfelelője, amellyel alacsony szintű memóriacímzés nélkül, magas szintű tömbműveletekkel érhető el jelentős GPU-s gyorsítás.
* RAPIDS ökoszisztéma (cuDF, cuML): Az adattudományi és gépi tanulási feladatokhoz (például a felügyelt gépi tanulás kurzushoz) készült RAPIDS stack a klasszikus Python adatfeldolgozó könyvtárakat gyorsítja fel GPU-n:
   * A pandas és a scikit-learn műveletei közvetlenül a grafikus kártyán futtathatók vele.
   * Előnye, hogy Google Colab környezetben gyakran alapértelmezetten elő van telepítve, így ha egy modell tanítása túl lassú CPU-n, minimális átalakítással gyorsítható a munkafolyamat.

### Kontroll, kényelem és iteratív fejlesztés

Az előadás az absztrakciós szintek közötti kompromisszumokat (kódolási kényelem vs. program feletti kontroll), valamint az iteratív fejlesztési stratégiát és az nvmath-python bevezetését foglalja össze:

* Absztrakció vs. kontroll (Key Takeaway): Minél magasabb absztrakciós szintre lépünk a Python ökoszisztémában, annál kevesebb kóddal és fejtöréssel tudjuk végrehajtani ugyanazt a számítást, viszont ezzel párhuzamosan fokozatosan elveszítjük a közvetlen kontrollt a program működése felett.
   * Az nvmath bindings rétegből a CuPy-ba lépve a saját kézi memóriakezelés helyett a könyvtár saját memory pool rendszere veszi át az irányítást.
   * A RAPIDS esetében (Jupyter magic parancsokkal) már szinte semmit sem kell átírnunk, a rendszer automatikusan cseréli le a háttérben a műveleteket a gyorsított cuML/cuDF megoldásokra.
* Prototipizálástól az alacsony szintű optimalizálásig: A gyakorlatban érdemes magas szinten (pl. CuPy-jal) elkezdeni a prototípus elkészítését. Ha a teljesítménymérés során kiderül, hogy a könyvtár saját működése (például a CuPy memóriakezelése) szűk keresztmetszetet (bottleneck) okoz, akkor egy-egy szinttel lejjebb léphetünk (nvmath bindings, majd végül saját Numba vagy cuda-bindings kernelek írása).
* Áttérés az nvmath-python részletezésére: Az oktató megjegyzi, hogy a cuda-bindings (Driver API) túlságosan rétegigényes (niche) a kurzus céljaihoz, ezért részletesebben az nvmath-python könyvtárral foglalkozik tovább.

### nvmath-python architektúra

Az előadás az nvmath-python könyvtár szerepét és a CUDA Python ökoszisztéma rétegeit bemutató architekturális ábrát ismerteti:

* Az nvmath-python elhelyezkedése: Az nvmath-python a C/C++ irányából nézve magasabb szintű Python-burkoló (wrapper), azonban a tiszta Python ökoszisztéma felől közelítve egy kifejezetten alacsony szintű konstrukció. Ez a réteg teszi közvetlenül elérhetővé Pythonból az NVIDIA alapvető matematikai könyvtárait: a cuBLAS-t, a cuFFT-t, a cuSOLVER-t és a cuDNN-t.
* A cuDNN említése: Az oktató röviden kitér a cuDNN (CUDA Deep Neural Network) könyvtárra, amely a világ neurális hálózatainak tanítását hajtja meg a háttérben, de ennek saját implementálása (például egy backpropagation leprogramozása) túlmutat a féléves beadandók keretein.
* A CUDA Python architektúra ábrája: A dián látható rétegzett felépítés alján az alacsony szintű C/C++ könyvtárak (pl. cuFFT, cuBLAS, cuSOLVER/LAPACK) helyezkednek el, közvetlenül felettük pedig az nvmath-python bindings (zöld blokk) található, amely ezeket a nyers C-s függvényeket emeli át a Python környezetbe.

### Könyvtárhasználat a beadandóban

Az előadás befejezi a CUDA Python architektúra ábrájának elemzését, és tisztázza a féléves beadandó feladat könyvtárhasználatra vonatkozó elvárásait:

* A Python ökoszisztéma építőkövei: Az nvmath-python által Pythonba emelt alacsony szintű C-s függvények képezik az alapját a magasabb szintű keretrendszereknek (például a PyTorch-nak vagy a scikit-learn-nek), amelyekből a valós produkciós alkalmazások felépülnek.
* A Numba és a CuPy helye az ábrán: A kurzuson eddig használt Numba és CuPy ezen a középső-alsó rétegen helyezkednek el: Pythonon belülről adnak alacsony szintű hozzáférést ezekhez a technológiákhoz, valamint lehetővé teszik saját CUDA kernelek megírását és indítását.
* Előrelépés a tavalyi kurzushoz képest: Míg a korábbi években a gyakorlat a nyers C++ könyvtárak szintjén mozgott, a mostani félévben négy absztrakciós szinttel feljebb léptek, ahol a Pythonos felületeken (hookokon) keresztül magasabb szintről is be lehet nyúlni a driverbe és a runtime-ba C++ programozás nélkül.
* Elvárások a beadandó feladattal kapcsolatban: A beadandónál önmagában nem fogadható el megoldásként, ha valaki csupán meghív egy kész magas szintű könyvtárfüggvényt (például egy CuPy-os szinguláris értékfelbontást – SVD-t). A kész könyvtári rutinokat (mint az előre implementált dekompozíciók) csak akkor fogadják el, ha arra a hallgató ráépíti (ráinjektálja) a saját írású CUDA kernelét és egyedi algoritmusát.

## CuPy – GPU-s numerikus számítások

### CuPy mint NumPy/SciPy alternatíva

Az előadás lezárja a beadandóval kapcsolatos példát, majd bemutatja a CuPy könyvtárat mint a NumPy és SciPy GPU-s alternatíváját:

* Szinguláris értékfelbontás (SVD) a beadandóban: Folytatva az előző gondolatot, egy SVD (Singular Value Decomposition) megvalósítása saját QR-dekompozícióval az egyik legnehezebb feladat lenne, de ha valaki egy meglévő dekompozíciós rutinra építi rá a saját kernelét, az már érvényes beadandó megoldásnak számít.
* A CuPy alapkoncepciója: A CuPy célja, hogy a GPU-s gyorsítás előnyeit zökkenőmentesen integrálja a meglévő tudományos Python munkafolyamatokba. Gyakorlatilag egy drop-in helyettesítő (drop-in replacement) a NumPy és a SciPy számára.
* Egyszerű migráció (import cupy as cp): Konvenció szerint a könyvtárat cp néven importáljuk (a NumPy np mintájára). A legegyszerűbb esetekben a meglévő CPU-s kód GPU-ra költöztetése mindössze annyiból áll, hogy a kódban az np. előtagokat egy egyszerű keresés és cserével (search and replace) cp.-re cseréljük.
* Elrejtett alacsony szintű részletek: Ezzel a lépéssel egy magasabb absztrakciós szintre jutunk: a fejlesztőnek itt már egyáltalán nem kell foglalkoznia a memóriacellákkal, offsetekkel vagy a leading dimension paraméterekkel, mivel a CuPy ezeket teljesen elfedi.

### Tömbök, memória és ufunc

Az előadás a CuPy adatstruktúráit, saját memóriakezelő alrendszerét, valamint az univerzális függvényeket (ufunc) mutatja be:

* NumPy- és SciPy-kompatibilis ndarray: A CuPy a NumPy és a SciPy funkcionalitásának minél nagyobb részhalmazát portolta GPU-ra. Ennek alapja a CuPy-os N-dimenziós tömb (cupy.ndarray), amely felületében és működésében megegyezik a NumPy tömbjeivel, és alkalmas a CPU–GPU közötti memóriamásolásra is.
* Önálló memóriakezelő alrendszerek: Mind az nvmath-python bindings rétegnek, mind a CuPy-nak megvan a saját, különálló memóriakezelő rendszere. Ugyanazokat a GPU-oldali memóriapointereket reprezentálják a háttérben, csak eltérő osztályokon és attribútumokon keresztül (míg a hagyományos C-ben ezek egyszerűen void* pointerek és cudaMalloc hívások lennének).
* Univerzális függvények (ufunc) és lineáris algebra: A CuPy-ban is elérhetők a NumPy-ból ismert univerzális függvények (universal functions), amelyek elemenkénti (element-wise) műveleteket (például pontonkénti szorzást) végeznek az N-dimenziós tömbökön, emellett számos lineáris algebrai rutin is be van építve.
* A Memory Pool koncepció bevezetése: A szakasz végén elindul a CuPy memory pool alapú memóriakezelésének ismertetése.

### Memory pool és saját kernelek

Az előadás a CuPy memory pool memóriakezelését, a saját kernelek injektálását, valamint a tudományos Python ökoszisztéma „legó-szerű” felépítését ismerteti:

* Memory Pool allokátor a CuPy-ban: A CuPy előre lefoglal egy nagyobb egybefüggő memóriaterületet a GPU oldalán, majd a saját allokátorával dinamikusan osztja ki és kezeli ebből a kisebb szeleteket (így elkerülve a gyakori, költséges cudaMalloc/cudaFree hívásokat). Az oktató megjegyzi, hogy egyedi párhuzamos memóriaallokátort írni CUDA-ban rendkívül összetett mérnöki feladat.
* Saját kernelek integrálása CuPy-ba: A CuPy rendelkezik egy saját kernelkezelő alrendszerrel is, amellyel – a Numbától eltérő módon – saját írású CUDA kernelek is beilleszthetők (injektálhatók) a magas szintű CuPy-os munkafolyamatba.
* A BLAS-örökség a modern Pythonban: Filozófiai szempontból a CuPy és a NumPy/SciPy ugyanazt a „legó-szerű” építkezési elvet követi, mint a 70-es évek óta a BLAS: a magas szintű tudományos Python csomagok a háttérben elemi BLAS/LAPACK komponensekből rakják össze a komplex numerikus algoritmusokat. Ez vált a tudományos számítások nyílt forráskódú közös nyelvéve (lingua franca) a drága licencdíjas MATLAB helyett.
* CuPy vs. SciPy átfedések a magas szintű FFT-nél: A szakasz végén az oktató rámutat, hogy a cupy.fft és a cupyx.scipy.fft felületek funkcionálisan szinte teljesen átfedik egymást, és mindkettő ugyanolyan egyszerű, magas szintű hívással teszi elérhetővé a Fourier-transzformációt.

### Lineáris algebra és teljesítmény

Az előadás a CuPy magas szintű lineáris algebrai képességeit és a saját kernelek kontra kész könyvtárak teljesítménybeli különbségeit zárja le, majd áttér a RAPIDS stack bemutatására:

* Vékony absztrakciós réteg a cuFFT felett: Mind a cupy.fft, mind a cupyx.scipy.fft egyetlen magas szintű függvényhívással elvégzi a transzformációt anélkül, hogy a fejlesztőnek a háttérben zajló memóriamásolásokkal kellene foglalkoznia – a valóságban mindkettő csak egy vékony burkolóréteg, amely az nvmath bindingokon keresztül a cuFFT-t hívja meg.
* Kész lineáris algebrai és mátrixfaktorizációs rutinok: A CuPy-ban számos összetett lineáris algebrai művelet (például a szinguláris értékfelbontás – SVD) előre implementálva elérhető, így kiváló numerikus referencia-implementációként szolgálhatnak.
* Könyvtári rutinok vs. saját kernel-fúzió: Önállóan nézve egy gyári könyvtári rutin szinte mindig gyorsabb, mint egy saját írású kernel. Ha viszont egy összetett számítási lánc (pipeline) részeként használjuk, előfordulhat, hogy a sok különálló könyvtárhívás memóriaműveletei miatt nem érjük el a várt gyorsulást – ilyenkor egyetlen összevont (fuzionált) saját kernel hatékonyabb lehet.
* Áttérés a RAPIDS ökoszisztémára: A szakasz végén az oktató rátér a RAPIDS keretrendszer bemutatására, amely egy teljesen más típusú interfésszel közelíti meg a GPU-s gyorsítást.

## RAPIDS – adatfeldolgozás és gépi tanulás

### RAPIDS komponensek

Az előadás az NVIDIA CUDA Python ökoszisztéma egységesítésére (föderálására) irányuló törekvéseit, valamint a RAPIDS stack főbb komponenseit mutatja be:

* A CUDA Python ökoszisztéma egységesítése: Az oktató megemlíti, hogy az NVIDIA nemrég jelentette be a széttagolt Python-csomagok egységesítését („föderálását”), mivel az ökoszisztéma rendkívül gyorsan fejlődik és alakul át. Emiatt a tárgy fő célja nem csupán a pillanatnyi szintaxis bemagolása, hanem azoknak az alapelveknek és háttérismereteknek az átadása, amelyekkel a hallgatók később önállóan is eligazodnak a dokumentációban.
* A RAPIDS stack fő elemei:
   * cuDF: A pandas GPU-n gyorsított megfelelője, amely nagyméretű adattáblák (DataFrame-ek) gyors transzformációjára szolgál.
   * cuML: A scikit-learn algoritmusainak GPU-ra írt implementációja. Az oktató saját példaként az SVM (Support Vector Machine) osztályozót említi, amellyel egy 3–4 perces CPU-s tanítási időt nagyjából fél percre sikerült lecsökkenteni.
   * cuGraph: Gráfelemzési és gráfalgoritmus-könyvtár GPU-ra.

### Telepítés és cudf.pandas

Az előadás a RAPIDS telepítési és platformspecifikus sajátosságait, valamint a kódmódosítás nélküli gyorsítást (%load_ext cudf.pandas) mutatja be:

* Vizualizáció és platformtámogatás (Linux vs. Windows): A RAPIDS közvetlenül integrálható a népszerű vizualizációs könyvtárakkal (például Plotly Express, Seaborn). Bár Google Colab és Jupyter környezetben azonnal használható, a saját gépre telepítés Windows alatt korlátozott: a cuML (és nagyrészt a cuDF) Linux-exkluzív, ezért Windowsos környezetben jellemzően WSL2 (Windows Subsystem for Linux) alól kell összehangolni a meghajtóprogramokat és a grafikus kártyát.
* Kódmódosítás nélküli pandas gyorsítás (%load_ext cudf.pandas): A RAPIDS legmagasabb absztrakciós szintjén már a könyvtárak átnevezésére sincs szükség. Egyetlen Jupyter line magic paranccsal (%load_ext cudf.pandas) a háttérben automatikusan felgyorsíthatók a szabványos pandas műveletek.
* Automatikus fallback mechanizmus: A cudf.pandas kiterjesztés folyamatosan figyeli a hívásokat: ha egy adott metódus vagy osztály implementálva van GPU-ra, akkor a műveletet a grafikus kártyán futtatja le, ha viszont nem támogatott, automatikusan és észrevétlenül visszavált (fallback) a klasszikus CPU-s pandas végrehajtásra.

### Automatikus másolás és cuML benchmark

Az előadás az automatikus memóriamásolás teljesítménybeli kockázatait, a cuML Jupyter magic kiterjesztését, valamint egy konkrét benchmark mérési eredményt mutat be:

* A kis adathalmazok csapdája (memóriamásolási overhead): A cudf.pandas kiterjesztés automatikusan másolja az adatokat a CPU és a GPU között. Ha egy túl kicsi problémára húzzuk rá, előfordulhat, hogy a host–device memóriamásolás időigénye elviszi a gyorsulást, sőt lassabb lesz a futás, mint CPU-n. Emiatt a magas szintű kész könyvtáraknál is elengedhetetlen a folyamatos teljesítménymérés (profilozás).
* Kódmódosítás nélküli scikit-learn gyorsítás (%load_ext cuml.accel): A pandas-hoz hasonlóan a scikit-learn gépi tanulási algoritmusai is felgyorsíthatók egyetlen Jupyter line magic paranccsal (%load_ext cuml.accel), amely minden cuML-ben elérhető algoritmust automatikusan GPU-ra terel.
* Benchmark eredmény: Random Forest Classifier: A RAPIDS hivatalos demóját futtatva Google Colab környezetben (NVIDIA Tesla T4 GPU-n) egy Random Forest osztályozó tanítási ideje 2 perc körüli értékről 8,18 másodpercre csökkent.

## Gyakorlati feladat – mátrixszorzás három megközelítéssel

### Gyorsítás és feladatkiadás

Az előadás lezárja a RAPIDS gyorsítás gyakorlati hasznát, majd kiadja az óra gyakorlati programozási feladatát:

* Hiperparaméter-hangolás (GridSearchCV) felgyorsítása: Folytatva az előző gondolatot, a GPU-s gyorsítás különösen olyan műveleteknél kifizetődő, mint a GridSearchCV hiperparaméter-keresés, amely CPU-n akár napokig is eltarthatna, GPU-n viszont töredékére csökkenthető a futási idő.
* Az elméleti rész lezárása és a gyakorlati feladat kiadása: Mivel ez az alkalom jelenléti formában zajlik, az oktató közös gyakorlati feladatot ad ki az előző órákon megismert mátrix–mátrix szorzás továbbfejlesztésére.
* A feladat három összehasonlítandó megvalósítása: A hallgatóknak nagyjából 20–30 perc alatt három különböző verziót kell elkészíteniük és összehasonlítaniuk:
   1. Saját CUDA kernel: A korábban (a 2. órán) megírt saját mátrix–mátrix szorzó kernel előkeresése vagy gyors optimalizálása.
   2. nvmath-python cuBLAS verzió: A mátrixszorzás megvalósítása az nvmath alacsony szintű cuBLAS bindingjain keresztül.
   3. CuPy verzió: A mátrixszorzás elkészítése a magas szintű CuPy könyvtár használatával.

### Dokumentáció és nvmath-python

Az előadás a gyakorlati feladathoz szükséges dokumentációs forrásokat, valamint az nvmath-python kísérleti státuszát mutatja be:

* Támogatás és dokumentációs segédletek: Az oktató jelzi, hogy amennyiben tömeges elakadás történik az alacsonyabb szintű cuBLAS-os megvalósítással, közösen is átnézik a megoldást. Addig is megmutatja a Moodle-be belinkelt CuPy User Guide dokumentációt, amely részletesen összefoglalja az előadáson tárgyalt fogalmakat.
* Az nvmath-python bindings dokumentációja: Megnyitja az NVIDIA Math Libraries hivatalos dokumentációját is, kiemelve a bal oldali menüben található bindings szekciót, ahol az egyes könyvtárak (cuBLAS, cuFFT stb.) alacsony szintű Python-burkolói érhetők el.
* Kísérleti (experimental) státusz és API-változások: A dokumentáció figyelmeztetésére mutatva („nvmath.bindings module is experimental, potentially subject to future changes”) rámutat, hogy a felület még kísérleti fázisban van, így a jövőben változhat – pont erre utalt az óra elején is az API-k gyors átalakulásával kapcsolatban.

### C++ példa, pointerhibák és órarend

Az előadás a C++-os cuBLAS példakódot, az alacsony szintű memóriakezelés futtatókörnyezet-összeomlasztó kockázatait, valamint az óra további menetrendjét ismerteti:

* C++-os cuBLAS mátrixszorzási példakód: Az oktató bemutat egy C++ demókódot, amelyben cudaMalloc-kal foglalnak memóriát, létrehozzák a cuBLAS handle-t, majd a cublasDgemm függvénnyel elvégzik a mátrix–mátrix szorzást.
* Négyzetes mátrixok és Google Colab összeomlási (crash) veszély: A feladathoz elegendő négyzetes mátrixokkal dolgozni. Fontos figyelmeztetésként elhangzik, hogy az nvmath.bindings réteg rendkívül alacsony szinten kezeli a memóriát: egy hibás pointerátadás vagy méretezés könnyen összeomlaszthatja (crash) a teljes Google Colab Python futókörnyezetet.
* Az óra további ütemezése: A gyakorlati munka és a szünet (kb. negyed ötig) után egy 20–25 perces előadás következik a szuperszámítástechnikáról és a magyar Komondor szuperszámítógépről, majd a félév végi vizsgatematika és vizsgainformációk átbeszélése zárja az alkalmat.

### Gyakorlati munka és Moodle

A gyakorlati feladat kidolgozásával és a szünettel telő félórás blokkban érdemi előadásanyag már nem hangzik el:

* Anyagok feltöltése Moodle-be: Az oktató feltölti a C++-os cuBLAS demókódot és a diasort a Moodle felületre, majd még egyszer röviden megismétli a feladatot (a mátrix–mátrix szorzás elkészítését Google Colab környezetben saját kernellel, nvmath cuBLAS bindingokkal és CuPy-jal).

## Gyakorlati megoldások és benchmark

### Saját kernel és nvmath előkészítés

Az előadás a három mátrix–mátrix szorzási implementáció megoldásának és benchmark eredményeinek bemutatását indítja el:

* 1. megközelítés: Saját írású CUDA kernel: Az oktató a korábbi gyakorlaton megírt, naiv (nem blokkosított / nem shared memory-t használó) mátrixszorzó kernelt veszi alapul, amely lekéri a 2D-s szálindexet, majd egy for ciklusban kiszámolja a megfelelő sor és oszlop skaláris szorzatát.
* Tesztelés és profilozás (nvprof): A helyességet egy 4×4-es mátrixon validálta, a skálázhatóságot pedig 1000×1000-es és 10000×10000-es négyzetes mátrixokon mérte le az nvprof profilozóval. A kernel futási ideje mérettől függően 4 mikroszekundum és 14 másodperc között alakult.
* 2. megközelítés: nvmath-python bindings előkészítése: Mivel az nvmath alacsony szintű bindingjai nem írják elő, milyen tömbobjektumokkal töltsük fel a device-oldali memóriát, a dokumentáció mintájára CuPy tömbökkel hozta létre a bemeneteket (A és B mátrixok, ahol B egy egységmátrix a könnyű ellenőrzéshez).

### dgemm paraméterezés és pointerek

Az előadás az nvmath-python bindings alapú cublasDgemm hívás felépítését és pointerkezelését mutatja be lépésről lépésre:

* Skalár paraméterek (α,β) pointerként való átadása: A cublasDgemm függvény az α és β skalárszorzókat nem érték, hanem cím szerint (pointerként) várja. Ehhez Pythonban egy-egy egyelemű tömböt kell létrehozni (pl. NumPy vagy CuPy formátumban, szigorúan ügyelve az adattípusra), és ezek memóriacímét kell átadni.
* Stream és cuBLAS kontextus (handle) inicializálása: A cuBLAS műveletek futtatásához szükséges egy CUDA stream (amit az oktató a már importált CuPy-jal hozott létre), majd létre kell hozni magát a cuBLAS kontextus handle-t, és hozzá kell rendelni a streamet.
* A dgemm hívás paraméterezése: Meghívja a dupla pontosságú általános mátrix–mátrix szorzást (dgemm) a következő argumentumokkal:
   * Kontextus és transzponálás: A cuBLAS handle, valamint kétszer a CUBLAS_OP_N enum érték, ami jelzi, hogy sem az A, sem a B mátrixot nem szeretnénk transzponálni.
   * Mátrixdimenziók: Háromszor az N érték (M,N,K), mivel négyzetes (N×N-es) mátrixokkal dolgoznak.
   * Pointerek kinyerése (ctypes vs. .data.ptr): A host-oldali egyelemű tömb memóriacímét a Python ctypes moduljával kéri le (a cuBLAS specifikációja szerint α és β lehet host- vagy device-oldali pointer is), míg a GPU-memóriában lévő CuPy mátrixok nyers device-oldali memóriacímét a .data.ptr attribútummal adja át.

### CuPy megoldás és mért futási idők

Az előadás befejezi az nvmath-python alapú dgemm hívás ismertetését, valamint bemutatja a 3. megközelítést (CuPy) és a három verzió mért futási idejeit:

* A dgemm paraméterlista lezárása és a kimenet visszamásolása: A B mátrix pointere és leading dimension-je (ami az oszlopfolytonos tárolás miatt az A sorainak számára, N-re állítódik) után átadja a β skalár pointerét, a kimeneti C mátrix device-oldali memóriacímét (.data.ptr), valamint annak leading dimension-jét (N). A számítás végén visszamásolja az eredményt a host oldalra az ellenőrzéshez.
* Google Colab telepítési és környezeti buktató: Az oktató felhívja a figyelmet arra, hogy az nvmath-python nincs előre telepítve a Google Colab környezetben, kézzel kell telepíteni (pip install), és régebbi CUDA-követelmények vagy környezeti ütközések miatt előfordulhat, hogy a futókörnyezetet (runtime) újra kell indítani a használatához.
* 3. megközelítés: Tiszta CuPy implementáció (cp.matmul): A legmagasabb absztrakciós szintű megoldáshoz mindössze egy CuPy tömböt és egy CuPy egységmátrixot kell létrehozni, majd egyetlen cp.matmul hívással összeszorozni őket – itt már sem a sor-/oszlopfolytonossággal, sem pointerekkel nem kell foglalkozni.
* Benchmark futási idők összevetése: A különböző mátrixméreteken mért futási idők nagyságrendileg megegyeztek:
   * Saját CUDA kernel: ~4 μs – 14 s
   * nvmath-python (dgemm): ~néhány μs – 8 s
   * CuPy (cp.matmul): ~7–8 μs – 7–8 s

### Benchmark, batched műveletek és Tensor magok

Az előadás a benchmark eredmények értékelését, a kötegelt (batched) mátrixszorzást, valamint a Tensor magok (Tensor Cores) hardveres szerepét mutatja be:

* Logaritmikus diagram és a közel kétszeres sebességkülönbség: A logaritmikus skálán ábrázolt futási idők alapján a legnagyobb (10000×10000-es) mátrix esetén a saját írású CUDA kernel közel kétszer annyi ideig futott (14 s), mint a gyári könyvtári (nvmath cuBLAS és CuPy) megoldások (7–8 s), ami nagyobb számítási feladatoknál már jelentős különbség.
* Skálázás több ezer mátrixpárra (batched mód): Ha nem egyetlen nagy, hanem egyszerre 10, 100 vagy 10 000 mátrixpárt kell összeszorozni, a saját kernelt egy extra dimenzióval kell kiegészíteni a párhuzamosításhoz. A cuBLAS viszont erre beépített batched függvényeket kínál, amelyek egyetlen hívással dolgozzák fel a teljes mátrixköteget – itt már drasztikusan megmutatkozik a könyvtárak előnye.
* Tensor magok (Tensor Cores): A cuBLAS képes automatikusan kihasználni a GPU dedikált Tensor magjait is. Ezek olyan hardveresen implementált mátrixszorzó egységek (amelyek eredetileg 8×8-as vagy 4×4-es FP32/FP16 blokkokat szoroznak össze egyetlen órajelciklus/művelet alatt), amelyeket kifejezetten a neurális hálók (backpropagation) tömeges kismátrixos szorzásaihoz terveztek.
* Fejlődési ív a Blackwell architektúráig: Míg néhány éve a dedikált mátrixszorzó egységek még újdonságnak számítottak, az újabb generációkban (például a Grace Blackwell szuperchipekben) már egész neurális hálós műveleti blokkokat építenek be közvetlenül a hardverbe.

## HPC – Komondor szuperszámítógép

### Tensor magok és HPC bevezetés

Az előadás lezárja a Tensor magok említését, majd bevezeti a szuperszámítástechnikát és a magyar Komondor szuperszámítógépet:

* Tensor magok programozása és a cuBLAS automatizmusa: Az oktató megjegyzi, hogy a Tensor magok saját algoritmusokból is viszonylag könnyen programozhatók, a cuBLAS viszont automatikusan be tudja kapcsolni és kihasználni őket a mátrixszorzásokhoz.
* A Komondor szuperszámítógép bemutatása: Áttér a magyarországi HPC (High-Performance Computing) infrastruktúrára (Juhász Zoltán tárgyfelelős és a DKF oktatási diasora alapján). Megemlíti, hogy Magyarországon régóta működnek kisebb klaszterek (például a Szegedi Tudományegyetemen is), de a csúcsrendszer a Debreceni Egyetemen néhány éve üzembe helyezett Komondor.
* Hardveres alapok és számítási teljesítmény: A Komondor egy HPE Cray EX (Hewlett Packard Enterprise Cray) kabinetekből álló rendszer, amelynek összesített számítási teljesítménye nagyjából 5–6 PetaFLOPS körül mozog (a dián 6,1 PetaFLOPS szerepel), és üzembe helyezésekor a világ 500 legnagyobb teljesítményű szuperszámítógépét gyűjtő TOP500-as listán is előkelő helyen szerepelt.

### Partíciók, exascale és tárhely

Az előadás a Komondor szuperszámítógép logikai partícióit, a HPE Cray EX architektúra exascale kontextusát, valamint a tárhely- és összeköttetési alrendszereket ismerteti:

* Felhasználói kör és négy logikai partíció: A Komondort a magyar felsőoktatás, az akadémiai kutatók és az ipari partnerek szolgálatára építették. Négy fő partícióra oszlik:
   * CPU-orientált partíció (általános számítási feladatokra),
   * GPU-gyorsított partíció (NVIDIA A100 GPU-kkal felszerelt csomópontokkal),
   * Nagy memóriájú / AI partíció (80 GB-os NVIDIA A100 GPU-kkal szerelt Big Data / mesterséges intelligencia partíció).
* A HPE Cray EX architektúra és az exascale rendszerek: Az oktató megjegyzi, hogy ugyanerre a HPE Cray EX kabinetarchitektúrára épülnek a világ csúcskategóriás szuperszámítógépei is – például az első exascale (1 ExaFLOPS feletti) teljesítményt elérő Frontier vagy az El Capitan.
* Háromszintű tárhely-hierarchia:
   * Long-term archive: Nagy kapacitású, de lassú, szalagos archiváló tároló a hosszú távú adatmegőrzésre.
   * Scratch tárhely: Nagy sebességű átmeneti tároló az aktív futások közbeni gyors I/O-műveletekhez.
   * Project storage: Általános projektfájlok és munkakönyvtárak tárolására szolgáló háttértár.
* HPE Slingshot interconnect: A számítási csomópontokat (node-okat) és a tárhelyrendszereket a nagy sávszélességű, alacsony késleltetésű Slingshot hálózati összeköttetés kapcsolja össze.

### Projektigénylés és fizikai hierarchia

Az előadás a Komondor erőforrás-igénylési lehetőségeit, valamint a rendszer fizikai felépítését (kabinet – blade – node hierarchia) ismerteti:

* Hozzáférés és projektigénylés: A Komondorra akadémiai alapon (oktatói, kutatói, hallgatói projektekhez) és ipari partnerségi keretben is lehet erőforrás-kvótát igényelni. Ha a pályázatot jóváhagyják, a kutatók vagy cégek lényegében díjmentesen használhatják a számítási kapacitást olyan nagy erőforrásigényű feladatokra, amelyeket egy helyi szerverrel nem lehetne lefuttatni.
* Operációs rendszer: A klaszter csomópontjain hagyományos vállalati Linux környezet (Red Hat Enterprise Linux / RHEL) fut.
* Fizikai hierarchia: Kabinet, Blade és Node:
   * A Komondor rendszere két kabinetszekrényből áll, amelyeken belül több chassis (keret) helyezkedik el.
   * A keretekbe becsúsztatható számítási kártyák a blade-ek.
   * Egyetlen blade-en belül két számítási csomópont (node) található, és minden egyes GPU-s node 4 darab NVIDIA A100 GPU-t (valamint AMD EPYC CPU-kat) tartalmaz – így egy blade összesen 8 GPU-t foglal magában.

### NVLink, Slingshot és hűtés

Az előadás a csomóponton belüli és csomópontok közötti kommunikációs sávszélesség-különbségeket, a logikai programozói nézetet, valamint a szuperszámítógépek hűtési infrastruktúráját mutatja be:

* Kommunikációs szintek: NVLink vs. Slingshot: Egyetlen node-on belül a négy GPU rendkívül gyors, közvetlen NVLink pont-pont összeköttetéssel kommunikál egymással. Ha azonban egy feladat több node-ot vagy eltérő blade-eket vesz igénybe, az adatoknak a Slingshot hálózaton keresztül kell utazniuk, ami nagyságrendekkel nagyobb késleltetéssel jár (hasonlóan ahhoz, mint amikor egyetlen gépen belül a CPU–GPU PCIe buszra kényszerülünk).
* Logikai nézet vs. fizikai topológia: Bár a hardver kabinetekre, blade-ekre és node-okra tagolódik, a fejlesztő felé a rendszer egy egységes node-szintű logikai nézetet mutat. A programozónak nem kell kézzel követnie, hogy két node fizikailag ugyanazon a blade-en van-e – a kommunikációs útvonalak kezelését a Slingshot és az alacsonyabb rétegek megoldják.
* Folyadékhűtés és hulladékhő-hasznosítás: A nagy sűrűségű szuperszámítógépeknél a hőelvezetés kritikus mérnöki kihívás (a modern HPC-konferenciák jelentős része már a speciális folyadékhűtési technológiákról szól). A Komondor esetében a rendszer által termelt hulladékhőt hőcserélőkön keresztül közvetlenül a debreceni városi uszoda fűtésére hasznosítják.

### GPU-s node és adatátviteli útvonalak

Az előadás a Komondor egyetlen számítási csomópontjának (node) belső felépítését és adatátviteli útvonalait mutatja be:

* Hulladékhő-hasznosítás lezárása: Az előző gondolatot lezárva az oktató megerősíti, hogy a Komondor hűtőrendszerének hulladékhőjével a debreceni uszodát fűtik.
* Négy NVIDIA A100 GPU és teljes NVLink háló (all-to-all): Egyetlen GPU-s node-on belül négy darab NVIDIA A100 (Ampere architektúrájú) gyorsítókártya található, amelyek minden-mindenkivel (all-to-all) NVLink kapcsolattal vannak összekötve. Ennek köszönhetően a csomóponton belüli GPU–GPU adatátvitel rendkívül gyors.
* CPU-k és PCI Express összeköttetés: A csomóponton emellett két AMD EPYC (7763-as) processzor és a hozzájuk tartozó rendszermemória (RAM) helyezkedik el. Mind a négy GPU külön-külön PCI Express buszon keresztül csatlakozik a CPU-khoz.
* Közvetlen NVLink vs. host memórián keresztüli másolás: Bár a GPU-k képesek közvetlenül NVLinken keresztül adatot cserélni egymással, ha szükséges, a programozó kézzel is vezényelheti az átvitelt a klasszikus, lassabb útvonalon (device memóriából a CPU host memóriájába, majd onnan a másik GPU device memóriájába). Az oktató megjegyzi, hogy ez a HPC hardverarchitektúrás rész csak kitekintés, nem része a számonkérésnek.

### A100 SM, TF32 és FP16

Az előadás az NVIDIA A100 GPU belső SM-architektúráját, a tenzor számformátumokat (TF32, FP16), valamint a csomóponton belüli és kívüli összeköttetések összegzését mutatja be:

* Az NVIDIA A100 SM felépítése és a Tensor magok: Az előadáson korábban bemutatott régebbi oktatási esettanulmányokhoz képest az A100-as streaming multiprocesszor (SM) felépítése elveiben megegyezik, de jelentősen bővült: a hagyományos 32 bites egész (INT32), 32 bites lebegőpontos (FP32) és 64 bites lebegőpontos (FP64) számolóegységek mellett nagy kiterjedésű dedikált Tensor mag blokkokat tartalmaz a gyorsított mátrix–mátrix szorzásokhoz.
* Csúcsteljesítmény és speciális tenzor számformátumok (TF32, FP16): Az A100-as kártya elméleti csúcsteljesítménye FP32 pontossággal közel 20 TeraFLOPS, a Tensor magok azonban ennél jóval magasabb teljesítményre képesek olyan speciális, alacsonyabb bitmélységű számábrázolási formátumokkal, mint a TF32 (TensorFloat-32) és az FP16.
* All-to-all NVLink topológia: A szakasz végén az oktató összefoglalja, hogy egy csomóponton belül a négy A100-as GPU egy teljes NVLink kapcsolóhálón keresztül egyetlen ugrással, közvetlenül eléri egymást, mielőtt rátérne a több-GPU-s és több-node-os programozási modellekre.

## Több-GPU-s és több-node-os programozás

### NCCL, MPI és egy-node-os minták

Az előadás a több-GPU-s és több-csomópontos (multi-node) programozási modellek alapjait, az NCCL és MPI könyvtárakat, valamint az egy csomóponton belüli CPU–GPU végrehajtási mintákat ismerteti:

* Kommunikációs könyvtárak (NCCL és MPI): Programozói szempontból az NVLinket nem közvetlen „NVLink copy” hívásokkal érjük el, hanem az NVIDIA kollektív kommunikációs könyvtárán (NCCL – NVIDIA Collective Communications Library) keresztül, amely az MPI (Message Passing Interface) mintájára épül. Míg az MPI az elosztott memóriás rendszerek (különálló node-ok és folyamatok) közötti üzenetalapú adatcserét biztosítja, addig az NCCL kifejezetten a GPU-k közötti nagy sebességű kollektív műveletekre és adatcserére optimalizált.
* 1. minta: Egy CPU-szál + egy GPU: A legegyszerűbb konfigurációban az elérhető erőforrások közül egyetlen CPU-magot és egyetlen GPU-t használunk a számítás meghajtására.
* 2. minta: Hibrid párhuzamosság (több CPU-mag + egy GPU): Közös memóriás párhuzamosítással (például OpenMP vagy POSIX szálak segítségével) több CPU-szálat indítunk ugyanazon a csomóponton, amelyek közösen készítik elő az adatokat és vezérlik az egyetlen GPU-t.

### Több GPU és több node

Az előadás a több GPU és több csomópont (multi-node) egyidejű meghajtásának programozási mintáit folytatja:

* 3. minta: Egy CPU-szál + több GPU (cudaSetDevice és aszinkron streamek): Egyetlen CPU-magról is vezérelhető egy csomópont összes (például mind a 4) GPU-ja. A CUDA Runtime API cudaSetDevice függvényével menet közben válthatunk az aktív eszközök között, és mindegyik GPU-hoz külön CUDA streamet rendelhetünk. Mivel a streamekre küldött memóriamásolások és kernelek aszinkron módon, azonnal visszatérnek, egyetlen for ciklussal mind a négy GPU párhuzamosan munkára fogható.
* 4. minta: Több CPU-szál + több GPU (OpenMP szál–GPU leképezés): Egy csomóponton belül több CPU-szálat indítva (például OpenMP-vel) minden egyes CPU-szálhoz egy-egy dedikált GPU rendelhető: az OpenMP szálindex közvetlenül meghatározza az adott szál által kezelt GPU eszközindexét.
* 5. minta: Több csomópont (multi-node) és MPI kommunikáció: Ha több különálló csomópontot (és azok saját CPU-it, GPU-it) vonunk be ugyanabba a számításba, a különböző node-ok processzorai között már nincs közös memória vagy közvetlen szinkronizáció. Ezt az MPI (Message Passing Interface) üzenetküldő függvényei hidalják át: a hagyományos útvonalon az egyik GPU-ból a saját host memóriájába másoljuk az adatot, MPI-jal átküldjük a másik node CPU-jának, majd onnan másoljuk be a cél-GPU memóriájába.

### GPU-aware MPI, NCCL, NVSHMEM és profilozás

Az előadás a host memóriát megkerülő gyorsított multi-node és multi-GPU adatátviteli mechanizmusokat, a szuperszámítógépes hierarchia bővítését, valamint a profilozást és projektigénylést ismerteti:

* GPU-aware MPI és DMA-alapú közvetlen adatátvitel: A lassú, kétszeres CPU-memóriás másolást elkerülendő elérhető a GPU-aware MPI, amely a DMA (Direct Memory Access) vezérlő segítségével közvetlenül az egyik node GPU-jából a másik node GPU-jába továbbítja az adatokat, teljesen megkerülve a host memóriát.
* Csomóponton belüli gyorsítás (NCCL és NVSHMEM): Egyetlen node-on belüli GPU-k között az NCCL kollektív kommunikációs könyvtárral vagy az NVSHMEM (NVIDIA OpenSHMEM) megoldással érhető el közvetlen, nagy sebességű adatcsere.
* A CUDA végrehajtási hierarchia kibővítése klaszter szintre: Míg egyetlen GPU-n belül a hierarchia a Grid → Block → Thread (SM/SP) szintekből áll, addig szuperszámítógépes környezetben erre épül rá felülről a több GPU és a több node rétege.
* Profilozás és erőforrás-igénylés diplomamunkához: Több-GPU-s környezetben is ugyanúgy használhatók az Nsight Systems és Nsight Compute profilozó eszközök (ilyenkor az idővonalon egyszerűen több párhuzamos GPU-sáv jelenik meg). Az oktató emellett felhívja a figyelmet arra, hogy diplomamunkához vagy kutatási projekthez (amelyhez a legnépszerűbb adatfeldolgozó csomagok előre telepítve vannak) bátran lehet projektidőt igényelni a Komondorra.

### Slurm és a HPC vizsgaanyag elhatárolása

Az előadás a szuperszámítógépes feladatütemezést (Slurm) és a Komondorral kapcsolatos gyakorlati tapasztalatokat mutatja be:

* Dedikált oktatási kvóta és kötegelt ütemezés (Slurm): A nappali tagozatos hallgatók dedikált idősávot és csomópont-kvótát (például 2 node-ot) kapnak a Komondoron. Mivel egyszerre sok felhasználó osztozik az erőforrásokon, a munkákat nem interaktív shellből indítják közvetlenül, hanem a Slurm kötegelt feladatütemezőn (batch scheduler) keresztül küldik be – megadva a célpartíciót és a prioritást.
* Várakozási idő és kihasználtság: Az oktató eltekint az élő Slurm-demótól, mivel a várólistán való áthaladás jelentős időt vehet igénybe. Megjegyzi, hogy míg az üzembe helyezés utáni első hónapokban szinte üresen állt a rendszer, mára a kutatók teljesen kihasználják („plafonon fut”), így a várólisták is telítettebbek.
* A HPC-anyag lezárása és a vizsgaanyag elhatárolása: Lezárja a szuperszámítástechnikai kitekintést, és hangsúlyozza, hogy a Komondor-specifikus rész nem része a vizsgaanyagnak (ezért a diát sem tölti fel a tananyagok közé, hogy senki ne tanulja meg feleslegesen a számonkérésre).

### DKF, Leonardo és hibakeresés

Az előadás a DKF HPC portál és továbbképzések bemutatásával, valamint a szuperszámítógépes hibakeresés gyakorlati korlátaival zárja le a HPC-blokkot:

* DKF HPC portál, dokumentáció és képzések: Az oktató megmutatja a DKF (Digitális Kormányzati Fejlesztés és Projektmenedzsment Kft. / korábban KIFÜ) HPC portálját, ahol a Komondor teljes rendszerdokumentációja elérhető. Emellett felhívja a figyelmet a hírlevélre és a DKF által évente szervezett hivatalos szuperszámítógépes képzésekre, ahol ezt a tananyagot részletesebb formában is oktatják.
* Hordozhatóság az európai csúcsgépekre (Leonardo): Megemlíti, hogy nemrég hozzáférést kaptak az olaszországi Leonardo szuperszámítógéphez is (amely Európa egyik legerősebb rendszere), és azon is ugyanaz a Slurm feladatütemező fut. Emiatt egy jól megírt, HPC-kompatibilis program minimális módosítással átvihető egyik klaszterről a másikra – szemben azzal, amikor egy szekvenciális kódot kell nulláról párhuzamosítani.
* A ptrace biztonsági korlátozás és a hibakeresés nehézségei: Saját kutatói tapasztalatként elmeséli, hogy a májusban felfedezett CVE-2026-4633 sebezhetőség miatt – amely a Linux ptrace rendszerhívásán (a gdb hibakeresőt meghajtó háttérfolyamaton) keresztül jogosultság-kiterjesztést (privilege escalation) tett lehetővé – a szuperszámítógép-üzemeltetők azonnal sudo jogosultsághoz kötötték a ptrace használatát. Emiatt a klaszteren megszűnt a hagyományos debuggeres hibakeresés lehetősége, és maradt a printf-alapú naplózás.

## Vizsgatematika és számonkérés

### Vizsgakövetelmények

Az előadás megnyitja a vizsgatematika és a számonkérés követelményeinek ismertetését:

* Tematika vs. tételsor: Az oktató rögtön az elején tisztázza, hogy a bemutatott anyag nem egy klasszikus, bemagolandó tételsor, hanem egy gondolatébresztő vázlat, amely segít rendszerezni a félév anyagát a felkészüléshez. A vizsgán a felsorolt témakörökhöz kapcsolódó, de akár mélyebb összefüggésekre rákérdező feladatok is előfordulhatnak.
* Programozás és algoritmustervezés a vizsgán: A számonkérésen nem kell teljes, szintaktikailag hibátlan programokat írni fejből, ugyanakkor a CUDA kernelek alapvető szintaxisát (mind C++, mind Python / Numba környezetben) ismerni kell. Emellett számítani kell algoritmustervezési jellegű kérdésekre: hogyan szerveznénk meg a memóriát és a szálakat, mekkora szálblokkokat (block) választanánk, és hogyan képeznénk le az adott párhuzamos problémát a GPU szálhierarchiájára.
* Elérhetőség a Moodle felületen: A vizsgatematika dokumentuma már fel van töltve a Moodle-be, és az óra után az oktató láthatóvá teszi minden hallgató számára.

### CPU és GPU architektúra

Az előadás az első vizsgatémakört (CPU vs. GPU architektúra), valamint a vizsgakérdések elvárt kifejtési mélységét ismerteti:

* CPU vs. GPU architektúra – tervezési filozófia: Az oktató összefoglalja az első órán tárgyalt alapvető különbségeket, amelyeket a táblára is felrajzol:
   * Multi-core CPU: Kevés (pl. ~16) összetett maggal rendelkezik, és a tervezési cél az alacsony késleltetés (low latency) optimalizálása bonyolult vezérlési logikával és nagy gyorsítótárakkal.
   * GPU: Több ezer egyszerűbb számolóegységet tartalmaz, és a fő tervezési cél a magas adatátviteli áteresztőképesség (high throughput) maximalizálása tömeges, párhuzamos aritmetikai műveletekhez.
* A vizsgaválaszok részletessége és a „kulcsszavas” válaszok elkerülése: Egy hallgatói kérdésre válaszolva az oktató hangsúlyozza, hogy nem elegendő 2–3 kulcsszót odavetni a papírra – a fogalmakat röviden, összefüggéseikben ki kell fejteni (a pontos elvárásokat és pontozási szempontokat a vizsgafeladatlapon is feltüntetik).

### Vizsgaszervezés és beadandó beszámítása

Az előadás a vizsga lebonyolításának gyakorlati részleteit, az időpontokat, valamint a beadandó beszámítását ismerteti:

* Vizsgaformátum és pontozás: A számonkérés személyes jelenléti, írásbeli vizsga lesz (online opció nincs, így téli időjárás esetén is érdemes időben elindulni). A vizsgasor 5 kérdésből áll, kérdésenként 5 ponttal (összesen 25 pont), ami egyenesen leképezhető az érdemjegyekre.
* Négy meghirdetett vizsgaidőpont: Összesen négy alkalmat hirdettek meg a Neptunban:
   * Egy decemberi alkalom (kifejezetten azoknak, akik januárban záróvizsgáznak, hogy a záróvizsga hetére biztosan meglegyen az eredményük),
   * Három januári alkalom, amelyek mind szombati napokra esnek.
   * Ha valakinél nem jelennek meg az időpontok a Neptunban, e-mailben kell jeleznie, hogy az oktató továbbíthassa a tanulmányi ügyintézőknek (mivel neki nincs közvetlen Neptun-jogosultsága).
* A beadandó feladat beszámítása: A félévközi beadandó feladat eredménye meghatározott arányban beleszámít a végső értékelésbe, és az arra kapott pontok hozzáadódnak a vizsgapontszámhoz.

## Beadandó – értékelés, dokumentáció és mérés

### Javítási ütemezés és értékelés

Az előadás a beadandó feladatok kijavításának ütemezését, valamint az értékelési szempontok (dokumentáció vs. nyers gyorsulás) ismertetését mutatja be:

* Beadandók javítási ütemezése (különösen a december 12-i vizsga előtt): Az oktató jelzi, hogy igyekszik minél hamarabb kijavítani a beérkező beadandókat – különösen azokét, akik a december 12-i első vizsgaalkalomra jelentkeznek (nekik célszerű december 9–10. körül beadni a munkát). Célja, hogy legkésőbb egy héttel a vizsga előtt mindenki visszajelzést kapjon a Moodle-ben, így legyen idő eldönteni a vizsgára való fel- vagy lejelentkezést, míg a többiek javítása a vizsgaidőszak első hetében, illetve karácsony után zárul.
* A dokumentáció elsődlegessége a nyers gyorsulással szemben: A beadandó osztályozásánál a legfontosabb szempont a feladat precíz dokumentálása és a módszertan indoklása, nem pedig egy előre rögzített (pl. ezerszeres) gyorsulási faktor elérése.
* A lassulás elkerülése (tanulságos példa): Alapvető elvárás, hogy a GPU-s implementáció ne legyen lassabb a CPU-s verziónál (az oktató megemlít egy korábbi esetet, amikor egy rosszul méretezett 4×4-es mátrixszorzásnál a GPU-kód ezerszer lassabb lett a CPU-nál, de a tizedesjegyek félreolvasása miatt a hallgatók ezt gyorsulásnak hitték).
* A párhuzamosítási stratégia indoklása: A dokumentációban részletesen ki kell fejteni, hogy az adott algoritmusban hol találhatók a párhuzamosítható részek, és milyen stratégiával képeztük le őket a GPU-ra.

### Dokumentáció és benchmarking

Az előadás a beadandó feladat dokumentálásának és teljesítménymérésének (benchmarking) kötelező elemeit részletezi:

* Párhuzamosítási stratégia dokumentálása: A dokumentációban világosan le kell írni, hogyan lett párhuzamosítva a feladat (bár a kiadott témák speciális kutatási jellegűek, maga a párhuzamosítási elv bemutatása kulcsfontosságú).
* Alapos benchmarkolás több tesztesettel: Nem elég egyetlen futási időt közölni: a megoldást különböző bemeneti méreteken és eltérő konfigurációkkal (például a szálblokk-méretek – block size – változtatásával) is le kell mérni és össze kell hasonlítani.
* Nsight Systems profilozás: A mérésekhez nagy segítséget nyújt az NVIDIA Nsight Systems profilozó. A Google Colab környezetben parancssorból (nsys profile) lefuttatva kinyerhető a riportfájl, amelyet a saját gépre letöltve az asztali Nsight Systems alkalmazásban lehet vizuálisan kiértékelni.
* A tesztkörnyezet hardveres specifikálása: A dokumentációban kötelező feltüntetni a méréshez használt pontos hardverkonfigurációt (milyen GPU-n és CPU-n készültek a grafikonok) – az oktató kiemeli, hogy a BSc-s párhuzamos programozás tárgyon is ez volt a leggyakoribb hiányosság, amely miatt pontlevonás járt.

### Technikai követelmények és CUDA hierarchia

Az előadás lezárja a beadandó feladat technikai követelményeit, majd rátér a CUDA hardver- és szálhierarchia vizsgaanyagának áttekintésére:

* Forráskód és reprodukálható környezet csatolása: A dokumentáció mellett magát a forráskódot is kötelező beadni (ezt az oktató külön kiemeli a specifikáció kapcsán):
   * Python alapú megoldásnál: Nem szükséges Docker konténert készíteni; elég egy requirements.txt fájl (virtuális környezethez) és a .py forrásfájlok, vagy egy komplett Google Colab (.ipynb) notebook, amelyet az oktató közvetlenül le tud futtatni.
   * C++ alapú megoldásnál: A .cpp és .cu fájlok mellett egy Makefile-t is mellékelni kell az egyszerű fordíthatóság érdekében.
   * Az értékelésnél nem a szélsőséges gyorsulási faktor a döntő, hanem a módszertan igényes kidolgozása.
* Vizsgatematika: GPU hardver- és szálmodell megfeleltetése: Az oktató elkezdi felrajzolni a hardveres és szoftveres absztrakciós szintek közötti kapcsolatot:
   * SP (Streaming Processor / CUDA mag): A fizikai számolóegység, amely a szoftveres modellben egyetlen szálnak (Thread) felel meg.
   * SM (Streaming Multiprocessor): Több SP-t és saját Shared Memory-t magában foglaló hardveres egység, amelyen a szoftveres modell szálblokkjai (Thread Block) futnak.

## CUDA hardver, szálmodell és kernelhívás

### Hardver- és szálmodell, memória és szinkronizáció

Az előadás a CUDA hardver- és szálmodell hierarchiáját, a memóriahierarchia szintjeit, valamint a szinkronizációs szabályokat foglalja össze a vizsgatematika részeként:

* Hardveres és szoftveres hierarchia megfeleltetése:
   * SP (Streaming Processor / CUDA mag): Egyetlen fizikai számolóegység, amely a szoftveres modellben egy szálnak (Thread) felel meg.
   * SM (Streaming Multiprocessor): Több SP-ből és egy közös Shared Memory egységből áll, és a szoftveres modell szálblokkjainak (Thread Block) futtatási környezetét adja.
   * Teljes GPU és Grid: A több SM-ből felépülő teljes GPU a szoftveres Grid szintjének felel meg.
* Memóriahierarchia (szintek, méret és sebesség):
   * Regiszterek: Szál-exkluzív (thread-private) tárolók, amelyek a legkisebb kapacitásúak, de a leggyorsabb elérést biztosítják.
   * Shared Memory: Blokk-exkluzív memória (az adott SM-en belül osztoznak rajta a blokk szálai).
   * Global Memory (DRAM): Az egész Grid (minden blokk és szál) által látható legnagyobb kapacitású, de leglassabb memória.
   * Irányelv: A Regiszter → Shared Memory → Global Memory irányban haladva nő a tárolókapacitás, viszont csökken az elérési sebesség (nő a késleltetés).
* Szinkronizációs korlátok (blokkon belül vs. blokkok között): Egy szálblokkon belül a szálak szinkronizálhatók egymással, maguk a szálblokkok azonban egymástól függetlenek: device oldalról (kernelen belül) két külön blokk között nem biztosítható szinkronizáció. Blokkok közötti szinkronizációhoz mindenképpen host-oldali beavatkozás szükséges (cudaDeviceSynchronize(), cudaStreamSynchronize() vagy egy új kernel indítása).

### Kernelhívás C++ és Numba környezetben

Az előadás a blokkok közötti szinkronizáció lezárását, a CUDA kernel fogalmát, valamint a C++ és Python (Numba) kernelhívási szintaxist és argumentumátadási szabályokat foglalja össze:

* Blokkok közötti szinkronizáció: Két külön szálblokk között device oldalról nem valósítható meg szinkronizáció; ehhez mindenképpen host-oldali szinkronizációs pont szükséges (cudaDeviceSynchronize(), cudaStreamSynchronize() vagy egy újabb kernel indítása).
* A CUDA kernel definíciója: Ahogyan a szálblokk (Thread Block) a GPU elemi ütemezési egysége, úgy a kernel az elemi programozási egység: egyetlen szál futási logikáját írja le. Programozástechnikai szempontból egy speciális szintaxissal konfigurálható függvény.
* Kernelindítási szintaxis (C++ vs. Python/Numba):
   * CUDA C++: Háromszögletű zárójelek (<<<grid, block, shared_mem, stream>>>) között adjuk meg a Grid méretét, a Block méretét, a dinamikusan foglalt Shared Memory bájtban mért nagyságát és a CUDA streamet, majd a hagyományos zárójelek között a függvényargumentumokat.
   * Numba CUDA (Python): Szögletes zárójelek ([grid, block, stream, shared_mem]) között állítjuk be a végrehajtási konfigurációt – itt a paraméterek sorrendje eltér (a stream megelőzi a shared memory-t) –, utána pedig ugyanúgy adjuk át az argumentumokat.
* Argumentumátadás szabályai (pointerek vs. primitívek): A kernelnek átadott összes tömbnek és összetett adatszerkezetnek device-oldali memóriacímen (pointeren) kell lennie, míg az egyszerű primitív skalár típusok (pl. int, float) érték szerint másolódnak át a kernel indításakor, hasonlóan egy hagyományos host-oldali függvényhíváshoz.

### Kerneldeklaráció és Python ökoszisztéma

Az előadás lezárja a kerneldeklarációs szintaxis áttekintését, majd megnyitja a CUDA Python ökoszisztéma evolúciójának vizsgatémakörét:

* Kerneldeklaráció kulcsszavai (C++ vs. Numba Python): A hívási szintaxis mellett a kernel létrehozásának módját is ismerni kell:
   * CUDA C++: A __global__ függvényminősítő kulcsszó jelzi, hogy a függvény a host oldalról hívható, de a GPU-n (device oldalon) fut le.
   * Numba CUDA (Python): A @cuda.jit (Just-In-Time fordító) dekorátorral látjuk el a Python függvényt.
* A CUDA C++ és a CUDA Python fejlődési irányának ellentéte: Az oktató rámutat egy fontos strukturális különbségre a két ökoszisztéma kialakulásában:
   * CUDA C/C++ (alulról felfelé építkezés): Először magát a GPU-programozási nyelvi magot és a kernelírás eszközeit hozták létre, és csak később építették rájuk a magasabb szintű matematikai könyvtárakat.
   * CUDA Python (felülről lefelé építkezés): Fordított utat járt be – először a már létező C/C++ könyvtárak Python-wrapperei és bindingjai jelentek meg, és csak később vált elérhetővé maga a közvetlen, alacsony szintű GPU-programozhatóság Pythonból.
* A cuda.core (CUDA Runtime API Python binding): Az ökoszisztéma alaprétegeként megjelenik a cuda.core csomag, amely a CUDA Runtime API-t teszi közvetlenül elérhetővé Python környezetből.

## CUDA Python, fordítás és memóriakezelés

### cuda.core, cuda.bindings, Numba, PTX és SASS

Az előadás a CUDA Python ökoszisztéma három alacsony szintű építőelemét (cuda.core, cuda.bindings, Numba), valamint a PTX köztes kód és a SASS gépi kód fordítási láncát foglalja össze:

* Az alacsony szintű CUDA Python rétegek:
   * cuda.core: A CUDA Runtime API-t teszi elérhetővé Python környezetből.
   * cuda.bindings: A még alacsonyabb szintű CUDA Driver API-t (és a matematikai könyvtárak C-s hívásait) biztosítja Pythonban.
* Numba és az @cuda.jit működési mechanizmusa: A Numba (amelyet az NVIDIA egyre inkább Numba ML néven fejleszt tovább) egy Pythonba ágyazott doménspecifikus nyelvet (DSL) kínál, amely a Python nyelv egy szűkített részhalmazát fordítja GPU-ra a @cuda.jit dekorátor segítségével. A lefordított kerneleket a cuda.core és a cuda.bindings rétegeken keresztül juttatja el és futtatja a GPU-n.
* Fordítási lánc: Python/C++ → PTX → SASS: A Numba kernelekből (ahogy a CUDA C++ kódból is) először egy hardverfüggetlen, köztes assembly nyelv, a PTX (Parallel Thread Execution ISA) készül, amelyet futásidőben a GPU-illesztőprogram (driver) fordít le az adott grafikus kártya architektúrájára szabott végleges gépi kódra, a SASS assemblyre.

### Magas szintű könyvtárak, lokalitás és memória

Az előadás a magasabb szintű CUDA Python könyvtárak lezárását, az időbeli és térbeli lokalitás (locality) elvét a Shared Memory használatában, valamint a Python-alapú GPU memóriakezelés vizsgatémakörét foglalja össze:

* Magasabb szintű CUDA Python könyvtárak lezárása: A cuda.core, cuda.bindings és Numba alapkövekre épülnek rá a magasabb absztrakciós szintű könyvtárak (nvmath-python, CuPy, RAPIDS), amelyeket az óra korábbi részében már részletesen tárgyaltak.
* Időbeli és térbeli lokalitás (Temporal & Spatial Locality) és a Shared Memory:
   * Időbeli lokalitás (Temporal locality): Ha a globális memóriából beolvasott adatokból köztes részeredményeket számolunk ki, amelyeket röviddel ezután egy következő műveletben újra felhasználunk, nem érdemes őket visszaküldeni a nagy késleltetésű Global Memory-ba, hanem a gyors helyi memóriában kell tartani.
   * Térbeli lokalitás (Spatial locality): Ha egy számítási lépéshez a memóriában egymás mellett vagy közel elhelyezkedő elemeket használunk többszörösen, ezeket célszerű betölteni az adott SM gyors, blokk-szintű Shared Memory területére, amivel rengeteg memóriaelérési órajelciklus spórolható meg.
* Memóriaszervezés és memóriakezelés CUDA Pythonban: Mivel a Python ökoszisztémában rengeteg eltérő megközelítés létezik a memóriakezelésre, a vizsgán a kérdés konkrét könyvtárak összevetésére fog irányulni (például hogyan kezeli a memóriát a Numba, a CuPy vagy a cuda.core).

### Memóriakezelési stratégiák

Az előadás a különböző CUDA Python könyvtárak memóriakezelési stratégiáit (CuPy, Numba, cuda.core) veti össze a vizsgatematika részeként:

* Absztrakciós réteg a nyers pointerek felett: A C++ környezettel ellentétben – ahol nyers memóriacímeket (pointereket) kezelünk – a Python-alapú CUDA ökoszisztéma szinte minden eleme valamilyen objektumorientált absztrakción keresztül rejti el a fizikai memóriát.
* CuPy (Memory Pool és egyedi allokátor): A CuPy egy előre lefoglalt memóriapoolt (memory pool) tart fenn a GPU-n, amelyből saját beépített allokátorával dinamikusan, alacsony többletköltséggel osztja ki és szabadítja fel a memóriablokkokat.
* Numba (manuális foglalás, pinned memory és reshape/ravel):
   * Lehetőséget ad a manuális memóriafoglalásra és a host–device közötti adatmásolásra.
   * Támogatja az aszinkron adatátvitelt laphibamentesített, rögzített host memóriával (pinned / page-locked memory).
   * Beépített tömbmanipulációs műveletekkel (pl. ravel, reshape, ascontiguousarray) hatékonyan kezelhető a memóriakép: egy N×N-es mátrix vektorrá lapítható, visszarendezhető, illetve könnyedén konvertálható C-folytonos (sorfolytonos) és Fortran-folytonos (oszlopfolytonos) elrendezés között.
* cuda.core (Memory Resource absztrakció): A cuda.core egy magas szintű, objektumorientált MemoryResource koncepcióval modellezi mind a device-oldali, mind a host-oldali (pinned) memóriafoglalásokat és azok közötti másolásokat.

## Kollektív műveletek és teljesítménymérés

### Memóriakezelés és redukció

Az előadás lezárja a memóriakezelési absztrakciók áttekintését, majd a kollektív műveletek (redukció) vizsgatémakörét foglalja össze:

* Absztrakciós szint és teljesítményoptimalizálás összefüggése: Minél magasabb absztrakciós szintre lépünk (például a cuda.core MemoryResource koncepciója vagy a CuPy felé), annál inkább automatizálódik a memóriakezelés, ugyanakkor a teljesítményoptimalizáláshoz továbbra is pontosan ismernünk kell, hol és milyen formában helyezkednek el az adatok a memóriában.
* Kollektív műveletek fogalma: Kollektív műveletnek minden olyan párhuzamos műveletet tekintünk, amelyben a párhuzamos számítási rendszer összes egysége egyidejűleg részt vesz.
* Párhuzamos redukció (Reduction) és optimalizálási elvek:
   * Tipikus példája a redukció, amikor egy tömb elemeit párosával összeadva, összeszorozva, vagy minimumot/maximumot keresve egyetlen végeredményre sűrítjük.
   * A vizsgán nem szükséges Mark Harris klasszikus előadásának mind a 7 optimalizálási lépését tételesen felsorolni, de az alapvető párhuzamosítási stratégiákat ismerni kell.
   * A naiv, egymás melletti párokat feldolgozó indexelés warp divergenciához és memóriabank-ütközésekhez vezet; ehelyett az adatokat felező lépésközökkel (strided / sequential addressing) érdemes egymásra hajtogatni (folding), hogy elkerüljük a warpokon belüli elágazási divergenciát.

### Redukció és teljesítménymutatók

Az előadás lezárja a párhuzamos redukció összegzését, majd a GPU-programok teljesítménymérésének és hardveres teljesítménymutatóinak vizsgatémakörét ismerteti:

* Párhuzamos redukció lezárása: A naiv páronkénti feldolgozás warpokon belüli divergenciát okoz, ezért az adatokat oldalról a másikra „hajtogatva” (folding) célszerű összegezni.
* Tudományos számításokra szánt GPU kiválasztási szempontjai: Ha tudományos számítási feladatokra (és nem játékra) választunk vagy értékelünk GPU-t, két alapvető hardveres elméleti csúcsértéket (peak performance) kell vizsgálni:
   * Számítási csúcsteljesítmény (FLOPS – Floating-Point Operations Per Second): Hány lebegőpontos műveletet képes elvégezni a kártya másodpercenként.
   * Memória-sávszélesség (Bandwidth, GB/s): Mekkora a memóriabusz elméleti csúcs-sávszélessége másodpercenként. (Emellett a host–device adatátvitelhez a GPU és az alaplap közötti PCI Express verziókompatibilitás is releváns).
* Hardveres kihasználtság mérése: A teljesítményelemzés alapja annak meghatározása, hogy a saját programunk a hardver elméleti csúcsteljesítményének (mind FLOPS, mind memória-sávszélesség terén) hány százalékát képes ténylegesen kihasználni.

## Roofline modell és optimalizálás

### Roofline matematikai felépítés

Az előadás a Roofline teljesítménymodell matematikai felépítését (tengelyek, aritmetikai intenzitás és a két hardveres teljesítménykorlát) vezeti le a vizsgatematika részeként:

* A Roofline modell tengelyei és az aritmetikai intenzitás: Az oktató logaritmikus skálán felrajzolja a modell koordináta-rendszerét:
   * Vízszintes (X) tengely – Aritmetikai intenzitás (FLOP / Byte): Megmutatja, hogy a globális memóriából beolvasott minden egyes bájtnyi adatra átlagosan hány lebegőpontos művelet jut.
   * Függőleges (Y) tengely – Elért számítási teljesítmény (FLOP / s): A másodpercenként végrehajtott lebegőpontos műveletek száma.
* A két hardveres felső korlát („tetővonal”):
   * Memória-sávszélesség korlát (ferde egyenes): Alacsony aritmetikai intenzitás mellett a teljesítményt a memóriabusz maximális átviteli sebessége (Max Bandwidth) korlátozza, így a elérhető FLOP/s egyenesen arányosan nő az aritmetikai intenzitással.
   * Számítási csúcsteljesítmény-korlát (vízszintes egyenes): Egy bizonyos aritmetikai intenzitás felett a grafikon ellaposodik, és eléri a GPU elméleti maximális számítási kapacitását (Peak FLOP/s), amely fölé már nem növelhető a sebesség.

### Roofline régiók és kernel fusion

Az előadás a Roofline modell értelmezését, a memóriakorlátos és számítás-korlátos régiók megkülönböztetését, valamint a memóriakorlátos programok optimalizálási stratégiáját (kernel fusion) ismerteti:

* A Roofline tér két tartománya és az optimális munkapont: A mért FLOP/s és aritmetikai intenzitás (FLOP/Byte) alapján az algoritmus két fő tartományba eshet:
   * Memóriakorlátos tartomány (Memory-bound, bal oldali ferde szakasz): A számolóegységek várakoznak az adatokra, mert a memóriabusz nem tudja elég gyorsan kiszolgálni őket (kevés művelet jut egy beolvasott bájtra).
   * Számítás-korlátos tartomány (Compute-bound, jobb oldali vízszintes szakasz): A számolóegységek teljes kapacitással dolgoznak, és a hardver aritmetikai csúcsteljesítménye jelenti a plafont.
   * Ideális állapot (a „töréspont” környéke): Az a leghatékonyabb, ha az algoritmus minél magasabban és a két egyenes találkozási pontjának (ridge point) szomszédságában helyezkedik el – ilyenkor a memóriabusz pontosan olyan ütemben szállítja az adatokat, ahogyan a számolóegységek fel tudják dolgozni azokat (kőműves brigád hasonlat: a segédmunkások pont annyi téglát hordanak, amennyit a mester lerak).
* Memóriakorlátos algoritmusok optimalizálása (Kernel Fusion): Ha egy program erősen memóriakorlátos, az egymás után futó különálló kerneleket célszerű egyetlen nagyobb kernelbe összevonni (kernel fúzió / kernel fusion), hogy a köztes részeredményeket ne kelljen kiírni a lassú globális memóriába, majd újra beolvasni onnan.

### Optimalizálás, warp divergence és streamek

Az előadás a Roofline modell beavatkozási lehetőségeit, a teljesítménykorlátozó tényezőket (warp divergence, memóriahozzáférés), valamint a CUDA streamek alapjait foglalja össze:

* Beavatkozási stratégiák a Roofline modell alapján:
   * Ha memóriakorlátos (memory-bound) a program: Amennyiben a kernel fúzió (kernel fusion) nem alkalmazható vagy nem elégséges, újra kell gondolni az algoritmus adatáramlását és matematikai megközelítését.
   * Ha számítás-korlátos (compute-bound) a program: Ha a teljesítmény a számolóegységek plafonjába ütközik (és még messze van az elvárt futási időtől), növelni kell a párhuzamos végrehajtási egységek számát – például több GPU bevonásával (multi-GPU skálázás).
* További teljesítményromboló tényezők:
   * Elágazási divergencia (Branch / Warp divergence): Mivel egy warpon belüli 32 szál egyetlen közös utasításszámlálón (instruction counter) osztozik, egy if–else elágazás szétválasztja a warpot: először az egyik ág szálai futnak le (miközben a többi várakozik), majd a rendszer visszagörget és lefuttatja a másik ágat is.
   * Rendszertelen memóriahozzáférés (Irregular memory access és versenyhelyzetek): Az összevissza (nem koaleszkált) memóriaelérés rontja a sávszélesség-kihasználtságot, ha pedig több szál ugyanazt a memóriacellát próbálja egyidejűleg módosítani, a versenyhelyzet (race condition) elkerülése érdekében (atomi műveletekkel) szekvenciálissá válik a végrehajtás.
* CUDA streamek fogalma: A CUDA stream egy aszinkron munkavárólista (work queue), amelyen belül a műveletek (memóriamásolások, kernelek) sorrendben hajtódnak végre, ugyanakkor több független stream párhuzamosan is futtatható a GPU-n.

## CUDA streamek, eventek és gráfok

### Streamek, eventek és CUDA gráfok

Az előadás a CUDA streamek párhuzamosítását, a CUDA eventek alapú szinkronizációt, valamint a CUDA gráfok (CUDA Graphs) vizsgatémakörét foglalja össze:

* Számítás és memóriamásolás átlapolása streamekkel: Több független CUDA stream (például Stream 1 és Stream 2) használatával párhuzamosítható az adatátvitel és a számítás: miközben az egyik streamen egy aszinkron cudaMemcpyAsync művelet zajlik, a másik streamen párhuzamosan futhat egy számítási kernel.
* Streamek szinkronizációja (cudaEvent és host-oldali hívások):
   * Stream-közi függőségek: A cudaEvent mechanizmussal szinkronizációs sorompókat (barriereket) lehet elhelyezni a streamekben, így egy adott stream várakoztatható egy másik stream bizonyos pontjának (eventjének) eléréséig.
   * Host-oldali szinkronizáció: A hostról várakoztathatunk egy konkrét eseményre (cudaEventSynchronize), egy kiválasztott stream befejezésére (cudaStreamSynchronize), vagy globálisan az összes stream összes feladatára (cudaDeviceSynchronize).
   * Ütemezési szabály: Az egyazon streambe korábban beküldött művelet mindig előbb hajtódik végre, mint a későbbi.
* CUDA gráfok (CUDA Graphs): A CUDA gráf a streamek feletti magasabb absztrakciós réteg, amelyben a teljes munkafolyamat (workload) – a kernelek és a memóriamásolások közötti függőségekkel együtt – egy irányított aciklikus gráfként modellezhető, egyszer példányosítható, majd egyetlen hívással elindítható.

### CUDA gráfok és vizsga formai követelményei

Az előadás a CUDA gráfok működését és előnyeit, a vizsga további témaköreit, valamint a számonkérés formai és nyelvi követelményeit foglalja össze:

* CUDA gráfok működése és a kernelindítási overhead csökkentése:
   * A munkafolyamatot függőségi gráfként definiáljuk (pl. Kernel 1 után párhuzamosan/konkurensen futhat Kernel 2 és Kernel 3, amelyek eredményére Kernel 4 vár), majd példányosítjuk (instantiate) és egyetlen hívással elindítjuk egy streamen.
   * Mikor éri meg? Sok apró kernel egymás utáni indításakor a driver/runtime indítási késleltetései (launch overhead, néhány mikroszekundum/kernel) összeadódnak, és akár milliszekundumos veszteséget okozhatnak. A CUDA gráf teljes indítási késleltetése viszont összemérhető egyetlen kernel indítási idejével.
* A mai órai anyag (NVIDIA matematikai könyvtárak) lezárása: A vizsgatematika végén az előadáson tárgyalt NVIDIA könyvtárak (cuBLAS, cuFFT, cuRAND) és azok Pythonos használata is szerepel.
* A vizsgaválaszok elvárt terjedelme és stílusa:
   * Az 5 kérdés mindegyikére papíron, kézzel kell válaszolni; egy kérdésre az irányadó terjedelem fél és egy oldal között mozog.
   * Célszerű vázlatos ábrákkal, folyamatábrákkal és jól strukturált pontokkal válaszolni (nem kötelező folyamatos esszéregényt írni, de a kulcsszavakat érthetően ki kell fejteni).
* A vizsga nyelve: Mivel a levelező tagozatos képzés nyelve magyar, a vizsgafeladatsor és a válaszadás is magyar nyelvű (bár a diák az egységes karbantartás miatt angol nyelvűek).

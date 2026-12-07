# GPU-programozás – 4. alkalom: Shared Memory, hisztogram és párhuzamos redukció

A két előadásrész teljes jegyzetanyaga, tematikusan tagolva, videó-időbélyegek nélkül. A részletes jegyzetek és az eredeti vizsgaösszefoglalók egyaránt szerepelnek.

## Források

- [GPU202627 class4 1 – CUDA Shared Memory](https://www.youtube.com/watch?v=YxR8IFf4Y3M) · [Eredeti jegyzet](https://gemini.google.com/app/c1c1919dff502253)
- [GPU202627 class4 2 – Mérések és redukció](https://www.youtube.com/watch?v=Z2-CmIlDPIw) · [Eredeti jegyzet](https://gemini.google.com/app/cff5ad5d67880a2e)

## I. Shared Memory, atomi műveletek és globális memóriás hisztogram

### A shared memory hardveres és programozási modellje

* Bevezetés és pótlás: Bár az elmaradt harmadik alkalomra kiadott egy rövid olvasnivalót a témában, az órán teljes részletességgel átveszik az anyagot.
* Kettős jelentés: A shared memory egyszerre utal egy fizikai hardverelemre a GPU Streaming Multiprocessorán (SM) belül, valamint a CUDA programozási modell egyik dedikált memóriaszintjére.
* Hardveres felépítés (NVIDIA A100 SM példa): Egy SM-en belül négy kisebb feldolgozóblokk (warp menedzser) található, saját instruction cache-sel és regiszterfájllal, amelyeket az adott blokk számítási magjai érnek el.
* Fizikai megosztás az L1 cache-sel: Hardveres szinten a shared memory és az L1 data cache ugyanazon a fizikai tárterületen osztozik az SM-en belül (az A100-as példán ez 192 KB). A különbség a vezérlésben van: míg az L1 cache-t a GPU automatikusan kezeli, a shared memory közvetlenül programozható, cserébe a mérete erősen limitált.
* Sebesség és működési elv: Azért hívják megosztott (shared) memóriának, mert az adott SM minden magja írhatja és olvashatja. Ez a gyakorlatban egy L1 cache elérési sebességével rendelkező, egyénileg programozható gyorsítótárat jelent.
* Leképezés a programozási modellre: A hardveres SM-szintű hozzáférés a CUDA szálarchitektúrájában úgy jelenik meg, hogy egy szálblokk (thread block) összes szála képes írni és olvasni ezt a közös memóriaterületet.

### Adatverseny, szinkronizáció és lokalitás

* Párhuzamos hozzáférés és adatverseny (data race): Mivel a warp szálai ugyanabban az utasításban egyszerre írhatják és olvashatják a shared memory-t, a memória konzisztenciájának fenntartásához explicit szinkronizációra van szükség. Enélkül az egyik szál felülírhat egy olyan adatot, amit egy másik éppen olvasni készül, ami data race-hez és hibás számítási eredményekhez vezet.
* A lokalitás elve (locality): A shared memory hatékony használatának kulcsa a térbeli (spatial) és az időbeli (temporal) lokalitás kihasználása.
* Időbeli lokalitás (temporal locality): Ha egy számítási folyamat során egy adott memóriaszegmenst gyakran olvasunk és írunk, érdemes azt a lehető legközelebb tartani a számítási egységekhez (klasszikus gyorsítótárazási elv).
* Időbeli lokalitás a gyakorlatban: Amikor a szálak egy adatszeletet gyakran olvasnak és írnak, a shared memory ideális hely annak tárolására, hogy az adat közel maradjon az SM számítási magjaihoz.
* Térbeli lokalitás (spatial locality): Az előző órai blokkosított mátrixszorzás példáján keresztül szemlélteti: amikor az A és B mátrix egy-egy részmátrixát (tile-ját) szorozzuk össze, nem szeretnénk minden egyes elem eléréséhez a lassú globális memóriába kimenni, mivel ezeket az elemeket többször is felhasználjuk a blokk többi elemével való szorzás során. A két szeletet érdemes bent tartani a shared memory-ban az állandó ki- és belapozás elkerülése érdekében.
* Méretkorlátok: A memóriahierarchiára jellemző átváltás (minél nagyobb egy memória, annál lassabb) itt is érvényesül: a shared memory rendkívül gyors elérést biztosít, de a kapacitása erősen korlátozott.

### Kapacitáskorlátok és Thread Block Cluster

* Sebesség–kapacitás kompromisszum: A shared memory rendkívül gyors elérést biztosít, de a mérete szűkös, ami gyakran komoly tervezési kihívást jelent, mivel nem fér el benne egyszerre minden adat.
* Blokkok közötti kommunikáció (hagyományos mód): Sokáig a szomszédos szálblokkok nem tudtak közvetlenül egymás shared memory-jába írni vagy onnan olvasni; az adatok átadásához ki kellett írni azokat a lassú globális memóriába, majd a másik blokknak onnan kellett visszaolvasnia őket.
* Thread Block Clusterek (Hopper architektúrától): Az újabb CUDA architektúrákban (Compute Capability 9.0, Hopper architektúra) megjelent a szálblokkok feletti új logikai szint, a block cluster. Az egy clusterbe tartozó blokkok már közvetlenül is megoszthatják egymással a shared memory-jukat globális memória használata nélkül.

### Statikus és dinamikus memóriafoglalás: C++ és Numba

* Elméleti összegzés: A klasszikus modellben a shared memory kizárólag egy szálblokkon belül értelmezhető, mivel a Grace Hopper architektúrához hasonló hardverek még ritkák. Fizikailag egy Streaming Multiprocessoron belül helyezkedik el, a programozási modellben pedig a blokk összes szála írhatja és olvashatja, de a race condition elkerüléséhez manuális szinkronizációra vagy atomic műveletekre van szükség.
* Statikus foglalás CUDA C++-ban: A kernel kódban a __shared__ kulcsszóval (amely egyfajta láthatósági módosítóként működik) lehet statikus shared memory tömböt deklarálni, ahol fordítási időben fixen meg kell adni a változó típusát és elemszámát.
* Statikus vs. dinamikus foglalás C++-ban: Statikus foglalásnál a méret fixen a kernelben szerepel, így a kernelhívás konfigurációja nem változik. Dinamikus foglalás esetén a kernelben nem szabad méretet megadni, az extern __shared__ kulcsszókombinációt kell használni, a kívánt méretet pedig bájtokban a kernelindítás harmadik konfigurációs argumentumaként kell átadni.
* Statikus foglalás Pythonban (Numba CUDA): Numba alatt a kernelen belül a cuda.shared.array(shape, dtype) függvénnyel hozható létre a buffer. Bár a dtype opcionális paraméter, az oktató hangsúlyozza, hogy GPU-programozásnál a típusosságot mindig érdemes explicit módon jelezni.
* Kernelindítás statikus foglalásnál: Mivel a buffer mérete rögzített, a Numba kernelhívás szintaxisa sem módosul (kernel[grid_size, block_size](paraméterek)), nincs szükség extra konfigurációs paraméterre.
* A statikus méret rugalmatlansága: A statikusan foglalt shared memory buffer a gyakorlatban sokszor kényelmetlen, mert minden méretváltoztatáskor módosítani kell a kernelkódban (vagy globális konstansként) rögzített értéket.
* Numba JIT-fordítás és PTX generálás: Bár a Python alapesetben interpretált nyelv, a @cuda.jit dekorátorral ellátott kerneleket a Numba indításkor alacsonyabb szintű GPU köztes reprezentációra (PTX-re) fordítja. Emiatt a kernel belsejében megadott shared memory méretnek fordítási időben ismert konstansnak kell lennie, nem adható át kívülről változóként.
* Áttérés a dinamikus foglalásra: Ha futási időben szeretnénk rugalmasan meghatározni a shared memory méretét, más megközelítésre van szükség, amely a Python/Numba esetében némileg eltér a klasszikus CUDA C++ szintaxistól.
* Dinamikus foglalás Numba alatt: Mivel a Python first-class kernelprogramozási támogatása utólag fejlődött ki a C/C++ alapok fölé, a Numba fejlesztői úgy oldották meg a dinamikus foglalást, hogy a kernelen belül 0 méretet kell megadni (cuda.shared.array(0, dtype=...)), a ténylegesen lefoglalandó méretet pedig bájtokban a kernelindításkor adjuk át.
* Konfigurációs paraméterek sorrendje (C++ vs. Numba): Míg C++-ban a tripla relációsjel (<<<grid, block, shared_mem, stream>>>) 3. helyén áll a shared memory mérete, addig a Numba szögletes zárójeles konfigurációjában (kernel[grid, block, stream, shared_mem]) a 3. és 4. paraméter fel van cserélve.
* A stream paraméter (0): Emiatt Numba alatt a 3. helyre kötelezően be kell írni a 0-t, ami az alapértelmezett CUDA végrehajtási stream azonosítója (a streamek részleteire a következő alkalommal térnek ki), és csak a 4. pozícióba kerül a shared memory mérete.

### Atomi műveletek: működés, hardveres támogatás és teljesítmény

* Bájtméret megadása (NumPy .nbytes vs. C++ sizeof): Míg C++-ban manuálisan kell kiszámolni a foglalni kívánt bájtok számát az elemszám és a típusméret szorzataként (count * sizeof(float)), Pythonban egy NumPy ndarray .nbytes attribútuma kényelmi funkcióként közvetlenül visszaadja az adatszerkezet teljes bájtméretét.
* Áttérés az atomi műveletekre: Miután tisztázták a shared memory foglalását, az oktató visszautal a szinkronizáció szükségességére. Ha a szálaknak nem komplex többlépcsős műveletre, hanem csak egyetlen elemi műveletre (pl. indexnövelés, összeadás, minimum/maximum keresés, inkrementálás) van szükségük a közös memórián, erre szolgálnak az atomi műveletek (atomic operations).
* Történeti háttér (Kepler architektúra): A régebbi CUDA architektúrákban (a Kepler generációig) még nem álltak rendelkezésre hardveres shared memory atomi műveletek, így az ilyen műveleteket teljes szálblokk-szinkronizációval (__syncthreads()) kellett megoldani.
* Elérhető CUDA atomi műveletek: C++-ban az atomi függvények neve atomic előtaggal és camelCase írásmóddal kezdődik, többek között a következő műveletekkel: atomicAdd, atomicSub, atomicExch, atomicMin, atomicMax, atomicInc, atomicDec és atomicCAS (compare-and-swap).
* Hardveres működés (Read-Modify-Write): Egy atomi művelet egyetlen, megoszthatatlan hardveres utasításon belül hajtja végre az olvasást, a módosítást és a visszaírást (read-modify-write). Ez garantálja, hogy a művelet idejére a szál kizárólagosan birtokolja az adott memóriacímet, így megelőzhető a klasszikus race condition.
* A túlzott használat hátulütője (szerializáció): Ha túl sok szál próbál egyszerre atomi műveletet végezni ugyanazon a memóriacímen (például egy 32 szálas warp összes szála ugyanazt a változót inkrementálja), a szálaknak sorba kell állniuk egymás mögött, ami gyakorlatilag szekvenciális végrehajtásra kényszeríti a párhuzamos modellt.
* Warp stalling és szekvenciális végrehajtás: Ha túl sok atomi műveletet használunk ugyanazon a memóriacímen, az komoly warp stalling-ot (warp-megállást) és a párhuzamos végrehajtás szekvenciálissá válását okozza. Bár bizonyos esetekben elkerülhetetlen az atomi műveletek alkalmazása, jobb teljesítmény érhető el az óra második felében tárgyalt hierarchikus redukcióval és kollektív műveletekkel (például összegzésnél).
* Logikai műveletek és hardveres támogatás (Kepler vs. Maxwell): Az aritmetikai műveletek mellett bitenkénti logikai atomi műveletek is végezhetők. A Kepler architektúrától kezdve jelent meg a hardveres támogatás a globális memórián (off-chip DRAM) belüli atomi műveletekre, majd a Maxwell architektúrában ezt kiterjesztették, így a hardveres atomic műveletek már a shared memory-n belül is közvetlenül működnek.
* Blokkon belüli atomi műveletek előnye: Az újabb GPU generációkban a shared memory-n belül is végrehajthatók hardveres atomi műveletek, ami sokkal gyorsabb és hatékonyabb megoldást kínál, mintha minden egyes inkrementáláshoz a lassú globális memóriába kellene kimenni.
* Numba CUDA szintaxis és hatókör: Pythonban a cuda.atomic névtér alatt érhetők el a műveletek (pl. cuda.atomic.add, sub, exch, min, max), amelyeket – a cuda.shared.array-hez hasonlóan – kizárólag a GPU kernelen belül lehet meghívni, a host oldalon nem.
* Függvényszignatúra: Az atomi függvényeknek három paramétert kell átadni: a cél GPU-tömböt (amely lehet globális vagy shared memóriában is), a módosítani kívánt elem indexét, valamint a hozzáadandó vagy elvégzendő értéket.

### Hisztogram: feladatmodell és adatpárhuzamosság

* A hisztogram mint gyakorlati példa: A hisztogram-számítás kiválóan szemlélteti mind az atomi műveletek szükségességét, mind a shared memory használatának előnyeit.
* A feladat egyszerűsített modellje: Egy korlátos intervallumba eső, nem negatív egész számokat (0-t és pozitív egészeket) tartalmazó bemeneti tömb elemeinek gyakoriságát kell megszámolni.
* Adatszerkezet és működés (C pszeudokód): A hisztogramot egy egyszerű tömbként (hist) ábrázolják, ahol a tömb egyes indexei maguknak a vizsgált értékeknek felelnek meg, az adott indexen tárolt elem pedig az előfordulási frekvenciát számlálja (hist[input[i]]++).
* Pythonos pszeudokód: A szekvenciális Python megoldásban egy egyszerű range-based for ciklussal végigmegyünk a bemeneti tömb összes elemén, és az adott elem értékét indexként használva növeljük a hisztogramtömb megfelelő számlálóját.
* Valós számok kezelése és vödrözés (binning): Ha nem diszkrét egészekkel, hanem lebegőpontos (float vagy double) valós számokkal dolgozunk, egy segédfüggvény segítségével kell meghatározni, hogy az adott érték melyik tartományba (bin-be) esik. Ez a folyamat megegyezik a gépi tanulásból ismert vödrözéssel (binning), amellyel folytonos változóból diszkrét, ordinális kategóriákat képezünk.
* Adatpárhuzamosság (Data Parallelism): A hisztogram-számítás ideális adatpárhuzamos feladat, mivel a bemeneti tömb egyes elemeinek kiértékelése független egymástól, így a cikluson belüli művelet minden elemre párhuzamosan elvégezhető a GPU-n.
* Szálak leképezése az adatokra: A párhuzamosítás alapelve, hogy a bemeneti tömb minden egyes eleméhez egy dedikált GPU-szálat rendelünk hozzá.
* Első megközelítés (Globális memóriás verzió): Ebben az alapverzióban az összes szál közvetlenül a GPU globális memóriájában tárolt közös hisztogramtömb megfelelő számlálóját módosítja (növeli meg eggyel).
* Globális memóriás vs. Shared Memory megközelítés: Az első verzióban minden egyes bemeneti elemhez egy szál tartozik, amely atomi művelettel növeli a globális memóriában lévő hisztogramszámlálókat, elkerülve így, hogy akár 10 000 párhuzamos szál inkonzisztens állapotot hozzon létre ugyanazon a memóriacímen. A második, optimalizált verzióban ezt már shared memory használatával fogják megvalósítani.
* Élő kódolás indítása Google Colabben: Az oktató megnyit egy új Google Colab munkafüzetet (GPU Class 4), mivel előzetesen nem töltött fel kiindulási sablonkódot, így a hallgatókkal közösen, lépésről lépésre írják meg a szekvenciális, a globális memóriás és a shared memory-s implementációkat.

### Szálak, blokkok és indexelés

* Google Colab előkészítése: Létrehozza a GPU Class 4 nevű munkafüzetet, és kódblokkokkal kezdi felépíteni a példaprogramot.
* Hallgatói kérdés (1:1 leképezés): Megerősíti, hogy egy 10 000 elemű bemeneti adathalmaz esetén 10 000 szálat indítanak, így a tömb minden egyes eleme egy saját, dedikált GPU-szálat kap a feldolgozáshoz.
* Vizuális szemléltetés indítása: Mivel nem áll rendelkezésére digitális rajztábla, Excel táblázat segítségével kezd el felvázolni egy 19 elemű bemeneti tömböt, hogy azon mutassa be a szálak és a hierarchikus blokkok elrendezését.
* Szálak és indexek kapcsolata: A bemeneti tömb elemeit egy az egyben leképezik a GPU szálaira, így a szálazonosító (thread ID) gyakorlatilag a bemeneti tömb indexét határozza meg. Minden szál kiolvassa a saját indexéhez tartozó értéket, majd a hisztogramtömb ennek az értéknek megfelelő vödrét (bin-jét) növeli meg.
* Több blokkra bontás szükségessége: Mivel egyetlen szálblokkon belül a hardveres korlát miatt maximum 1024 szál indítható, a nagyobb adathalmazok feldolgozásához a szálakat több szálblokkra (például 0-s és 1-es indexű blokkra) kell felosztani.
* Globális index számítása: Több szálblokk használatakor (az Excel-példában 10-es blokkmérettel) minden szál a blockIdx.x * blockDim.x + threadIdx.x képlettel számítja ki a saját globális indexét, amely megadja, hogy a bemeneti tömb hányadik elemét kell beolvasnia.
* Vödörválasztás (binning) a hisztogramnál: A GPU-s algoritmusban a szál először meghatározza a saját indexét, kiolvassa az adott pozíción lévő egész számot a bemeneti tömbből, majd magát ezt a kiolvasott értéket használja indexként a hisztogramtömb megfelelő vödörszámlálójának növeléséhez.

### CPU-referencia és tesztadatok

* Vödörválasztás megerősítése: Még egyszer összefoglalja, hogy a szál által kiolvasott tömbelem értéke közvetlenül meghatározza, melyik vödör (bin) számlálóját kell megnövelni.
* Szekvenciális referenciafüggvény (histogram_host): Létrehoz egy új kódblokkot a Google Colabben, és definiálja a CPU-n futó histogram_host(array, bins) függvényt. Ebben egy egyszerű for ciklussal végigmegy a bemeneti tömb (array) minden elemén, és eggyel növeli a bins tömb adott elemnek megfelelő indexű értékét (bins[elem] += 1).
* Tesztadatok generálása: Elkezdi összeállítani a tesztkörnyezetet np.random.randint segítségével, hogy véletlenszerű egész számokból álló bemeneti tömböt hozzon létre a referenciafüggvény kipróbálásához.
* Tesztadatok paraméterezése: Meghatározza a tesztadatok generálásához szükséges változókat: az értéktartományt (range = 5, vagyis 0 és 4 közötti egész számok), az adattípust (32 bites egész, int32), valamint a tömb elemszámát (N = 10), amellyel az np.random.randint függvény létrehozza a bemeneti tömböt.
* Google Colab GPU runtime csatlakoztatása: Mivel elfelejtette beimportálni a numpy könyvtárat, a kód futtatása előtt még beállítja a Colab futtatókörnyezetet is, hogy az az előző órán használt NVIDIA Tesla T4 GPU-s runtime-hoz csatlakozzon.
* NumPy import és adatok generálása: Beimportálja a numpy könyvtárat (import numpy as np), majd legenerálja a 10 elemű, 0 és 4 közötti véletlen egészeket tartalmazó bemeneti tömböt.
* A bins tömb inicializálása: Létrehoz egy range (5) méretű, 32 bites egészekből álló nullatömböt (np.zeros(range, dtype=np.int32)), amelynek minden eleme egy-egy hisztogramvödröt (bin-t) reprezentál. Külön kiemeli, hogy bár pythonosabb lenne a függvényen belül létrehozni ezt a tömböt, szándékosan kívülről adja át paraméterként, hogy a struktúra minél könnyebben átültethető legyen a későbbi CUDA kernelre.
* Referenciafüggvény futtatása: Meghívja a histogram_host függvényt a bemeneti adatokkal és a számlálótömbbel a CPU-s referenciaeredmény előállításához.

### Globális memóriás GPU-kernel

* Referenciaeredmény ellenőrzése: Kiíratja a bemeneti tömböt és a histogram_host függvény által kiszámolt gyakorisági értékeket (például egy 0-s, három 1-es, egy 2-es), megbizonyosodva arról, hogy a CPU-s alapmegoldás helyesen működik.
* A CUDA kernel definiálása (@cuda.jit): Új kódblokkot nyit, beimportálja a numba.cuda modult (from numba import cuda), és a @cuda.jit dekorátorral létrehozza a histogram_kernel függvényt, amely ugyanazt a két tömböt (array, bins) kapja paraméterként, mint a host oldali függvény.
* Globális szálindex kiszámítása: Mivel a GPU kernelben már nincs range-based for ciklus, manuálisan kell meghatározni, hogy az egyes szálak melyik tömbelemen dolgoznak.
* Kommentelési nyelv: A kód megjegyzéseit angolul folytatja, mivel ez természetesebb számára a programozási környezetben.
* Globális szálindex képlete: A Numba CUDA beépített szál- és blokkváltozóival számítja ki az aktuális szál globális pozícióját a bemeneti tömbben: idx = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x.
* Explicit számítás vs. segédfüggvények (cuda.grid(1)): Bár megjegyzi, hogy a Numba CUDA rendelkezik beépített kényelmi függvényekkel a globális index közvetlen lekérdezésére (amelyek a hivatalos NVIDIA példákban gyakran szerepelnek), oktatási célból szándékosan a teljes szorzatösszeget írja ki, hogy világosan látszódjon a motorháztető alatti működés.
* Tömbhatár-ellenőrzés (bounds check): Egy if idx < array.size: feltétellel védi ki az alul- vagy túlindexelést (out-of-bounds memóriahozzáférést), mivel a szálblokkok mérete miatt több szál indulhat el, mint ahány eleme a bemeneti tömbnek van.
* Érték kiolvasása a bemeneti tömbből: Amennyiben a szál indexe a tömb határain belül esik, a szál kiolvassa a saját pozíciójához tartozó elemet (value = array[idx]), amely közvetlenül megadja a célzott hisztogramvödör (bin) indexét.

### Atomi növelés, memóriafoglalás és eredményellenőrzés

* Atomi növelés a globális memóriában: A kernelen belül meghívja a cuda.atomic.add(bins, value, 1) függvényt, amellyel a bins tömb value-adik elemének értékét biztonságosan, adatverseny (race condition) nélkül növeli meg eggyel.
* Adatok átmásolása a GPU-ra (cuda.to_device): Mivel a kernel csak a GPU memóriájában lévő adatokat éri el, a host oldali bemeneti tömböt a d_array = cuda.to_device(array) utasítással másolja át a device memóriába. Ez a függvény a CUDA C-ből ismert cudaMalloc és cudaMemcpy műveleteket egyesíti egyetlen lépésben.
* Kimeneti tömb előkészítése (d_bins): A nullákkal feltöltött host oldali számlálótömböt (amelyet a CPU-s referenciaeredménytől való megkülönböztetés érdekében bins_ref-re nevez át) szintén átmásolja a GPU memóriájába d_bins = cuda.to_device(bins) paranccsal. Megjegyzi, hogy Numba alatt a cuda.device_array_like vagy a zeros_like segítségével közvetlenül a GPU-n is inicializálható lenne nullákkal a tömb, de a példa egyszerűsége miatt most másolást alkalmaz.
* Kernel indítása és hibakezelés: Meghívja a histogram_kernel függvényt kezdetben 1 blokkal és N szállal ([1, N]), átadva neki a két GPU-oldali (d_) tömböt, miközben a hívást hibakezelő blokkba helyezi az esetleges futásidejű hibák elkapására.
* Eredmények visszamásolása (copy_to_host()): A GPU-n kiszámolt hisztogramtömböt a h_bins = d_bins.copy_to_host() metódussal másolja vissza a host oldali memóriába.
* Ellenőrzés és validáció: Egymás mellett kiíratja a szekvenciális referencia (bins_ref) és a GPU-s kernel (h_bins) eredményét, amelyek pontosan megegyeznek. Ezzel összeállt az alapvető, globális memóriát és atomi műveleteket használó CUDA hisztogram-implementáció váza.

### Vizualizáció, skálázás és profilozás

* Hisztogram megjelenítése (matplotlib): Kihasználva a Python környezetet, egy plt.bar oszlopdiagramon ábrázolja a kiszámolt vödörértékeket (bins), vizuálisan is ellenőrizve az eloszlást.
* Skálázás több blokkra (grid és block méretezés): Mivel egyetlen szálblokk legfeljebb 1024 szálat kezelhet, a nagyobb bemeneti tömbök feldolgozásához bevezet egy konfigurálható blokkméretet, majd a szükséges blokkok számát (grid size) dinamikusan számítja ki a np.ceil(N / block) felső egészrész függvénnyel.
* Kimenet letisztítása és elemszám növelése: Hogy nagyobb adathalmazokon is tesztelhessen, kiveszi a bemeneti tömb teljes kiíratását, és növelni kezdi az N elemszámot.
* A 1024-es szálkorlát és a kernelhívás javítása: Amikor 2000-re állítja az elemszámot, a program hibát dob, mert a kernelindításnál még a korábbi [1, N] konfiguráció maradt bent, így egyetlen blokkban próbált 2000 szálat elindítani – túllépve a hardveres 1024 szál/blokk limitet. Egy hallgató jelzésére a kernelindítást átírja a dinamikusan kiszámolt [grid, block] paraméterezésre, amivel a program már 2000 elemre is hibátlanul lefut, és közel egyenletes (uniform) eloszlást mutat a diagramon.
* Hallgatói visszajelzés és a kód konszolidálása: Miután megerősíti, hogy a kódot követő hallgatóknál is hibátlanul lefutott a program, a különálló cellákban lévő kódrészleteket egyetlen egységes kódblokkba vonja össze, hogy átláthatóbbá tegye a későbbi shared memory-s átalakítást.
* Exportálás fájlba (%%writefile) és profilozás előkészítése: A teljes kódot a Google Colab %%writefile histogram.py mágikus parancsával egy különálló Python-fájlba menti ki, majd elkezdi előkészíteni a parancssori profilozó eszköz (nvprof) futtatását a kernel végrehajtási idejének pontos megméréséhez.
## II. Teljesítménymérés, optimalizált hisztogram és redukció

### Futtatókörnyezet és alapmérések (nvprof)

* Futtatókörnyezet és nvprof helyreállítása: A Google Colab 2026. október eleji környezetfrissítése miatt az nvprof nem működött, ezért az oktató visszaváltott a régebbi, 2026.07-es futtatókörnyezetre, ahol az nvprof továbbra is elérhető a kernel futási idejének méréséhez.
* Alapmérések (Baseline) indítása: A hisztogram kernel futási idejének skálázódását kezdi el mérni növekvő elemszám mellett, fix 1024-es blokkmérettel:
   * 1 blokk (N=1024): A kernel futási ideje 4,7 mikroszekundum.
   * 2 blokk (N=2048): A futási idő nem változik érdemben az egyblokkos esethez képest.
* Skálázódási mérések folytatása:
   * 2 blokk (N=2048): A futási idő változatlan marad az egyblokkos méréshez képest, mivel még csak 2 blokk fut párhuzamosan.
   * 4 blokk (N=4096): Megjelenik egy enyhe emelkedés a kernel futási idejében a növekvő globális memória- és atomi művelet-terhelés miatt.
* Adatgenerálás optimalizálása a mérésekhez: A mérési folyamat felgyorsítása érdekében az oktató előre kigenerálja a tesztadatokat, hogy a nagyobb elemszámú futtatásokat gyorsabban tudja végigmérni az nvprof segítségével. (A szakasz utolsó percében csendben futtatja és rögzíti a különböző méretekhez tartozó mérési eredményeket.)

### A shared memory alapú hisztogram tervezése és implementációja

* Baseline mérési sorozat lezárása: Az oktató befejezi a különböző bemeneti adatméretekhez tartozó futási idők (mikroszekundumban mért értékek) rögzítését. Bár az alapváltozat is tizenpár mikroszekundum körüli értékeket produkál, a skálázódás javítása érdekében áttér az optimalizált megoldásra.
* Shared memory alapú hisztogram koncepciója:
   * A shared memory a blokkon belül egy gyors, programozott gyorsítótárként (cache-ként) működik.
   * Kétlépcsős megközelítés: Először minden blokk a saját shared memory területén épít fel egy különálló, kis lokális hisztogramot, majd a végén ezeket a részeredményeket egyesítik (merge-elik) a globális memóriában tárolt nagy hisztogrammá.
* A shared memory alapú hisztogram kernel felépítése: Az oktató elkezdi megírni a histogram_shared_kernel függvényt. A globális szálindex kiszámítása változatlan marad az alapváltozathoz képest.
* Shared memory tömb deklarálása: Létrehoz egy bins_local nevű tömböt a cuda.shared.array hívással. Először még statikusan adja meg a méretét (5 elemre, ami a hisztogram kosarak / binek számának felel meg), de megjegyzi, hogy később ezt dinamikus foglalásra fogják átírni.
* Lokális buffer inicializálásának előkészítése: Mivel a shared memory tartalma induláskor nem garantáltan nulla, elkezdi megírni a nullázó logikát: csak azokat a szálakat engedi írni a tömbbe, amelyek beleesnek a kosarak tartományába (0–4 indexek), hogy elkerülje a tömbön kívüli címzést (out-of-bounds hozzáférést).
* Shared memory buffer kinullázása: A lokális hisztogram tömb (bins_local, amely az 5 kosarat tárolja) első öt elemét az első öt szál nullára állítja. A határérték-ellenőrzés (if feltétel) azért elengedhetetlen, hogy a nagyobb indexű szálak ne címezzék túl a shared memory puffert.
* A cuda.syncthreads() szinkronizációs barrier szerepe: A syncthreads() egy blokkszintű szinkronizációs pont, amely megállítja a szálakat addig, amíg a blokk összes szála el nem éri ezt a sort.
* Miért kötelező a nullázás utáni szinkronizáció?: Standard CUDA-ban (és biztosra menve Numba alatt is) a shared memory nem inicializáltan, véletlenszerű szeméttel kerül lefoglalásra. Ha elmaradna a barrier, a többi szál már azelőtt elkezdené növelni a kosarak értékeit, hogy az első öt szál befejezte volna a nullázást – ez race condition-höz (versenyhelyzethez) vezetne, és a késleltetett nullázás felülírná a már megszámolt találatokat.
* Lokális hisztogram építése shared memoryban: A nullázás és az első syncthreads() barrier után a blokk szálai cuda.atomic.add művelettel a gyors, blokkszintű bins_local tömbben számolják össze a saját elemeiket a globális memória helyett.
* Részösszegek visszaírása (merge) a globális memóriába: A blokk szintjén elkészült lokális hisztogramok értékeit a végén össze kell egyesíteni a globális bins tömbben. Ehhez az első néhány szál egy újabb cuda.atomic.add hívással hozzáadja a bins_local adott kosarának értékét a globális bins megfelelő eleméhez.
* Tipikus indexelési hiba a kódban: Az oktató jelzi, hogy a megírt kódban két hiba is maradt, amelyek közül az elsőt kezdi elemezni: a shared memory inicializálásánál és visszaírásánál rossz indexet használt.

### Indexelési hibák, barrier és dinamikus foglalás

* Globális vs. blokkon belüli indexelés hibájának javítása: A shared memory tömb (bins_local) inicializálásánál és visszaírásánál korábban a globális szálindexet (idx, azaz cuda.grid(1)) használta. Emiatt csak a 0. blokk első öt szála nullázta ki a saját shared memory pufferét, míg a magasabb sorszámú blokkokban (ahol idx >= 5) a shared memory teljesen inicializálatlanul maradt.
* A megoldás – cuda.threadIdx.x használata: Mivel a shared memory blokkszintű erőforrás, a tömb nullázásakor és a globális memóriába történő visszaírásakor a blokkon belüli lokális szálindexet (cuda.threadIdx.x) kell vizsgálni és indexként használni. Ezzel minden blokkban az adott blokk első öt szála végzi el a műveletet.
* Kosarak számának általánosítása és a második szinkronizációs pont: Az oktató lecseréli a fixen beégetett 5-ös értéket a len(bins) kifejezésre, hogy tetszőleges kosárszámmal működjön a kernel. Ezt követően egy hallgatói észrevétel nyomán pótolja a második hibát: a globális memóriába történő visszaírás elé is kötelező egy cuda.syncthreads() hívás. Enélkül az első néhány szál már azelőtt kiírná a bins_local tartalmát a globális memóriába, mielőtt a blokk többi szála befejezte volna a saját elemeinek összeszámolását.
* Tesztelés és dinamikus shared memory foglalás: A histogram_shared_kernel első futtatása helyes eredményt ad. Ezután az oktató megszünteti a kernelen belüli fix méretmegadást: a cuda.shared.array méretét 0-ra állítja, és a kernel indításakor (konfigurációs paraméterként a stream mellett) adja át a dinamikusan foglalt shared memory bájtban mért méretét.

### Teljesítménymérés és a hisztogram hangolása

* Dinamikus shared memory változat ellenőrzése: A dinamikus shared memory foglalással módosított histogram_shared_kernel lefuttatva szintén hibátlan eredményt ad.
* Teljesítménymérés előkészítése nvprof segítségével: Az oktató előkészíti a mérési szkriptet a különböző bemeneti adatméretek (pl. 8192-től felfelé) vizsgálatához. Előzetes várakozása szerint kis adatméreteknél a globális és a shared memorys változat futási ideje közel azonos lesz, nagyobb tömbméreteknél viszont a shared memorys megoldás érezhetően jobban fog skálázódni az alacsonyabb atomi műveleti torlódás miatt.
* Mérési szkript futtatása és kiértékelése: Az oktató lefuttatja a méréseket a nagyobb elemszámokra is, és diagramon hasonlítja össze a két megoldást.
* A shared memorys hisztogram teljesítményelőnye:
   * Kis bemeneti tömbméreteknél a globális memóriás és a shared memorys kernel futási ideje közel azonos tartományból indul.
   * Ahogy nő az elemszám, a shared memorys változat futási ideje szinte végig konstans marad (nem emelkedik meg úgy, mint a tiszta globális memóriás verzióé), mivel az atomi összeadások túlnyomó része a gyors on-chip shared memoryban zajlik le, így elkerülhető a globális memórián belüli atomi versengés (contention).
* Hisztogram lezárása és hangolási paraméterek: A shared memorys változat érezhető sebességnövekedést hoz. Az oktató kiemeli, hogy a blokkméret és a kosarak számának (range) változtatásával tovább kísérletezhetünk: minél nagyobb a blokkméret és minél kisebb a kosárszám (vagyis minél nagyobb az ütközési esély egy blokkon belül), annál látványosabb a shared memory előnye.
* Áttérés a kollektív műveletekre és a redukcióra:
   * Kollektív művelet (collective operation): A párhuzamos programozásban olyan művelet, amelyet a szálak (vagy egy adott részhalmazuk) egyszerre, egymással együttműködve hajtanak végre egy közös eredmény előállításához (ilyen például az MPI-ban a scatter, gather vagy maga a reduction).
   * Redukció lényege: Egy teljes adatsor (tömb) összes elemét egyetlen skalár értékké vonja össze valamilyen asszociatív operátor (például összegzés, minimum- vagy maximumkeresés) mentén.

### Kollektív műveletek és párhuzamos redukció

* Redukció mint kollektív művelet: A redukció során minden szál részt vesz az adatok feldolgozásában és egymás közötti cseréjében, hogy egy teljes adatsort egyetlen közös változóba sűrítsenek össze (tipikus példái a sorösszegzés, valamint a minimum- vagy maximumkeresés).
* Szekvenciális vs. naiv párhuzamos megközelítés:
   * Szekvenciális esetben: Egy egyszerű for ciklussal végigjárható a tömb, ami egy elemi programozási tétel.
   * Párhuzamos esetben: Nem magától értetődő a megvalósítás, mert minden szál részeredményét hozzá kell adni egy közös végeredményhez. Ha a hisztogramnál látott mintát követve egyszerűen kijelölnénk egyetlen globális sum változót, és minden szál erre hajtana végre atomicAdd műveletet, az a tömeges atomi ütközések miatt teljesen szekvencializálná a végrehajtást (minden szál sorban állna a memóriacímnél), ami rendkívül lassú és hatékonytalan lenne.
* Miért rossz az egyszálas GPU-s összegzés?: Ha a naiv megoldásként csak egyetlen blokkot és egyetlen szálat indítanánk el, amely for ciklusban számolja ki az összeget, a GPU számítási kapacitásának döntő része tétlenül állna (~0,1%-os kihasználtság mellett). Ráadásul a GPU magjai nem alacsony késleltetésű (low-latency) egyszálas végrehajtásra, hanem nagy áteresztőképességű (high-throughput), tömegesen párhuzamos feladatokra vannak optimalizálva.
* A fastruktúrás (bináris fa alapú) párhuzamos redukció elve: A hatékony párhuzamosításhoz lokális részösszegeket képzünk egy redukciós fa mentén:
   * 1. lépés: Szomszédos elempárokat adunk össze párhuzamosan, így az aktív elemek száma megfeleződik (minden második elembe kerül egy részösszeg).
   * 2. lépés: Az így kapott részösszegeket ismét páronként összevonjuk a következő szinten.
* A redukciós fa befejezése és a naiv változat korlátai: A páronkénti összevonás addig ismétlődik a fa szintjein felfelé haladva, amíg a legfelső szinten már csak két elem marad, amelyek összegzésével megkapjuk a végeredményt. Ez a kezdeti, atomi műveletekre épülő fa a legnaivabb és legkevésbé hatékony megközelítés, amelyre a továbbiakban optimalizációkat fognak építeni.
* Miért van szükség egyedi redukciós kernelekre?: A párhuzamos redukcióra számos különböző optimalizációs stratégia létezik. A CUDA nyílt architektúrája lehetővé teszi (és gyakran meg is követeli, például többdimenziós adatok esetén), hogy a fejlesztő saját, a konkrét problémára szabott redukciós algoritmust írjon.
* Beépített megoldások vs. saját implementáció: Bár ma már léteznek magasabb szintű, beépített CUDA/Numba eszközök, amelyek megkönnyítik a redukciót, az alapok megértése érdekében először kézzel fogják implementálni a saját redukciós algoritmusukat.

### Kernel fusion és hierarchikus redukció

* Teljes rendszer-szintű optimalizálás (Kernel Fusion / Monolitikus megközelítés): A GPU-s számítások akkor igazán hatékonyak, ha nemcsak különálló, előre elkészített könyvtári építőkockákat hívunk meg egymás után (amelyek között drága globális memória-átvitelek zajlanak), hanem a teljes algoritmust egyetlen nagy egységként, a hardveres architektúrához igazítva optimalizáljuk.
* Hardvertudatos párhuzamos programozás (Bill Dally előadására hivatkozva): Az oktató megemlíti a CUDA egyik szellemi atyjának, Bill Dallynek az előadását (amelyet a Moodle-be is belinkel): a valóban hatékony GPU-programozás ott kezdődik, amikor a fejlesztő ismeri a hardveres korlátokat (memóriahierarchia, sávszélesség, végrehajtási modell), és ezek köré tervezi meg a saját egyedi algoritmusát.
* Hierarchikus redukció szükségessége: A globális memóriában végzett közvetlen atomi összeadások helyett hierarchikus felépítést kell alkalmazni: először blokkokon belüli részösszegeket számolunk, majd ezeket a részeredményeket vonjuk össze egy végső értékké.
* A két fő tervezési kérdés:
   1. Hogyan valósítjuk meg a blokkon belüli redukciót, és hova mentjük a részeredményeket?
   2. Hogyan redukáljuk össze a különböző blokkok által előállított részeredményeket?
* Miért nem elég egyetlen kernelhívás a teljes tömbre?: A redukciós fa minden egyes szintjére lépés előtt garantálni kell, hogy az előző szint összes összeadása befejeződött, ami szinkronizációt követel meg. Mivel a CUDA a syncthreads() segítségével csak egyetlen blokkon belül tud szálakat szinkronizálni (különböző blokkok szálai között nincs közvetlen barrier), a blokkok közötti részeredmények összevonásához globális szintű szinkronizációs mechanizmusra van szükség.
* Miért nincs globális szinkronizáció a CUDA blokkok között?: A CUDA blokkoknak egymástól függetlenül, tetszőleges sorrendben ütemezhetőknek kell lenniük a hardveren (hogy a program skálázódjon különböző SM-számú GPU-kon). Emiatt nem feltételezhető blokkok közötti végrehajtási sorrend, és nincs beépített globális barrier sem.
* Kernelhívások mint globális szinkronizációs pontok: A blokkok részeredményeinek biztonságos összevonásához egymást követő kernelhívásokat használunk szinkronizációs mechanizmusként: egy adott kernel biztosan befejezi a futását az összes blokkon, mielőtt a következő elindulna, így az első kernel lefutása garantálja, hogy a következő szintű redukció már a kész részeredményeken dolgozik.
* Áttérés a szekvenciális címzésű (felező / stride-alapú) redukciós fára: A gyakorlatban nem az elsőként bemutatott (MPI-ban jól működő, szomszédos elemeket összeadó) redukciós fát használják GPU-n, hanem egy olyan struktúrát, amely a blokk első felét és második felét párosítja össze.

### Szekvenciális címzés és stride-alapú redukció

* Szekvenciális címzés (Sequential Addressing) és a warp divergencia elkerülése:
   * A szomszédos elemek párosítása helyett a blokk első és második felét párosítjuk össze.
   * Miért előnyös? Ha szomszédos (páros/páratlan) szálak hajtanak végre elágazást (if/else), a 32 szálas warpon belül warp divergencia (warp stalling) lép fel, és a végrehajtás szekvencializálódik. Ha viszont az aktív szálak egybefüggő blokkban (az alsó félben) helyezkednek el, akkor az egész warpok együtt dolgoznak vagy együtt állnak le, így elkerülhető a warpon belüli széttöredezés.
* Atomi műveletek kiváltása közvetlen memóriafeldolgozással: A szálak atomi összeadás helyett közvetlenül beolvassák a saját elemüket és a párjuk értékét, összeadják, majd eltárolják a saját helyükön.
* Kezdőállapot és átváltás Python/Numba implementációra: Minden elemre elindítunk egy szálat a blokkon belül (az oktató itt egy rövid C++ kitérő után visszatér a Python/Numba alapú algoritmus magyarázatához).
* A stride változó és a felező algoritmus működése:
   * A kernelben a stride kezdeti értéke minden szál számára a blokkszélesség fele (blockDim.x // 2).
   * Ennek segítségével a blokk alsó feléhez tartozó szálak (threadIdx.x < stride) a tőlük stride távolságra (a blokk felső felében) lévő párjukat olvassák be és adják hozzá a saját elemükhöz.
* Iteráció a redukciós fa szintjein (while ciklus):
   * Amíg stride > 0, a ciklus minden egyes lépése a redukciós fa egy-egy újabb szintjének felel meg.
   * Minden iterációban az alsó fél aktív szálai elvégzik az összeadást, a stride értéke megfeleződik (stride //= 2), majd egy kötelező cuda.syncthreads() hívás következik, hogy a következő fa-szint csak a teljes előző szint befejezése után induljon el.
* Blokkszintű részösszeg kiírása: A ciklus végén (amikor az összes elem összeadódott a blokk 0. pozíciójába) a 0. szál kiírja a blokk részösszegét a kimeneti tömb blokkindexnek (blockIdx.x) megfelelő elemébe, amelyből egy második redukciós lépéssel kapható meg a teljes végeredmény.

### Globális memóriás redukciós kernel és tesztelés

* Áttérés a gyakorlati kódolásra (Numba CUDA): Mivel ennek a diáknak nem készült előre külön Pythonos verziója, az oktató élőben kezdi el implementálni a párhuzamos redukciós kernelt Pythonban.
* Új kódblokk és tesztkörnyezet előkészítése: Létrehoz egy új kódcellát, átemeli a szükséges alapváltozókat a korábbi hisztogramos példából, majd egész számokkal (int) és kezdetben egy kisméretű, 16 elemű tömbbel készíti elő a tesztelést, és elkezdi kézzel begépelni a redukciós kernel függvényt.
* A redukciós kernel (reduce_kernel) paraméterei és kezdeti változói: A kernel bemenetként egy bemeneti tömböt (array_in) és egy kimeneti tömböt (array_out) vár. A függvény elején meghatározza a szál globális indexét (cuda.grid(1)), majd beállítja a kezdeti lépésközt (stride = cuda.blockDim.x // 2).
* Egész osztás (//) fontossága Pythonban: Az oktató felhívja a figyelmet arra, hogy mindenképpen egész osztást (//) kell használni a sima osztás (/) helyett, különben a Python lebegőpontos számot (float) állít elő, ami miatt a ciklus végén a stride nem érné el pontosan a nullát, és végtelen ciklusba futna a kernel.
* A while ciklus belseje: Amíg stride > 0, a blokk alsó feléhez tartozó szálak (cuda.threadIdx.x < stride) hozzáadják a saját elemükhöz a tőlük stride távolságra lévő elem értékét (array_in[idx] += array_in[idx + stride]), majd megfelezik a stride értékét (stride //= 2).
* Szinkronizáció a cikluson belül és az algoritmus korlátai:
   * A while ciklus minden iterációjának végén kötelező egy cuda.syncthreads() hívás, hogy a következő fa-szint csak a teljes előző szint kiszámítása után induljon el.
   * Az oktató megjegyzi, hogy ez az egyszerűsített, bemutató jellegű implementáció kettőhatvány méretű tömbökre működik tisztán; páratlan vagy nem kettőhatvány elemszám esetén külön peremfeltétel-kezelésre lenne szükség, különben egyes elemek kimaradnának a redukciós fából.
* A blokkszintű részösszeg kiírása: Miután a while ciklus véget ér, a blokk összes elemének összege a blokk első pozíciójában gyűlik össze. Ezt a részösszeget blokkonként egyetlen szál – a 0. lokális szál (cuda.threadIdx.x == 0) – írja ki a kimeneti tömb adott blokkhoz tartozó helyére (array_out[cuda.blockIdx.x] = array_in[idx]).
* Globális memóriás implementáció megjegyzése: Az oktató felhívja a figyelmet arra, hogy ebben az első, alapváltozatban minden olvasás, összeadás és írás közvetlenül a globális memóriában zajlik (array_in tömbön), de a következő lépésben ezt is ki fogják váltani gyors shared memory használatával.
* Host-oldali előkészítés és adatmásolás:
   * A bemeneti tömböt átmásolja a GPU eszközmemóriájába (cuda.to_device).
   * Előkészít egy block_sum nevű kimeneti tömböt, amely a blokkszintű részösszegek tárolására fog szolgálni.
* Grid- és blokkméretek, valamint a részösszeg-tömb lefoglalása:
   * Az oktató beállítja a blokkméretet és a gridméretet (a bemeneti elemszám alapján, kisebb tesztméreteknél figyelve arra, hogy a blokkméret ne lépje túl az elemszámot).
   * Lefoglalja a GPU-n a d_block_sum tömböt (cuda.device_array), amelynek hossza megegyezik a blokkok számával (grid), mivel minden blokk egyetlen részösszeget állít elő.
* A reduce_kernel első elindítása: Meghívja a reduce_kernel[grid, block](d_array, d_block_sum) kernelt, amely elvégzi a blokkon belüli redukciót, és a blokkok részeredményeit a d_block_sum tömbbe írja.
* Eredmények visszamásolása a hostra és futtatókörnyezet ellenőrzése: Az oktató visszamásolja a d_block_sum tömb tartalmát a CPU (host) memóriába (copy_to_host()). Közben észreveszi, hogy az inaktivitás miatt a Google Colab újracsatlakozott, de ellenőrzi, hogy továbbra is a megfelelő, nvprof-ot támogató környezeten fut-e.
* Validáció NumPy referenciaimplementációval: A GPU által kiszámolt részösszeget összehasonlítja a CPU-s NumPy sum függvény által adott referenciaértékkel.
* Első tesztfutás eredménye (1 blokk, 16 elem): Az egyblokkos tesztesetnél a kernel első futásra hibátlanul lefut, és a GPU-s összeg pontosan megegyezik a NumPy referenciaértékkel.

### Kétlépcsős redukció és ellenőrzés

* Többblokkos tesztelés (32 elem, 2 blokk): Az oktató növeli a tömb méretét 32 elemre (16-os blokkmérettel, így 2 blokk fut párhuzamosan). Az első kernelhívás után a d_block_sum tömb két részösszeget (31 és 31) tartalmaz, amelyek összege (62) megegyezik a NumPy referenciaértékkel.
* A kétlépcsős redukció (blokkszintű + globális redukció):
   * Mivel több blokk esetén az eredmény még egy több elemű részeredmény-tömbben van szétszórva, ezeket is össze kell vonni.
   * Megoldás: Ugyanazt a reduce_kernel függvényt másodszor is meghívja, ezúttal 1 blokkal (grid = 1), bemenetként a korábban előállított d_block_sum részösszeg-tömböt átadva, a végeredményt pedig egy külön kimeneti változóba (result) gyűjtve.
* A második redukciós hívás befejezése és validálása: Az oktató lefoglalja az egyelemű d_result kimeneti tömböt (a C++ CUDA pointeres szemléletet idéző módon 1 elemű device ndarray-ként kezelve), majd elindítja a második kernelhívást (reduce_kernel[1, grid](d_block_sum, d_result)). Egy apró szintaktikai hiba javítása után a végeredmény (74) sikeresen előáll és megegyezik a NumPy referenciaértékkel.
* In-place (helyben történő) redukció működése: Az oktató felhívja a figyelmet arra, hogy a d_block_sum tömb 0. eleme is felülíródott a végeredménnyel (74). Ennek oka, hogy a reduce_kernel a bemeneti tömb első elemében gyűjti össze az összeget – így a gyakorlatban nem is feltétlenül szükséges külön result tömböt foglalni, hanem egyetlen munkaterületen (minimális memóriaallokációval) helyben is elvégezhető a végső összevonás.
* Hallgatói kérdések és tempóellenőrzés: Az oktató megáll egy rövid szünetre, hogy megkérdezze, van-e kérdés az imént megírt kétlépcsős redukciós implementációval kapcsolatban, illetve hogyan haladnak a hallgatók a kód élőben történő másolásával és futtatásával.
* Visszajelzés a chaten a tempóról: Az egyik hallgató a chaten jelzi, hogy kissé gyors volt a diktálás, és a program második felénél (a kernelhívásoknál és a boilerplate kódnál) elakadt. (Ez a kétperces szakasz teljes egészében a szünetről és a hallgatói egyeztetésről szól, új szakmai anyag nem hangzik el benne.)
* Visszalépés a kód nézetbe a hallgatói kérésre: Miután kiderül, hogy a hallgató a kernelhívásoknál és a keretkódnál (boilerplate) akadt el, az oktató visszagörget a kód alsó felére, és láthatóan hagyja a képernyőn, hogy a hallgató be tudja fejezni a másolást.
* A globális memóriás redukció szűk keresztmetszete: Amíg a hallgató másol, az oktató folytatja az elméleti magyarázatot: az előző while ciklusban minden iterációban közvetlenül a lassú globális memóriából olvastunk, ott végeztük el az összeadást, oda írtunk vissza, majd syncthreads()-szel szinkronizáltunk. Ez a ismétlődő globális memóriahozzáférés jelentősen lelassítja a programot, ezért a következő lépésben ezt fogják kiváltani.

### Shared memory alapú redukció

* Shared memory bevezetése a redukcióba: A lassú, ismétlődő globális memória-hozzáférések (off-chip memory round-tripek) kiváltására minden blokk egy saját shared memory puffert kap. A blokkon belüli részösszeg-számítás összes lépése ezen a gyors, chipen belüli gyorsítótáron belül zajlik le, és csak a legvégén, a blokk kész részösszegét írjuk ki a globális memóriába.
* A shared memorys redukciós kernel felépítése:
   * A puffer lefoglalása a hisztogramos példához hasonlóan dinamikusan történik.
   * A legfőbb különbség a hisztogramhoz képest az inicializálásban rejlik: itt nullázás helyett a kernel elején minden szál bemásolja a saját bemeneti elemét a globális memóriából a shared memory puffer megfelelő helyére, majd ezt egy syncthreads() szinkronizációs pont követi.
* A shared memorys redukciós folyamat lezárása és C++ kitekintés: Miután minden szál betöltötte a saját bemeneti elemét a globális memóriából a shared memory pufferbe, kötelező egy syncthreads() szinkronizációs pont, mielőtt elindul a redukciós fa. Az oktató megemlíti, hogy a Moodle-re feltöltött diasorban a C++-os kódok is benne maradnak referenciaként azok számára, akik esetleg C++-ban szeretnék elkészíteni a féléves beadandót.
* Áttérés a shared memorys kernel (reduce_shared_kernel) élő implementációjára: Miután egyeztet a hallgatókkal, hogy rendben van-e az előző kód másolása, az oktató lemásolja a korábbi redukciós kernelt reduce_shared_kernel néven, és elkezdi átírni:
   * Deklarál egy dinamikus méretű, 32 bites egészeket (int32) tároló shared memory tömböt (cuda.shared.array(0, dtype=numba.int32)).
* A shared memory inicializálása és a redukciós ciklus átírása:
   * A kernel elején minden szál betölti a saját bemeneti elemét a globális memóriából a lokális shared memory tömb megfelelő pozíciójára (shared[cuda.threadIdx.x] = array_in[idx]), majd egy cuda.syncthreads() hívás biztosítja, hogy az összes adat a gyorsítótárban legyen, mielőtt a számítás elkezdődik.
   * A while ciklus belsejében az összeadás már nem a globális array_in tömbön, hanem a shared memory pufferen történik. Mivel a ciklusban már eleve benne van a syncthreads(), nincs szükség további extra szinkronizációs pontokra.
* A blokkszintű részeredmény visszaírása és egy indexelési hiba felfedezése:
   * A ciklus végén a 0. szál kiírja a blokk részösszegét a shared memory tömb elejéről a globális kimeneti tömbbe.
   * Az oktató ekkor észreveszi, hogy a referencia-diasor kódjában egy indexelési hiba maradt (idx globális indexet használt a cuda.threadIdx.x lokális index vagy a 0 helyett a kiolvasásnál), amelyet rögtön javít is a kódban és a jegyzetben.

### Dinamikus foglalás és hibakeresés

* Dinamikus shared memory méret megadása a kernelhíváskor: Mivel a kernelben dinamikus shared memory foglalást (0 mérettel) állítottak be, a kernel meghívásakor a konfigurációs zárójelben kötelező megadni a lefoglalandó memóriaterület méretét bájtokban (a harmadik stream paraméter utáni negyedik argumentumként).
* Bájtméret kiszámítása mindkét redukciós lépéshez:
   * Mivel int32 típusú (4 bájtos) elemekkel dolgoznak, a lefoglalandó méret a szálak száma szorozva 4 bájttal (block * 4 az első hívásnál, illetve grid * 4 a második, blokkösszegeket egyesítő hívásnál).
   * Egy hallgatói közbevetés segít időben észrevenni, hogy a második kernelhívásnál is meg kell adni a dinamikus shared memory méretét.
* A futtatás és a hibakeresés kezdete: Az oktató elindítja a programot, de az első futtatáskor még hibás végeredmény születik, így a hallgatókkal közösen elkezdik átnézni a kódot, hogy megtalálják a shared memory indexeléséből adódó hibát.
* Hibakeresés és a copy-paste hiba azonosítása: Az oktató és a hallgató közösen végignézi a reduce_shared_kernel kódját, hogy kiderítsék, miért adott hibás eredményt a futtatás.
* Globális vs. lokális indexelés összekeverése a while ciklusban:
   * A probléma gyökere az volt, hogy a korábbi globális memóriás kernelből történő másolás után a while ciklus belsejében továbbra is a globális szálindexet (idx) használták a shared tömb indexelésére (shared[idx] += shared[idx + stride]), ahelyett, hogy a blokkon belüli lokális szálindexet (cuda.threadIdx.x) használták volna.
   * Emiatt a 0. blokkon túli blokkok szálai túlindexeltek a saját blokkjuk shared memory pufferén (nem létező memóriaterületre hivatkoztak).
* A shared memory indexelési hiba javítása és sikeres tesztfutás: Az oktató kijavítja a while ciklus belsejében maradt globális indexelést lokális szálindexre (cuda.threadIdx.x), és megjegyzi, hogy három helyen is ez a copy-paste hiba bújt meg a referenciaimplementációban. A javítás után a kétlépcsős, shared memoryt használó redukciós kernel hibátlanul lefut, és a végeredmény megegyezik a NumPy referenciaértékkel.
* A diasorok hibáinak összegzése: Az oktató átnézi a prezentáció vonatkozó diáit is, ahol rögzíti, hogy a dinamikus shared memory méretét bájtokban (size * 4) kell megadni a kernelhívásnál.
* További haladó redukciós optimalizációk (Mark Harris webinár): Hivatkozik a Moodle-re feltöltött Optimizing Parallel Reduction in CUDA című NVIDIA prezentációra (Mark Harris, a GPGPU fogalmának egyik megalkotója), amely mélyebb, C++ template-alapú optimalizációs lépéseket (pl. bank konfliktusok elkerülése, első összeadás betöltéskor, warp-szintű unrolling) mutat be azoknak, akiket részletesebben érdekel a téma.

### Haladó optimalizációk és Cooperative Groups

* A Mark Harris prezentáció háttere és a tananyag korlátai: Az oktató megjegyzi, hogy a haladó redukciós optimalizációk mélyen belemennek a C++ template-ekbe és alacsony szintű technikákba, amelyekre a levelezős képzés feleakkora óraszámában nincs idő részletesen kitérni.
* Beépített magas szintű redukciós megoldások (C++ és Python): Korábbi kijelentését pontosítva bemutatja, hogy modern környezetben ma már léteznek beépített eszközök a redukció leegyszerűsítésére:
   * C++ CUDA-ban (Cooperative Groups): A Cooperative Groups absztrakciós réteg segítségével rugalmas szálcsoportok hozhatók létre (akár warp-részekből vagy több warpból is), amelyeken csoportszintű barrier szinkronizáció és hardveresen gyorsított kollektív műveletek (cg::reduce) futtathatók.
   * Python Numbában (@cuda.reduce): A Numba rendelkezik a @cuda.reduce dekorátorral, amely automatizálja a teljes redukciós folyamatot.
* C++ cooperative_groups::reduce működése: A C++ kódpéldán keresztül az oktató bemutatja, hogyan néz ki a modern beépített redukció: a this_thread_block() hívással lekérhető az aktuális blokk objektuma, majd a cg::reduce(block, val, cg::plus<int>()) függvénnyel egyetlen sorban kiszámítható a blokk részösszege. A háttérben ez a függvény hardveres warp-szintű intrinzikus utasításokra (__shfl_sync / shuffle) épül, az összeadást pedig egy típusparaméteres funktor (cg::plus) absztrahálja.
* Numba @cuda.reduce dekorátor működése: Pythonban a Numba még magasabb szintű kényelmi réteget (syntactic sugar) kínál: a @cuda.reduce annotációval ellátott bináris operátorfüggvény közvetlenül hívható akár host-oldali NumPy tömbökre, akár device tömbökre (ekkor az adatmozgatást is automatikusan kezeli), és lambda-függvényes szintaxist is támogat.
* Miért kell ismerni az absztrakciók mögötti működést?: Az oktató elmagyarázza, miért csak az óra legvégén mutatta be a beépített @cuda.reduce dekorátort: ha rögtön ezzel kezdték volna, kimaradtak volna a párhuzamos redukció kulcsfontosságú implementációs részletei (szinkronizáció, hierarchikus felépítés, shared memory).
* Absztrakciós költség vs. csúcsteljesítmény (HPC szemlélet): A nagy teljesítményű számításoknál (High-Performance Computing) minden kényelmi absztrakció teljesítménybeli kompromisszummal (performance cost) járhat. Amikor a cél a maximális sebesség elérése vagy egy összetettebb számítási folyamatba integrált egyedi redukció készítése, a saját, hardverhez igazított kernel megírása gyakran hatékonyabb, mint a kész könyvtári hívások használata.

### Numba @cuda.reduce és az absztrakció költsége

* A @cuda.reduce gyakorlati kipróbálása: Az oktató élőben is bemutatja a Numba beépített redukciós dekorátorát (@cuda.reduce), definiálva egy egyszerű kétváltozós összeadó függvényt (def easy_reduce(a, b): return a + b).
* Helyesség ellenőrzése és gyakorlati felhasználás: A függvényt közvetlenül meghívja a bemeneti tömbre, és a kapott eredmény pontosan megegyezik a korábbi saját kernelek és a NumPy referenciaértékével. Hozzáteszi, hogy gyakorlati feladatoknál, ha egy önálló, különálló tömbösszegzésre van szükség, ez az egyszerűsített megoldás gond nélkül használható.
* Teljesítménymérés és saját kernel vs. beépített megoldás: Az oktató megjegyzi, hogy az idő rövidsége miatt már nem mérik le külön a három megvalósítás (globális, shared memorys, @cuda.reduce) futási idejét, de ajánlja otthoni kísérletezésre különböző blokk- és tömbméretekkel. Kiemeli, hogy a beépített @cuda.reduce önálló redukcióra kényelmes, viszont ha a redukciót egy nagyobb, komplexebb GPU-számítási folyamatba (kernel fusion) szeretnénk beépíteni, akkor saját, optimalizált implementációra van szükség.
* A következő óra témája és az előadás lezárása: Bár maradt még körülbelül negyedóra az órából, a párhuzamos számítási metrikák és Amdahl törvényének tárgyalását már a következő alkalomra hagyják. Miután a hallgatóktól nem érkezik további kérdés, az oktató leállítja a felvételt.

## III. Az első rész vizsgára strukturált összefoglalója

### 1. A Shared Memory helye a GPU architektúrában és a programozási modellben

* Hardveres elhelyezkedés: A shared memory fizikailag az egyes Streaming Multiprocessorokon (SM) belül helyezkedik el, és közös fizikai tárterületen osztozik az L1 Data Cache-sel (pl. NVIDIA A100 SM esetén összesen 192 KB). Míg az L1 cache-t a hardver automatikusan kezeli, a shared memory programozható (egyéni gyorsítótárként működik), és L1 cache sebességű elérést biztosít.
* Programozási modell leképezése: A shared memory egy szálblokkon (thread block) belül létezik – a blokk összes szála tudja írni és olvasni, más blokkok szálai viszont közvetlenül nem érik el.
   * Kivétel (Hopper architektúra / Compute Capability 9.0+): A Thread Block Cluster fogalmával a klusteren belüli szomszédos blokkok megoszthatják egymással a shared memory-t anélkül, hogy ki kellene menniük a globális memóriába.
* Lokálitási elvek (Locality):
   * Időbeli lokalitás (Temporal locality): Gyakran írt/olvasott adatszegmensek SM-hez közel tartása.
   * Térbeli lokalitás (Spatial locality): Egymás melletti adatelemek (pl. mátrixcsempék / tile-ok) egyszeri betöltése globális memóriából a shared memory-ba, hogy elkerüljük az ismétlődő lassú off-chip DRAM hozzáféréseket.
* Explicit szinkronizáció és Data Race: Mivel egy warp (32 szál) párhuzamosan hajtja végre az utasításokat, szinkronizáció nélkül versenyhelyzet (data race) alakul ki (egyik szál felülírja, amit a másik olvasna). Ezt a blokkon belüli explicit szinkronizációval (__syncthreads() / cuda.syncthreads()) kell kezelni.

### 2. Shared Memory foglalás: CUDA C++ vs. Python (Numba CUDA)

| Tulajdonság | CUDA C++ | Python (Numba CUDA) |
| --- | --- | --- |
| Statikus foglalás | __shared__ float buf[SIZE]; a kernelben (fordítási idejű konstans méret) | buf = cuda.shared.array(shape=SIZE, dtype=np.int32) a kernelen belül |
| Dinamikus foglalás | extern __shared__ float buf[]; a kernelben + <<<grid, block, bytes>>> indításkor | buf = cuda.shared.array(shape=0, dtype=np.int32) a kernelben |
| Kernel indítási szintaxis | kernel<<<grid, block, shared_bytes, stream>>>(...) | kernel[grid, block, stream, shared_bytes](...) (stream és byte méret felcserélve!) |

* Fontos Numba sajátosságok:
   * A cuda.shared.array kizárólag a @cuda.jit kernelen belül hívható meg, a host oldalon nem.
   * A Numba a kernelt indításkor PTX köztes kódra fordítja, ezért a statikus foglalásnál nem célszerű kívülről változókat beadni; dinamikus foglalásnál a shape=0 beállítással, híváskor pedig pl. arr.nbytes értékkel adható meg a kívánt bájtméret.

### 3. Atomi műveletek (Atomic Operations) és hardveres korlátok

* Működési elv: Az atomi műveletek hardveresen támogatott, megszakíthatatlan Read-Modify-Write instrukciók. Egyetlen szál kizárólagosan lefoglalja az adott memóriacímet, kiolvassa, módosítja és visszaírja az értéket, megakadályozva a race condition-t.
* Elérhető műveletek:
   * CUDA C++: atomicAdd, atomicSub, atomicExch, atomicMin, atomicMax, atomicInc, atomicDec, atomicCAS (aritmetikai és bitenkénti logikai műveletek).
   * Numba CUDA: cuda.atomic.add(array, index, value), sub, exch, min, max (szintén csak kernelen belül).
* Architekturális fejlődés:
   * Kepler: Hardveres támogatás a globális memórián (off-chip DRAM) belüli atomi műveletekre.
   * Maxwell-től: Hardveres támogatás kiterjesztve a shared memory-n belüli atomi műveletekre is.
* Teljesítménybeli buktató (Warp Stalling): Ha egy warp több szála ugyanazt a memóriacímet próbálja atomi művelettel módosítani, a szálak sorba állnak, ami warp stalling-ot okoz és szekvenciálissá degradálja a párhuzamos végrehajtást. Nagyobb adatok összesítésére a hierarchikus redukció hatékonyabb.

### 4. Hisztogram-számítás: Elmélet és Numba CUDA implementáció

#### Feladatmodell és adatpárhuzamosság

* Probléma: Egy N elemű, nem negatív egészeket (0 .. range-1) tartalmazó bemeneti tömb elemeinek gyakorisági eloszlását számoljuk ki egy bins számlálótömbben (bins[array[i]] += 1). Folytonos értékek esetén előzetes vödrözés (binning) szükséges.
* Párhuzamosítási stratégia: Klasszikus adatpárhuzamos feladat: minden bemeneti tömbelemhez egy dedikált GPU-szálat rendelünk (1:1 leképezés). Mivel egy blokkban legfeljebb 1024 szál lehet, a nagyobb tömböket több blokkra osztjuk: grid=⌈N/block⌉.

#### Szekvenciális CPU referencia és Globális memóriás GPU kernel

```python
import numpy as np
from numba import cuda

# 1. Szekvenciális CPU referencia
def histogram_host(array, bins):
   for elem in array:
       bins[elem] += 1

# 2. GPU kernel (globális memóriás atomi művelettel)
@cuda.jit
def histogram_kernel(array, bins):
   # Globális szálindex explicit kiszámítása
   idx = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
   
   # Tömbhatár-ellenőrzés (out-of-bounds védelem)
   if idx < array.size:
       value = array[idx]
       # Atomi növelés a globális memóriában lévő hisztogram tömbben
       cuda.atomic.add(bins, value, 1)

# Host oldali előkészítés és futtatás
N = 2000
val_range = 5
array = np.random.randint(0, val_range, size=N, dtype=np.int32)
bins_ref = np.zeros(val_range, dtype=np.int32)
bins = np.zeros(val_range, dtype=np.int32)

histogram_host(array, bins_ref)

# Adatmásolás Host -> Device (cudaMalloc + cudaMemcpy egyben)
d_array = cuda.to_device(array)
d_bins = cuda.to_device(bins)

# Grid és Block méretezés (max 1024 szál/blokk!)
block = 256
grid = int(np.ceil(N / block))

# Kernel indítás és eredmény visszamásolása Device -> Host
histogram_kernel[grid, block](d_array, d_bins)
h_bins = d_bins.copy_to_host()
```

#### Vizsgatippek a kódhoz:

1. Memóriakezelés: A cuda.to_device() a C-s cudaMalloc és cudaMemcpy(..., HostToDevice) műveleteket egyesíti, míg a .copy_to_host() visszahozza az eredményt a RAM-ba.
2. Túlindexelés elleni védelem: A np.ceil(N / block) miatt az utolsó blokkban felesleges szálak is elindulnak, ezért az if idx < array.size: feltétel kötelező.
3. Következő optimalizációs lépés: A globális memóriás cuda.atomic.add sok szál esetén szűk keresztmetszetet okoz; a megoldás a privatizáció, ahol minden blokk a saját gyors shared memory-jában vezet egy lokális rész-hisztogramot, és csak a blokk végén (szinkronizáció után) adja hozzá az eredményt atomi művelettel a globális d_bins tömbhöz.

## IV. A második rész vizsgára strukturált összefoglalója

Forrás: GPU202627 class4 2 Fő témakörök: nvprof mérési környezet, Shared Memory alapú hisztogram, párhuzamos redukciós stratégiák, kétlépcsős redukció (globális és shared memory), valamint magas szintű redukciós absztrakciók (Cooperative Groups, @cuda.reduce).

### 1. Teljesítménymérés és Shared Memory alapú hisztogram

#### Környezet és nvprof mérés

* A 2026 októberi Google Colab futtatókörnyezet-frissítés miatt az nvprof alapértelmezetten nem működik; a mérésekhez vissza kell állítani a 2026.07-es runtime verziót.
* Globális memóriás hisztogram szűk keresztmetszete: Nagyobb adatméretek és kevés bin (pl. range = 5) esetén rengeteg szál próbálja ugyanazokat a globális memóriacímeket frissíteni atomicAdd művelettel. Ez szerializálja a memória-hozzáféréseket és rontja a futásidőt.

#### Shared Memory optimalizáció elve

A shared memory a blokkon belüli szálak által közösen elérhető, programozható on-chip gyorsítótár. A globális versengés csökkentésére privatizációt (lokális rész-hisztogramokat) alkalmazunk:
1. Deklaráció és inicializálás: A shared memory nem nullázódik automatikusan! A blokk első K szála (cuda.threadIdx.x < len(bins)) nullára állítja a blokk lokális hisztogramját, majd kötelező egy cuda.syncthreads() barrier, hogy elkerüljük a versenyhelyzetet (race condition).
2. Lokális akkumuláció: Minden szál a gyors shared memory pufferben hajtja végre az atomicAdd műveletet.
3. Szinkronizáció és globális egyesítés (merge): Egy második cuda.syncthreads() után a blokk első K szála hozzáadja a lokális bin értékeket a globális tömbhöz (cuda.atomic.add(bins, tid, bins_local[tid])).
Kritikus buktató (Indexelés): A shared memory tömböt mindig lokális szálindexszel (cuda.threadIdx.x) kell indexelni, soha nem globális indexszel (cuda.grid(1)), különben az 1. és későbbi blokkok túlcímeznek a pufferen, vagy inicializálatlanul hagyják azt!

#### Dinamikus Shared Memory Numba CUDA-ban

Ha a bin-ek száma futásidőben változik, a tömb méretét 0-ra állítjuk a kernelben, és híváskor adjuk meg bájtokban:

```python
import numba
from numba import cuda

@cuda.jit
def histogram_shared_kernel(data, bins):
   idx = cuda.grid(1)
   tid = cuda.threadIdx.x

   # Dinamikus shared memory deklaráció (méret = 0, híváskor adjuk meg bájtokban)
   bins_local = cuda.shared.array(0, dtype=numba.int32)

   # 1. Inicializálás lokális indexszel + barrier
   if tid < len(bins):
       bins_local[tid] = 0
   cuda.syncthreads()

   # 2. Lokális hisztogram építése shared memoryban
   if idx < data.size:
       bin_idx = data[idx]
       cuda.atomic.add(bins_local, bin_idx, 1)
   cuda.syncthreads()

   # 3. Lokális eredmények egyesítése a globális memóriába
   if tid < len(bins):
       cuda.atomic.add(bins, tid, bins_local[tid])

# Kernel indítása (3. paraméter: stream=0, 4. paraméter: shared mem méret BÁJTBAN)
# histogram_shared_kernel[grid, block, 0, bins.size * 4](d_data, d_bins)
```

### 2. Párhuzamos redukció elmélete

A redukció egy kollektív művelet, amely egy N elemű tömbből egyetlen skalár értéket állít elő asszociatív bináris operátorral (pl. összegzés, minimum, maximum).

| Megközelítés | Működés | Teljesítmény / Probléma |
| --- | --- | --- |
| 1. Naiv globális atomicAdd | Minden szál egyetlen globális változóhoz adja hozzá az elemét. | Nagyon lassú: a szálak sorba állnak, a végrehajtás szekvenciálissá válik. |
| 2. Egyetlen szál (1 block, 1 thread) | Egyetlen GPU mag for ciklussal összegzi a tömböt. | Használhatatlan: ~0,1%-os GPU kihasználtság; a GPU nem alacsony késleltetésű soros futásra készült. |
| 3. Szomszédos párosítás (Interleaved) | Páros indexű szálak összeadják a szomszédos elemeket (stride = 1, 2, 4...). | Warp divergencia: az if/else elágazás miatt warpon belül szekvencializálódik a végrehajtás. |
| 4. Szekvenciális címzés (Sequential Addressing) | A blokk alsó fele összeadja a felső felét (stride = blockDim // 2 lefelé felezve). | Optimális: aktív szálak egybefüggő blokkban futnak, minimalizálja a warp divergenciát. |

#### Miért kötelező a kétlépcsős (hierarchikus) redukció?

* A redukciós fa minden szintje között szinkronizálni kell, hogy a következő lépés már a kész részeredményekkel dolgozzon.
* A CUDA nem támogat globális, blokkok közötti barriert (cuda.syncthreads() csak egy blokkon belül működik), mivel a blokkok ütemezési sorrendje nem garantált.
* Megoldás: Kernelhívások közötti implicit szinkronizáció használata:
   1. 1. lépés (Blokkszintű redukció): A kernel minden blokk elemeit egyetlen részösszegbe redukálja, és kiírja a d_block_sum[blockIdx.x] tömbbe.
   2. 2. lépés (Globális redukció): Ugyanezt a kernelt 1 blokkal (grid = 1) újra meghívjuk a d_block_sum tömbre, amely előállítja a végső összeget.

### 3. Redukciós kernelek implementációja Numba CUDA-ban

#### A) Globális memóriás kétlépcsős redukció

Minden fa-szinten közvetlenül a globális memóriából olvas és oda ír vissza. (Megjegyzés: ez az alapverzió kettőhatvány elemszámra működik tisztán peremfeltétel-kezelés nélkül).

```python
@cuda.jit
def reduce_kernel(array_in, array_out):
   idx = cuda.grid(1)
   tid = cuda.threadIdx.x
   # KÖTELEZŐ az egész osztás (//), különben float lesz és végtelen ciklusba fut!
   stride = cuda.blockDim.x // 2

   while stride > 0:
       if tid < stride:
           array_in[idx] += array_in[idx + stride]
       stride //= 2
       cuda.syncthreads()

   # A blokk részösszege a blokk első elemében gyűlik össze
   if tid == 0:
       array_out[cuda.blockIdx.x] = array_in[idx]
```

* In-place tulajdonság: Mivel a kernel a bemeneti tömb első elemében gyűjti össze a részösszeget, a második híváskor a d_block_sum[0] elem is felülíródik a végeredménnyel, így minimális munkaterület-allokációval (in-place) is használható.

#### B) Optimalizált Shared Memory redukció

A lassú, ismétlődő globális memória-hozzáférések (off-chip memory round-trips) kiváltására a blokk betölti az adatokat a shared memoryba, ott végzi el a teljes redukciós fát, és csak a végeredményt írja ki a globális memóriába.

```python
@cuda.jit
def reduce_shared_kernel(array_in, array_out):
   idx = cuda.grid(1)
   tid = cuda.threadIdx.x

   # Dinamikus shared memory puffer deklarálása
   shared = cuda.shared.array(0, dtype=numba.int32)

   # 1. Adatok betöltése globális memóriából lokális indexszel
   shared[tid] = array_in[idx]
   cuda.syncthreads()

   # 2. Fa-redukció kizárólag a gyors shared memoryban (lokális indexekkel!)
   stride = cuda.blockDim.x // 2
   while stride > 0:
       if tid < stride:
           shared[tid] += shared[tid + stride]
       stride //= 2
       cuda.syncthreads()

   # 3. Blokk részösszegének kiírása globális memóriába
   if tid == 0:
       array_out[cuda.blockIdx.x] = shared[0]

# Kétlépcsős indítás (int32 = 4 bájt/elem):
# 1. lépés: reduce_shared_kernel[grid, block, 0, block * 4](d_array, d_block_sum)
# 2. lépés: reduce_shared_kernel[1, grid, 0, grid * 4](d_block_sum, d_result)
```

### 4. További optimalizációk és beépített absztrakciók

* Haladó hardveres optimalizációk (Mark Harris – NVIDIA): A saját shared memory kernel tovább gyorsítható olyan technikákkal, mint a bank konfliktusok elkerülése, az első összeadás elvégzése már a globális memóriából történő betöltéskor (feleannyi blokk indítása), valamint az utolsó 32 szál (1 warp) ciklusának kibontása (warp unrolling – szinkronizáció nélkül, mert a warp szálai lockstep-ben futnak).
* C++ Cooperative Groups (cg::reduce): Modern C++ CUDA-ban rugalmas szálcsoportok (blokk, csempe vagy warp-részhalmaz) hozhatók létre. A cg::reduce(block, val, cg::plus<int>()) függvény hardveres warp shuffle (__shfl_sync) utasításokkal hajtja végre a redukciót.
* Python Numba @cuda.reduce: Magas szintű dekorátor, amely egy bináris műveletből automatikusan teljes GPU redukciót generál, kezelve a memóriaallokációt és az adatmozgatást is:

```python
@cuda.reduce
def easy_reduce(a, b):
   return a + b

total = easy_reduce(d_array)
```

* Mikor melyiket használjuk?: Önálló tömbösszegzésre a @cuda.reduce kényelmes és gyors. Azonban minden absztrakciónak van teljesítménybeli ára (abstraction cost), és ha a redukciót egy komplexebb számítási folyamatba (kernel fusion) kell integrálni, a saját shared memory alapú implementáció elengedhetetlen.

# GPU-programozás – 3. előadás

## 1. rész – Shared memory, atomikus műveletek, profilozás és hisztogram

- Előadás: GPU 20251017 class3 1
- Videó: https://www.youtube.com/watch?v=wL6VbMazg1g
- Eredeti jegyzet: https://gemini.google.com/app/ec20e8026427352a

### Shared memory: hardver, programozási modell és lokalitás

* A harmadik alkalom témája: A shared memory (megosztott memória) működésének és használatának áttekintése NVIDIA profilozóeszközök segítségével, valamint két gyakorlati példán – a hisztogram és a redukció kollektív műveletén – keresztül.
* Alapvető kérdések: Mi pontosan a shared memory, hol helyezkedik el a GPU-n, és miért előnyös a használata?
* Hardveres felépítés és elhelyezkedés:
   * A shared memory az L1 data cache szintjén található, on-chip (magán a szilíciumlapkán) helyezkedik el, fizikailag közvetlenül a számítást végző magok közelében.
   * Egy Streaming Multiprocessoron (SM) belül egy közös shared memory terület van, amelyet az adott SM összes magja képes elérni és használni.
   * Mivel L1 cache-szintű memóriáról van szó, az elérési ideje rendkívül gyors, mindössze néhány órajelciklust vesz igénybe.

* Programozási modell és hierarchia:
   * A CUDA szálmodell alapja a szál (thread), amely hardveresen egy számítási magon fut.
   * A szálblokk (thread block) hardveres szinten egy Streaming Multiprocessornak (SM) felel meg, a grid pedig több blokkból áll.
   * Logikailag a shared memory a blokk szintjén helyezkedik el: a blokk összes szála szabadon írhatja és olvashatja.
* Méretbeli korlátok és konfigurálhatóság:
   * Mivel on-chip területről van szó, a kapacitása erősen limitált (néhány száz kilobájt).
   * Példaként egy Ampere architektúrájú GPU-n összesen 192 KB memória áll rendelkezésre az L1 data cache és a shared memory közös használatára, amelynek aránya driveren keresztül állítható.
* Blokkok közötti elszigeteltség:
   * A shared memory rendkívül gyors, de kizárólag az adott blokkon belül látható; más blokkok nem férnek hozzá.
   * Ha két blokk között adatot kell megosztani, azt előbb ki kell másolni a globális memóriába, majd onnan visszaolvasni.
* Versenyhelyzet (race condition) veszélye: A shared memory használatának egyik leggyakoribb buktatója, hogy a szálak aszinkron elérése miatt versenyhelyzet alakulhat ki, ezért elengedhetetlen a szálak szinkronizálása.

* Versenyhelyzet (data race) a szálak között:
   * Mivel a blokkon belül bármelyik szál bármelyik pillanatban írhatja vagy olvashatja a shared memory adott címét, klasszikus data race alakulhat ki.
   * Bár egy warp (32 szál) egyszerre hajtja végre az írási és olvasási műveleteket, a különböző warpok közötti ütemezés miatt az egyik warp felülírhatja az adatot, miközben a másik még olvassa, ami hibás végeredményhez vezet.
* Blokkon belüli szinkronizáció (__syncthreads()):
   * A probléma megoldására a __syncthreads() szinkronizációs barrier szolgál.
   * Ez biztosítja, hogy a blokkon belül minden warp összes szála elérje a szinkronizációs pontot, mielőtt bármelyik szál továbbhaladna a végrehajtásban.
* Globális szinkronizáció hiánya és független blokkok:
   * Szinkronizálni kizárólag egy adott blokkon belül lehetséges; a teljes grid (a blokkok közötti) globális szinkronizációja nem támogatott.
   * Ez a CUDA hatékonyságának alapja: a blokkok egymástól teljesen függetlenül, tetszőleges sorrendben futhatnak, így a hardveres ütemező (scheduler) rugalmasan oszthatja ki őket az elérhető Streaming Multiprocessorokra (SM).

* Programozható gyorsítótár (cache) előnyei:
   * A shared memory hasonló elven javítja a teljesítményt, mint a hagyományos cache-ek: a gyakran írt és olvasott adatrészeket fizikailag közel tartja a számítási egységekhez.
   * Míg a CPU-knál a cache kezelését teljes egészében a hardveres vezérlő mikrokódja végzi, addig az NVIDIA GPU-kon a shared memory teljes mértékben programozható a fejlesztő által.
* A lokalitás alapelvei (Locality):
   * Időbeli lokalitás (Temporal locality): Azokat az értékeket, amelyekre rövid időn belül többször is szükség van, célszerű betölteni a shared memory-ba, hogy elkerüljük a lassú globális memóriaismétléseket.
   * Térbeli lokalitás (Spatial locality): A térbelileg összetartozó adatokat (például egy differenciálegyenletek vagy hőegyenletek megoldásához használt számítási rács szomszédos pontjait) érdemes egymáshoz közel tárolni. Így a processzor kevesebb memórialapból képes beolvasni a szükséges adatokat, ami drasztikusan csökkenti a cache miss-ek számát.

### Statikus és dinamikus memóriafoglalás

* Deklaráció CUDA C++-ban (__shared__):
   * A shared memory kizárólag a kernelen belül deklarálható a __shared__ nyelvi kiegészítő kulcsszóval, amely a standard C++-ban nem létezik.
* Statikus shared memory allokáció:
   * Akkor használható, ha fordítási időben előre ismert a szükséges memória pontos mérete (például __shared__ float buffer[64];, ami 64×4=256 bájtot foglal le).
   * Ha az adott SM-en nincs elegendő szabad shared memory a kért mennyiséghez, a program hibával leáll, ezért a hardveres limiteket előzetesen ellenőrizni kell.
   * Kernelhívás: Statikus foglalás esetén a kernel indítási szintaxisa (<<<grid, block>>>) változatlan marad, kívülről nem látszik, hogy a kernel shared memory-t használ.
   * Hátránya: A tömb mérete csak fordítási időben adható meg konstansként; futásidejű paraméterrel (változóval) nem méretezhető át, ugyanúgy, ahogy a hagyományos C-ben sem.

* Dinamikus shared memory allokáció (extern __shared__):
   * Akkor használatos, ha a szükséges memória mérete csak futásidőben, a kernel indításakor dől el.
   * Kernelbeli deklaráció: Az extern __shared__ float buffer[]; (vagy más adattípus, pl. int, char, unsigned char) szintaxissal kell deklarálni a dinamikus tömböt.
* Kernelindítási konfiguráció és bájtméret:
   * A lefoglalandó shared memory méretét a kernelhívás konfigurációjában, a három kacsacsőrön belül harmadik paraméterként kell megadni: kernel<<<grid, block, shared_mem_bytes>>>(...).
   * Kritikus szabály: A méretet mindig bájtokban kell megadni (azaz meg kell szorozni a sizeof(típus) értékkel), és ez az érték blokkonként értendő. A sizeof elhagyása nehezen észrevehető, egzotikus memóriahibákhoz vezet.
   * (Megjegyzés a negyedik paraméterről: a következő órán kerül elő a CUDA stream és az aszinkron kernelvégrehajtás konfigurálása.)

### Atomikus műveletek

* Atomikus műveletek (Atomic operations) fogalma:
   * Olyan hardveresen támogatott, versenyhelyzet-mentes (race condition-mentes) adatmanipulációs utasítások, amelyek egyetlen oszthatatlan lépésben hajtanak végre egy olvasás–módosítás–írás (read-modify-write) ciklust.
   * Mivel a teljes gridet (a különböző blokkokat) nem tudjuk globálisan szinkronizálni, az atomikus műveletek elengedhetetlenek akkor, ha több szál vagy blokk egyszerre módosít egy közös memóriaterületet (például egy dinamikusan változó adattömb méretének számlálóját).
* Támogatott architektúrák, adattípusok és függvények:
   * A Kepler architektúrától kezdve a globális memórián végzett atomikus műveletek hardveresen gyorsítottak, és 32, valamint 64 bites szavakon működnek (bizonyos esetekben vektoros típusokkal is, például 2 elemű int vagy 4 elemű half vektorokkal).
   * Főbb műveletek: atomicAdd, atomicSub, atomicExch (csere), atomicMin, atomicMax, atomicInc, atomicDec, atomicCAS (Compare-And-Swap), valamint bitműveletek (atomicAnd, atomicOr, atomicXor).
   * (Gyakorlati tanács: az atomicInc és atomicDec használata kerülendő a speciális, moduló alapú viselkedésük miatt, amely könnyen félrevezető hibákhoz vezet.)

* Atomikus műveletek shared memory-ban:
   * A Maxwell architektúrától felfelé az atomikus utasítások már nemcsak a globális memóriában, hanem hardveresen a shared memory-n belül is működnek.
   * Ennek köszönhetően egy lokális számláló növeléséhez nem szükséges folyamatosan __syncthreads() barrierekkel szinkronizálni az egész blokkot, ami sokkal hatékonyabb végrehajtást tesz lehetővé.
* Több logikai tömb kezelése egyetlen shared memory bufferben:
   * Egy kernelen belül dinamikus allokáció esetén összesen egy darab shared memory buffer foglalható le.
   * Ha egyszerre többféle adatszerkezetet (például egy számlálót és egy adattömböt) szeretnénk benne tárolni, a memóriát nyers bájttömbként (unsigned char / char) kell kezelni, és kézzel (pointer-aritmetikával és offsetekkel, kvázi assembly-szerű veremkezeléssel) kell kiszámolni, hogy hol kezdődik és meddig tart az egyes változók területe.
* Áttérés a profilozásra és a gyakorlati példákra:
   * A shared memory működését elsőként a hisztogram számításán keresztül fogjuk kipróbálni, de még előtte – mivel elindult a Google Colab környezet – áttekintjük az NVIDIA profilozóeszközöket.

### NVIDIA profilozóeszközök és teljesítménymérés

* NVIDIA profilozóeszközök – nvprof:
   * Egyszerűbb parancssori profilozó, amely lefuttatja a kernelt, közben folyamatosan mintavételezi a háttérben futó folyamatokat és a GPU Streaming Multiprocessorainak (SM) állapotát, majd riportot nyomtat.
   * Segítségével (--print-gpu-trace kapcsolóval vagy különféle metrikák megadásával) mérőszámok gyűjthetők a futásról.
* Rendszerszintű elemzés – NVIDIA Nsight Systems:
   * Az Nsight Systems teljes rendszerszintű profilozó, amely az operációs rendszer összes folyamatát begyűjti, így azok kontextusában vizsgálható a CUDA kernelek ütemezése és futási ideje.
   * Az idővonalon (timeline) vizuálisan azonosíthatók a kernelhívások közötti üresjáratok (például egy ~160 mikroszekundumos rés, amikor a GPU tétlenül áll).
   * Fő optimalizálási cél: Minimalizálni a tétlen időszakokat, hogy a GPU folyamatosan dolgozzon és ne pihenjen, mert így érhető el maximális számítási hatékonyság.
* Kernel-szintű mélyelemzés – NVIDIA Nsight Compute:
   * Az Nsight Compute az algoritmikus késleltetés (latency) és a kernelen belüli szűk keresztmetszetek felderítésére szolgál.

* Kernel-szintű mélyelemzés – NVIDIA Nsight Compute:
   * Az Nsight Compute kizárólag magát a CUDA kernelt méri, nem foglalkozik az operációs rendszer egyéb folyamataival.
   * Részletes statisztikákat, áteresztőképességi (throughput) mutatókat és Roofline-modellt készít a GPU futásáról.
   * Lehetőséget ad a disassembly (SASS/assembly kód) megtekintésére is, így utasításonként azonosíthatók a programon belüli szűk keresztmetszetek (bottleneck pontok).
* Nsight Systems élő demonstráció indítása:
   * Az előadó saját gépén megnyitja az Nsight Systems grafikus felületét, hogy lemérje az előző órán készített mátrixszorzási programot.
   * A rendszerszintű hardveres számlálók méréséhez rendszergazdai jogosultságra van szükség, majd a parancssori célalkalmazás kiválasztása után elindítja a profilozást, amely a háttérben lefuttatja a binárist.

* Nsight Systems beállítások finomhangolása:
   * A túl részletes rendszerprofilozás (például a CPU context switch-ek és a WDDM események rögzítése) jelentősen lelassíthatja a mérést, ezért ezeket érdemes kikapcsolni, ha kizárólag a CUDA-specifikus futásra vagyunk kíváncsiak.
* A profilozási riport elemzése:
   * Összesített arányok: A CUDA Hardware sávon látható, hogy a GPU-idő 14%-a memóriaműveletekkel, 86%-a pedig kernelek futtatásával telt.
   * Memóriafoglalás költsége (cudaMalloc): A nagyítás során jól látszik, hogy a memóriafoglalás rendkívül lassú művelet — önmagában több mint 1 másodpercet vett igénybe.
   * Host vs. Device idősávok: Az alsó sávokon a CPU (host) oldal szálai és API-hívásai (cudaMemset, cudaMemcpy), míg a felső sávokon a GPU hardver tényleges végrehajtása követhető nyomon.
   * Kernelindítási overhead: Kisebb kernelek esetén a CPU oldali elindítás (launch overhead) akár 250 mikroszekundumot is igénybe vehet.

* Mikor éri meg GPU-ra vinni egy számítást?:
   * A kis kernel futási ideje mindössze 6 mikroszekundum volt, miközben a CPU oldali indítás (launch overhead) ~250 mikroszekundumot vett igénybe.
   * Alapvető szabály, hogy csak olyan feladatot érdemes GPU-ra kiszervezni, amelynek a számítási ideje elég hosszú ahhoz, hogy elfedje a memóriafoglalás (cudaMalloc) és az adatátvitel (cudaMemcpy) költségét. Kis bemeneteknél a CPU gyakran gyorsabb, mert nincs átviteli és allokációs overhead.
* Nagyobb bemeneti méretek előnye (2048×2048-as mátrix):
   * A nagyobb mátrixszorzási kernel esetében a teljes végrehajtási idő döntő részét már maga a hasznos GPU-számítás teszi ki, míg a memóriaműveletek aránya elenyészővé válik — itt már egyértelműen kifizetődő a GPU-s gyorsítás.
* Nsight Systems gyakorlati használata és automatizálás:
   * A riportfájlok megtekintéséhez nincs szükség CUDA-képes GPU-ra a kliensgépen; a távoli szerveren (pl. Google Colabon) rögzített profilozási eredmények helyben is elemezhetők.
   * Az eszköz rendelkezik Python API-val is, amellyel a kernelek teljesítménystatisztikái automatizált adatfeldolgozó pipeline-okba is beköthetők.

* Nsight Compute elhalasztása és nvprof bevezetése:
   * Az Nsight Compute részletes bemutatása a következő órára marad, mivel előbb a Roofline-modell elméleti alapjait szükséges átvenni hozzá.
   * Az nvprof az Nsight Systems parancssori elődjének tekinthető.
* Élő demonstráció Google Colab környezetben:
   * Az előadó áttér a Google Colab felületére, ahol az előző órai mátrixszorzási kódból kikommentezi a felesleges teszteket, hogy kizárólag a GPU-s mátrixszorzás (MxM_test_GPU) maradjon aktív.
   * Lefordítja a forráskódot (nvcc kernel.cu -o matrix), majd lefuttatja a binárist az nvprof ./matrix paranccsal.
   * A profilozó azonnal kiírja a parancssori összesítést a GPU-aktivitásokról (GPU activities), megmutatva a kernelvégrehajtás és a memóriaműveletek időbeli megoszlását.

* A nvprof kimenetének elemzése és a latency hiding:
   * A 2048×2048-as mátrixszorzásnál is jól látható a ~80–20%-os számítás-memória arány: a GPU az idő döntő részét tényleges számolással tölti.
   * Az ideális cél a 90%+ körüli kernel-kihasználtság elérése — ez a latency hiding (késleltetés elrejtése) lényege, amikor a GPU annyi hasznos munkát végez, hogy a memóriamásolás ideje elenyészővé válik mellette.
   * A CUDA API-hívások listájában itt is a cudaMalloc bizonyult a legtöbb időt igénylő műveletnek (cudaMemcpy és cudaMemset előtt).
* Részletes eseménylista a --print-gpu-trace kapcsolóval:
   * Az nvprof --print-gpu-trace ./matrix paranccsal (a kapcsolót a futtatandó program neve elé helyezve) egy időrendi táblázat kérhető le.
   * Ez pontosan ugyanazokat az információkat (kezdési időpont, időtartam, memóriamásolások és kernelek részletei) jeleníti meg szöveges formában, mint az Nsight Systems grafikus idővonala.
   * Ez a parancssori profilozó kiválóan alkalmas Google Colab környezetben a kernelek finomhangolására és különböző blokkméretek kipróbálására.

### Hisztogramszámítás: elmélet és párhuzamosítás

* Blokkméret-optimalizálás és áttérés a hisztogram példára:
   * A Google Colabban rendelkezésre álló profilozóval könnyen tesztelhetők különféle blokkméretek a kód finomhangolásához (fine-tuning), majd az előadó áttér a gyakorlati programozási feladatra: a hisztogram számítására.
* A hisztogram fogalma és szerepe:
   * Gyakori statisztikai és feltáró adatelemzési (EDA) alapművelet, amely során a bemeneti adatokat egyenlő szélességű intervallumokba, úgynevezett „vödrökbe” (bin-ekbe) soroljuk.
   * Az egyes vödrök elemszámát ábrázoló oszlopdiagram alapján – különböző felbontásokkal vizsgálva – következtetni tudunk az adathalmaz eloszlására.
* Szekvenciális algoritmus felépítése:
   * CPU-n egy egyszerű for ciklussal végigmegyünk a bemeneti tömb összes elemén.
   * Minden adatelemnél meghatározzuk, hogy melyik bin-be tartozik, majd eggyel megnöveljük az adott vödörhöz tartozó számlálót (counter) a hisztogram tömbjében.

* Párhuzamosíthatóság (Embarrassingly parallel jelleg):
   * A szekvenciális for ciklusban az egyes iterációk kizárólag az adott i-edik adatelemre hivatkoznak (nincs i - 1 vagy i + 1 irányú adatfüggőség), így a ciklus lépései egymástól teljesen függetlenek.
   * Emiatt a feladat embarrassingly parallel módon párhuzamosítható: a ciklust egy CUDA kernelre cseréljük, ahol minden egyes szál (thread) egy-egy adatelemet dolgoz fel.
* Globális memóriás megoldás és az atomicAdd használata:
   * Mivel a teljes grid (a különböző blokkok) nem szinkronizálható globálisan, a közös hisztogram tömb elemeinek biztonságos növeléséhez atomikus műveletre van szükség.
   * Az atomicAdd(pointer, érték) függvény egyetlen oszthatatlan lépésben adja hozzá a második argumentumot a megadott memóriacímen található értékhez, és visszaadja a módosítás előtti értéket.
* Következő lépés – Shared memory alapú optimalizáció:
   * A nagy globális memóriatér közvetlen, folyamatos írása helyett a második változatban minden blokk a saját, gyors shared memory-jában épít fel egy lokális rész-hisztogramot, amelyeket a végén összegzünk.

### CPU referencia, tesztadatok és validáció

* A gyakorlati program felépítése és validációs terv:
   * A shared memory működésének bemutatásához egy komplett C++/CUDA tesztprogram készül, amelyben a main függvény először kiszámolja a hisztogramot szekvenciálisan a CPU-n, majd párhuzamosan a GPU-n, és a két eredményt összevetve ellenőrzi a helyességet.
* Segédfüggvények implementálása:
   * random_array: Bemeneti tesztadatokat generáló függvény, amely egy adott tömböt tölt fel véletlenszerű float értékekkel a megadott [min, max] intervallumból, determinisztikus kezdőérték (seed) használatával.
   * constant_array: Olyan segédfüggvény, amely a tömb minden elemét egy adott kezdeti konstans értékre (például nullára a hisztogram bin-ek esetében) inicializálja.

* Rövid Teams-megszakadás és visszacsatlakozás: A közvetítésben rövid hálózati akadás történik a Microsoft Teamsben, így az előadó egyeztet a hallgatókkal arról, hol szakadt meg a hang, majd folytatja a random_array függvény paramétereinek írását.
* A constant_array segédfüggvény implementálása: Egy egyszerű for ciklussal végighalad a tömb elemein, és mindegyiket a megadott kezdeti konstans értékre állítja.
* Véletlenszám-generátor inicializálása (srand):
   * A random_array függvény elején az srand(seed) hívással inicializálja a standard C könyvtár véletlenszám-generátorát.
   * Megjegyzi, hogy C++-ban elérhetőek pontosabb generátorok is (például a Mersenne Twister – mt19937), de az egyszerűség kedvéért a példában a standard rand() függvénynél marad.

* Véletlenszerű float értékek generálása adott intervallumban:
   * A rand() függvény egész számmal (int) tér vissza, ezért az előadó lebegőpontos (float) típusra konvertálja, majd elosztja RAND_MAX + 1.0f értékkel, így egy [0,1) (alulról zárt, felülről nyitott) intervallumba eső véletlenszámot kap.
   * Ezt az értéket megszorozza az intervallum szélességével (max - min), majd hozzáadja a min eltolást, így a generált számok pontosan a kívánt [min, max) tartományba esnek.
* A CPU-s referencia hisztogramfüggvény (histogram_CPU) előkészítése:
   * Megkezdi a szekvenciális referencia-implementáció deklarálását, amely paraméterként megkapja a bemeneti tömböt, annak hosszát, az intervallumhatárokat, valamint a bin-ek tömbjét (bins) és azok darabszámát.

* A vödörszélesség (bin width) és az indexelés elve:
   * Az előadó egy előre elkészített Excel-táblázaton szemlélteti az adatok intervallumokba sorolásának matematikai logikáját.
   * Egy vödör szélességét a teljes értéktartomány és a bin-ek darabszámának hányadosa adja: bin_width=num_binsmax−min​.
   * Ha egy adott adatpont értékét (szükség esetén a min értékkel eltolva) elosztjuk a vödörszélességgel, majd az eredményt egész számmá (int) csonkoljuk (truncation), pontosan megkapjuk a célvödör indexét.
* Számpélda a felbontás hatására:
   * A [0,20) tartományt 4 vödörre osztva (szélesség: 5) az elemek négy egyenlő csoportba kerülnek; 10 vödör esetén kettesével, 20 vödör esetén pedig egyesével külön bin-ekbe rendeződnek.

* A vödörindexet meghatározó segédfüggvény (calc_bin):
   * Az előadó külön kis függvénybe szervezi a célvödör indexének kiszámítását, amely bemenetként megkapja az aktuális adatpontot (item), az intervallum alsó és felső határát (min, max), valamint a vödörszélességet (bin_width).
   * Az index kiszámításához az adatpont értékét eltolja az alsó határral (item - min), elosztja a vödörszélességgel (bin_width), majd az eredményt egész számmá (int) konvertálva (lefelé kerekítve) visszaadja a célvödör indexét.
* A CPU-s hisztogramszámító ciklus megírása:
   * A histogram_CPU függvény egy for ciklussal végighalad a bemeneti tömb összes elemén (0-tól length-ig), minden elemre meghívja a calc_bin függvényt, és az így kapott indexű vödör számlálóját növeli a bins tömbben.

* A vödörszélesség kiszámítása a ciklus előtt:
   * Hogy ne kelljen a ciklus minden egyes lépésében újraszámolni, a histogram_CPU függvény elején egyszer kiszámítja a vödörszélességet: bin_width = (max - min) / num_bins, majd átadja a calc_bin segédfüggvénynek.
* A main függvény és a tesztkörnyezet felépítése:
   * Az előadó összeállítja a tesztadatokat a main függvényben: lefoglal egy 10 elemű bemeneti float tömböt (array_length = 10), valamint gondoskodik a dinamikusan foglalt memória későbbi felszabadításáról (delete[]).
   * Deklarálja a hisztogram bin-jeit tároló int tömböt (bins) is.

* Tesztparaméterek beállítása a main függvényben:
   * A hisztogram felbontását kezdetben 2 vödörre (num_bins = 2) állítja, a generált értékek tartományát pedig a [0.0,10.0) intervallumban rögzíti (min = 0.0f, max = 10.0f).
* Determinisztikus véletlenszám-generálás (seed):
   * Meghívja a random_array függvényt, ahol az aktuális dátumot (20251017) adja meg fix seed értékként (a szokásos time(NULL) helyett).
   * Ennek célja a reprodukálhatóság: ugyanazzal a seed-del a véletlenszám-generátor minden futtatáskor pontosan ugyanazt a számsort állítja elő, ami megkönnyíti a hibakeresést és az eredmények összehasonlítását.
* A constant_array segédfüggvény sablonosítása (template):
   * Mivel a bins tömb int típusú, míg a korábbi függvény float tömbre készült, az előadó C++ template segítségével általánosítja a constant_array függvényt, hogy az tetszőleges típusú tömbök nullázására használható legyen.

* A sablonosított (template) constant_array használata és a nullázás fontossága:
   * A C++ template megoldással a constant_array egyaránt használható float és int típusú tömbökhöz, mivel a fordító automatikusan kikövetkezteti a típust a paraméterekből.
   * Meghívja a függvényt a bins tömbre 0 kezdőértékkel, és pótolja a korábban kifelejtett számlálónövelést (++) a histogram_CPU ciklusában.
   * Kiemeli, hogy C++-ban a dinamikus tömbfoglalás (new) nem garantál nullázott memóriaterületet, ezért az explicit nullázás elengedhetetlen a helyes számláláshoz.
* Memóriafelszabadítás és a CPU-s számítás futtatása:
   * Hozzáadja a delete[] bins; utasítást a program végéhez a memóriaszivárgás elkerülése érdekében, majd a main függvényben meghívja a histogram_CPU függvényt az összes szükséges bemeneti paraméterrel.

* A hisztogram kiíratásának megírása (printf):
   * A main függvény végén egy for ciklus segítségével (0-tól num_bins-ig) kiíratja a kiszámított bin-ek értékeit a szabványos kimenetre a printf("%4d\n", bins[i]); formázással.
   * Javítja az elsőre elgépelt ciklushatárt (array_length helyett a helyes num_bins változót használja).
* A CPU-s referencia-implementáció ellenőrzése (debug):
   * Átmeneti ellenőrzésként bemásol egy kiírató ciklust a bemeneti tömb elemeinek megjelenítéséhez (%.4f), hogy kézzel is validálni tudja a generált véletlenszámokat és a várt vödörbeosztást.

### Naiv GPU-s hisztogram globális memóriával

* A CPU-s referencia futtatása és ellenőrzése:
   * Lefordítja és lefuttatja a kódot; a 10 darab [0,10) közötti véletlenszámból pontosan 5 darab 5-nél kisebb és 5 darab 5-nél nagyobb elem keletkezett, így a két bin értéke 5 és 5 lett.
   * Ezután törli az ideiglenes debug kiíratást, és kiegészíti a printf sort a bin sorszámának (%d) megjelenítésével is.
* A naiv, globális memóriás GPU kernel (histogram_kernel_naive) megírása:
   * Áttér a párhuzamos CUDA implementációra: létrehozza a __global__ void histogram_kernel_naive(...) kernelt, amely ugyanazokat a paramétereket kapja meg, mint a CPU-s függvény.
   * Kiszámítja a szál globális 1D indexét a szokásos képlettel: int idx = blockIdx.x * blockDim.x + threadIdx.x;.

* A vödör számlálójának atomikus növelése (atomicAdd):
   * A kernelben minden szál kiszámítja a vödörszélességet (bin_width), majd a calc_bin segédfüggvénnyel meghatározza, hogy a saját globális indexű (idx) bemeneti eleme melyik bin-be tartozik.
   * Az eredményt az atomicAdd függvénnyel írja be a globális bins tömb megfelelő elemébe, megelőzve a párhuzamos szálak közötti versenyhelyzetet.
* Segédfüggvény elérhetővé tétele GPU-n (__host__ __device__):
   * Egy sima C++ függvény alapértelmezetten csak a CPU-n (host) hívható meg, ezért a CUDA fordító nem engedi közvetlenül a kernelből meghívni a calc_bin függvényt.
   * Ahhoz, hogy mind a CPU-s referenciafüggvényből, mind a GPU kernelből használható legyen, elé kell írni a __host__ __device__ minősítőket — így a fordító mindkét architektúrára legenerálja a megfelelő gépi kódot.

* Kényszerített beágyazás (__forceinline__):
   * A __host__ __device__ minősítők mellé az előadó hozzáadja a __forceinline__ kulcsszót is.
   * Ez arra kényszeríti a fordítót, hogy a függvény törzsét valódi függvényhívás (call) helyett közvetlenül a hívás helyére másolja be (inline), így elkerülhető a hívási overhead, miközben a kód tiszta és újrafelhasználható marad mindkét oldalon.
* Pointer-aritmetika az atomicAdd címzésénél:
   * Az atomicAdd első paramétereként egy memóriacímet vár, amelyet az előadó pointer-aritmetikával ad meg: bins + calc_bin(...).
   * Így a mutató automatikusan a megfelelő bin elem címére lép eltolással (offset), ami tisztább megoldás, mint a tömbindexelés és a címképző operátor (&bins[...]) kombinálása.
* Host és Device memóriaváltozók szétválasztása:
   * A main függvényben elkezdi előkészíteni a GPU-s futtatást: a meglévő CPU-s tömböket h_-val (h_array, h_bins), a GPU-n lefoglalandó mutatókat pedig d_-vel (d_array, d_bins) jelöli és nullptr-re inicializálja.

* Hallgatói észrevétel és printf formázási hiba javítása:
   * Az előadó kérdésére egy hallgató jelzi, hogy a korábbi printf kiíratásból lemaradt a % jel a formátumspecifikátor elől (d szerepelt %d helyett).
   * Megerősítik a pointer-aritmetikai címzést is (bins + index használata a &bins[index] helyett), amely felesleges dereferálás nélkül adja át a memóriacímet az atomicAdd függvénynek.
* A main függvény változóinak átnevezése és GPU-memória foglalása:
   * Frissíti a korábbi CPU-s változóhivatkozásokat h_array és h_bins nevekre.
   * Elkezdi a device (GPU) oldali memóriaterületek lefoglalását a hibakezelő makróval védett cudaMalloc hívásokkal (array_length * sizeof(float) méretben).

* GPU-memória lefoglalása és hibajavítás (cudaMalloc):
   * Javítja az elgépelt pointerneveket (h_array helyett a helyes d_array és d_bins mutatókra foglal memóriát), majd lefoglalja a d_bins tömböt is num_bins * sizeof(int) méretben.
* Bemeneti adatok átmásolása a GPU-ra (cudaMemcpy):
   * A már feltöltött h_array tartalmát átmásolja a GPU globális memóriájába (d_array) a cudaMemcpy(..., cudaMemcpyHostToDevice) hívással.
* A GPU-s eredménytömb nullázása (cudaMemset):
   * Mivel az atomicAdd művelet meglévő értékekhez ad hozzá, a d_bins tömböt a kernel futtatása előtt kötelező nullával feltölteni a GPU-n a cudaMemset(d_bins, 0, num_bins * sizeof(int)) paranccsal.

* A kernelindítási konfiguráció (dim3 block, dim3 grid) meghatározása:
   * A blokkméretet az std::min(array_length, 1024) képlettel állítja be, figyelembe véve, hogy egy CUDA blokkban legfeljebb 1024 szál indulhat.
   * A grid méretét a szokásos felfelé kerekítő egészosztással számítja ki: (array_length + block.x - 1) / block.x.
* Túlindexelés elleni védelem a kernelben (bounds check):
   * Mivel a grid méretének felfelé kerekítése miatt az utolsó blokkban felesleges szálak is elindulhatnak, a kernel elejére beilleszti az if (idx >= array_length) return; ellenőrzést, megelőzve a tömbhatáron túli memóriahozzáférést.
* A kernel meghívása és hibakezelés:
   * Elindítja a histogram_kernel_naive<<<grid, block>>>(...) kernelt, majd egy szinkronizációs/hibakezelő makróval ellenőrzi a végrehajtás sikerességét.

* CPU-s és GPU-s eredménytömbök szétválasztása (h_bins_CPU, h_bins_GPU):
   * Hogy a szekvenciális és a párhuzamos futtatás eredményei ne írják felül egymást, az előadó két külön tömböt hoz létre a host oldalon: h_bins_CPU és h_bins_GPU.
   * Mindkettőt nullára inicializálja, a histogram_CPU függvénynek a h_bins_CPU mutatót adja át, míg a GPU-ról visszamásolt eredményt a h_bins_GPU tömbbe menti.
* Eredmények visszamásolása a GPU-ról (cudaMemcpyDeviceToHost):
   * A cudaMemcpy hívással átmásolja a d_bins tartalmát a h_bins_GPU tömbbe (num_bins * sizeof(int) méretben), pótolva a hívás végéről elsőre kifelejtett cudaMemcpyDeviceToHost irányjelzőt.
* Validációs táblázat kiíratása:
   * A main függvény végén módosítja a printf kiíratást, hogy egyetlen táblázatban, oszlopokba rendezve jelenítse meg egymás mellett a CPU-s és a GPU-s bin értékeket az azonnali ellenőrzéshez.

* Host és Device memória felszabadítása (delete[], cudaFree):
   * A main függvény végén felszabadítja mindkét CPU-s eredménytömböt (delete[] h_bins_CPU, delete[] h_bins_GPU), valamint a GPU-n lefoglalt memóriaterületeket is a cudaFree(d_array) és cudaFree(d_bins) hívásokkal.
* Fordítási hibák javítása és validáció:
   * Javítja az első fordítási kísérletkor jelzett elgépeléseket (beans helyett d_bins, h_array helyett d_array átadása a kernelnek).
   * Lefordítja és lefuttatja a kódot, majd tabulátorokkal formázza a táblázatos kimenetet (CPU, GPU oszlopfejlécekkel); az eredmények 10 és 1000 elemű tömb esetén is pontosan megegyeznek.
* Áttérés a Shared Memory alapú kernelre:
   * Rámutat, hogy a naiv kernel fő szűk keresztmetszete a globális memórián végzett sok párhuzamos atomicAdd művelet, ezért következő lépésként egy blokkszintű shared memory pufferben gyűjti össze a lokális rész-hisztogramokat.

### Shared memory alapú hisztogram

* Dinamikus shared memory puffer deklarálása a kernelben:
   * Lemásolja a naiv kernelt, és a törzsében deklarál egy dinamikusan foglalt, blokkszintű rész-hisztogramot: extern __shared__ int bins_shared[];.
* A lokális shared memory tömb inicializálása:
   * Mivel a shared memory tartalma induláskor nincs nullázva, az első num_bins darab szál (if (threadIdx.x < num_bins)) párhuzamosan nullára állítja a saját indexének megfelelő elemet: bins_shared[threadIdx.x] = 0;.
   * Megjegyzi, hogy ez az egyszerűsített inicializálás azt a korlátot szabja, hogy a bin-ek száma nem haladhatja meg az egy blokkban indított szálak számát.
* Blokkszintű szinkronizációs korlát (__syncthreads()):
   * Hogy a blokk többi szála ne kezdjen el előbb atomikus összeadásokat végezni a még nullázatlan shared memory területen, az inicializálás után kötelező elhelyezni a __syncthreads(); szinkronizációs pontot.

* A __syncthreads() működési elve és veszélyei elágazásokban:
   * A __syncthreads() egy blokkszintű szinkronizációs korlát (barrier): a blokk minden egyes szálának el kell érnie ezt a pontot, mielőtt bármelyik szál továbbhaladhatna.
   * Soha nem szabad feltételes elágazás (if) belsejébe tenni: ha csak az if egyik ágában szerepel a __syncthreads(), akkor a másik ágra futó szálak kikerülik a korlátot, így az erre várakozó szálak örökre elakadnak (deadlock).
   * Ezért a szinkronizációs hívást az inicializáló if (threadIdx.x < num_bins) blokkon kívülre, közvetlenül utána helyezi el.
* A vödörszélesség kiszámításának előrehozása:
   * A bin_width értékének kiszámítását áthelyezi a szinkronizáció előtti részre, hogy a korlát után minden szál azonnal elvégezhesse a lokális shared memory-ba történő atomikus beszúrást.

* Lokális atomikus növelés a shared memory-ban:
   * A __syncthreads() után minden szál a lassú globális memória helyett a blokk saját, gyors bins_shared tömbjében végzi el az atomicAdd műveletet (atomicAdd(bins_shared + calc_bin(...), 1);).
   * Mivel a versengés (contention) így csak egyetlen blokk szálaira korlátozódik a teljes grid helyett, az atomikus ütközések száma drasztikusan lecsökken.
* A rész-hisztogram visszaírása a globális memóriába:
   * Mivel a shared memory tartalma csak az adott blokk futásáig létezik és más blokkok nem látják, a végén a lokális részeredményeket összegezni kell a globális bins tömbbe.
   * Ehhez ismét az első num_bins darab szálat (if (threadIdx.x < num_bins)) használja: mindegyikük egyetlen atomicAdd(bins + threadIdx.x, bins_shared[threadIdx.x]); művelettel hozzáadja a saját vödrének lokális összegét a globális számlálóhoz.

* A kernel átnevezése és meghívása dinamikus shared memory mérettel:
   * Átnevezi az új kernelt histogram_kernel_shared-re, majd a main függvényben módosítja a kernelindítást.
   * Mivel a kernelben az extern __shared__ szintaxist használta, a három kacsacsőrön belül harmadik paraméterként bájtban kell megadni a blokkonkénti shared memory méretét: <<<grid, block, num_bins * sizeof(int)>>>.
* Helyesség ellenőrzése és nagyobb vödörszám tesztelése:
   * Lefordítja és lefuttatja a programot: a shared memory-s GPU kernel eredményei pontosan megegyeznek a CPU-s referenciaértékekkel, még 8 vödör (num_bins = 8) esetén is.
* A naiv és a shared memory-s verzió futási idejének összehasonlítása:
   * Előkészíti az időmérést (start és end időbélyegek rögzítését) a két GPU kernel összehasonlításához.

* Host oldali időmérés korlátai és nagyobb bemenet tesztelése:
   * A CPU oldali időmérővel (host timer) mérve a két kernel között először hasonló (~29 µs) futási időt lát a kernelindítási overhead miatt, azonban nagyobb tömbméretek (10 000, majd 100 000 elem) és 20 vödör (num_bins = 20) esetén a shared memory-s verzió már látványosan gyorsabbá válik.
* Pontos mérés profilozóval (Nsight Compute / nvprof):
   * A host oldali indítási késleltetések kiszűrése érdekében mindkét kernelt (histogram_kernel_naive és histogram_kernel_shared) bennhagyja a kódban, hogy a GPU-profilozóval mérje meg a tiszta végrehajtási idejüket.
   * Az eredmény igazolja a shared memory erejét: a lokális gyorsítótárazásnak és a globális atomikus ütközések csökkentésének köszönhetően a histogram_kernel_shared jelentős sebességnövekedést ért el a naiv változathoz képest.
* Első előadásblokk lezárása:
   * Összegzi, hogy a térbeli és időbeli lokalitás (locality) kihasználása shared memory-val már egy egyszerű hisztogramszámításnál is komoly gyorsulást hoz, majd lezárja az óra első felét.

### Vizsgafelkészítő összefoglaló


#### 1. Shared Memory (Osztott memória) három nézőpontból



| Nézőpont | Jellemzők és szerep |
| --- | --- |
| Hardveres szint | On-chip (szilíciumon belüli), fizikailag közvetlenül az SM (Streaming Multiprocessor) számítási magjai mellett, az L1 adat-cache szintjén helyezkedik el. Ampere architektúrán tipikusan 192 KB oszlik meg dinamikusan (driverből állítható arányban) az L1 cache és a shared memory között. Elérése mindössze néhány órajelciklus. |
| Programozási modell | Blokk-szintű (thread block): egy adott blokk összes szála szabadon írhatja és olvashatja, de más blokkok nem látják. Blokkok közötti adatcseréhez a globális memórián keresztül kell másolni. |
| Teljesítmény (Lokalitás) | Programozható cache-ként kihasználja az időbeli lokalitást (temporal locality — gyakran újrahasznált adatok közel tartása) és a térbeli lokalitást (spatial locality — pl. rács-/szomszédsági számításoknál a cache miss-ek csökkentése). |

Allokációs módok és szinkronizáció
* Statikus allokáció: Fordítási időben ismert méret esetén a kernelen belül deklarálható: __shared__ float buffer[64];. A kernelhívás szintaxisa nem változik.
* Dinamikus allokáció: Futásidőben megadott méret esetén a kernelben extern __shared__ int bins_shared[]; szerepel, a méretet pedig bájtban kell átadni a kernelindítás 3. konfigurációs paramétereként: kernel<<<grid, block, num_bins * sizeof(int)>>>(...). Egy kernelen belül egyetlen egybefüggő dinamikus puffer foglalható (több tömb esetén manuális offset-elés szükséges).
* Blokkszintű szinkronizáció (__syncthreads()): Megakadályozza a blokkon belüli data race-eket. Minden szálnak el kell érnie a korlátot (barrier), mielőtt továbbhaladnak.
   * Kritikus szabályok: A teljes grid globálisan nem szinkronizálható (ez biztosítja a blokkok független ütemezhetőségét). Továbbá __syncthreads() tilos feltételes elágazás (if) egyik ágába helyezni, mert a másik ágra futó szálak kikerülik, ami örökös elakadáshoz (deadlock) vezet.

#### 2. Atomikus műveletek (atomic*)

* Működés: Hardveresen támogatott, oszthatatlan Read-Modify-Write műveletek, amelyek versenyhelyzet (race condition) nélkül módosítanak közös memóriaterületet.
* Támogatás: Kepler architektúrától globális memóriában, Maxwell architektúrától pedig shared memory-ban is hardveresen gyorsítottak (32 és 64 bites szavakra).
* Kulcsfüggvény (atomicAdd): old = atomicAdd(addr, val); — egyetlen atomi lépésben hozzáadja val-t a *addr címen lévő értékhez, és visszaadja a módosítás előtti értéket. (További műveletek: atomicSub, atomicExch, atomicMin, atomicMax, atomicCAS, bitműveletek).

#### 3. GPU profilozó eszközök és teljesítményelvek



| Eszköz | Fókusz és használat |
| --- | --- |
| nvprof | Parancssori profilozó (Nsight Systems elődje), Google Colabban is azonnal futtatható (nvprof ./program). Az --print-gpu-trace kapcsolóval időrendi táblázatot ad a memóriaműveletekről és kernelekről. |
| Nsight Systems | Rendszerszintű idővonal (system-wide timeline): a CPU-folyamatok, API-hívások (cudaMalloc, cudaMemcpy) és GPU-kernelek közötti rések, indítási késleltetések (launch overhead) vizsgálatára. Python API-val automatizálható. |
| Nsight Compute | Kernel-szintű mélyelemzés: SM-kihasználtság, Roofline-modell, throughput metrikák és PTX/SASS disassembly utasításonkénti szűk keresztmetszetek kereséséhez. |

* Mikor éri meg GPU-ra vinni egy feladatot?: Ha a hasznos kernel-számítás ideje elég hosszú ahhoz, hogy elfedje a host oldali launch overhead-et (~250 µs), a lassú cudaMalloc foglalást és a cudaMemcpy adatátvitelt (latency hiding, cél a 80–90%+ GPU kernel-arány).

#### 4. Esettanulmány: Hisztogramszámítás (CPU vs. Naiv GPU vs. Shared Memory GPU)

A feladat embarrassingly parallel jellegű, mert a bemeneti tömb elemei függetlenül sorolhatók be az egyenlő szélességű vödrökbe (bin-ekbe).
Közös vödörindex-számító függvény (__host__ __device__)
A __host__ __device__ minősítőkkel mindkét architektúrára lefordul, a __forceinline__ pedig megszünteti a függvényhívási költséget:
```cpp
__host__ __device__ __forceinline__ int calc_bin(float item, float min, float max, float bin_width) {
   return (int)((item - min) / bin_width);
}
```

A két GPU-implementáció összehasonlítása
1. Naiv globális memóriás verzió (histogram_kernel_naive):
   * Minden szál egy bemeneti elemet dolgoz fel (idx = blockIdx.x * blockDim.x + threadIdx.x), és közvetlenül a lassú globális memóriában növeli a számlálót: atomicAdd(bins + calc_bin(...), 1);.
   * Hátrány: Az összes blokk összes szála ugyanazokat a globális memóriacímeket támadja (high atomic contention), ami sorba állítja a memóriaműveleteket.
2. Shared Memory alapú verzió (histogram_kernel_shared):
   * 1. fázis (Inicializálás): Az első num_bins darab szál lenullázza a blokk saját extern __shared__ int bins_shared[] tömbjét, majd __syncthreads() szinkronizálja a blokkot.
   * 2. fázis (Lokális gyűjtés): Minden szál a gyors shared memory-ban végez atomikus növelést (atomicAdd(bins_shared + bin_idx, 1)), így a versengés csak a blokkon belüli szálakra korlátozódik.
   * 3. fázis (Visszaírás globálisba): Az első num_bins darab szál egy-egy atomicAdd(bins + threadIdx.x, bins_shared[threadIdx.x]) művelettel összesíti a blokk részeredményét a globális bins tömbbe.
   * Eredmény: Nagy bemeneti tömb (pl. 100 000 elem) és több bin (pl. 20) esetén a globális atomikus ütközések drasztikus csökkenése miatt jelentős gyorsulást ér el a naiv kernelhez képest.

---

## 2. rész – Kollektív műveletek és redukció

- Előadás: GPU 20251017 class3 2
- Videó: https://www.youtube.com/watch?v=HXX9KlstSV0
- Eredeti jegyzet: https://gemini.google.com/app/416952fdbf96ba5a

### Redukciós fák, párhuzamosítás és szinkronizáció

* Témabevezetés – Kollektív műveletek és redukció: Az óra második részének központi témája a kollektív műveletek közül a redukció, amelyben minden párhuzamos szál beszáll egy közös számításba (hasonlóan az MPI adatszétosztás/visszagyűjtés műveleteihez). Tipikus példája a tömbelemek összegzése (sorösszeg) vagy a globális minimum/maximum kiválasztása.
* Szekvenciális vs. CUDA megközelítés: Szekvenciális esetben egy egyszerű for ciklussal O(N) lépésben megoldható a feladat. Ezzel szemben CUDA-ban nincs beépített globális bevárakozás a szálak között: csak egy-egy blokkon belül tudunk szinkronizálni, és nincs kész, általános könyvtári megoldás teljes tömbökre.
* Warp-szintű korlátok és a redukciós fa: Bár létezik beépített warp-szintű redukció (__reduce_sync), ez kizárólag 32 elemre (egy warp méretére) működik. Nagyobb adathalmazokhoz saját algoritmust kell implementálnunk: az órán a legegyszerűbb stratégiát, a redukciós fát tekintjük át, ahol minden elem összeművelődik a szomszédjával, így logaritmikus, O(log2​N) lépésszámmal előállítható a végeredmény.

* Többblokkos redukció problémája: Amíg a redukció egyetlen blokkon belül zajlik, a blokkszintű szinkronizációval minden gond nélkül működik, ám ha az adathalmaz több blokkra terjed ki, a blokkok közötti közvetlen szinkronizáció hiánya miatt külön megoldásra van szükség. Erre alkalmazhatunk atomikus műveleteket, vagy több, egymás után meghívott redukciós kernelt.
* A klasszikus redukciós fa hátránya CUDA-ban: A szomszédos elemeket párosító redukciós fa CUDA architektúrán kevésbé előnyös, mivel a műveletek előrehaladtával nagyon szakadozottá (fragmentálttá) válik az elérendő memóriaterület.
* Parciális redukció és kétlépcsős kernelhívás: A megoldás a parciális redukció, amely végigmegy az adott blokk elemein, és előállítja a blokk részeredményét (ezt először globális memóriában, később shared memory-ban valósítjuk meg). Mivel két egymás után indított CUDA kernel garantáltan szekvenciálisan (egymás után) fut le, az első kernel kimenti a blokkok részeredményeit a globális memóriába, majd egy második blokkredukciós kernel összegzi ezeket a részeredményeket.

* Kétlépcsős redukciós folyamat áttekintése: Az első kernel a blokkszintű részeredményeket egy módosított redukciós gráffal állítja elő és menti ki a globális memóriába, majd egy második kernel végrehajtja ugyanezt a blokkredukciót ezen a részeredmény-szeleten. A példában az összeadásos (szummázó) redukciót nézzük végig.
* Memóriafragmentáció és coalesced memory access: Ha szomszédos elemeket párosítunk össze, az fragmentálja a memóriát. A CUDA hardver viszont azt szereti, ha az egymás melletti szálak egymás melletti memóriaterületeket olvasnak be (coalesced memory access), mert így vektorosan, párhuzamosan tudja áthozni az adatokat a memóriából.
* A módosított redukciós fa (felezős elv) és a kernel felépítése: A fragmentáció elkerülése érdekében a blokkot mindig kettéfelezzük: a felső rész elemeit összeműveljük az alsó rész megfelelő elemeivel, és ezt ismételjük, amíg egyetlen részeredmény marad, amit kiírunk a globális memóriába. A kernel ehhez megkapja a bemeneti (idata) és kimeneti (odata) tömböket, majd meghatározza a szál blokkon belüli és globális azonosítóját a nagy memóriatömb helyes címzéséhez.

* Globális indexelés (My ID) és stride alapú redukció: A szálak blokkon belüli és globális azonosítójának meghatározása után egy for ciklussal lépdelünk végig a redukció szintjein. A lépéstávolságot (stride / s) a blokkméret feléről (blockDim.x / 2) indítjuk: például 8 elemű blokk esetén a 0. indexű szál a 4. indexű elemmel végzi el az összeadást.
* Biteltolás (>>= 1) az osztás helyett: A ciklus addig fut, amíg a stride nagyobb nullánál (hogy önmagával ne adjunk össze elemet), és minden iterációban megfelezzük a stride >>= 1 jobbra biteltoló operátorral. Bár a modern fordítók már optimalizálják a /= 2 műveletet, régi architektúrákon a bitshift sokkal gyorsabb volt az egész osztásnál.
* Feltételes összeadás és blokkszintű szinkronizáció: Csak a blokk aktív felébe eső szálak adják hozzá saját értékükhöz a stride távolságra lévő elemet. Minden iterációs lépés végén kötelező a szinkronizáció (__syncthreads()), nehogy bármelyik szál előreszaladjon, és a következő körben még frissítetlen, félkész részeredményt olvasson ki a memóriából.

* Miért kötelező a szinkronizáció minden iterációban (Lane-ek és versenyhelyzet): CUDA terminológiában a szálakat lane-eknek is hívják. Ha egy szál előreszaladna a ciklusban, előfordulhatna, hogy olyan értéket próbál kiolvasni a memóriából, amelyet a másik szál az előző iterációs lépésben még nem írt meg. A __syncthreads() garantálja, hogy az adott szintű részösszeg már helyesen ott van a memóriában, mielőtt a következő iteráció elindulna.
* A kétlépcsős redukció lezárása: A ciklus végén minden blokk 0. indexű eleme tartalmazza az adott blokk részeredményét. Ezután meghívunk egy második kernelt, amelyben már csak egyetlen blokk fut: ez ugyanazzal a logikával végigredukálja a blokkok részeredményeit, előállítva a végső összeget.
* Áttérés az élő kódolásra – CPU referencia függvény: Az elmélet után az oktató átvált a kódra: a korábbi hisztogram példából átveszi a randomArray és constantArray segédfüggvényeket, majd megkezdi a CPU-s referencia redukció (a klasszikus sorösszeg programozási tétel) megírását egy float tömbre.

### CPU referencia és tesztadatok

* CPU referencia redukció (sorösszeg) megírása: Az oktató befejezi a float tömb elemeit összegző szekvenciális referencia függvényt, amely egy sum változóban halmozza fel az értékeket (a klasszikus sorösszeg programozási tétel).
* A main függvény és a tesztadatok előkészítése: A hisztogram példából átveszi a length, grid, block változókat, valamint a randomArray függvényt a bemeneti tömb véletlenszerű feltöltéséhez.
* Demonstrációs indítási konfiguráció: Mivel a kezdeti naiv kernel még nem kezel általános (nem 2-hatvány vagy csonka) méreteket, demonstrációs célból szép páros konfigurációt állít be: 16 szál/blokk és 8 blokk mérettel indítja a tesztet (összesen 128 elemre).

* Tömbméret kiszámítása dim3 dimenziókból: A bemeneti tömb teljes elemszámát (length) közvetlenül a block.x * grid.x szorzatként állítja be (megjegyezve, hogy az 1D konfigurációhoz nem is kötelező a dim3 típus használata, egyszerű unsigned int is elegendő lenne).
* Host-oldali tömb (h_array) lefoglalása és feltöltése: A megfelelő méret meghatározása után lefoglalja a host-oldali bemeneti tömböt, majd a randomArray függvénnyel és rögzített seed-del feltölti véletlen lebegőpontos értékekkel.
* Referencia-számítás (sumCPU) előkészítése: Létrehoz egy float sumCPU változót, amelybe meghívja a korábban megírt szekvenciális referencia függvényt, hogy legyen egy biztos ellenőrző (kontroll) érték a későbbi GPU-s eredmények validálásához.

* Változó-elnevezések egységesítése: Az oktató javítja a korábban h_array_CPU-nak nevezett bemeneti tömb nevét sima h_array-re, mivel a bemeneti adatok közösek lesznek a CPU-s és a GPU-s futtatáshoz is; csak az eredményváltozókat (sumCPU, illetve később a sumGPU) különbözteti meg.
* A referencia-eredmény kiíratása: Elkészíti a konzolos kimenet formázását (printf), amely tabulátorokkal elválasztva, 4 tizedesjegy pontossággal (%.4f) jeleníti meg a CPU és a GPU által számított részösszegeket (egyelőre csak a sumCPU értékkel).
* Fordítás és futtatás Debug módban: Kijavít egy elgépelést (hiányzó szóközt), beállítja a megfelelő projektet, majd Debug konfigurációban lefordítja és lefuttatja a programot, amely visszaadja az első CPU-s referenciaösszeget.

### Globális memóriás redukciós kernel

* CPU-s referenciaösszeg ellenőrzése Excellel: Az oktató kiíratja a bemeneti tömb elemeit, és Excelben is kiszámolja a szummát, hogy megbizonyosodjon róla, a CPU-s referencia függvény pontosan számol.
* A globális memóriás redukciós kernel elkezdése: Megkezdődik a CUDA kernel (__global__ void reduce...) megírása, amely bemenetként megkapja a float* input és output tömböket. A demonstráció során páros blokk- és grid-méretekkel dolgozik, hogy a mögöttes algoritmikus logika tisztán látható legyen.

* Globális index és stride alapú ciklus felépítése: Az oktató kiszámítja a szál globális lineáris indexét (blockIdx.x * blockDim.x + threadIdx.x), majd elindítja a redukciós for ciklust, amelyben a lépéstávolság (stride) blockDim.x / 2-ről indul, és minden körben feleződik (stride >>= 1), amíg stride > 0. (Megjegyzi, hogy az újabb fordítók a /= 2 osztást is ugyanilyen hatékonyra optimalizálják, a bitshift leginkább a régebbi architektúrák öröksége).
* Részösszegek képzése a bal oldali szálakkal: Ha a blokkon belüli szálindex (threadIdx.x) kisebb, mint az aktuális stride, a szál hozzáadja saját eleméhez a stride távolsággal eltolt párját (idx + stride).

* Blokkszinkronizáció és részeredmény kiírása: A stride ciklus minden lépésében kötelező meghívni a __syncthreads() függvényt az adatkoherencia biztosításához. A ciklus lefutása után a blokk 0. indexű szála (threadIdx.x == 0) kiírja a blokk végső részösszegét a kimeneti tömb megfelelő helyére.
* Két tipikus programozási hiba javítása:
   * Kimeneti indexelés (blockIdx.x vs. threadIdx.x): A kimeneti tömbbe nem a threadIdx.x helyre kell írni, hanem a blockIdx.x indexre, hiszen minden blokk egyetlen saját részeredményt állít elő.
   * Helyben (in-place) módosítás a bemeneti tömbön (array_in): A köztes összeadásokat nem szabad közvetlenül az array_out tömbön végezni, mert az csak blokkszámú (gridDim.x) hosszúságú; a részösszegeket a nagy array_in tömbben kell képezni, majd a legvégén a globális array_in[idx] elemet kell kimásolni az array_out[blockIdx.x] helyre.

* Globális memóriás redukciós kernel lezárása: A blokkredukció végén a nagy bemeneti tömbből (array_in[idx]) írja ki a részeredményt a kimenetbe (megjegyezve, hogy a későbbi shared memory-s verziónál itt majd a lokális tömb 0. elemét másoljuk ki). Ezzel elkészül a globális memórián dolgozó kernel.
* Device pointerek és memóriafoglalás (cudaMalloc): A main függvényben deklarálja a float* d_array_in és float* d_array_out mutatókat, majd hibakezeléssel (cudaErrorCheck) lefoglalja számukra a memóriát a GPU-n:
   * d_array_in: a teljes bemeneti tömb méretét (length * sizeof(float)) kapja meg.
   * d_array_out: csak a blokkok számának megfelelő méretet (grid.x * sizeof(float)) igényel a részeredmények tárolásához.

* reinterpret_cast és memória-inicializálás: A cudaMalloc mutatóátadásánál a reinterpret_cast<void**>(&d_array_in) használatát emeli ki a fordító és a szintaxisellenőrző hibajelzéseinek elkerülésére (utalva a korábbi órán megosztott cppreference dokumentációra is).
* Adatmásolás a GPU-ra (cudaMemcpy): Hibakezelés mellett átmásolja a bemeneti adatokat a host-oldali h_array tömbből a device-oldali d_array_in tömbbe (cudaMemcpyHostToDevice). A d_array_out tömböt nem szükséges előre inicializálni, mert a kernelek felülírják a blokkok részeredményeivel.
* Az első redukciós kernel elindítása: A reduceCPU hívás után elindítja az első lépcsős reduceKernel<<<grid, block>>>(d_array_in, d_array_out) hívást, amely elvégzi a blokkon belüli parciális redukciót.

* A második redukciós kernel indítása (1 blokkal): Az első kernel után közvetlenül elindítja a második reduceKernel hívást <<<1, grid>>> konfigurációval. Mivel a két kernel egymás után garantáltan szekvenciálisan fut le, az egyetlen blokkban elindított grid.x darab szál végigredukálja a korábbi blokkok részeredményeit.
* Hibakezelés és erőforrás-felszabadítás (cudaFree): Elhelyez egy hibakezelő ellenőrzést (cudaErrorCheck), majd a memóriaszivárgás elkerülése érdekében felszabadítja mindkét device-oldali tömböt (d_array_in és d_array_out) a cudaFree hívásokkal.
* A végeredmény visszamásolásának előkészítése: A második redukció végén a teljes tömb végső összege a d_array_out tömb 0. indexű elemében áll elő. Ennek átvételéhez deklarálja a host-oldali float sumGPU változót, és elkezdi a cudaMemcpy hívás megírását.

* A végeredmény visszamásolása és egy fontos javítás: Az oktató cudaMemcpy hívással (cudaMemcpyDeviceToHost) visszamásolja az egyetlen float méretű végeredményt a d_array_out[0] címéről a host-oldali &sumGPU változóba. Közben észrevesz és javít egy hibát: a második kernelhívásnál mindkét paraméterként (array_in és array_out helyére is) a d_array_out tömböt kell átadni, hiszen ekkor már kizárólag a blokkok részeredményeit redukáljuk tovább helyben.
* A cudaFree hívások sorrendje és a kiíratás kiegészítése: Mivel a sumGPU egy skalár változó, közvetlenül a memóriacímét (&sumGPU) adja át a másoláshoz (ügyelve arra, hogy a felszabadítás előtt történjen meg az olvasás), majd kiegészíti a konzolos kiíratást a GPU címkével és a sumGPU értékével.
* Sikeres fordítás és futtatás: Lefordítja a programot, és megjegyzi, hogy bár a demó most szándékosan szép páros blokk- és tömbméretekkel dolgozik (a csonka blokkokat kezelő határellenőrzések, például az idx + stride < length feltételek elhagyásával a kód átláthatósága érdekében), a GPU és a CPU pontosan ugyanazt az eredményt adja vissza.

### Shared memory alapú redukció

* Globális memóriás redukció lezárása és áttérés a shared memory-ra: A konzolos formázás (tabstopok) igazítása után lezárul a globális memóriás megoldás áttekintése, és az oktató rátér az óra fő témájára: hogyan gyorsítható a blokkszintű redukció shared memory használatával.
* Miért éri meg a shared memory a globális memória helyett? Ahelyett, hogy a redukció minden egyes lépésében a lassú globális memóriát olvasnánk és írnánk, blokkonként egyszer kimásoljuk a bemeneti szeletet a blokk saját shared memory területére. Az összes köztes összeadást itt végezzük el, majd a végén kizárólag a blokk kész részeredményét írjuk vissza a globális memóriába.
* Globális memóriaforgalom drasztikus csökkentése és SM-közelség: Ezzel a módszerrel a globális memóriaműveletek száma a töredékére csökken (blokkonként csupán egyszeri beolvasás és egyszeri kiírás történik), miközben a számítások a Streaming Multiprocessorokhoz (SM) fizikailag nagyon közel eső, rendkívül gyors on-chip memóriában futnak.

* További redukciós stratégiák áttekintése: A reduction.pdf prezentáció alapján az oktató röviden felvázolja, milyen más irányok léteznek a redukcióra:
   * Atomikus műveletek (atomicAdd): A második redukciós kernel elhagyható úgy is, ha a blokkok részeredményeit egy ciklusban atomikus összeadásokkal gyűjtjük össze.
   * Triviális (egyszálas) redukció: Létezik az a naiv megoldás is, amikor egyetlen GPU-szálat indítunk el, amely végigiterál a tömbön, de ez a GPU-t gyakorlatilag egy lassú egymagos processzorrá degradálja, így teljesen célszerűtlen.
* A shared memory-s redukció működési sémája: A folyamat három jól elkülönülő szakaszból áll:
   1. A globális memóriából bemásoljuk a blokkhoz tartozó adatszeletet a lokális shared tömbbe (sdata).
   2. A gyors shared memory-n belül hajtjuk végre a szinkronizáció-intenzív redukciós lépéseket.
   3. A végeredményt visszamásoljuk a globális memóriába.
* Kódkiegészítés indítása: Az oktató megkezdi a meglévő kernel átalakítását a shared memory-s változatra.

* Dinamikus shared memory tömb deklarálása: Az oktató a kernelen belül az extern __shared__ float array_shared[]; szintaxissal deklarálja a blokk lokális gyorsítótárát, amelynek méretét majd kernelindításkor adjuk meg dinamikusan.
* Globális adatok betöltése a shared memory-ba: A blokk minden egyes szálának be kell töltenie a saját elemét a globális memóriából a lokális tömbbe: array_shared[threadIdx.x] = array_in[idx];. Itt a blokkon belüli indexszel (threadIdx.x) címezzük a shared tömböt, míg a globális indexszel (idx) a nagy bemeneti tömböt.
* Kötelező szinkronizáció betöltés után: Mivel a teljes blokk adatai a shared memory-ba kerülnek, és a következő lépésben a szálak már egymás elemeit fogják olvasni, közvetlenül a betöltés után kötelező kiadni egy __syncthreads() hívást.

* Miért kötelező a szinkronizáció a betöltés után? Az oktató megjegyzi, hogy ha a __syncthreads() hívást eltávolítanánk a shared memory-ba töltés és a számítás közül, a szálak aszinkron módon, még üres vagy félkész memóriacellákból olvasnának, ami teljesen hibás eredményhez vezetne.
* A stride alapú redukciós ciklus a shared memory-ban: Ugyanazt a felező (stride >>= 1) for ciklust futtatjuk le, mint korábban, de most a globális tömb helyett a lokális array_shared tömbben dolgozunk: ha threadIdx.x < stride, akkor array_shared[threadIdx.x] += array_shared[threadIdx.x + stride];.
* Lépésenkénti szinkronizáció és részeredmény kiírása: Minden iterációs szint végén ismét __syncthreads() hívás áll, így a ciklus végére a blokk teljes részösszege az array_shared[0] elembe kerül. Végül a blokk első szála (threadIdx.x == 0, azaz az első warp első lane-je) kimásolja ezt az egyetlen értéket a globális kimeneti tömb megfelelő helyére (array_out[blockIdx.x] = array_shared[0];).

* A shared memory-s kernel folyamatának összegzése: Az oktató röviden visszatekint a teljes kernelre: a globális adatok egyfajta cache-ként betöltődnek a shared memory-ba, ezt kötelező szinkronizáció követi, majd a redukciós gráfon lépdelve mindig a blokk alsó felébe eső szálak adják hozzá a stride távolságra lévő elemeket a gyors shared memory-n belül. A végén kizárólag a threadIdx.x == 0 szál írja ki az array_shared[0] részeredményt a globális array_out[blockIdx.x] helyre.
* Dinamikus shared memory méret megadása indításkor: A main függvényben lemásolja a kétlépcsős kernelhívást, és átállítja a shared memory-s kernelre. Mivel a kernelben az extern __shared__ szintaxist használta, a kernelindítás harmadik paraméterében (<<<grid, block, sharedMemBytes>>>) bájtokban meg kell adni a lefoglalandó shared memory méretét:
   * Első kernelhívás: block.x * sizeof(float) méretű shared memory-t kér, mivel blokkonként ennyi elemet tárolunk el.

* A második shared memory-s kernelhívás paraméterezése: A második lépcsős kernelindításnál (<<<1, grid, grid.x * sizeof(float)>>>) a dinamikus shared memory méretét a grid.x * sizeof(float) értékre kell állítani, hiszen itt egyetlen blokkban a korábbi grid méretének megfelelő számú (például 8) szál dolgozik.
* A shared memory-s verzió tesztelése: Az oktató kikommentezi a korábbi naiv (globális memóriás) kernelhívásokat, majd lefuttatja a programot, és ellenőrzi, hogy a shared memory-s változat is pontosan ugyanazt a végeredményt adja, mint a CPU-s referencia.
* Problémaméret növelése profilozáshoz: Annak érdekében, hogy érdemi futásidő-különbséget tudjon mérni, megnöveli a konfigurációt 256 szál/blokk és 64 blokk méretre (összesen 16 384 elem), majd átvált Release módra a fordítási optimalizációk bekapcsolásához.

### Profilozás és teljesítmény-összehasonlítás

* Profilozás Nsight Compute-tal (shared kernel): Miután Release módban lefordította és lefuttatta a programot (ellenőrizve az eredmények egyezését), az oktató betölti a futtatható fájlt az Nsight Compute profilozóba. A mérésben jól látszik a két egymást követő reduceKernelShared hívás (először 64 blokkal, másodszor 1 blokkal), és a teljes futási idő nagyjából 6,3 mikroszekundum körül alakul.
* Összehasonlító mérés előkészítése a naiv kernelre: Ezután visszakapcsolja a korábbi globális memóriás (naiv) kernelt, és elindítja annak profilozását is, hogy megvizsgálja, mekkora problémaméretnél jelentkezik számottevő teljesítménykülönbség a két megoldás között.

* Kis problémaméret vs. skálázás (1024 szál × 256 blokk): A 256 szál × 64 blokkos méreten a naiv (globális memóriás) és a shared memory-s kernel nagyjából azonos idő alatt futott le, mivel kis adatméretnél még nem mutatkozik meg érdemben a memóriahierarchia előnye. Ezért az oktató megnöveli a konfigurációt a maximális 1024 szál/blokk és 256 blokk méretre (262 144 elem).
* Valós mérési eredmények Nsight Compute-ban (~22%-os gyorsulás): A nagyobb problémaméreten már jól mérhető a különbség: míg a globális memórián dolgozó naiv kernel futásideje nagyjából 45 mikroszekundum körül alakul, addig a shared memory-s változat 34 mikroszekundum alatt végez (~10–11 mikroszekundumos javulás).
* A optimalizációs lehetőségek kontextusa: Hangsúlyozza, hogy ezzel még csak a redukciós optimalizációk felszínét kapargatjuk, és megnyitja a kapcsolódó prezentációt a további fejlett technikák bemutatásához.

### További redukciós optimalizációk

* Interleaved vs. Sequential Addressing (szekvenciális címzés): A prezentáció alapján az oktató összeveti a fa-alapú redukciós stratégiákat: a mi implementációnk eleve a fejlettebb sequential addressing (felezős, egymást követő memóriaterületeket olvasó) megközelítéssel indított, nem a szomszédos elemeket párosító (interleaved) módszerrel.
* Shared Memory Bank Conflict elkerülése: A shared memory-ban különösen fontos elkerülni a szomszédos párosítást, mert az nemcsak fragmentálja a memóriát, hanem gyakori shared memory bank conflict-ot is okoz: ilyenkor több szál próbálja egyszerre olvasni ugyanazt a memóriabankot/cellát, ami szerializálja (sorba állítja) a műveleteket. (A bank konfliktusok részleteire a következő órán tér majd vissza.)
* Következő optimalizáció – Első összeadás betöltéskor (First Add During Load): A sequential addressing utáni következő lépcsőfok, hogy már a globális memóriából a shared memory-ba történő bemásoláskor elvégzünk egy első összeadást. Így eleve feleakkora gridet indítunk el, mivel minden szál rögtön két, egymástól adott offsettel eltolt elem összegét tölti be a lokális gyorsítótárba.

* Az utolsó warp redukciója (Warp-level Reduction / Unroll Last Warp): Amikor a redukció során a stride 32 alá csökken, már csak egyetlen warp (32 szál) végez aktív munkát. Mivel egy warp minden szálán egyszerre, szinkron módon (SIMT) futnak az utasítások, a felesleges __syncthreads() hívások elhagyhatók: régebbi megoldásokban manuálisan (vagy C++ template-ekkel) hajtogatták szét (unroll) az utolsó 32 elem összeadását.
* Beépített CUDA warp-szintű redukciós függvények (__reduce_sync): A modern CUDA Programming Guide már kínál hardveresen támogatott warp-redukciós műveleteket (__reduce_add_sync stb.), amelyekkel a ciklust elég csak stride > 32-ig futtatni, az utolsó 32 elemet pedig egyetlen warp-szintű művelettel lehet azonnal összegezni.
* Összegzés és óra lezárása: A párhuzamos redukció optimalizálása rendkívül mély témakör, amely a végtelenségig finomítható, de az óra keretein belül ezzel lezárul a második blokk anyaga.

### Vizsgafelkészítő összefoglaló


#### 1. Kollektív műveletek és a redukció alapjai

* Kollektív műveletek: Olyan párhuzamos algoritmikus minták, amelyekben minden szál (vagy folyamat) részt vesz egy közös számítási feladatban (pl. MPI-ban az adatszétosztás és visszagyűjtés).
* Redukció (Reduction): Egy N elemű tömb elemeinek egyetlen skalár értékké történő összevonása valamilyen asszociatív bináris művelettel (pl. összegzés/sorösszeg, globális minimum/maximum keresése).
   * Szekvenciális futásidő: O(N) egyetlen for ciklussal.
   * Párhuzamos (fa-alapú) futásidő: O(log2​N) lépésszám, mivel minden iterációs szinten megfeleződik az aktív elemek száma.
* CUDA-specifikus korlátok és kihívások:
   * Nincs általános, teljes tömbre működő beépített könyvtári primitív; a szálak csak blokkon belül szinkronizálhatók (__syncthreads()), a blokkok között nincs közvetlen hardveres bevárakozás egyetlen kernelhíváson belül.
   * A beépített warp-szintű redukció (__reduce_add_sync stb.) kizárólag 32 elemre (egy warp méretére) használható.

#### 2. Redukciós fák és memória-hozzáférési minták



| Megközelítés | Párosítási logika | Hardveres hatás CUDA-ban |
| --- | --- | --- |
| Interleaved Addressing (szomszédos párosítás) | A 0. a 1.-vel, a 2. a 3.-mal stb. művelődik össze, majd lépésenként duplázódik az ugrásköz (1, 2, 4...). | Kedvezőtlen: Szakadozottá (fragmentálttá) teszi a memóriahozzáférést, rontja a coalesced memory access-t, shared memory-ban pedig bank conflict-ot okoz. |
| Sequential Addressing (felezős megközelítés) | A blokkot kettéfelezzük: a felső (bal) fél szálai a stride = blockDim.x / 2 távolságra lévő alsó (jobb) fél elemeivel művelődnek össze, majd stride >>= 1. | Előnyös: Egymás melletti szálak egymás melletti memóriacímeket olvasnak (coalesced access), és minimalizálja a shared memory bankkonfliktusokat. |


#### 3. Kétlépcsős redukciós architektúra (Multi-block megoldás)

Mivel a blokkok között nincs globális szinkronizáció, a teljes tömb redukcióját két egymást követő kernelhívásra bontjuk (kihasználva, hogy ugyanabban a CUDA streamben két egymás után indított kernel garantáltan szekvenciálisan fut le):
1. 1. lépcső (Parciális blokkredukció): <<<grid, block>>> konfigurációval elindulva minden blokk kiszámítja a saját adatszeletének részeredményét, amelyet a threadIdx.x == 0 szál kiír a globális d_array_out[blockIdx.x] tömbbe.
2. 2. lépcső (Végső blokkredukció): <<<1, grid>>> konfigurációval (egyetlen blokkban grid.x szállal) ugyanaz a kernel végigredukálja a d_array_out tömbben tárolt részeredményeket. A végső összeg a d_array_out[0] elembe kerül.
(Megjegyzés: Alternatívaként a 2. kernel helyett atomicAdd is használható a részeredmények összegzésére, míg az egyetlen GPU-szállal végzett ciklus teljesen kerülendő, mert egy lassú CPU-maggá degradálja a GPU-t.)

#### 4. Implementációk: Globális vs. Shared Memory

A) Naiv (globális memóriás) kernel
Minden iterációs lépésben közvetlenül a globális memóriában (array_in) olvassa és írja a részeredményeket.
```cpp
__global__ void reduceKernelGlobal(float* array_in, float* array_out) {
   int idx = blockIdx.x * blockDim.x + threadIdx.x;

   for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
       if (threadIdx.x < stride) {
           array_in[idx] += array_in[idx + stride];
       }
       __syncthreads(); // Kötelező: megelőzi a versenyhelyzetet a következő kör előtt
   }

   if (threadIdx.x == 0) {
       array_out[blockIdx.x] = array_in[idx];
   }
}
```

B) Shared Memory-s kernel
A globális memóriából blokkonként egyszer betöltjük az adatokat a Streaming Multiprocessorhoz (SM) közeli, gyors shared memory-ba, ott végezzük el a log2​(blockDim.x) lépéses redukciót, majd csak a végeredményt írjuk vissza globális memóriába.
```cpp
__global__ void reduceKernelShared(const float* array_in, float* array_out) {
   extern __shared__ float array_shared[];
   int idx = blockIdx.x * blockDim.x + threadIdx.x;

   // 1. Betöltés globális memóriából shared memory-ba + szinkronizáció
   array_shared[threadIdx.x] = array_in[idx];
   __syncthreads();

   // 2. Redukció gyors on-chip shared memory-ban
   for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
       if (threadIdx.x < stride) {
           array_shared[threadIdx.x] += array_shared[threadIdx.x + stride];
       }
       __syncthreads();
   }

   // 3. Blokkszintű részeredmény kiírása globális memóriába
   if (threadIdx.x == 0) {
       array_out[blockIdx.x] = array_shared[0];
   }
}
```

* Host-oldali indítás (extern __shared__ esetén): A kernelkonfiguráció 3. paraméterében bájtokban kell megadni a dinamikus shared memory méretét:
   *       1. hívás: reduceKernelShared<<<grid, block, block.x * sizeof(float)>>>(d_in, d_out);
   *       2. hívás: reduceKernelShared<<<1, grid, grid.x * sizeof(float)>>>(d_out, d_out);
* Gyakori buktatók:
   * A stride >>= 1 biteltolás régebbi fordítókon gyorsabb volt az egész osztásnál (/= 2), de a modern fordítók már automatikusan optimalizálják.
   * Minden __syncthreads() elhagyása adathibához (race condition) vezet, mert a szálak (lane-ek) még frissítetlen memóriacellákat olvashatnak ki.
   * A demonstrációs kód szép páros / 2-hatvány méreteket feltételez; általános tömbméreteknél határellenőrzésre (idx < length és threadIdx.x + stride < blockDim.x) van szükség.

#### 5. Nsight Compute profilozási eredmények (Release mód)

* Kis problémaméret (256×64=16384 elem): A shared memory-s verzió két kernelhívása összesen ~6,3 μs alatt futott le, és a naiv globális verzió is közel azonos időt produkált (kis terhelésnél a memóriahierarchia előnye még kevésbé dominál).
* Nagyobb problémaméret (1024×256=262144 elem):
   * Globális memóriás (naiv) kernel: ~45 μs
   * Shared memory-s kernel: ~34 μs (~24%-os gyorsulás a globális memóriaforgalom csökkentésével)

#### 6. További redukciós optimalizációs lépcsők

1. First Add During Load (első összeadás betöltéskor): A grid méretét eleve megfelezzük, és a szálak már a globális memóriából a shared memory-ba történő másoláskor összeadnak két, adott offsettel eltolt elemet (sdata[tid] = g_idata[i] + g_idata[i + blockDim.x]).
2. Warp-szintű redukció az utolsó 32 elemre: Amikor stride <= 32, már csak egyetlen warp aktív. Mivel a warp szálai SIMT módon szinkronban futnak, nincs szükség __syncthreads() hívásokra:
   * Régebbi módszer: az utolsó warp utasításainak manuális vagy C++ template alapú szétbontása (unroll last warp).
   * Modern CUDA megoldás: a ciklust csak stride > 32-ig futtatjuk, az utolsó 32 elemet pedig egyetlen hardveres __reduce_add_sync(0xffffffff, val) művelettel összegezzük.

---

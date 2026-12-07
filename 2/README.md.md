# GPU-programozás – 2. előadás

A két előadásrész teljes jegyzete, az eredeti összefoglalókkal és példákkal.

---

## GPU2A Programozás Alapjai

Forrásvideó: https://www.youtube.com/watch?v=rULruwzRyZI

Eredeti jegyzet: https://gemini.google.com/app/e3319712b9d32586

### Részletes előadásjegyzet

A GPU programozás második előadásának (http://www.youtube.com/watch?v=rULruwzRyZI) elején Tóth Bálint az első óra legfontosabb hardveres alapfogalmait ismétli át:
* Bevezetés és áttekintés: Ez a kurzus második órája (egyben az első online alkalom), amely az előző előadáson vett alapvető GPU-programozási fogalmak rövid felfrissítésével indul.
* A GPU eredeti célja és párhuzamossága: A GPU (Graphics Processing Unit) eredetileg videórenderelésre, képernyővezérlésre és képfeldolgozásra/képgenerálásra tervezett célhardver, amely a felépítéséből adódóan nagyfokúan párhuzamos.
* CPU vs. GPU magok felépítése:
   * CPU: Kevés számú, de magas teljesítményű, alacsony késleltetésű (low-latency), rendkívül szofisztikált és gyors komplex processzormagot tartalmaz.
   * GPU: Több ezer, nagyon egyszerű számítási magból áll.

Az előadó a GPU hardveres felépítését és a memóriaarchitektúra hierarchiáját részletezi:
* Streaming Multiprocessor (SM) és magok: A GPU nagy mennyiségű, egyszerűsített (streamline-olt) számítási magot tartalmaz, amelyek logikailag a Streaming Multiprocessorokban (SM) helyezkednek el. Maga a GPU hardveres rácsa (gridje) ezekből az SM-ekből épül fel.
* SM-en belüli memóriák és gyorsítótárak:
   * Shared Memory (megosztott memória): Az SM-en belül található dedikált memória, amelyet az adott SM-ben működő összes mag közösen tud használni.
   * Regiszterek: Közvetlenül az egyes magokhoz tartozó gyors tárhelyek (hasonlóan az L1 gyorsítótárhoz, de memóriaként könyvelendők el), amelyeket más magok nem tudnak írni vagy olvasni.
   * Cache hierarchia: Az egyes SM-eken belül L1 cache, míg az SM-ek között közösen megosztva L2 cache helyezkedik el.
* Memóriaarchitektúra hierarchiája: A hardverhez hasonlóan a memória is hierarchikus felépítésű:
   * Chipen belüli (on-chip) memória: A regiszterek és a shared memory közvetlenül a chipen, a műveletvégző egységek közelében találhatók.
   * DRAM-ban található memóriák: A global, local, constant és texture memóriák a kártya DRAM-jában foglalnak helyet. Elérésük lassabb, viszont jóval nagyobb kapacitásúak (jellemzően 40–80 GB-os GDDR5/HBM memóriák az adatközponti kártyákon, amelyeken például a nagy nyelvi modellek futnak).

Az előadó a shared memory programozhatóságát, majd a CUDA szoftveres szálarchitektúráját ismerteti:
* Shared memory és a CUDA programozási modell pillérei: A shared memory fontos tulajdonsága, hogy közvetlenül a kódból programozható. A CUDA programozási modell pontosan követi a hardver- és memóriaarchitektúrát, és három alapelemre épül: a hardveres, a memóriakezelési, valamint a szoftveres szálarchitektúrára.
* Szálak (Threads) és a SIMT modell: Mindennek az alapja a szál, amely egy számítási mag működését írja le (általában egy adatpontot rendelünk egy szálhoz a SIMT – Single Instruction, Multiple Threads – elv alapján). A szál műveleteit egy speciális függvény, a kernel definiálja (az előző órán ennek a C++ nyelvi kiegészítésekkel írt verzióját nézték meg, ezen az órán pedig a Python-alapú megoldás kerül sorra).
* Blokkok (Blocks) és ütemezés az SM-eken: A szálak 1, 2 vagy 3 dimenzióban blokkokba szerveződnek. A blokk a GPU alapvető ütemezési egysége: egy adott blokk mindig egyetlen Streaming Multiprocessoron (SM) fut.
* Blokkok függetlensége és ütemező: A blokkok egymástól teljesen függetlenek, ami lehetővé teszi, hogy a GPU hardveres ütemezője (scheduler) folyamatosan, dinamikusan indítsa el és állítsa le őket az SM-eken.

Az előadó a latency hiding mechanizmusát, a grid szerkezetét, a szálak szinkronizációját, valamint a host–device (CPU–GPU) végrehajtási modellt ismerteti:
* Latency hiding (késleltetés elrejtése): Mivel a blokkok függetlenek egymástól, ha egy blokk éppen memóriaműveletre (írásra vagy olvasásra) vár, az SM hardveres ütemezője azonnal egy másik, számításra kész blokkot tesz a helyére. Így a kontextusváltási idő gyakorlatilag eltűnik.
* Grid és szinkronizáció: A blokkok többdimenziós gridbe szerveződnek. Egy blokkon belüli szálak tudják használni a közös shared memory-t, és GPU-oldali szinkronizációs sorompóval (sync barrier) összevárhatók. A teljes grid globális szinkronizálására viszont nincs lehetőség GPU-oldalon – ez csak a host oldalról, újabb kernel-, gráf- vagy stream-indítással érhető el.
* Heterogén architektúra és a host vezérlő szerepe: A GPU egy alárendelt társprocesszor (coprocessor), amely jellemzően a PCI Express buszon csatlakozik a rendszerhez. Minden folyamatot a host (CPU) vezérel: a CPU indítja el az adatok átmásolását a rendszermemóriából (RAM) a PCIe buszon keresztül a GPU saját DRAM memóriájába, majd kiadja a parancsot a GPU-oldali kód végrehajtására.

Az előadó lezárja a heterogén memóriakezelés áttekintését, majd bevezeti a warp fogalmát és a hardveres–szoftveres megfeleltetések összefoglalását:
* Host–Device végrehajtási ciklus és architektúrák: Miután a CPU elindítja a munkát, a GPU párhuzamosan olvassa és írja a saját dedikált memóriáját, a host pedig megvárja a futás végét, majd visszamásolja az eredményt a rendszermemóriába. (Megjegyzi, hogy az Apple egységes fizikai memóriát használó megoldása ettől eltér, a kurzuson azonban a klasszikus NVIDIA dedikált memóriás architektúra az alap.)
* A Warp működése: Kiemelten fontos végrehajtási egység a warp, amely 32 szálból áll. Ez a 32 szál mindig egyszerre, szinkronban fut a GPU magjain, és fizikailag pontosan ugyanazt az alacsony szintű gépi utasítást hajtják végre egy közös utasításszámláló (instruction pointer) vezérlésével.
* Hardveres és szoftveres elemek párhuzamba állítása: A hardveres felépítés és a CUDA szoftveres modellje szorosan illeszkedik egymáshoz (a szálak és blokkok leképeződnek a számítási magokra és az SM-ekre).

Az előadó összegzi a CUDA programozási modell elemeit, majd áttér a második előadás fő témájára, a Python-alapú GPU-programozásra:
* A CUDA programozási modell összefoglalása: A hardveres hierarchia (mag → SM → GPU) pontos szoftveres megfelelői a szál → blokk → grid szintek. Miközben bármely szál elérheti a globális memóriát (a gyorsítótár-láncokon keresztül), egy blokkon belül a szálak közös shared memory-n osztoznak, és minden szál saját dedikált regiszterterülettel rendelkezik.
* Áttérés a Python környezetre: A Google Colab környezetben a korábbi CUDA C++ példák mellett ezen az órán már a Python-alapú megoldások kerülnek előtérbe, amelyek használata jóval egyszerűbb.
* Bevezető a Python–C++ kapcsolódáshoz: Az ismétlést lezárva az előadó jelzi, hogy a következő percekben a mélyebb technikai háttérrel (nem kötelező kiegészítő anyagként) folytatja, hogy érthető legyen, miként illeszkedik a Python interfész a meglévő C++ ökoszisztémához.

Az előadó a Python-alapú CUDA háttérarchitektúráját, majd a Compute Capability fogalmát vezeti be:
* Hogyan épül a Python a C++ ökoszisztémára: Az NVIDIA a Python-alapú CUDA támogatás kialakításakor nem írta újra az alapokat a nulláról, hanem a már meglévő C++ eszközparkra épített interfészt.
* Architektúrák vs. Compute Capability: Bár leegyszerűsítve gyakran azonosnak tekintik őket, a Compute Capability a gyakorlatban nem egyenlő magával a GPU-architektúrával (amelyeket az NVIDIA fizikusokról és matematikusokról nevez el, nem pedig számoz).
* Hardverfunkciók verziózása és visszafelé kompatibilitás: Azért nincs egy-az-egyben megfeleltetés az architektúrák és a Compute Capability számok között, mert az egyes generációk között van átjárás és visszafelé kompatibilitás (például egy Tesla architektúrára írt kód el fog futni a Fermi architektúrán is, csak esetleg eltérő belső hardveres implementációval). A Compute Capability valójában ezen hardveres képességek (feature-ök) verziószáma vagy mérőszáma.

Az előadó konkrét GPU-generációk Compute Capability értékeit és a hardveres funkciókhoz kötődő kompatibilitási kérdéseket tárgyalja:
* Konkrét architektúrák és Compute Capability példák: A számozás a Tesla architektúrával indult (1.x), majd az újabb generációkkal folyamatosan nőtt:
   * Ampere architektúra (pl. RTX 3050): 8.6
   * Ada Lovelace architektúra (pl. a laborban található RTX 6000 Ada, korábbi nevén Quadro): 8.x / 8.9 generáció
   * Grace Hopper: 9.0
   * Blackwell (legmodernebb adatközponti GPU-k): 10+
* Hardverfüggő függvények és visszafelé portolás: A Compute Capability határozza meg, milyen speciális hardveres utasításokat és függvényeket érünk el (például bizonyos atomikus műveletek – mint az atomic add vagy multiply – csak a Volta generációtól érhetők el natívan). Ha egy kódot régebbi (legacy) kártyákra kell visszaportolni, ezeket a műveleteket gyakran kézzel kell implementálni.
* Futásidejű lekérdezés és verzióviszonyok: Az aktuális kártya Compute Capability értéke futásidőben is lekérdezhető a runtime-tól, így beépíthető a programlogikába. A szakasz végén egy hallgatói kérdés érkezik arról, hogyan viszonyulnak ezek a számok magukhoz a CUDA verziókhoz.

Az előadó megválaszolja a Compute Capability és a CUDA Toolkit verziószámai közötti különbségre vonatkozó kérdést:
* Hardveres képesség vs. szoftveres eszközkészlet: A Compute Capability magát a fizikai hardvert (annak architektúrális funkciókészletét) írja le, míg a CUDA verzió (a CUDA Toolkit verziója) a gépünkön telepített fordító (nvcc), a könyvtárak és a runtime verziószáma – tehát a kettő nem ugyanaz.
* Visszafelé kompatibilitás a fordításnál: A CUDA Toolkit visszafelé kompatibilis: egy modern (például 13.0-s) CUDA Toolkit egyszerre képes a legújabb (Blackwell) kártyák programozására, ugyanakkor a fordítóval képes olyan kódot is generálni, amely akár az 1.0-s Compute Capability-vel rendelkező régebbi GPU-kon is elfut.
* Célarchitektúra megadása fordításkor (nvcc): C++ fordításkor a -arch=sm_xy kapcsolóval adhatjuk meg az nvcc fordítónak, hogy pontosan milyen Compute Capability értékre fordítsa le a kódot (ez akkor is lényeges, ha külső környezetekkel, például a MATLAB saját MEX GPU fordítójával dolgozunk).

Az előadó lezárja a Compute Capability gyakorlati tanácsait, majd bevezeti a PTX köztes reprezentációt és a CUDA fordítási folyamatát:
* Gyakorlati tippek a Compute Capability kezeléséhez: Kezdő szinten érdemes elkerülni a kézi verzióállítgatást; ez akkor válik kritikussá, ha ugyanazt a kódot eltérő generációjú kártyákon futtatjuk (például egy otthoni RTX 3070/3080-on és a Google Colab régebbi GPU-ján). A legbiztosabb módszer az NVIDIA hivatalos táblázatából kikeresni a pontos kártyamodellhez tartozó értéket.
* PTX (Parallel Thread Execution) köztes reprezentáció: A Compute Capability nemcsak a hardverfunkciókat, hanem a PTX nevű köztes reprezentációt is verziózza, amelyre a CUDA kernelek lefordulnak.
* A .cu fájl kettéválasztása fordításkor: CUDA C++ esetén a fordítás egy összetett láncolat. Amikor beadunk egy .cu kiterjesztésű fájlt (amely egyszerre tartalmaz host-oldali C++ és device-oldali CUDA kódot), a fordító azonnal két ágra bontja a folyamatot, és külön kezeli a CPU-s, illetve a GPU-s komponenseket.

Az előadó részletesen végigköveti, hogyan dolgozza fel a CUDA fordító külön ágon a host- és a device-oldali kódrészeket:
* Host-oldali C++ ág: Az egyik ágon a fordító a hagyományos C++ kódrészekből egy köztes C++ reprezentációt (cudafe1.cpp – amelyet igény esetén ki is lehet íratni, dumpolni a fordítóval) generál, majd ezt szabványos C++ tárgykóddá (object file) fordítja. Ez azonban még nem tartalmazza a GPU-n futó komponenseket.
* Device-oldali fordítás és PTX generálás: A GPU-oldali kódrészeket a cicc komponens fordítja le a magas szintű assemblynek számító PTX (.ptx) köztes reprezentációra.
* Cubin és Fat Binary létrehozása: A ptxas assembler a PTX kódból egy cubin fájlt állít elő, majd az összecsomagolt binárisokból összeáll a Fat Binary, amely több architektúrához tartozó gépi/köztes kódot is képes egyetlen állományban tárolni.
* Kernelindítási hívások beágyazása: Bár a forráskódban a kernelt hagyományos függvényként hívjuk meg, a valóságban a fordító ezeket a hívásokat egy stub fájl segítségével olyan CUDA Runtime hívásokká alakítja át, amelyek a CUDA meghajtón keresztül töltik be és indítják el a binárisba ágyazott GPU-kódot.

Az előadó lezárja a fordítási folyamat lépéseit, majd elmagyarázza, hogyan hat a Compute Capability a PTX utasításkészletre és a teljesítményre:
* Linkelés és a futtatható állomány összeállítása: A fordítás végén az előállított tárgykódokhoz az NVIDIA linker hozzáfűzi a szükséges CUDA és runtime könyvtárakat, majd a host linker összeállítja a végső futtatható programot (amelybe a lefordított GPU-bináris is be van ágyazva).
* Miért kritikus a Compute Capability megválasztása?: A Compute Capability határozza meg, milyen PTX utasítások kerülhetnek a kernelbe. Ha nem adjuk meg pontosan, az nvcc fordító alapértelmezés szerint gyakran egy alacsonyabb (például 7.x-es) verzióra fordít, ami a gyakorlatban érezhetően rosszabb teljesítményű kódot eredményezhet, mint ha kihasználnánk az adott kártya legújabb hardveres utasításait.
* Visszafelé kompatibilitás régebbi kártyákra: Ezzel szemben, ha kifejezetten egy régebbi Compute Capability verzióra állítjuk be a fordítót, az alacsonyabb verziószámú PTX-utasításokat generál, így a kód régebbi GPU-kon is gond nélkül le tud futni.

Az előadó a PTX és az SASS közötti különbséget tisztázza, majd a Compiler Explorer eszközön keresztül mutat be egy élő példát a lefordított CUDA kódra:
* PTX (hordozhatósági réteg) vs. SASS (natív gépi kód): A PTX egy dokumentált, alacsony szintű absztrakt utasításkészlet-architektúra, amely a hordozhatóságot (portability layer) biztosítja: egyetlen PTX program többféle GPU-ra is átvihető újrafordítás nélkül. Ezzel szemben a fizikai GPU ténylegesen az SASS (Streaming Assembly) kódot futtatja, amely már az adott kártya hardverére szabott, nem dokumentált natív gépi kód. (A PTX elvileg kézzel is írható – erre egy saját vektorösszeadási példát is felvillant –, de a gyakorlatban ez csak ritka kutatási feladatoknál fordul elő.)
* Élő bemutató a Compiler Explorer (Godbolt) felületén: Az előadó a godbolt.org eszközön keresztül szemlélteti, hogyan fordul le egy CUDA C++ kernel, milyen kiegészítő host-oldali stub hívásokat generál hozzá a fordító, és hogyan ágyazódik be a lefordított GPU-utasítássorozat a futtatható állományba.

Az előadó befejezi a Compiler Explorer bemutatót, összeköti a PTX-et a Pythonos fordítással, és kitér a CUDA C++ hibakezelésre:
* Architektúraváltás hatása a gépi kódra (Godbolt demó): Megmutatja, hogyan alakul át a lefordított Streaming Assembly (SASS) kód, ha a célarchitektúrát a régebbi Maxwell (sm_52) helyett a saját GPU-jának megfelelő Ampere (sm_86) értékre állítja át – a két kártyára teljesen eltérő gépi kód generálódik.
* Hogyan kapcsolódik mindez a Pythonhoz?: Ez a PTX-alapú fordítási mechanizmus képezi a Pythonos GPU-programozás alapját is: a későbbiekben használt Numba JIT fordító pontosan ugyanilyen PTX kódot fog generálni Python-szerű szintaxisból (ez főként teljesítményprofilozáskor válik láthatóvá).
* Hibakezelés CUDA C++-ban: Az előző órán kimaradt részletként megjegyzi, hogy minden CUDA Runtime függvény egy cudaError_t típusú hibakóddal (enum értékkel) tér vissza, így minden hívás után ellenőrizhető és visszakövethető, ha valami elromlott a futás során.

Az előadó befejezi a C++ hibakezelést, lezárja az architektúrális kitekintést, és rátér a Python-alapú GPU-programozásra:
* cudaGetLastError() segédfüggvény: C++-ban a visszatérési értékek folyamatos ellenőrzése mellett érdemes időnként meghívni a cudaGetLastError() függvényt is, amely lekérdezi a CUDA program aktuális hibaállapotát (arra az esetre, ha valahol elmaradt volna az explicit hibakezelés).
* Kérdések és interakció ellenőrzése: Az előadó rövid szünetet tart, hogy megkérdezze a hallgatókat, van-e kérdésük a Compute Capability-vel vagy a PTX-szel kapcsolatban, illetve ellenőrzi, hogy az online közvetítés hangja és képe megfelelően működik-e.

Az előadó rátér arra, miért választották a Python nyelvet a levelező tagozat GPU-programozás kurzusához, és milyen szerepet tölt be a nyelv a modern gépi tanulási és ipari környezetekben:
* Miért Python a GPU-programozáshoz?: A Python napjainkban megkerülhetetlen nyelv a tudományos számítások és a mesterséges intelligencia területén – gyakorlatilag minden jelentős AI- és kutatási pipeline Python-környezetben készül.
* Wrapper szemlélet és teljesítmény: A nagy gépi tanulási keretrendszerek (például a TensorFlow és társai) valójában többnyire C/C++-ban vannak implementálva. A Python egy kényelmes, magas szintű wrapper (burkoló) réteget biztosít hozzájuk: magát a számításigényes nyers logikát nem Pythonban írjuk (mivel interpretált nyelvként lassabb), hanem C++-ban megírt rutinokat hívogatunk meg vele.
* Ipari gyakorlat: gyors prototípusgyártás vs. éles termék: Egy hallgatói hozzászólás kapcsán (amely az ipari – például boschos – tapasztalatokra utal) megerősítik azt a bevett gyakorlatot, hogy az első kísérleti prototípusokat gyors szkripteléssel Pythonban készítik el, majd amikor a megoldás éles termékbe kerül, átírják C++-ba a maximális hatékonyság érdekében.

Az előadó tovább vizsgálja a Python-alapú GPU-programozás kompromisszumait, és rámutat a natív Python kernelek írásakor felmerülő buktatókra:
* Fejlesztési idő vs. futási teljesítmény: A Python használatával csökkentjük a programkomplexitást és a fejlesztési időt, cserébe viszont elfogadunk egy kisebb teljesítményveszteséget (performance penalty), mivel az interpreter futásideje elvihet valamit a GPU-val nyert gyorsulásból.
* Típusosság és natív kernelek buktatói: Ha nemcsak kész C++ könyvtárakat hívogatunk Pythonból, hanem magát a GPU-oldali kódot is Pythonban írjuk, szembesülünk a nyelv gyenge típusosságával. A háttérben a lefordított CUDA kód szigorúan típusos, ezért mindig pontosan figyelnünk kell a GPU-n használt tömbök adattípusaira (például előjeles vs. előjel nélküli egészek keveredése).

Az előadó elmagyarázza, hogyan működik a Python-kód lefordítása a GPU számára, valamint milyen sajátosságai vannak a dinamikusan fejlődő CUDA Python ökoszisztémának:
* Interpretálás helyett PTX-fordítás (@cuda.jit): A GPU-n nem lehetséges és nincs is értelme Python-kódot interpretálni. Ehelyett, amikor a Python interpreter végighalad a kódon és találkozik egy @cuda.jit dekorátorral ellátott függvénnyel, azt a háttérben lefordítja PTX köztes reprezentációra, memóriában tartja, és ugyanúgy hívja meg, mint egy hagyományos C++ kernelt.
* Kiforrott C++ vs. dinamikusan változó Python ökoszisztéma: Míg a szabványos C++ CUDA Toolkit több mint húszéves, egységes és alaposan dokumentált rendszer, addig a Pythonos ökoszisztéma számos különálló, esetenként átfedő modul összeépítéséből áll össze, amely dinamikusan változik (évről évre módosulhatnak az API-k, új könyvtárak jelennek meg, régiek pedig kivezetésre kerülnek).

Az előadó a CUDA Python ökoszisztéma aktuális helyzetét és az oktatási módszertanát ismerteti:
* Hivatalos CUDA Python támogatás (CUDA 13): A CUDA Toolkit 13-as verziójával hivatalosan is megjelent a CUDA Python az NVIDIA CUDA Programming Guide-ban. Bár még fiatal, frissen kiforrott rendszerről van szó, amelynél a jövőben is várhatók API-változások, a legmodernebb (state-of-the-art) eszközök közé tartozik, így érdemes megismerkedni vele.
* C++ alapokra épülő magyarázatok: Az előadó a Pythonos eszközöket minden esetben a már ismert C++ koncepciókból kiindulva mutatja be, és a prezentációkban továbbra is szerepelteti mind a C++, mind a Python megoldásokat, hogy aki szeretne C++-ban is kísérletezni, minden segédanyagot megtaláljon.
* A CUDA Python ökoszisztéma fő moduljai: Elkezdődik a legfontosabb Python-modulok áttekintése, elsőként a cuda.core csomaggal, amely a CUDA Runtime objektumorientált burkolója (wrapper), és a hagyományos C-stílusú memóriafoglaló, másoló és szinkronizáló függvények (cudaMalloc, cudaMemcpy, cudaDeviceSynchronize) Pythonos megfelelőit biztosítja.

Az előadó folytatja a CUDA Python ökoszisztéma legfontosabb építőelemeinek bemutatását:
* cuda.compute modul: Előre elkészített, optimalizált „GPU Lego kockákból” álló könyvtár, amellyel szinte natív Python kódból építhetünk GPU-val gyorsított programokat. Bár a CUDA Programming Guide ezek használatát javasolja (és későbbi órákon elő is kerülnek), most a mélyebb megértés érdekében megtanulják a kernelek közvetlen írását is.
* Saját kernelek írása könnyebb szintaxissal: Pythonban lényegesen egyszerűbb nyelvi környezetben programozhatjuk a kerneleket, mint C++-ban, és kevesebbet kell bajlódnunk a manuális memóriafoglalással és -másolással.
* CuPy (cupy): Gyakorlatilag a NumPy tömbök és adatszerkezetek GPU-ra helyezését és kezelését végző segédeszköz.
* Numba (numba): Egy JIT (Just-In-Time) fordító csomag, amely a Python szintaxis egy kijelölt részhalmazából képes közvetlenül a GPU-n futtatható, alacsony szintű kódot generálni.

Az előadó lezárja a Python ökoszisztéma elemeinek és a hivatalos dokumentációknak az áttekintését, majd rátér a telepítésre és a gyakorlati kódolásra:
* Numba JIT és a RAPIDS ökoszisztéma: Kiegészíti a Numba JIT fordító bemutatását, majd megemlíti a hivatalos CUDA Python dokumentációban felsorolt további komponenseket (például a cuFFT vagy az NVRTC elemeket), valamint a RAPIDS könyvtárgyűjteményt – ezen belül is a cuDF csomagot, amellyel hagyományos Pandas táblázatos műveleteket lehet GPU-val gyorsítva végrehajtani.
* Hivatalos dokumentációk és segédanyagok: Megmutatja az egyes komponensek dokumentációs linkjeit és a CUDA Programming Guide második, Intro to CUDA Python című fejezetét, amelyek mind az órai munkához, mind a későbbi beadandó feladathoz kulcsfontosságú források lesznek.
* Áttérés a telepítésre és a futtatásra: Az elméleti alapozás végére érve az előadó jelzi, hogy a következő szakaszban megkezdik a környezet beállítását, a csomagok telepítését és az első CUDA Python programok futtatását.

Az előadó bemutatja a telepítési lehetőségeket és megkezdi a munkát a Google Colab környezetben:
* cuda-python metacsomag és helyi telepítés: Létezik egy cuda-python nevű pip metacsomag, amely egyben telepíti az összes szükséges összetevőt, emellett az NVIDIA külön útmutatót (How-To) is biztosít a saját gépre történő telepítéshez.
* Google Colab előnyei: A Google Colab (colab.research.google.com) környezetben ezek a komponensek már előre telepítve rendelkezésre állnak, így az órai munka során nem kell külön bajlódni a telepítéssel, azonnal lehet új Jupyter jegyzetfüzetet nyitni.
* Hallgatói Python/NumPy előismeretek felmérése: Mivel a levelező órarend szerint a külön Python programozás órák csak két hét múlva indulnak, az előadó rákérdez a hallgatók aktuális Python- és NumPy-ismereteire, és jelzi, hogy egyszerűbb példákon, sorról sorra haladva nézik át a kódot.

Az előadó elindítja a Google Colab munkafüzetet, és elmagyarázza a futtatókörnyezet kiválasztását és verziózását:
* T4 GPU futtatókörnyezet kiválasztása: A Google Colab felületén a futtatókörnyezet módosításánál ki kell választani a T4 GPU opciót, és azon belül a legújabb (latest) környezetverziót.
* Verzióváltások kockázatai a felhőben: Figyelmeztet arra, hogy a Colab „latest” környezete időnként úgy frissül, hogy korábbi munkamódszerek megszűnhetnek (ahogy egy korábbi évben a CUDA fordítóhoz használt megoldások is megváltoztak a frissítések miatt). Így bár a jelenlegi (2026 őszi) környezetben minden zökkenőmentesen működik, hosszú távon a csomagverziók változása okozhat eltéréseket.
* Virtuális környezetek (venv) használata helyi gépen: A Python package és version hell elkerülése érdekében erősen ajánlja, hogy ha valaki saját számítógépre telepíti a CUDA Python eszközöket, mindenképpen külön virtuális környezetben (virtual environment) tegye azt.

Az előadó a helyi telepítési segédleteket említi, majd ellenőrzi a Google Colab GPU-környezetét az nvidia-smi paranccsal:
* Helyi telepítési útmutató és verziókonfiguráció: Készített egy rövid összefoglalót arról, hogyan lehet Linuxon és Windowson virtuális környezetet (virtual environment) létrehozni és abba telepíteni a CUDA Python csomagokat, emellett rendelkezik egy korábban bevált, stabil csomagverzió-konfigurációval is.
* Környezet ellenőrzése (nvidia-smi): A Google Colab futtatókörnyezethez való csatlakozás után lefuttatja az nvidia-smi parancsot, amely megerősíti, hogy a környezetben egy 13.0-s verziójú CUDA Toolkit és egy T4 GPU áll rendelkezésre.
* CUDA Toolkit és meghajtó (driver) függőségek: Bár a dokumentáció szerint nem minden esetben kötelező, erősen ajánlott, hogy legyen egy működő CUDA Toolkit telepítve a rendszeren a könyvtárak miatt, emellett a GPU illesztőprogram (driver) verziójára is figyelni kell, mert a régebbi meghajtókat a CUDA Python környezet nem támogatja.

Az előadó ellenőrzi a telepített csomagokat a Google Colab környezetben, majd élőben bemutatja a saját gépén történő virtuális környezet létrehozását és a csomagok telepítését:
* pip install cuda-python ellenőrzése a Colabon: A Colab munkafüzetben lefuttatja a pip install cuda-python parancsot, amely visszaigazolja (Requirement already satisfied), hogy a szükséges csomagok már előre telepítve megtalálhatók a felhős futtatókörnyezetben.
* Helyi virtuális környezet (venv) létrehozása és aktiválása: Bemutatja a lokális telepítés lépéseit a saját gépén: egy üres könyvtárban virtuális környezetet hoz létre, majd Windowson elindítja az activate parancsfájlt, hogy belépjen az elkülönített környezetbe.

Az előadó lezárja a környezet telepítését, majd megkezdi az első Python-alapú GPU-kernel megírását:
* Beadandó feladatok futtathatósága és helyi telepítés: Miután elindítja a csomagok telepítését a virtuális környezetben, jelzi, hogy a féléves beadandó feladatokat úgy fogja összeállítani, hogy azok teljes egészében végrehajthatók legyenek Google Colab környezetben is (figyelembe véve a napi időkorlátokat és az időtúllépéseket).
* Python kernel definiálása (@cuda.jit): Míg C++-ban speciális fordítóra és a __device__ / __global__ kulcsszavakra volt szükség, Pythonban a Numba könyvtár @cuda.jit dekorátorával jelölhetünk meg egy hagyományos függvényt GPU-kernelként. Hozzáteszi, hogy a kernelen belül nem érhető el minden Python nyelvi elem, de a számításokhoz szükséges alapvető műveletek gond nélkül használhatók.
* Az AXPY példa bevezetése: Első példaként a BLAS (Basic Linear Algebra Subprograms) terminológiából ismert AXPY műveletet választja, amely az xi​=a⋅xi​+yi​ vektorműveletet hajtja végre (ahol a egy skalár, x és y pedig vektorok).

Az előadó részletezi az AXPY vektorművelet képletét, és elkezdi megírni a Python-alapú CUDA kernelt:
* Az AXPY képlet pontosítása: Kifejti, hogy a művelet során a skalár (a) és két vektor (x és y) felhasználásával az xi​=a⋅xi​+yi​ számítást végezzük el elemenként (ez az elnevezés a régi Fortran-alapú BLAS terminológiából ered).
* A numba.cuda importálása és tesztelése: A Google Colab cellában végrehajtja a from numba import cuda utasítást, hogy ellenőrizze, hiba nélkül elérhető-e a könyvtár a futtatókörnyezetben.
* A kernel függvény vázának létrehozása (@cuda.jit): Létrehoz egy szabványos Python függvényt, és elé helyezi a @cuda.jit dekorátort, amellyel GPU-kernelként definiálja azt. Majd rákérdez a hallgatóknál, hogy követik-e élőben a kódolást, hogy ennek megfelelően igazítsa a tempót.

Az előadó az órai tempóról egyeztet a hallgatókkal, majd folytatja az AXPY kernel törzsének megírását:
* Kódok megosztása és órai ütemezés: A hallgatók visszajelzése alapján (többen élőben írják vele a kódot) az előadó ígéretet tesz arra, hogy a szünetben feltölti a kész kódot a Moodle-be, és jelezte, hogy a szünet utáni mátrixos példát már eleve feltöltött állapotban csak futtatni és mérni fogják. Addig viszont hagy rövid szüneteket, hogy mindenki tudja követni és másolni a lépéseket.
* Az AXPY kernel paraméterei és adattípusok: Megadja a kernel függvény bemeneti paramétereit (a, x, y). Mivel Pythonban nem kell előre típusokat deklarálni, megjegyzi, hogy egyelőre 32 bites lebegőpontos (float32) számokkal számolnak.
* Globális szálindex számításának előkészítése: Elkezdi levezetni, hogyan határozzuk meg az adott szálhoz tartozó globális tömbindexet (i), felidézve az előző órán vett, nullától indexelt blokk- és tömbelrendezést.

Az előadó befejezi az AXPY kernel törzsének megírását a globális szálindex képletével:
* Globális indexszámítás képlete: Bemutatja, hogyan határozzuk meg az adott szálhoz tartozó tömbindexet (i) több blokk esetén (példaként 4 elemű blokkokkal számolva):
i=cuda.blockIdx.x⋅cuda.blockDim.x+cuda.threadIdx.x
(Vagyis az aktuális blokk indexét megszorozzuk a blokkmérettel, majd hozzáadjuk a blokkon belüli szálindexet.)
* A számítási művelet beírása a kernelbe: Miután kiszámoltuk az i indexet, elvégezzük magát az AXPY értékadást a tömbelemre (x[i] = a * x[i] + y[i]).
* Colab figyelmeztetés: Megjegyzi, hogy a Google Colab figyelmeztetést küldött az inaktivitás miatt, de semmiképp sem szabad átváltani normál CPU-s futtatókörnyezetre, mert akkor nem fog lefutni a GPU-kód.

Az előadó a tömbhatár-túllépés kérdését veti fel, visszacsatlakozik a megszakadt Colab környezethez, majd bemutatja a Python-alapú kernelindítás szintaxisát:
   * Nem egész blokkméretű tömbök problémája: Felveti, mi történik akkor, ha például egy 7 elemű vektorra indítunk 4-es blokkméretű kerneleket (2 blokk = 8 szál), így az utolsó szál egy nem létező tömbelemre próbál hivatkozni – jelezve, hogy erre hamarosan külön védelmet kell építeni.
   * Colab runtime visszacsatlakozás és hangellenőrzés: Miután a Google Colab futtatókörnyezete időtúllépés miatt megszakadt és újracsatlakozik, rákérdez a hallgatóknál, hogy az egyetemi hálózatról minden jól hallható-e.
   * Kernelindítás Pythonban ([grid, block]): Összehasonlítja a C++ és a Python indítási szintaxisát: míg C++-ban a <<<grid, block>>> operátort használták, Pythonban (Numbában) a kernel neve után szögletes zárójelben adjuk meg a konfigurációt (kernel[grid, block](...)).

Az előadó részletezi a Pythonos kernelindítás paraméterezését, és elkezdi megírni a kernel hívásáért és az adatok előkészítéséért felelős host-oldali keretfüggvényt:
   * Többdimenziós grid és blokk megadása (tuple): Kifejti, hogy a kernel[grid, block](...) szintaxisban ha többdimenziós (X, Y, Z irányú) blokkot vagy gridet szeretnénk indítani, akkor a méreteket Python tuple formátumban adhatjuk meg. Emellett megerősíti, hogy a kernelen belül ugyanazok a beépített indexváltozók érhetők el (blockIdx, gridDim, threadIdx), csak Pythonban a cuda. előtaggal (cuda.blockIdx.x stb.) kell hivatkozni rájuk.
   * A kernel_test keretfüggvény létrehozása: A globális változók helyett definiál egy kernel_test függvényt, amely paraméterként várja a tömb- és blokkméretet, majd ebben állítja be a skalárt (a = 2), valamint megkezdi az x és y vektorok előkészítését.
   * Adatátvitel a host és a GPU között: Felvázolja a két legfontosabb módszert arra, hogyan juttathatjuk át a Python-adatokat a GPU memóriájába: a Numba beépített cuda.to_device() függvényével (amely tetszőleges NumPy tömböt átmásol), illetve a CuPy (cp.ndarray) könyvtár objektumaival.

Az előadó az explicit memóriakezelés fontosságát hangsúlyozza a GPU-programozásban, és előkészíti a tesztvektorokat a host oldalon:
   * Explicit memóriakezelés (CPU vs. GPU memória elkülönítése): Rámutat, hogy míg a hagyományos Pythonban a memóriakezelés implicit (automatikusan lefoglalódik és felszabadul), addig a CUDA-ban nekünk kell tudatosan nyomon követni, hol helyezkedik el az adat. Egy ndarray objektum vagy a CPU-n, vagy a GPU-n létezik (soha nem egyszerre mindkettőn), ezért a host és a device közötti oda-vissza másolást kifejezetten nekünk kell vezérelni.
   * Tesztvektorok létrehozása NumPy segítségével: A kernel_test függvényen belül létrehoz két host-oldali NumPy tömböt: az x vektort csupa egyesekkel (np.ones), az y vektort pedig egy számsorozattal (np.arange) tölti fel, miközben pótolja a hiányzó import numpy as np utasítást is.

Az előadó lefuttatja a tesztfüggvényt, és átmásolja az adatokat a GPU memóriájába:
   * A tesztfüggvény meghívása: Miután első futtatáskor nem jelenik meg kimenet, észreveszi, hogy lemaradt a kernel_test függvény tényleges meghívása, így pótolja azt, és létrehozza a két host-oldali tömböt.
   * Adatok másolása a GPU-ra (cuda.to_device): Létrehozza a GPU-oldali dx és dy változókat, és a cuda.to_device() metódus segítségével átmásolja a NumPy vektorokat a videókártya memóriájába.
   * A device array viselkedésének ellenőrzése: Kiíratással megvizsgálja a dx objektumot (amely egy GPU-s device array struktúraként jelenik meg), és megjegyzi, hogy bár alapvetően GPU-oldali memóriaterületről van szó, a Numba bizonyos indexelési műveleteknél a háttérben implicit adatátvitelt is képes végezni a hibakeresés megkönnyítése érdekében.

Az előadó elindítja a Python-alapú AXPY kernelt a device tömbökön, majd elkezdi az eredmény visszamásolását a host memóriába:
   * A kernel elindítása GPU-oldali tömbökkel: Meghívja az axpy_kernel függvényt a GPU memóriájába másolt dx és dy vektorokkal (grid = 1, block = N konfigurációban), egyelőre egy 4 elemű vektoron tesztelve a műveletet.
   * Teljesítményfigyelmeztetés (NumbaPerformanceWarning): Futtatáskor a Numba egy figyelmeztetést ad vissza, amiért mindössze egyetlen blokkból álló gridet indított el – mivel a GPU architektúrája a nagyszámú blokk párhuzamos futtatására van optimalizálva, az egyblokkos indítás alulhasznosítja a hardvert.
   * Eredmények visszamásolása a host memóriába (copy_to_host): Mivel a kiszámított eredmények a videókártya memóriájában (dx) vannak, elkezdi megírni a copy_to_host() metódushívást, hogy az adatokat visszatöltse a CPU-oldali memóriába a kiíratáshoz és ellenőrzéshez.

Az előadó lezárja az adatok visszamásolását és ellenőrzését, valamint kitér a Python-oldali hibakezelésre:
   * Helyes visszamásolási szintaxis (dx.copy_to_host()): Pontosítja, hogy a copy_to_host() nem a cuda modul statikus függvénye, hanem közvetlenül a device array objektumon meghívható metódus (x = dx.copy_to_host()). Az előtte és utána állapotok kiíratásával ellenőrzi, hogy a kernel helyesen számolt (a csupa egyesekből álló tömbből a 2⋅1+i művelet eredményeként egy 2-ről induló, növekvő számsort állított elő).
   * Hibakezelés Pythonban (try-except): Összeveti a C++ és a Python hibakezelési gyakorlatát: míg C++-ban minden CUDA-hívás után külön visszatérési hibakódokat kell ellenőrizni, addig Pythonban a hagyományos try-except blokkokkal kényelmesen elkaphatjuk és kezelhetjük a futás közben fellépő kivételeket.

Az előadó a több blokkra skálázott vektorok kezelését és a blokkszám kiszámítását mutatja be:
   * Több blokk indítása hosszabb vektorokhoz: Megvizsgálja, mi történik, ha egy hosszabb (például 8 elemű) tömböt szeretnénk feldolgozni fixen 4 szálas blokkokkal. Ilyenkor a grid méretét dinamikusan kell meghatározni a bemeneti tömb hossza és a választott blokkméret alapján.
   * Szükséges blokkszám kiszámítása felső egészrésszel: Kifejti, hogy a szükséges blokkok számát a tömbméret és a blokkméret hányadosának felfelé kerekítésével (felső egészrésszel, math.ceil) kapjuk meg. Pythonban egyszerűen a beépített függvényt és egész típusra konvertálást (int) alkalmazza, ami pontosan 2 blokkot eredményez a 8 elemű tömb esetében.
   * Skálázott futtatás ellenőrzése: A kód lefuttatásával visszaigazolja, hogy a korábban a kernelbe írt többblokkos globális szálindex-képlet helyesen működik, így mind a 8 tömbelemre hibátlanul lefutott a számítás.

Az előadó bemutatja, mi történik akkor, ha a vektor hossza nem osztható maradék nélkül a blokkmérettel, és hogyan lehet kivédeni a memóriahatár-túllépést:
   * Nem egész blokkméretű tömbök esete (N=7): Kipróbálja a kódot egy 7 elemű vektorral és 4 szálas blokkokkal. A felső egészrészes osztás miatt ekkor is 2 blokk (összesen 8 szál) indul el, így az utolsó szál már egy nem létező tömbindexre (i = 7) mutat.
   * Tömbhatár-ellenőrzés beépítése a kernelbe (if i < x.shape[0]:): Bár a tesztfutás során a háttérben elnyelődött a túlindexelési kivétel (exception), a biztonságos és hibamentes működés érdekében a kernel elején mindig ellenőrizni kell, hogy az adott szál globális indexe kisebb-e a vektor tényleges méreténél, és csak ebben az esetben szabad elvégezni a számítást.

Az előadó befejezi a tömbhatár-ellenőrzés magyarázatát, és megválaszolja a szünet előtti hallgatói kérdéseket:
   * Túlindexelési kivétel (exception) elnyelődése és a határvédelem: Megjegyzi, hogy bár a 7 elemű tesztnél valamiért nem propagálódott át a hibaüzenet a host oldalra, a biztonságos működéshez elengedhetetlen a feltétel (if i < x.shape[0]:) beépítése a kernelbe.
   * Aszinkron kernelindítás és szinkronizáció (cuda.synchronize()): Egy hallgatói kérdésre válaszolva tisztázza, hogy a kernel meghívása Pythonban is teljesen aszinkron – a host oldali kód azonnal továbbhalad a meghívás után. A cuda.synchronize() parancs megállítja a CPU-oldali futást addig, amíg a GPU be nem fejezi a rá bízott munkát (megjegyezve, hogy a copy_to_host() önmagában is szinkronizál).
   * Miért NumPy-t használtak CuPy helyett?: Egy másik kérdésre válaszolva elmondja, hogy az oktatási példa célja mindkét megközelítés bemutatása volt, hogy a hallgatók lássák a hagyományos host-oldali NumPy tömbök manuális GPU-ra másolását (cuda.to_device) is, mielőtt rátérnek a közvetlenül GPU-n élő CuPy struktúrákra, majd ebédszünetet tartanak.

### Strukturált vizsgajegyzet

#### 1. GPU hardver-, memória- és szálarchitektúra (Alapok)
   * CPU vs. GPU felépítés: Míg a CPU kevés számú, komplex, alacsony késleltetésű magot tartalmaz, a GPU több ezer egyszerűbb, nagy áteresztőképességre (throughput) optimalizált számítási magból áll, amelyek Streaming Multiprocessorokba (SM) szerveződnek.
   * SIMT (Single Instruction, Multiple Threads) és Warp:
   * A végrehajtás alapegysége a Warp, amely mindig 32 szálból áll. Egy warpon belül közös az utasításmutató (instruction pointer), így a 32 szál fizikailag ugyanazt az utasítást hajtja végre egyszerre különböző adatokon.
   * Latency Hiding (késleltetés elrejtése): Egy blokk mindig egyetlen SM-en fut, de egymástól függetlenül ütemezhető. Ha egy blokk memóriaműveletre vár, az SM hardveres ütemezője azonnal átvált egy másik számításra kész blokkra, így a kontextusváltási idő eltűnik.
   * Szinkronizáció: Egy blokkon belüli szálak a shared memory-n keresztül kommunikálhatnak és blokkszinten szinkronizálhatók, de a teljes grid szinkronizálása csak a host oldalról lehetséges (újabb kernelindítással vagy explicit szinkronizációval).


| Hardveres szint | Szoftveres (CUDA) megfelelő | Memóriatípus és jellemzők |
| --- | --- | --- |
| CUDA Core (mag) | Thread (szál) | Regiszterek: Chipen belüli, leggyorsabb; csak az adott szál látja. |
| Streaming Multiprocessor (SM) | Block (blokk) (1D/2D/3D) | Shared Memory & L1 Cache: Chipen belüli, programozható; a blokk összes szála közösen eléri. |
| Teljes GPU | Grid (rács) (1D/2D/3D) | Global, Constant, Texture, Local (DRAM): Nagy kapacitású (40–80 GB), de lassabb elérésű; az L2 cache gyorsítja. |

#### 2. Compute Capability és a CUDA fordítási folyamat
   * Compute Capability (sm_xy): Nem azonos az architektúra nevével (pl. Maxwell: 5.2, Volta: 7.0, Ampere: 8.6, Hopper: 9.0), hanem a hardveres funkciókészlet és a PTX utasítások verziószáma. Meghatározza, milyen modern utasítások érhetők el (pl. hardveres atomi műveletek), és biztosítja a visszafelé kompatibilitást. Ha nem adjuk meg, az nvcc gyakran alacsonyabb alapértelmezett verzióra fordít, ami teljesítményvesztést okozhat.
   * Kétágú fordítási lánc (.cu forrásból):
   1. Host ág: A standard C++ kódot a host fordító (pl. gcc/MSVC) tárgykóddá (.o/.obj) fordítja. A kernelindításokat a fordító host-oldali stub függvényhívásokká alakítja, amelyek a CUDA Runtime-on keresztül indítják a GPU-t.
   2. Device ág: A cicc komponens a GPU-kódot PTX (Parallel Thread Execution) köztes reprezentációra fordítja. A ptxas assembler ebből bináris cubin állományt készít, amelyet a rendszer egy Fat Binary-ba csomagol, majd a linker beágyazza a végső futtatható programba.


| Réteg | Teljes név | Szerepe és jellemzői |
| --- | --- | --- |
| PTX | Parallel Thread Execution | Dokumentált, alacsony szintű virtuális utasításkészlet (portability layer). Biztosítja, hogy egy program újrafordítás nélkül hordozható legyen újabb GPU-generációkra. |
| SASS | Streaming Assembly | Nem dokumentált, az adott GPU-architektúrára szabott natív gépi kód, amelyet a hardver ténylegesen végrehajt (a PTX-ből fordítja a driver vagy a ptxas). |

   * C++ hibakezelés: Minden CUDA Runtime hívás egy cudaError_t (enum) értékkel tér vissza, emellett a cudaGetLastError() függvénnyel kérdezhető le az aktuális hibaállapot.
#### 3. A CUDA Python ökoszisztéma
A Python egy magas szintű wrapper réteget biztosít a C/C++ alapú CUDA eszköztár fölé: gyors prototípusgyártást és alacsonyabb fejlesztési komplexitást ad, cserébe az interpreter futásideje kisebb többletterhelést jelent, illetve a gyenge típusosság miatt fokozottan figyelni kell a tömbök pontos adattípusára (pl. float32, előjeles vs. előjel nélküli egészek).
   * cuda.core: A CUDA Runtime objektumorientált Python burkolója (memóriafoglalás, másolás, eszközszinkronizáció).
   * cuda.compute: Előre optimalizált alapvető algoritmusok („GPU Lego elemek”) natív Python környezethez.
   * Numba (numba.cuda): JIT (Just-In-Time) fordító. A @cuda.jit dekorátorral ellátott Python-függvényeket nem interpretálja, hanem közvetlenül PTX köztes kóddá fordítja a GPU számára.
   * CuPy (cupy): A NumPy GPU-megfelelője; az adatszerkezetek (cp.ndarray) közvetlenül a videókártya memóriájában jönnek létre és élnek.
   * RAPIDS (cuDF): A Pandas táblázatkezelő műveletek GPU-val gyorsított megfelelője.
#### 4. Numba CUDA kernel implementáció (AXPY példa)
Az AXPY művelet a BLAS terminológiából származó vektorművelet:
xi​=a⋅xi​+yi​
##### Kulcsképletek az indexeléshez és méretezéshez
   * Globális 1D szálindex:
i=cuda.blockIdx.x⋅cuda.blockDim.x+cuda.threadIdx.x
   * Szükséges blokkok száma (Grid méret) felső egészrésszel:
grid_size=⌈block_sizeN​⌉=int(math.ceil(N/block_size))
   * Memóriahatár-védelem: Ha N nem osztható maradék nélkül a blokkmérettel (pl. N=7, blokkméret 4→8 elindított szál), a felesleges szálak túlindexelnék a tömböt. Ezt mindig ki kell védeni a if i < x.shape[0]: feltétellel.
##### Teljes, működő Numba CUDA kód
```python
import math
from numba import cuda
import numpy as np


# 1. GPU kernel definiálása JIT fordítással
@cuda.jit
def axpy_kernel(a, x, y):
   # Globális 1D szálindex kiszámítása
   i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x

   # Tömbhatár-ellenőrzés (nem egész blokkméretű tömbök védelmére)
   if i < x.shape[0]:
       x[i] = a * x[i] + y[i]


# 2. Host-oldali vezérlő és tesztfüggvény
def kernel_test(n=7, block_size=4):
   try:
       a = np.float32(2.0)
       # Host oldali tömbök létrehozása explicit típussal
       x = np.ones(n, dtype=np.float32)
       y = np.arange(n, dtype=np.float32)

       # Adatok másolása a CPU (host) memóriából a GPU (device) memóriába
       dx = cuda.to_device(x)
       dy = cuda.to_device(y)

       # Grid méret meghatározása felső egészrésszel
       grid_size = int(math.ceil(n / block_size))

       # Aszinkron kernelindítás Python [grid, block] szintaxissal
       axpy_kernel[grid_size, block_size](a, dx, dy)

       # Explicit szinkronizáció (opcionális, ha a másolás előtt bevárjuk a GPU-t)
       cuda.synchronize()

       # Eredmény visszamásolása a GPU memóriából a host memóriába
       x_result = dx.copy_to_host()
       print("Eredmény:", x_result)

   except Exception as e:
       print(f"CUDA futási hiba történt: {e}")


kernel_test(n=7, block_size=4)
```

##### Fontos végrehajtási szabályok Pythonban
      * Explicit adatmozgatás: Egy ndarray objektum vagy a CPU-n (np.ndarray), vagy a GPU-n (DeviceNDArray / cp.ndarray) él. A cuda.to_device() másolja fel az adatot, a .copy_to_host() pedig hozza vissza.
      * Aszinkron futás: A kernel[grid, block](...) hívás azonnal visszatér a CPU-n, miközben a GPU a háttérben számol. A cuda.synchronize() bevárja a GPU befejezését (megjegyzés: a copy_to_host() önmagában is szinkronizáló művelet).

---

## GPU2B Mátrixszorzás párhuzamosítása összefoglaló

Forrásvideó: https://www.youtube.com/watch?v=mV8bvSDvgUM

Eredeti jegyzet: https://gemini.google.com/app/fd9ddcac5326e72f

### Részletes előadásjegyzet

* Témafelvetés és célkitűzés: Az előadó felvezeti az óra második felének programját, amely a mátrix-mátrix szorzás párhuzamos megvalósítását és annak Google Colab környezetben történő mérését, profilozását foglalja magában.
* Párhuzamosítási megközelítés: Kiemeli, hogy a feladat a párhuzamos programozás egyik klasszikus mintapéldája, amelyet az egyszerűbb módszerrel, a belső skaláris szorzat kiszámításának párhuzamosításával fognak megoldani.
* Matematikai alapok felfrissítése: A hallgatók kérésére átismétli a mátrixszorzás alapvető szabályát: az eredménymátrix minden egyes elemét úgy kapjuk meg, hogy az első mátrix megfelelő sorvektorának és a második mátrix megfelelő oszlopvektorának képezzük a skaláris szorzatát (azaz az elemeket páronként összeszorozzuk, majd az eredményeket összeadjuk).

* Párhuzamosítás alapelve: Az előadó rámutat, hogy a szorzatmátrix minden egyes (i,j) elemének kiszámítása teljesen független egymástól — egyik elem előállításához sincs szükség a szomszédos eredményelemekre.
* Csak olvasható bemenetek: Bár a bemeneti A és B mátrixok ugyanazokat a sor- és oszlopvektorait több különböző eredményelemhez is felhasználjuk, ezek az adatok a művelet során nem módosulnak, így nincs adatfüggőségi akadály.
* Szálak leképezése: A GPU-s megvalósításban az eredménymátrix minden egyes eleméhez egy külön szálat rendelünk; minden szál beolvassa a saját sor- és oszlopvektorát, majd kiszámítja azok skaláris szorzatát.

* Történeti háttér és blokk-korlátok: Az előadó megemlíti, hogy az eredeti GPU-k fix grafikus futószalagjai nagyrészt ilyen mátrixszorzási feladatokat végeztek. Rávilágít a hardveres korlátra is: mivel egy CUDA blokkban maximum 1024 szál lehet, nagyobb mátrixok esetén elkerülhetetlenül több blokk indítására van szükség, és ezen a mintafeladaton keresztül fognak profilozóméréseket is végezni.
* Szekvenciális referencia-megoldás: Ismerteti a klasszikus, egymásba ágyazott ciklusos CPU-s algoritmust (C=A⋅B). Két külső for ciklus iterál végig a C eredménymátrix összes (i,j) elemén, míg egy belső for ciklus (egy segédváltozóba gyűjtve a részösszeget) kiszámítja az A mátrix megfelelő sorvektorának és a B mátrix megfelelő oszlopvektorának skaláris szorzatát.

* Indexelési jelölések: Az előadó tisztázza a klasszikus szekvenciális algoritmus indexváltozóit: az i index jelöli a sort, a j az oszlopot, a k pedig a belső skaláris szorzat szummájában végigfutó közös futóindexet.
* Hallgatói kérdés — Blokkok vs. mátrixelemek: Egy hallgató rákérdez a diasoron látható zöld blokkos ábrára, mivel elsőre úgy tűnt számára, mintha a C eredménymátrix minden egyes elemével egy külön CUDA blokk foglalkozna, nem pedig egy-egy szál.
* A felosztás tisztázása (csempézés / blokkosítás): Az előadó pontosítja, hogy az ábra már a GPU-s implementációt szemlélteti: egy-egy zöld blokk nem egyetlen elemet, hanem az eredménymátrix több eleméből álló kisebb régióját („csempéjét”) fedi le, és ezen a blokkon belül dolgoznak a különálló szálak az egyes elemeken.

* C++ CUDA kernel felépítése: Az előadó megemlíti, hogy a Moodle-re feltöltött szekvenciális és hagyományos C++ CUDA megoldásban a kernel logikája abból áll, hogy kiszámítjuk a C eredménytömbben elfoglalt pozíciót, lefuttatjuk a skaláris szorzat for ciklusát, majd az eredményt visszaírjuk a globális memóriába — ezt követően viszont egyből a Python (Numba) megvalósításra tér át.
* 2D-s blokkméret és több blokk indítása: Feleleveníti, hogy egy blokkban maximum 1024 szál lehet, ami kétdimenziós elrendezésben legfeljebb 32 × 32-es blokkméretet jelent. Ennél nagyobb mátrixok esetén több blokkot kell indítani a gridben.
* Globális indexszámítás: A diasor ábrája alapján bemutatja, hogyan határozzuk meg a globális koordinátákat a blokkindexből (hányadik blokkban vagyunk) és a blokkon belüli szálindexből (hányadik szál vagyunk a blokkban), hogy minden szál pontosan a rá eső C mátrixelemet számolja ki.

* 1D kiterített memóriacímzés vs. 2D Numba indexelés: Az előadó rámutat, hogy a diasor ábrája még a klasszikus C/C++ megközelítést mutatja, ahol a 2D mátrixot egyetlen 1D tömbként kiterítve (sorfolytonosan) tároljuk a memóriában. Ott a globális 1D tömbindexhez a sorindexet meg kell szorozni a mátrix szélességével, majd hozzáadni az oszlopindexet — Pythonban (Numba kernelben) erre nincs szükség, mert közvetlenül 2D sor- és oszlopindexekkel dolgozhatunk.
* A Moodle mintakód előkészítése: Átnyergel a Moodle-ről származó Python kódblokkra, amelyben egy 10 × 10-es mátrixot szoroznak össze 4 × 4-es blokkokkal.
* Optimális blokkméret megválasztása: Megjegyzi, hogy a gyakorlatban célszerű a blokkméretet a mátrix méretének (N) és a hardveres korlátnak (max_n = 32, hiszen 32×32=1024 szál) a minimumára állítani, de az aktuális példában meghagyja a kiindulási beállításokat.

* Blokkméret és teljes kernel-implementáció: Az előadó megjegyzi, hogy ha a mátrix elég kicsi, befér egyetlen blokkba, ellenkező esetben pedig a legnagyobb megengedett blokkméretet érdemes választani, de a példában marad az alapértelmezett beállításnál. Ezt követően átvált a már teljesen készre implementált kernelverzióra, mivel ezen keresztül fogja bemutatni a méréseket és a profilozást.
* CuPy használata a memóriaátvitelhez: A Numba-féle cuda.to_device megoldás alternatívájaként bemutatja a CuPy könyvtárat is. Rövid Colab futtatókörnyezeti újracsatlakozás után megmutatja, hogy a cp.array hívással közvetlenül a GPU memóriájában hozható létre a tömb reprezentációja (például egy véletlenszerű mátrixé).

* Eredmény visszamásolása és tesztadatok: Az előadó bemutatja, hogy a GPU oldali CuPy tömböt a cp.asnumpy függvénnyel hozhatjuk vissza a gazdagép (CPU) memóriájába. A helyesség ellenőrzéséhez egy véletlenszerű A mátrixot, egy egységmátrixként szolgáló B mátrixot, valamint egy megfelelő méretű nullmátrixként inicializált C eredménymátrixot másol át a GPU-ra — mivel egységmátrixszal szoroz, az eredménynek meg kell egyeznie az eredeti A mátrixszal.
* 2D-s blokk- és grid-konfiguráció: Az egyszerűség kedvéért egy 4×4-es mátrixszal indítja a tesztet, és ismerteti a többdimenziós blokk- és grid-megadás szintaxisát (tuple segítségével).
* Blokkok számának meghatározása (felső egészrész): Rávilágít, hogy a gridben szükséges blokkok számát úgy kapjuk meg, ha a mátrix méretét elosztjuk a blokkmérettel, és ennek vesszük a felső egészrészét (ceil), hogy a széleken kilógó részeket is lefedje a rács.

* Határellenőrzés (bounds checking) és kernel-logika: Az előadó elmagyarázza, hogy amikor a felső egészrész miatt a szélső blokkok túllógnak a mátrix tényleges méretén, a kilógó szálak már nem a mi programunk memóriaterületére mutatnak. Ezért a 2D indexelésnél (amely ugyanúgy működik, mint 1D-ben) feltételes vizsgálattal biztosítjuk, hogy ne lépjük túl a mátrix dimenzióit, mielőtt lefutna a skaláris szorzat for ciklusa és a végeredmény kiírása a GPU memóriába.
* Változók elhelyezkedése a GPU memóriahierarchiában (regiszter vs. globális memória): Megvizsgálja, hol tárolódnak a Python kernelben deklarált változók a hardveren:
   * A szálhoz kötődő lokális, primitív változók (i, j, size, valamint az akkumulátor acc) gyors regiszterekbe kerülnek, és nem íródnak ki a külső memóriába.
   * Maguk a bemeneti és kimeneti tömbök (A, B és C mátrixok) a GPU kártya dedikált, chipen kívüli (off-chip) DRAM moduljaiban, azaz a globális memóriában foglalnak helyet.

* Rövid hangtechnikai fennakadás: Az előadás elején egy hallgató véletlenül bekapcsolva hagyott mikrofonja zavarja meg rövid időre a magyarázatot, ami után az oktató folytatja a memóriaműveletek elemzését.
* Globális memória vs. regiszter elérés költsége: Az előadó tisztázza, hogy a ciklusban végrehajtott műveletek során az adatokat a külső globális memóriából kell kiolvasni és a végeredményt oda visszamenteni, ami lényegesen lassabb, mint a regiszterek használata.
* Hardveres ok (órajelciklusok és gyorsítótárazás): Rámutat, hogy a globális memória elérése azért igényel sokkal több órajelciklust, mert az adatot a kártya külső DRAM-jából először be kell tölteni a gyorsítótárba (cache) egészen a Streaming Multiprocessorig (SM), és csak ezután tudja a szál elvégezni rajta a számítást.

* Kernel futtatása és helyesség-ellenőrzés: Az előadó pótolja a korábban kimaradt kernelhívást, majd lefuttatja a kódot, és ellenőrzi, hogy az egységmátrixszal való szorzás valóban az eredeti bemeneti mátrixot adja-e vissza.
* Aszimmetrikus (nem négyzet alakú) blokkok tesztelése: Megmutatja, hogy a gridben egyetlen 4×4-es blokk futtatásán túl semmi sem akadályozza meg, hogy eltérő oldalhosszúságú — például 4×2-es (X irányban 4, Y irányban 2 szálat tartalmazó) — blokkokat konfiguráljunk.
* Dinamikus grid-követés: Rövid kódverzió-pontosítás után kiemeli, hogy a blokkméret megváltoztatásakor nem szükséges statikus, négyzet alakú blokkokhoz ragaszkodni: a grid méretezése dinamikusan leköveti a beállított X és Y irányú blokkdimenziókat.

* Nagyobb mátrixok és eddigi lépések összegzése: Az előadó megemlíti, hogy a kód lényegesen nagyobb mátrixokkal is működik (bár azok teljes kiíratása már nem praktikus), majd három pontban összefoglalja a naiv GPU-s mátrixszorzás felépítését:
   1. Az eredménymátrix minden egyes eleméhez egy külön szálat rendelünk.
   2. A mátrixokat sorfolytonosan tároljuk a memóriában.
   3. A blokkok méretét előre konfiguráljuk, a grid dimenzióit (a blokkok számát a két irányban) pedig dinamikusan számítjuk ki.
* A naiv megoldás szűk keresztmetszete (redundáns globális memória-olvasások): Rámutat a megközelítés legnagyobb teljesítménybeli hátrányára: egy blokkon belül minden szál külön-külön olvassa be a globális memóriából az egyik mátrix teljes sorát és a másik teljes oszlopát. Emiatt a globális memória-elérések száma rendkívül magas, és ugyanazokat az értékeket a szomszédos szálak újra és újra, redundánsan töltik be.

* Redundáns memória-betöltések és blokkos (csempézett) megoldás: Az előadó szemlélteti, hogy a naiv megközelítésben egy blokk minden egyes szálának külön-külön kell behúznia a teljes sor- és oszlopvektorokat, ami feleslegesen terheli a globális memóriát. Erre létezik egy optimalizált megoldás, az úgynevezett blokk-mátrix szorzás (csempézett / tiled matrix multiplication, amely megosztott memóriát használ), és amelyre C++ CUDA-ban a hivatalos matrixMul mintaprogram ad kész példát, bár az órán időhiány miatt nem mennek végig rajta.
* NVIDIA Accelerated Python User Guide és Jupyter Notebookok: Megmutatja az NVIDIA hivatalos Accelerated Python User Guide dokumentációját (amely a Programming Guide-ból érhető el). Ez a gyűjtemény számos interaktív Jupyter notebookot és referenciapéldát tartalmaz (többek között a most tárgyalt Numba kernelekhez hasonlót is), amelyeket önálló gyakorláshoz érdemes átnézni.

* Hivatalos NVIDIA CUDA mintaprogramok és kiegészítő anyagok: Az előadó felhívja a figyelmet a korábban is említett hivatalos CUDA mintaprogram-gyűjteményre (amelyet saját gépen Visual Studio vagy CMake segítségével lehet lefordítani és futtatni), valamint az interaktív Jupyter notebookokra, amelyek extra gyakorlóanyagként szolgálnak.
* Konyhakész referencia-megoldások a gyűjteményben: Kiemeli, hogy a minták között számos azonnal kipróbálható példa található: az első órára feltöltött tesztprogram például a deviceQuery minta egyszerűsített változata volt, emellett szerepel benne mátrixszorzás, különféle függvénykönyvtárak használata, Jacobi-iterációs szimuláció és képfeldolgozó algoritmusok is.
* Áttérés a profilozásra: Összegzi, hogy bár a haladóbb, optimalizált mátrixszorzás mintaként elérhető, az óra hátralévő részében nem ezen mennek végig, hanem a meglévő megoldás teljesítménymérésével és profilozásával fognak foglalkozni.

* Kód előkészítése a profilozáshoz: Az előadó jelzi, hogy a mátrixszorzási példakódot hamarosan finomhangolni („tuningolni”) fogják, és ezen keresztül mutatják be a profilozási lépéseket.
* A kész mintakód feltöltése Moodle-re: Megemlíti, hogy maga a jelenlegi kód már alapállapotban is alkalmas a mérések elvégzésére, ugyanakkor kimásolja a teljes működő scriptet, és feltölti a Moodle-felületre, hogy a hallgatók is közvetlenül használhassák a közös munka során.

* Hallgatói hibaelhárítás (hiányzó visszamásolás): Az előadó észreveszi a chaten, hogy néhány hallgatónál eltérő eredmények, kinullázódott értékek vagy nem várt kimenetek jelentek meg. A kód ellenőrzésekor kiderül, hogy a Moodle-re korábban feltöltött kiindulási vázból szándékosan (három ponttal, ellipszissel jelezve) hiányzott a kernel futtatása utáni eredmény-visszamásolási sor (device-ról hostra), amit néhányan nem pótoltak.
* Áttérés a profilozásra és az APOD ciklusra: A hiba tisztázása után az előadó megnyitja a kernelek profilozásáról szóló témakört. Bevezeti az APOD (Assess, Parallelize, Optimize, Deploy – kiértékelés, párhuzamosítás, optimalizálás, telepítés) módszertant, amely a szisztematikus, profilozásorientált GPU-s alkalmazásfejlesztés és -optimalizálás alapvető munkafolyamatát írja le.

* A profilozás jelentősége a GPU-fejlesztésben: Az előadó hangsúlyozza, hogy a GPU-programozói munka nagy része nem csupán a kód megírásából és a numerikus konvergencia ellenőrzéséből áll, hanem trace-ek (nyomkövetési naplók), profilok és teljesítménymutatók folyamatos elemzéséből.
* NVIDIA profilozó eszközök és Colab kompatibilitás: Bemutatja, hogy az NVIDIA számos mérőeszközt kínál ezekhez a vizsgálatokhoz: vannak olyanok, amelyeket közvetlenül a Google Colabban is le lehet futtatni, míg mások asztali alkalmazás telepítését igénylik, de a terminálos, Colab-kompatibilis megoldások is nagyon hasznos adatokat szolgáltatnak.
* nvprof bemutatása: Első eszközként bevezeti az nvprof nevű, régebbi típusú, tisztán szöveges, parancssori profilert, és felvázolja, hogy megnézik majd az alapértelmezett futtatását, valamint a különböző hardveres metrikák kinyerését szolgáló üzemmódjait.

* Kód módosítása nagyobb mátrixokhoz: Az előadó kikommenteli az eredménymátrix kiíratását, mivel feljebb viszi a bemeneti méreteket, és nem szeretné, hogy a konzol megteljen adatokkal. A blokkméretet beállítja a maximális 32×32-es (1024 szálas) értékre, majd elindít egy tesztet egy 100×100-as mátrixszal (amely 4×4-es griden fut le).
* Skálázás 1000×1000-es méretre és Numba figyelmeztetés eltűnése: Amikor a méretet 1000×1000-re növeli, észreveszi, hogy eltűnik a korábbi figyelmeztetés (warning), amelyet a Numba akkor dobott, ha a grid túl kicsi volt (alulhasznált GPU kihasználtság miatt).
* Futási idő mérésének előkészítése: Rövid megszakítás után visszatérve jelzi, hogy a következő lépésben konkrétan le fogja mérni, mennyi ideig fut ez a kódblokk.

* Külön mérő cella és futási idők összehasonlítása: Az előadó nyit egy új kódblokkot a Google Colabban, hogy külön megmérje a tesztfüggvény futási idejét, amely egy 1000×1000-es mátrixnál nagyjából 178 ms körüli értéket ad.
* Skálázás 10000×10000-es méretre: Amikor tovább emeli a méretet 10000×10000-re, a nem optimalizált (naiv) algoritmus futása már látványosan hosszú időt vesz igénybe.
* A hagyományos CPU-s időmérés torzításai: Paraméteresíti a függvényt az N mérettel, és több egymást követő hívást tesztel, majd rámutat, hogy a Python-oldali teljes függvényhívás mérése nem elég szofisztikált. Ennek oka, hogy ez az időtartam nemcsak magát a kernel-végrehajtást tartalmazza, hanem a tömbök memóriafoglalását és a kernel indítási (launch) overheadjét is.

* Nagyságrendi ugrások a futási időben: Az előadó összegzi a naiv időmérés eredményeit: a 100×100-as mátrix (főleg gyorsítótárazás után) néhány milliszekundum alatt lefut, az 1000×1000-es már tízes milliszekundumos nagyságrendű, míg a 10000×10000-es mátrix szorzása már körülbelül 17 másodpercig tart — szépen követve a nagyságrendi ugrásokat.
* Átállás az nvprof profilerre (%%writefile magic): Mivel a CPU-oldali teljes függvényidő mérése nem elég pontos és szofisztikált, áttér az nvprof parancssori profiler használatára. Ehhez a Google Colab %%writefile mxm.py cell magic parancsával kiírja a kódblokkot egy önálló Python fájlba, hogy parancssorból futtatható legyen.
* main belépési pont pótlása: A script első parancssori futtatásakor észreveszi, hogy a main metódus (függvényhívás) kimaradt a fájlból, így ezt gyorsan pótolja.

* Az nvprof futtatása és a kernel azonosítása: A kiírt Python script elkészülte után az előadó lefuttatja a programot az nvprof parancssori profilerrel (megjegyezve, hogy natív C++ CUDA bináris esetén közvetlenül a lefordított fájlt adnánk meg a python parancs helyett). A kimeneti táblázatban azonosítja a hosszú nevű Numba függvényt, amely a tényleges mxm_kernel végrehajtását jelöli.
* Alacsony szintű CUDA API hívások értelmezése a profilban: Rámutat, hogy a Python/Numba réteg alatt is a múlt héten C++-ban megismert alacsony szintű CUDA műveletek látszanak a profilban:
   * cudaMalloc: a GPU-oldali memória lefoglalásának ideje.
   * cudaMemcpy (Host to Device és Device to Host): az adatok CPU és GPU közötti oda-vissza másolási műveletei (a példában néhány mikroszekundumot vettek igénybe).
* A GPU-aktivitás százalékos megoszlása: Kiemeli, hogy a táblázatban a GPU-aktivitás 76%-át maga a kernel futása tette ki.

* A GPU-aktivitási százalék félrevezető jellege: Az előadó felhívja a figyelmet arra, hogy az alapértelmezett nvprof összegzésben látható 76%-os kernel-kihasználtság csalóka. Ez az arány ugyanis kizárólag a GPU-n végzett műveleteken belüli megoszlást mutatja — a teljes program futási idejének 86–87%-át valójában API-hívások (memóriafoglalás, inicializálás) tették ki.
* A --print-gpu-trace kapcsoló használata: A részletesebb, tisztán GPU-oldali időzítések megtekintéséhez lefuttatja a profilert a --print-gpu-trace opcióval.
* Hardveres részletek a trace kimenetből: Megmutatja, milyen hasznos technikai paraméterek olvashatók ki ebből a nézetből:
   * Az eszközként használt Tesla T4 GPU azonosítása.
   * A kernel regiszterhasználata szálanként, a blokkok által lefoglalt shared memory mérete, valamint a memória írási/olvasási sávszélessége (throughput).
   * Az időzítések lebontása: a három bemeneti mátrix feltöltése (Host-to-Device másolás) mindössze néhány mikroszekundumot vett igénybe.

* Kernel futási ideje vs. lassú visszamásolás: Az előadó a --print-gpu-trace kimenetében megmutatja, hogy maga a kernelhívás körülbelül 16 ms alatt lezajlott, viszont az eredmény visszamásolása (Device-to-Host) feltűnően sokáig, 2,6 ms-ig tartott a néhány száz mikroszekundumos odafelé másolásokhoz képest.
* A különbség oka (Pinned vs. Pageable memória): A trace SrcMemType és DstMemType oszlopaiból kiolvassa a jelenség okát: az odafelé irányuló másolásoknál a forrásmemória pinned (lapozhatatlan / page-locked) volt, míg a visszamásolás sima pageable (lapozható) gazdagép-memóriába történt, ami lassabb DMA-átvitelt eredményez.
* Gyakorlófeladat és további nvprof mód: Javasol egy gondolatkísérletet (házi feladatot), hogy a visszamásolási célt is érdemes pinned memóriára állítani és megmérni a gyorsulást, majd megpróbálja bemutatni az nvprof egy újabb (metrikákat/eseményeket mérő) üzemmódját.

* Az nvprof elavult (deprecated) státusza: Az előadó a sikertelen metrikalekérdezési kísérlet után rávilágít, hogy az nvprof ma már egy elavult (deprecated) eszköz. Míg a Google Colab környezetben kompatibilitási okokból még elérhető, az újabb, standard Windows-os és Linuxos CUDA Toolkit csomagokban már nem szerepel.
* A modern NVIDIA profilozók bemutatása: Az nvprof utódjaként két fejlettebb eszközt vezet be: az Nsight Systems és az Nsight Compute programokat.
* Nsight Systems működése és rendszerszintű nézete: Kifejti, hogy az Nsight Systems képes vizuálisan megjeleníteni a korábban szöveges formában látott trace-eket és memóriamásolásokat egyetlen idővonalon. Emellett nem csupán a GPU-t vizsgálja, hanem az egész rendszert végigprofilozza az operációs rendszer CPU-folyamataitól kezdve a GPU-eseményekig (bár a gyakorlatban többnyire a GPU-sávokra fókuszálnak).

* Nsight Systems beállításai és NVTX: Az előadó megnyitja a saját gépén telepített asztali Nsight Systems alkalmazást, és bemutatja, hogyan választható ki a profilozandó célprogram. Ismerteti a legfontosabb mintavételezési opciókat: kiválasztható, hogy a CUDA-események mely részeit rögzítse, hardveres mérőszámokat (metrikákat) is gyűjthetünk vele, az NVTX (NVIDIA Tools Extension) segítségével pedig saját egyedi jelölőket (trace marker-eket) helyezhetünk el a kódunkban.
* Nsight Systems telepítése Google Colabba: Mivel a grafikus asztali felület közvetlenül nem fut a böngészős Colab környezetben, az előadó elindítja a CUDA Nsight Systems parancssori csomag telepítését a Colab virtuális gépén.

* Nsight Systems parancssori futtatása (nsys profile): Miután a telepítés lefutott, az előadó elindítja az Nsight Systems parancssori kliensét (nsys profile) a mátrixszorzási szkriptre, a -o kapcsolóval megadva a kimeneti riportfájl nevét.
* Riportfájl (.nsys-rep) letöltése és megnyitása saját gépen: A parancs lefutása után a Colab virtuális gépén létrejön a .nsys-rep kiterjesztésű profilozási fájl. Az előadó letölti ezt a fájlt a saját számítógépére, majd megnyitja a helyben telepített grafikus Nsight Systems alkalmazásban, ahol megjelenik a teljes futás vizuális idővonala (trace diagramja).

* Navigálás az Nsight Systems idővonalán: Az előadó bezárja a felesleges rendszer- és CPU-sávokat, és a Python folyamaton belül a CUDA hardware (Tesla T4) sávra fókuszál. Megmutatja, hogy a grafikus idővonalon vizuálisan is megjelennek a korábban nvprof-ban látott események: a Host-to-Device memóriamásolások és a hosszú nevű Numba mátrixszorzó kernel, amelyre rámutatva szintén leolvasható a 16 ms-os futási idő.
* Üresjáratok és ütemezési késleltetések felfedése: Kiemeli, hogy bár a Python háttérben használt memóriakezelője (managed memory) miatt ebben a nézetben maga a memóriafoglalás kevésbé látszik elkülönülve, az idővonal rendkívül jól szemlélteti a valós arányokat. A program elindulása után nagyjából 1,8 másodperc telik el előkészítéssel és másolással, majd további 500 ms várakozás (ütemezési késleltetés) következik, mire maga a 16 ms-ig futó kernel ténylegesen elindul.

* Miért lassulnak le a GPU-programok? (Munkaterhelés-elosztás): Az előadó rámutat, hogy a GPU-s alkalmazások jelentős része azért válik lassúvá, mert a nem megfelelő munkaterhelés-elosztás (workload ütemezés) miatt túl sok üresjárat marad a kernelek futása között. A tényleges hasznos számítás sokszor csak egy apró szeletet tesz ki, míg a futási idő döntő részét az előkészítés és a várakozás („sallang”) viszi el.
* C++ CUDA mátrixszorzó példa előkészítése: A memóriaallokációk pontosabb megfigyeléséhez átvált egy előre bekészített C++ CUDA mátrixszorzó kódra, amely explicit módon végrehajtja a memóriafoglalást, az adatok feltöltését, a kernelhívást, az eredmény visszamásolását és a memória felszabadítását is.
* Kód módosítása a teszthez: Átnevezi a korábbi main függvényt, majd létrehoz egy új main belépési pontot, amely meghívja a C++-os tesztfüggvényt az 1000×1000-es mátrixmérettel.

* C++ CUDA kód fordítása és profilozása: Az előadó lefordítja az előkészített C++ CUDA mátrixszorzó forráskódot, ellenőrzi a sikeres futást, majd elindítja rajta a parancssori Nsight Systems profilert (nsys profile).
* A C++ trace megnyitása és összevetése a Pythonos futással: Betölti a lefutott C++ program .nsys-rep riportfájlját a grafikus felületen, és összeveti a Pythonos verzióval. Megállapítja, hogy mivel ugyanarról az algoritmusról van szó, a GPU-oldali végrehajtás szinte azonos, azonban jól látszik a két nyelv környezete közötti különbség: míg a Pythonos verziónál a Numba JIT fordítás és a keretrendszer miatt hosszabb volt az indítási idő, addig a C++-os profilban tisztán kirajzolódik az explicit memóriaallokáció.

* C++ és Python profilozás tanulságai: Az előadó megmutatja, hogy a C++ CUDA kódok pontosan ugyanúgy profilozhatók Nsight Systems segítségével (csak előtte le kell fordítani őket), és kiemeli, hogy a trace-en tisztán látszik, mennyire időigényes maga a memóriafoglalás (cudaMalloc).
* A malloc elkerülése ismétlődő kódrészekben: Hangsúlyozza, hogy a gyakran lefutó ciklusokból és függvényekből célszerű kiszervezni a memóriafoglalást: mind C++-ban, mind Pythonban érdemes egyszer előre lefoglalni a puffereket a host és a device oldalon, majd azokat újrahasznosítani.
* Kétszeri egymás utáni hívás tesztelése Pythonban: Annak szemléltetésére, hogyan működik a memória-újrahasznosítás a gyakorlatban, módosítja a Python szkriptet úgy, hogy a kernel-tesztfüggvény kétszer egymás után fusson le.

* Automatikus memória-újrahasznosítás Pythonban (Numba): A kétszeri egymás utáni hívás tesztelésekor az előadó bemutatja, hogy a CUDA / Numba futtatókörnyezet memóriakezelője elvégzi az első memóriafoglalást, majd a második futtatásnál már felismeri, hogy az erőforrások rendelkezésre állnak. Emiatt nem foglal újra memóriát, és gyorsan egymás után futtatja le a két kernelt, még akkor is, ha a Python függvényben formálisan szerepel a foglalás.
* Explicit memóriakezelési felelősség C++ CUDA-ban: Hangsúlyozza, hogy ez a kényelmi egyszerűsítés csak Pythonban működik így; C++ CUDA-ban a programozónak magának kell megírnia a memóriakezelési logikát. Ha C++-ban egyszerűen kétszer meghívjuk a tesztfüggvényt, az ténylegesen végrehajt két teljes memóriafoglalást, másolást és felszabadítást is.
* A C++ trace megfigyelése: A lefuttatott C++ mérés alapján rámutat, hogy az első cudaMalloc művelet látványosan hosszú ideig tart, míg a második futásnál a rendszer már sokkal gyorsabban kezeli az azonos méretű memóriaterületet, az oda-vissza másolási idők pedig közel azonosak maradnak.

* Az Nsight Compute bemutatása: Az előadó áttér a másik modern NVIDIA profilozó eszközre, az Nsight Compute-ra. Míg az Nsight Systems a teljes rendszert és az események időbeli ütemezését vizsgálja, addig az Nsight Compute egy-egy konkrét kernelt futtat le többször egymás után (úgynevezett replay technológiával), és ezek teljesítményét átlagolja.
* Nsight Compute vs. Nsight Systems szerepe: Kifejti, hogy az Nsight Compute rendkívül részletes sávszélesség- (throughput) és memóriaelemzést tesz lehetővé a kernel belsejére vonatkozóan, ugyanakkor — az Nsight Systems-szel ellentétben — nem mutatja meg, hogy a különálló kernelek milyen időzítéssel és ütemezéssel követik egymást a programban.
* Valós szimulációs trace-ek előkészítése: Mivel Nsight Compute példát most külön nem készített be ehhez a kódrészlethez, elővesz néhány saját, valódi szimulációs programokról készült korábbi Nsight Systems trace-et, hogy bemutassa, hogyan jelennek meg az optimalizálási lépések eredményei a grafikus idővonalon.

* Memóriaszünetek felhalmozódása szimulációs ciklusokban: Az előadó egy valódi szimulátor Nsight Systems trace-én bemutatja, hogyan ékelődnek be kisebb (1,5–5 ms-os) memóriaműveleti szünetek a számítási blokkok közé. Rámutat, hogy bár egyetlen szünet elhanyagolhatónak tűnik, egy több milliószor lefutó ciklusban ezek összeadódnak, és komoly lassulást okoznak.
* Sok apró kernelhívás vs. tömörített végrehajtás: Egy másik példán szemlélteti a helyzetet, amikor nagyon sok apró kernel követi egymást felesleges memóriamásolásokkal megtörve. Megmutatja az optimalizált állapotot is: a fölösleges memóriamásolások kiiktatásával a trace látványosan tömörödik, a kernelek közötti késleltetés (latency) pedig milliszekundumokról mikroszekundumos nagyságrendre csökken.

* Több GPU-s végrehajtás profilozása (Nsight Systems): Az előadó megnyit egy újabb optimalizált trace fájlt, amellyel szemlélteti, hogy az Nsight Systems képes több GPU egyidejű profilozására is. A képernyőn egyszerre négy GPU sávja látható, amelyek üresjáratok nélkül, folyamatos kihasználtsággal számolnak párhuzamosan.
* Nsight Systems vs. Nsight Compute választása: Összegzi, hogy rendszerszintű ütemezésre és kernelek közötti szünetek felderítésére az Nsight Systems a legjobb választás, míg ha mélyen bele kell ásni egy adott kernel belső teljesítményébe, akkor az Nsight Compute-ra van szükség.
* Nsight Compute bemutató (Fourier-transzformációs difegyenlet-megoldó): Megnyit egy korábban elmentett Nsight Compute profilt egy Fourier-transzformáción alapuló differenciálegyenlet-megoldó programról. Megmutatja, hogy ebben a nézetben azonnal láthatók a kernelek pontos futási idejei, valamint a GPU teljes kihasználtsága (throughput) is.

* Nsight Compute részletes hardveres nézetei: Az előadó megmutatja, hogy az Nsight Compute segítségével egy adott kernelen belül részletesen elemezhető az L1 és L2 gyorsítótárak (cache) és a különböző memóriaegységek áteresztőképessége (throughput), ráadásul a szoftver konkrét optimalizálási tippeket is ad az algoritmus gyorsításához.
* Forráskód-, SASS- és soronkénti elemzés: Kiemeli, hogy a C++ CUDA fordító segítségével a program SASS (Streaming Assembly) kódja és az eredeti forráskód egymás mellett is megjeleníthető (Python esetén ez korlátozottabb). Ebben a nézetben soronként vizsgálható a regiszterkihasználtság, valamint a warp stalling (a végrehajtási szálcsoportok megakadása), amelyeket a következő előadásokon fognak részletesen tárgyalni.
* Az óra lezárása és tananyagok megosztása: Az előadó megemlíti, hogy készített egy összefoglaló diát a Google Colabban használható profilozó parancsokról is, és jelzi, hogy a bemutatott Jupyter notebookot is feltölti a Moodle-re a többi tananyag mellé, majd lezárja az óra hivatalos felvételét.

### Strukturált vizsgajegyzet

A GPU202627 class2 2 (http://www.youtube.com/watch?v=mV8bvSDvgUM) előadás vizsgára kész, rendszerezett összefoglalója:
#### 1. Párhuzamos mátrixszorzás (C=A⋅B)
##### Alapelv és szál-leképezés (Naiv megközelítés)
* Független részelemek: Az eredménymátrix (C) minden egyes (i,j) elemét egy külön GPU-szál számolja ki az A mátrix i-edik sorvektorának és a B mátrix j-edik oszlopvektorának skaláris szorzataként (Ci,j​=∑k​Ai,k​⋅Bk,j​),.
* 2D Grid és Block konfiguráció:
   * Egy blokkban maximum 1024 szál lehet (2D-ben jellemzően 32×32).
   * A grid méretét (a blokkok számát a két irányban) a mátrixméret és a blokkméret hányadosának felső egészrészével számítjuk ki: ⌈N/blockDim⌉.
   * Határellenőrzés (if i < N and j < N) szükséges, hogy a peremen lévő, részben üres blokkok szálai ne indexeljenek túl a lefoglalt memórián.
* Változók elhelyezkedése a memóriahierarchiában:
   * Regiszterek: Szálhoz kötött lokális skaláris változók (i, j, size, akkumulátor acc) — leggyorsabb elérés.
   * Globális memória (off-chip VRAM): A bemeneti és kimeneti mátrixok (A, B, C) — nagy késleltetésű elérés.
##### Szűk keresztmetszetek és optimalizálási irányok
* Redundáns globális memória-olvasások: A naiv algoritmusban egy blokkon belül minden szál külön-külön olvassa be a teljes sort és oszlopot a globális memóriából, így a szomszédos szálak ugyanazokat az elemeket töltik be újra és újra.
* Megoldás: Blokk-mátrix (csempézett / tiled) szorzás, amely a gyors, blokkszintű shared memory-ba tölt be részblokkokat (pl. hivatalos CUDA matrixMul minta).
* Pinned (page-locked) vs. Pageable memória: A lapozható (pageable) host memóriába történő visszamásolás (Device-to-Host) lényegesen lassabb, mint a pinned (lapozhatatlan) memóriából induló másolás (Host-to-Device), mert utóbbi közvetlen DMA-átvitelt tesz lehetővé.
#### 2. APOD fejlesztési ciklus
A szisztematikus, profilozásorientált GPU-alkalmazásfejlesztés négy lépése:
1. Assess (Kiértékelés): A szekvenciális kód elemzése, a számításigényes szűk keresztmetszetek (hotspotok) azonosítása.
2. Parallelize (Párhuzamosítás): A független részfeladatok átültetése GPU-kernelekbe (pl. Numba vagy C++ CUDA segítségével).
3. Optimize (Optimalizálás): Profilozók (trace-ek és hardveres metrikák) alapján a memóriahozzáférések, a memóriaallokációk és a munkaterhelés-elosztás finomhangolása.
4. Deploy (Telepítés): A kész, gyorsított megoldás éles környezetbe helyezése.
#### 3. Profilozó eszközök összehasonlítása
A CPU-oldali teljes függvényidő mérése félrevezető, mert egybemossa a memóriafoglalást, a JIT-fordítást, a másolást és a tényleges kernel-végrehajtást. Ezek szétválasztására szolgálnak az NVIDIA profilozói:


| Eszköz | Típus / Státusz | Fő funkció és erősség | Mikor használjuk? |
| --- | --- | --- | --- |
| nvprof | Parancssori, szöveges (elavult / deprecated) | Összegzi a CUDA API hívásokat (cudaMalloc, cudaMemcpy) és a GPU-aktivitást (--print-gpu-trace: regiszterszám, shared memory, memóriatípusok),. | Régebbi környezetekben (pl. Google Colab gyors szöveges ellenőrzéshez); újabb Toolkit verziókból már kikerült. |
| Nsight Systems (nsys) | Rendszerszintű, vizuális idővonal (aktuális szabvány) | Az egész rendszert (CPU folyamatok + GPU hardversávok) egy közös idővonalon (.nsys-rep) ábrázolja; támogatja az NVTX markereket és több GPU egyidejű mérését,,. | Elsődleges eszköz a munkaterhelés-elosztás, az üresjáratok, az ütemezési késleltetések és a fölösleges memóriaszünetek felderítésére,. |
| Nsight Compute (ncu) | Kernel-szintű, mély hardveres elemző (aktuális szabvány) | Replay technológiával többször futtat egyetlen kernelt; méri az L1/L2 gyorsítótárak és memóriaegységek áteresztőképességét (throughput), mutatja a SASS assembly kódot és a warp stalling okait,. | Amikor egy konkrét kernel belső futási hatékonyságát, memóriasávszélességét és regiszterhasználatát kell optimalizálni. |

#### 4. Gyakorlati profilozási tanulságok (Python/Numba vs. C++ CUDA)
* Alacsony GPU-kihasználtság és üresjáratok: Egy program lassulását gyakran nem maga a kernel számítási ideje okozza (pl. 16 ms), hanem a köré épülő „sallang”: az inicializálás, a másolás és az ütemezési várakozás (akár több száz ms vagy másodperc),.
* A cudaMalloc kivétele a ciklusokból: A dinamikus GPU-memóriafoglalás rendkívül költséges művelet.
   * Python (Numba): A háttérben futó memóriakezelő intelligensen gyorsítótárazza és újrahasznosítja a már lefoglalt puffereket egymást követő hívásoknál.
   * C++ CUDA: Nincs automatikus újrahasznosítás — a programozónak kell gondoskodnia arról, hogy a host és device puffereket egyszer, a számítási ciklus előtt foglalja le és szabadítsa fel.
* Apró memóriamásolások összeadódása: Sok millió iterációt futtató szimulációknál már az 1–5 ms-os memóriaszünetek és a túl apró, töredezett kernelhívások is drasztikus lassulást okoznak; ezek összevonásával a késleltetés mikroszekundumos szintre szorítható,.

### Profilozási parancsok Google Colabhoz

A Google Colab környezetben a parancssori profilozók (nvprof, nsys, ncu) futtatásához először önálló fájlba kell menteni a kódot, majd ! előtaggal kiadni a terminálparancsokat.
#### 1. Előkészítés Google Colabban
A cellák tartalmának fájlba írása (hogy parancssorból futtatható legyen):
```bash
%%writefile mxm.py
# Ide kerül a teljes futtatható Python/Numba kód (a main() hívással együtt)
```

C++ CUDA kód fordítása (ha natív .cu fájlt profilozol):
```bash
!nvcc -O3 mxm.cu -o mxm
```

(Megjegyzés: Nsight Compute forráskód + SASS assembly összerendeléséhez a -lineinfo kapcsoló is ajánlott: !nvcc -O3 -lineinfo mxm.cu -o mxm.)
#### 2. nvprof (Régebbi, tisztán szöveges parancssori profiler)
Bár újabb CUDA Toolkit csomagokban már elavult (deprecated), a Google Colab Tesla T4 példányain még elérhető gyors szöveges ellenőrzéshez.


| Parancs | Mit csinál? |
| --- | --- |
| `!nvprof python mxm.py` | Alapértelmezett futtatás: összegzi a CUDA API hívásokat (cudaMalloc, cudaMemcpy) és a GPU-aktivitás százalékos megoszlását. |
| `!nvprof --print-gpu-trace python mxm.py` | Részletes GPU trace: kiírja a kernel regiszterhasználatát, a shared memory méretét, az áteresztőképességet (throughput), valamint a forrás- és célmemória típusát (Pinned vs. Pageable). |
| `!nvprof --print-api-trace python mxm.py` | A host-oldali CUDA Runtime/Driver API hívások időrendi listázása. |
| `!nvprof ./mxm` | Lefordított natív C++ CUDA bináris profilozása. |

#### 3. Nsight Systems (nsys — Rendszerszintű idővonal)
Az nvprof modern utódja a teljes rendszer (CPU folyamatok, memóriamásolások, ütemezési késleltetések és GPU sávok) vizsgálatára.
##### Telepítés Colabban (ha nincs előre telepítve)
```bash
!apt-get update && apt-get install -y cuda-nsight-systems-13-0
```

(A verziószám — pl. 12-6 vagy 13-0 — a Colab aktuális CUDA környezetétől függ; !nsys --version paranccsal ellenőrizhető, hogy már elérhető-e.)
##### Profilozás és riportgenerálás
```bash
# Python/Numba szkript profilozása és mentése .nsys-rep fájlba
!nsys profile -o mxm_report python mxm.py
```

```bash
# C++ bináris profilozása felülírással (--force-overwrite=true) és NVTX/CUDA nyomkövetéssel
!nsys profile --trace=cuda,nvtx --force-overwrite=true -o mxm_cpp_report ./mxm
```

##### Eredmények megtekintése
* Grafikus felületen (ajánlott): A létrejött mxm_report.nsys-rep fájlt töltsd le a Colab bal oldali fájlkezelőjéből (vagy files.download('mxm_report.nsys-rep') paranccsal), és nyisd meg a saját gépeden futó asztali Nsight Systems alkalmazásban.
* Közvetlenül a Colab termináljában (szöveges összegzés):
```bash
!nsys stats mxm_report.nsys-rep
```

#### 4. Nsight Compute (ncu — Kernel-szintű mélyelemzés)
Egy adott kernel belső hardveres teljesítményének (L1/L2 cache kihasználtság, memóriasávszélesség, warp stalling, SASS assembly) mérésére szolgál replay módszerrel.


| Parancs | Mit csinál? |
| --- | --- |
| `!ncu python mxm.py` | Alapértelmezett kernel-szintű gyorsjelentés (SpeedOfLight metrikák: Compute vs. Memory throughput) közvetlenül a terminálba. |
| `!ncu --set full -o mxm_ncu_report python mxm.py` | Teljes részletességű hardveres profil (cache, regiszter, warp stall okok) mentése .ncu-rep fájlba, amely asztali Nsight Compute-ban megnyitható. |
| `!ncu --kernel-name regex:mxm_kernel python mxm.py` | Csak a megadott nevű kernel mérése (kiszűri a keretrendszer egyéb segédkerneljeit). |
| `!ncu --launch-skip 1 --launch-count 1 python mxm.py` | Átugorja az első (warm-up / JIT fordításos) futást, és csak a második kernelindítást méri. |

##### Gyors döntési segédlet a méréshez
   1. Hol akad el a program az idővonalon? (Sok üresjárat, lassú cudaMalloc vagy másolás) → nsys profile -o riport python script.py
   2. Miért lassú maga a kernel számítás közben? (Memóriasávszélesség, regiszterek, warp elakadások) → ncu --set full -o riport python script.py
   3. Csak egy 3 másodperces szöveges ellenőrzés kell Colabban letöltés nélkül? → nvprof --print-gpu-trace python script.py vagy nsys stats riport.nsys-rep

# GPU-programozás – 2026/27, 1. előadás

Az első előadás két részének teljes egyesített jegyzete, az eredeti részletes magyarázatokkal, összefoglalókkal és kódpéldákkal. A videós időbélyegek és a beszélgetés technikai kérdéssorai elmaradnak; az ismétlődő szakmai tartalom megmarad. A forrásállítások külön ellenőrzése nem része az egyesítésnek.

## Források

- [GPU202627 class1 1 – előadás](https://www.youtube.com/watch?v=eck4gQuX6g0) · [eredeti jegyzet](https://gemini.google.com/app/67d1454f78ac52e4)
- [GPU202627 class1 2 – előadás](https://www.youtube.com/watch?v=C02bS4LPua4) · [eredeti jegyzet](https://gemini.google.com/app/ebcdc529fae2be92)

---

## 1. rész – GPU202627 Kurzusismertető


### Kurzusismertető, követelmények és szakirodalom


A kurzus tematikai irányairól, a fejlesztői környezetről és a gyakorlatok formátumáról esik szó:

* Beadandó feladatok iránya: Tekintettel a mesterséges intelligencia mérnök és adattudós hallgatók nagy számára, a félév végi választható beadandók között kifejezetten nekik szóló témák is megjelennek majd, például egyszerűbb adattranszformációk vagy képfeldolgozó algoritmusok megvalósítása.
* Oktatói háttér és programozási szemlélet: Az oktató kutatási területe a párhuzamos numerikus algoritmusok és a fizikai szimulációk gyorsítása, amelyeket alapvetően C++-ban fejleszt, ezért a Python-alapú órai anyagokban sem a nyelvi trükkökre, hanem az átlátható, lényegre törő megvalósításra helyezi a hangsúlyt.
* Fejlesztői környezet (Google Colab): Mivel sem az előadótermi, sem a kari géptermi számítógépek nem rendelkeznek dedikált GPU-val, a kurzus során a Google Colab virtuális környezetét használják – az első órán még C++ fordításra, a későbbi alkalmakon pedig a Pythonos gyakorlatok futtatására.
* A gyakorlatok menete: Az online közvetítés miatt a klasszikus, élőben követős közös kódolás nehezen ütemezhető, ezért a programozási feladatokról előre felvett, végignarrált oktatóvideók készülnek, amelyek bármikor visszanézhetők, emellett az órák alatt folyamatosan van lehetőség kérdezni.


Az oktató a kurzus adminisztratív követelményeit, a vizsgázási rendet és az első szakirodalmakat ismerteti:

* Kérdések és tárgyfelelős: Az órák közben bármikor lehet kérdezni; ha olyan adminisztratív vagy speciális kérdés merül fel, amelyre az oktató nem tud azonnal válaszolni, továbbítja azt a tárgyfelelősnek.
* Aláírás és vizsgaidőpontok: Az aláírás megszerzésének feltétele a félév végi beadandó feladat teljesítése. A december 6-i konzultációs alkalmat követően várhatóan karácsony előtt is meghirdetnek egy elővizsga-lehetőséget (különösen az államvizsga előtt állókra tekintettel), ezen túl pedig januárban három rendes vizsgaidőpont lesz.
* A vizsga formátuma: A vizsga papíralapú írásbeli lesz, amelynek fontos sajátossága, hogy nem tartalmaz programozási feladatokat – kizárólag elméleti és kifejtős kérdésekre kell számítani.
* Moodle-anyagok és szakkönyvek: Fél órával az óra előtt számos tananyag és segédlet került fel a Moodle felületére. A feltöltött szakkönyvek többsége C++ alapú, ezek közül kiemelkedik a CUDA Programming (Shane Cook), mivel a kurzus elméleti törzsanyaga gyakorlatilag erre a kötetre épül, így a megfelelő fejezetek áttanulmányozása erősen ajánlott a vizsgára való felkészüléshez.


Az oktató a Moodle-ba feltöltött szakirodalmakat, a fejlesztői eszközöket és a hivatalos dokumentációs forrásokat veszi sorra:

* Ajánlott szakkönyvek: A feltöltött kötetek – köztük a CUDA by Example és a GPU Computing Gems – C++ alapúak. Ezek közül kiemelten fontos a Shane Cook: CUDA Programming című könyve, mivel a tantárgy elméleti anyaga erre épül; a tartalomjegyzék alapján érdemes az órákkal párhuzamosan, de a vizsgáig mindenképp áttanulmányozni a releváns fejezeteket.
* CUDA Toolkit és Nsight eszközök: Az első órai diasor tartalmazza a CUDA Toolkit ([nvidia.com/get-cuda](https://nvidia.com/get-cuda)) telepítési linkjét azoknak, akik saját gépen is szeretnének fejleszteni – bár a telepítés az oktató tapasztalata szerint 5 perctől akár két napig tartó küzdelemmé is fajulhat. Szó esik az Nsight eszközökről (profiler és Visual Studio kiegészítők) is a C++-os fejlesztéshez.
* Dokumentáció és hardver-referencia: Az óra folyamán áttekintik a hivatalos CUDA Programming Guide-ot és a Pythonos dokumentációt, emellett a legújabb fejlesztésekről az NVIDIA fórumain érdemes tájékozódni. A GPU-specifikációk ellenőrzéséhez pedig a Wikipedia NVIDIA GPU-listáját ajánlja, mivel az a hivatalos dokumentációknál sokkal átláthatóbban összegzi a paramétereket.


Az oktató lezárja az adminisztratív bevezetőt, egyezteti a szünetet, és elindítja az első szakmai előadást:

* Elérhetőségek és eszkaláció: Általános, a tárggyal kapcsolatos kérdésekkel közvetlenül az előadót érdemes keresni; amennyiben valamilyen súlyosabb vagy speciális ügy merül fel, Juhász Zoltán tárgyfelelőshöz lehet fordulni.
* Példakódok és órarendi szünet: A mai órához két példakód is felkerült a rendszerbe, amelyekre az alkalom második felében lesz szükség. A hallgatókkal egyeztetve maradnak az eredeti beosztásnál, így 11:15-kor tartanak egy 15 perces kávészünetet.
* Angol nyelvű diasorok, magyar előadás: Bár a levelező képzés nyelve magyar, minden oktatási anyag és diasor angolul készült, mivel a nappali tagozaton angolul oktatják a tárgyat; az előadó ezért élőben fordítja és magyarázza a diákat magyarul.
* A mai előadás fókusza: Áttekintik a párhuzamos programozás alapjait, majd részletesen foglalkoznak a GPU-architektúrával és a CUDA programozási modellel, hogy tisztázódjon, milyen hardveres felépítésre kell optimalizálni a kódot.


Az oktató rátér a tárgy szemléletmódjára, a Pythonos keretrendszerek működésére, valamint egy hallgatói kérésre feltölti az aktuális diasort:

* Hardverközeli megközelítés: Bár léteznek olyan modern keretrendszerek, amelyek megpróbálják automatikusan, kódmódosítás nélkül GPU-ra ültetni a programokat, ezek gyakran nem hatékonyak és nem használják ki a hardver valódi számítási erejét. Mesterképzéses tárgyként ezért nem egy fordítóprogram mögé rejtett „mágikus” megoldást néznek meg, hanem mélyebben belemennek a hardveres működésbe.
* A félév íve (C++-tól a Pythonig): Az első órán átvett CUDA-alapokra építve a következő alkalmon már Pythonban nézik meg ugyanezt. Az oktató hangsúlyozza, hogy a Pythonos GPU-keretrendszerek nem írták újra a rendszert a nulláról: valójában a C++-os CUDA könyvtárakat csomagolták be Python-modulokba egy új szintaxissal.
* Diasor feltöltése: Egy hallgató jelzi, hogy az előadás diái még nem láthatók a Moodle-ben, mert jegyzetelni szeretne rajtuk óra közben; az oktató azonnal feltölti az anyagot, azzal a kéréssel, hogy ne lapozzanak előre lelőve a következő diákat.


### A párhuzamos számítás motivációja és fizikai korlátai


Az oktató rátér a párhuzamos számítások mögötti alapvető motivációra:

* Diasor feltöltése PDF-ben: A rövid szünet után az oktató végül PDF formátumban tölti fel a diasort a Moodle felületére, hogy ne foglalja el a rendszer tárhelyének nagy részét.
* A párhuzamosítás alapgondolata: A párhuzamos számítás célja, hogy egy feladatot minél gyorsabban végezzünk el. Az oktató a szoftverfejlesztői párhuzamra utalva (ahol a több fejlesztő nem feltétlenül jelent arányosan gyorsabb munkát) kiemeli: a hardveres műveletvégző egységeknél ez szerencsére jól skálázódik, így több végrehajtó egység hozzáadásával valódi sebességnövekedés érhető el.
* Alkalmazási területek és a klasszikus CPU-k korlátai: Napjainkban a párhuzamos számításokat elsősorban a rohamosan fejlődő mesterséges intelligencia modellek tanítása hajtja, de korábban a tudományos szimulációk és a nagy mennyiségű adat feldolgozása motiválta. A GPU-k pont ott lépnek be a képbe, ahol a hagyományos, 16 magos processzorok már kevésnek bizonyulnak.


Az oktató a hagyományos processzorok utasítás-végrehajtási ciklusán keresztül mutatja be, miért van szükség párhuzamosításra:

* A klasszikus processzor működése: Egy hagyományos CPU alapvetően a fetch–decode–execute–store ciklust hajtja végre: a programszámláló (Program Counter) alapján lekéri a következő utasítást a memóriából, a logikai egységek dekódolják azt, elvégzi a memóriaműveletet vagy a számítást, majd az eredményt visszaírja a memóriába.
* Az órajel fizikai korlátai: Ennek a szekvenciális ciklusnak a sebességét alapvetően a processzor órajel-ciklusai határozzák meg. Egy bizonyos ponton túl azonban az órajel már nem emelhető tovább, mert a keletkező hőt fizikailag lehetetlen lenne elvezetni a CPU-ról.


Az oktató a processzorok teljesítménynövelésének két fő irányát, a párhuzamosítás kihívásait és a Moore-törvény megtorpanását tárgyalja:

* Teljesítménynövelés két útja: Miután az órajel-frekvencia emelése fizikai (hőelvezetési) korlátokba ütközött, a másik lehetőség a végrehajtó egységek megsokszorozása (2, 4, 8, 16 mag), bár egy idő után a klasszikus többmagos skálázás is kevésnek bizonyul.
* A Moore-törvény kimerülése: A korábbi évtizedekben működött az a megközelítés (Moore-törvény), hogy elég volt várni néhány évet az erősebb CPU-ra – amire a játékipar is épített –, mára azonban az egységnyi felületre jutó tranzisztorok sűrítése fizikai határokhoz érkezett,.
* A párhuzamosítás ára: Több végrehajtó egység használata nem olyan egyszerű, mint „két kupac földet összelapátolni”; a megnövekedett számítási kapacitás valódi kihasználásához komoly számításelméleti, ütemezési és sorbanállás-elméleti problémákat kell megoldani, amihez elengedhetetlen a megfelelő programozási modellek (például a CUDA) elsajátítása.


Az oktató a tranzisztor-sűrítés fizikai határáról, a speciális célhardverek (FPGA, tenzormagok) térnyeréséről és a számítási teljesítmény méréséről beszél:

* Atomi lépték és célhardverek: A hagyományos CPU-chipek további sűrítése azért állt meg, mert a tranzisztorok hamarosan atomszélességűvé válnának, ami fizikailag már nem működőképes. Emiatt a fejlesztések a párhuzamosítás és a speciális célhardverek irányába mozdultak el.
* FPGA vs. dedikált GPU-egységek: Elméletben a legnagyobb teljesítményt programozható logikai áramkörökkel (FPGA) lehetne elérni, amelyekbe közvetlenül hardveresen implementálható a teljes számítási pipeline, ám ez a gyakorlatban túl drága és bonyolult. Ehelyett az NVIDIA is integrált célhardverekkel kísérletezik a GPU-kon belül – ilyen például a tenzormag (Tensor Core), amely egy hardveresen megvalósított mátrixszorzó egység.
* A számítási teljesítmény mértékegysége (FLOPS): Az előadásban megjelenik a FLOPS (Floating Point Operations Per Second) mérőszám, amely általában egy FMA (Fused Multiply-Add, azaz szorzó-összeadó) műveletet jelent másodpercenként, és a modern szuperszámítógépek már az Exascale (exaFLOPS) korszakba léptek.


### Szuperszámítógépek és exascale rendszerek


Az oktató a szuperszámítástechnika történeti fejlődését és a számítási teljesítmény léptékváltásait mutatja be:

* Az Exascale korszak: Napjaink csúcsteljesítményű szuperszámítógépei már a 2,2 exaFLOPS körüli tartományban működnek, több ezer GPU összekapcsolásával.
* A megaFLOPS-tól a teraFLOPS-ig: A fejlődés áttekintése az 1970-es évek klasszikus Cray szuperszámítógépeivel indul, amelyek sok CPU összekapcsolásával érték el a megaFLOPS nagyságrendet, majd az Intel processzorok fejlődésén (gigaFLOPS tartomány) át jutott el a technológia a teraFLOPS-os szuperszámítógépekig.
* Fizikai felépítés: A szuperszámítógépek fizikai megjelenése – legyen szó 1990-es évekbeli vagy modern rendszerekről – alapvetően ugyanaz: egy nagy teremben sorakozó, számítási hardverrel telepakolt rackszekrényekből állnak.


Az oktató a szuperszámítástechnika geopolitikai erőviszonyait, az első exascale rendszerek megjelenését és a nagy léptékű párhuzamosítás kommunikációs szűk keresztmetszeteit tárgyalja:

* Nemzetközi verseny és a Frontier: Sokáig az Egyesült Államok és Japán (utóbbi már specializált hardverelemekkel) dominálta a szuperszámítógép-piatot, majd a 2010-es években Kína is felzárkózott az élmezőnybe. Az első valódi exascale teljesítményt elérő szuperszámítógép az amerikai Oak Ridge Nemzeti Laboratóriumban működő Frontier lett.
* Pre-exascale rendszerek és a kommunikációs szűk keresztmetszet: A néhány száz petaFLOPS teljesítményű rendszereket pre-exascale architektúráknak nevezik. Míg néhány tíz petaFLOPS-ig jól működik a feladatok egyszerű szétosztása a számítási egységek között, az exascale tartományban már olyan sok GPU működik együtt, hogy a köztük lévő adatcsere és kommunikációs idő válik a rendszer fő szűk keresztmetszetévé (bottleneck).
* A tárgy központi problémája: Ez a jelenség a GPU-programozás egyik legfontosabb kulcskérdése is egyben – az egész félév során sokat foglalkoznak majd a számítási és a memória/kommunikációs korlátok egyensúlyával, valamint az algoritmusok ennek megfelelő átalakításával.


Az oktató a nagy szuperszámítógépek kommunikációs késleltetését, a csúcstartó El Capitan rendszert, valamint az elméleti és a gyakorlati teljesítmény közötti különbséget magyarázza el:

* Hálózati kommunikáció akkumulálódása: Exascale rendszerekben nem pusztán a számítási egységek fizikai távolsága jelent problémát, hanem az, hogy az adatoknak rengeteg switchen és hálózati komponensen kell áthaladniuk; a sok apró átviteli késleltetés pedig összeadódva komoly szűk keresztmetszetté válik.
* El Capitan: A diasoron az előző évben még a világ leggyorsabbjaként szereplő El Capitan szuperszámítógép is látható, amelynek az elméleti csúcsteljesítménye 2,7 exaFLOPS körül mozog.
* Elméleti vs. gyakorlati teljesítmény: Az elméleti teljesítményt úgy számolják ki, hogy egyszerűen összeszorozzák a hardveres egységek számát a maximális számítási sebességükkel. Ezzel szemben a gyakorlati (mért) teljesítményt speciális terheléstesztekkel (sorozatos összeadásokkal és FMA-műveletekkel) mérik; valós programok futtatásakor pedig már annak is nagyon örülnek, ha a hardver elméleti kapacitásának tizenegynéhány százalékát sikerül kihasználni.


Az oktató a legújabb kínai csúcsszámítógépet és az európai, valamint hazai szuperszámítástechnikai fejlesztéseket mutatja be:

* Saját fejlesztésű kínai exascale gép: A júniusi TOP500-as lista élére került egy sencseni szuperszámítógép-központban működő rendszer, amelynek gyakorlati mért teljesítménye eléri a 2,2 exaFLOPS-ot. Ennek különlegessége, hogy a korábbi kínai gépekkel ellentétben ebben már nem amerikai hardverek dolgoznak: teljes egészében saját tervezésű és gyártású GPU-kból, egyedi hálózati összeköttetésekből és saját operációs rendszerből épül fel, megtörve ezzel a nyugati technológiai monopóliumot.
* Az európai EuroHPC kezdeményezés: Európa az EuroHPC Joint Undertaking nevű közös uniós finanszírozású programmal zárkózik fel, amely egy egységes európai szuperszámítógép-hálózat kiépítését és üzemeltetését célozza. Ennek részeként több pre-exascale gép (például a LUMI, a MareNostrum és a Leonardo) is működik már, sőt Magyarországon, a KFKI pincéjében is előkészítették a helyet a majdani Levente szuperszámítógép számára.


Az oktató az első európai exascale szuperszámítógépet és a magyarországi Komondor rendszert mutatja be:

* JUPITER – Európa első exascale gépe: A németországi Jülich Szuperszámítógép Központban (JSC) átadták a JUPITER nevű szuperszámítógépet, így Európának is van már működő exascale rendszere. A gépet kifejezetten mesterséges intelligencia, okosgyárak és digitális iker (digital twin) projektek támogatására építették, és uniós pályázatokon vagy konzorciumokon keresztül külső kutatók és projektek is igényelhetnek rá számítási kapacitást.
* A magyar Komondor szuperszámítógép: Magyarországon jelenleg a Debreceni Egyetem dedikált épületében működő Komondor a legnagyobb szuperszámítógép, amely 5 petaFLOPS számítási teljesítményre képes. Hardveresen ez egy félig megtöltött HPE Cray kabinet (hasonló architektúra, mint az amerikai Frontier), amelyben NVIDIA A100-as GPU-k dolgoznak.
* Hozzáférés a kurzuson: A nappali tagozatos hallgatók kaptak tesztelési órákat a Komondorra, a levelező tagozaton viszont a tavalyi évfolyamban senki sem használta ki a keretet, így idén a levelezősök nem kapnak hozzáférést – helyette a Google Colab környezetét használják, amely hardveresen szintén egy hasonló alaparchitektúrájú, csak kisebb léptékű rendszernek felel meg.


### Párhuzamos végrehajtási modellek és programozási paradigmák


Az oktató lezárja a szuperszámítógépes bevezetőt, és rátér a párhuzamos végrehajtási stratégiákra, különösen az adatpárhuzamosságra és az elméleti modellekre:

* Adatpárhuzamosság (SIMD és SIMT): A hétköznapokban leggyakrabban előforduló párhuzamosítási forma az adatpárhuzamos végrehajtás, amelynek klasszikus példája az SIMD (Single Instruction, Multiple Data). Ez a hagyományos processzorokban is megjelenik (például az Intel CPU-k AVX utasításkészletében), ahol egyetlen utasítással egy vektor több elemén hajtunk végre ugyanazt a műveletet ciklus írása nélkül. A CUDA ennél egy módosított változatot, a SIMT (Single Instruction, Multiple Threads) modellt használja.
* Elméleti modellek vs. hardveres valóság: Az oktató röviden megemlíti az olyan, természetüknél fogva párhuzamos elméleti számítási modelleket is (a Turing-gépen kívül), mint a lambda-kalkulus vagy az interaction combinator rendszerek. Ezeknél a műveletek függőségi viszonyok alapján, párhuzamosan értékelődnek ki, de a fizikai hardvereink nem így épülnek fel, így a gyakorlatban csupán szimulálni tudjuk őket.


Az oktató a párhuzamos végrehajtási stratégiák két további alapvető formáját – az általános célú többszálú végrehajtást (MIMD) és a futószalagos feldolgozást (pipelining) – ismerteti:

* MIMD (Multiple Instruction, Multiple Data): Az általános párhuzamosság és a klasszikus konkurens programozás modellje, ahol különböző végrehajtó egységek vagy szálak egymástól eltérő feladatokat végeznek különböző adatokon. Ilyen például, amikor az operációs rendszer több folyamatot futtat egyszerre, C++-ban elindítunk egy külön szálat (std::thread), vagy egy játékban az egyik szál a grafikát számolja, míg a másik a játéklogikát kezeli – ami egyben szinkronizációs kihívásokat is felvet.
* Futószalagos végrehajtás (Pipelining): Hardveresen a processzorokban is alkalmazott technika, amelynél egy több lépésből (például adatbeolvasásból, számításból és adatkiírásból) álló munkafolyamatot szakaszokra bontanak. Mivel az egyes részfeladatok eltérő hardveregységeket használnak, az egymást követő műveletek időben átfedésbe hozhatók: miközben az egyik adatcsomagon a számítás zajlik, már indulhat a következő beolvasása és az előző eredményének kiírása. Az oktató jelzi, hogy a GPU-k esetében ezt a szemléletet a félév végén, a CUDA streamek tárgyalásakor veszik majd elő.


Az oktató a párhuzamos programozási paradigmák szoftveres megvalósításait – a közös memóriás (OpenMP) és az üzenetküldés-alapú (MPI) rendszereket – ismerteti:

* Közös memóriás rendszerek és az OpenMP: Az oktató jelezte, hogy a párhuzamos rendszerekhez egy külön bevezető jegyzetet is feltölt majd, amely részben az OpenMP-vel foglalkozik. Ez a megközelítés közös memóriás (shared memory) architektúrákon működik: egy többmagos processzor magjai ugyanazt a közös memóriaterületet használják, és ezen keresztül kommunikálnak egymással. Programozás szempontjából ez C/C++ (illetve Fortran) környezetben speciális fordítói direktívákkal (#pragma omp) érhető el.
* Elosztott rendszerek és az MPI (Message Passing Interface): Olyan többprocesszoros gépeknél vagy hálózatba kötött számítógépfürtöknél (például egy egész gépterem gépeinek összekapcsolásakor), ahol a számítási egységek nem osztoznak közös memórián, hálózati kommunikációs rétegre van szükség. Az MPI pontosan ezt a szabványos pont-pont és kollektív üzenetküldési felületet specifikálja.


Az oktató az MPI GPU-fürtökön belüli alkalmazását, a heterogén rendszereket célzó OpenCL keretrendszert, valamint az OpenMP gyakorlati megjelenését tárgyalja:

* MPI és több-GPU-s rendszerek: Az oktató saját kutatásai során is alkalmazza az MPI-t GPU-kkal együtt: egy többprocesszoros és több-GPU-s csomóponton belül a CPU-k az MPI segítségével koordinálják a rájuk bízott grafikus kártyákat, majd hálózaton keresztül kommunikálnak a többi csomóponttal. Hozzáteszi, hogy sok GPU-t tartalmazó szuperszámítógépeknél ez az egyetlen működőképes módszer, bár a hálózati kommunikáció még nagy sebességű összeköttetések (például InfiniBand) mellett is lassú szűk keresztmetszetet jelent.
* Heterogén rendszerek és az OpenCL: Szóba kerül az OpenCL is, amely egy régebb óta létező törekvés arra, hogy heterogén rendszereket (CPU-t és GPU-t vegyesen) egyetlen egységes programozási modellel és kódbázissal írjunk le. Bár kényelmes, hogy ugyanaz a kernel lefordítható különböző eszközökre, ez az automatizált megközelítés jelentős teljesítményveszteséggel jár.
* OpenMP a gyakorlatban: Végül bemutatja az OpenMP kód szintű működését: a programozó egyszerűen megjelöl egy ciklust (például egy for ciklust), hogy azt a rendszer párhuzamosan hajtsa végre.


Az oktató a közös memóriás és az üzenetküldés-alapú párhuzamosság gyakorlati példáit zárja le, majd felvezeti a GPU-használat fő kérdését:

* Közös memóriás párhuzamosság (OpenMP) és versenyhelyzetek: Egy gyors Fourier-transzformációs (FFT) kódpéldán keresztül szemlélteti, hogyan osztják fel a többmagos CPU szálai logikailag a feldolgozandó adatot, és hogyan férnek hozzá ugyanazon közös memóriához – ami megfelelő szinkronizáció nélkül összeakadáshoz és adatsérüléshez (memory corruption) vezethet.
* Elosztott memóriás kommunikáció (MPI) szimulációkban: Olyan feladatoknál – például az FFT-nél vagy a parciális differenciálegyenletek numerikus megoldásánál –, ahol a csomópontok nem látják egymás memóriáját, gyakran van szükség a szomszédos tartományok (tile-ok, csempék) adataira. Ilyenkor az MPI kollektív műveleteivel szinkronizálnak: minden CPU megáll, lebonyolítja az adatcserét a hálózaton keresztül, majd minden csomópont folytatja a saját adatainak feldolgozását.
* Áttérés a GPU-programozásra: Mivel nincs hozzáférésük szuperszámítógépes fürthöz, az MPI-val a félév során kevesebbet foglalkoznak (bár példakódokat mutat majd róla), és az oktató a kérdés feltevésével – miért is használunk egyáltalán GPU-kat számításokra? – átvezeti az előadást a grafikus kártyák architektúrájára.


### A GPU fejlődése, CPU–GPU összehasonlítás


Az oktató azt magyarázza el, hogyan vált a eredetileg grafikus megjelenítésre tervezett hardver általános célú tudományos számítási eszközzé:

* Miért használunk GPU-t számításokra? A GPU-kat eredetileg nem tudományos számításokra, hanem képernyőpixelek kiszámítására tervezték. Mivel azonban rengeteg, eleve párhuzamosan működő műveletvégző egységet tartalmaznak – és a hagyományos CPU-k utasításszintű párhuzamossága (Instruction-Level Parallelism, ILP) elérte a határait –, kézenfekvő megoldás volt a már meglévő, nagy számítási sűrűségű grafikus hardvert bevetni általános számítási feladatokra.
* A grafikus csővezeték „eltérítése” (hijacking): A GPU-k alapvető feladata a 3D-s objektumok csúcspontjainak (vertexek) transzformálása, pozicionálása, forgatása, valamint a képpontok színkeverésének (blending) és árnyalásának (shading) kiszámítása. A kutatók felismerték, hogy ezek a grafikus műveletek lényegében nagyméretű lineáris algebrai és mátrixműveletek, így a grafikus csővezeték „eltérítésével” (hijacking) a képernyőre rajzolás helyett általános számításokra is befogható a hardver.


Az oktató a fix grafikus futószalagtól a programozható GPU-kig vezető átmenetet, a GPGPU fogalmát, valamint a CPU és a GPU alapvető tervezési különbségeit ismerteti:

* Fix pipeline-tól a GPGPU-ig: A korai grafikus kártyák (például a GeForce 2) még fix funkcionalitású grafikus csővezetékkel (fixed pipeline) rendelkeztek, amelybe koordinátákat és textúraadatokat betáplálva képernyőképet kaptunk. Mivel ezek mögött lineáris algebrai és mátrixműveletek állnak, a kutatók rájöttek, hogy ha a fizikai számítások illeszkednek ehhez a műveletsorhoz, a képernyőre rajzolás helyett a memóriába írt számítási eredmények is kinyerhetők – így született meg a GPGPU (General-Purpose computing on Graphics Processing Units).
* Programozható GPU-k és platformok (CUDA vs. HIP): Az első valóban programozható GPU-k a 2000-es évek közepén jelentek meg az NVIDIA-tól, és a széles körű fejlesztői ökoszisztéma miatt a kurzus is erre épít. Az AMD kártyái szintén programozhatók a HIP modellel, amely felépítésében gyakorlatilag megegyezik a CUDA-val (a függvénynevek elején a cuda előtagot hip váltja fel), így a kettő között nagyon egyszerű az átjárás.
* Alacsony késleltetés (CPU) vs. magas áteresztőképesség (GPU): Végül rátér a két architektúra alapvető filozófiai különbségére: a CPU-t az alacsony késleltetésre (low latency) optimalizálták, nagy gyorsítótárakkal (cache) és komplex vezérlőlogikával, hogy egy-egy műveletet a lehető leggyorsabban befejezzen.


Az oktató a GPU magas áteresztőképességre optimalizált belső felépítését és a szekvenciális CPU-végrehajtás jellemzőit mutatja be:

* Magas áteresztőképesség (high throughput): A CPU alacsony késleltetésre törekvő felépítésével szemben a GPU célja a magas számítási áteresztőképesség, vagyis hogy egyszerre minél több műveletet hajtson végre.
* Chipfelület elosztása (ALU-k vs. cache): Míg egy többmagos CPU-ban kevés (például 4) komplex mag és hatalmas gyorsítótár (cache) található, addig a GPU-ban jóval kevesebb a gyorsítótár és a bonyolult vezérlőlogika, cserébe több száz vagy több ezer egyszerűbb aritmetikai-logikai egységet (ALU) zsúfolnak a chipre. Ezek az egyszerűsített egységek az alapműveletekre (összeadás, kivonás, szorzás, osztás, modulo) fókuszálnak a CPU-k kiterjesztett utasításkészletei helyett, viszont hatalmas számban helyezhetők el egymás mellett.
* Önálló vezérlés a CPU-n: Szekvenciális program futtatásakor a CPU önállóan menedzseli a saját működését (utasításmutatók, regiszterek kezelése), míg a GPU nem önálló egységként működik.


Az oktató a GPU alárendelt szerepét, a heterogén rendszerarchitektúrát és a host–device (CPU–GPU) közötti vezérlési modellt ismerteti:

* Heterogén architektúra és alárendelt szerep: A CPU-val ellentétben a GPU nem képes önálló működésre; mindig alárendelt egységként (device) vesz részt egy heterogén rendszerben, ahol az alaplapi CPU (host) a PCI Express buszon keresztül kapcsolódik a külön fizikai kártyán lévő grafikus processzorhoz.
* Vezérlés a CPU oldaláról: A GPU minden műveletéhez – legyen szó memóriamásolásról vagy programfuttatásról – a CPU-tól érkező vezérlőutasításokra van szükség. Egy CUDA-program futtatásakor a futtatókörnyezet (CUDA runtime és just-in-time fordító) előkészíti a lefordított kódot, majd a CPU elküldi azt a GPU-nak végrehajtásra.
* Host és device kód elkülönülése: Programozás szempontjából a kódunk két részre oszlik: a GPU-n futó számítási kernelekre, valamint az azokat körülvevő host-oldali vezérlőkódra, amely a CUDA runtime könyvtárakon keresztül menedzseli az adatmozgatást és a grafikus kártya működését.


Az oktató lezárja a GPU hardveres szerepéről szóló elméleti blokkot, áttekinti a felhasználási területeket, és elindítja a gyakorlati bemutatókat:

* Speciális célhardver szemlélet: Az oktató még egyszer nyomatékosítja, hogy a GPU nem önállóan működő általános processzor, hanem egy dedikált célhardver, amelyet minden fejlesztési lépésnél ennek megfelelően kell kezelni.
* Alkalmazási területek: Bár napjainkban a mesterséges intelligencia dominálja a GPU-használatot, továbbra is kulcsszerepe van a tudományos szimulációkban (például Magyarországon is futnak sejtbiológiai és fehérjeműködési szimulációk GPU-kon), emellett a nagy számítási kapacitása miatt autonóm rendszerekbe is beépítik.
* Élő demonstrációk indítása: Ezzel az óra egy interaktívabb szakaszba lép: az oktató a kávészünetig hátralévő időben saját és hivatalos NVIDIA példaprogramokon keresztül mutatja be, mire képes a GPU-alapú számítás a gyakorlatban.


### Gyakorlati demonstrációk és teljesítmény


Az oktató az NVIDIA hivatalos mintagyűjteményéből (CUDA Samples) származó N-body (többtest-probléma) szimuláción keresztül szemlélteti a CPU és a GPU számítási teljesítménye közötti drasztikus különbséget:

* N-body szimuláció CPU-n: A klasszikus gravitációs kölcsönhatásokat (galaxis- vagy ősrobbanás-szimulációt) modellező programot először a processzoron futtatja: 4096 részecskével a szimuláció körülbelül 20 FPS (szimulációs lépés/másodperc) sebességgel és 6,2 gigaFLOPS teljesítménnyel fut, ami éppen csak élvezhető.
* Ugyanez a szimuláció GPU-n: Kikapcsolva a CPU-kényszerítést és átterhelve a feladatot a grafikus kártyára, a sebesség azonnal stabil 400 FPS körülire ugrik, miközben a számítási teljesítmény eléri a 2,3 teraFLOPS-ot.
* Skálázás nagyobb részecskeszámmal: A GPU mindezt úgy produkálja, hogy közben a részecskék számát is megnégyszerezték (16 000 részecskére), ami jól mutatja a hardver párhuzamos számítási fölényét.


Az oktató az N-body szimuláció részecskeszámának módosításával mutatja be a GPU terhelhetőségének és kihasználtságának egyik alapvető törvényszerűségét:

* Alulterhelés jelensége kisebb részecskeszámnál: Amikor a részecskeszámot visszaveszi 16 000-ről 4096-ra, a szimuláció ugyan több mint 1000 lépés/másodperccel fut, a mért számítási teljesítmény azonban jelentősen visszaesik (kb. 300 gigaFLOPS környékére). Ennek oka, hogy ekkora feladatméretnél egyszerűen nincs elég munka ahhoz, hogy a GPU összes végrehajtó egységét leterhelje.
* A GPU „beterítése” feladattal: A grafikus kártya akkor működik magas hatékonysággal, ha elegendő párhuzamos számítással látjuk el – a terhelés növelésével a számítási teljesítmény is egészen addig skálázódik, amíg a hardver el nem éri a telítettségi határát.
* CPU-összehasonlítás nagyobb terhelésnél: Ha ugyanazt a 16 000 részecskés szimulációt újra a CPU-n indítja el, a folyamat diavetítéssé lassul (1,3 FPS), miközben a processzor minden magja 100%-on pörög (kb. 2 gigaFLOPS mellett) – ezzel szemben a GPU még 65 000 részecskével is gond nélkül, 3000 gigaFLOPS (3 teraFLOPS) feletti teljesítménnyel számol.


Az oktató lezárja a részecskeszimulációs példát a késleltetésrejtés jelenségével, majd egy saját fejlesztésű fraktálmegjelenítő alkalmazást mutat be:

* Kontextusváltás elrejtése (Latency Hiding): Az N-body példa kapcsán rávilágít, hogy amikor a GPU-t elegendő számítással látjuk el, a különböző szálcsoportok közötti váltás (context switch) ideje gyakorlatilag eltűnik, mivel a hardver mindig talál végrehajtásra kész szálakat.
* Mandelbrot-halmaz megjelenítő és OpenGL interoperabilitás: Az oktató elindít egy saját fejlesztésű Mandelbrot-fraktál vizualizációs programot, amely CUDA–OpenGL interoperabilitással működik. Ennek lényege, hogy a GPU által kiszámolt képpontértékek nem kerülnek vissza a rendszermemóriába, hanem közvetlenül a grafikus kártya saját videómemóriájába íródnak be, a CPU pedig csupán a megjelenítési ciklust vezérli.
* Valós idejű nagyítás és pontosság: A program több száz FPS sebességgel számolja újra a teljes képernyő színezését nagyítás közben is – bár az egyszeres pontosságú lebegőpontos számábrázolás (float) korlátai miatt egy bizonyos nagyítási mélység után már elfogy a felbontás (ellentétben a hivatalos CUDA Samples dupla pontosságú, double alapú változatával).


Az oktató a fraktálvizualizációs bemutatókat zárja le, és áttér a valós tudományos és ipari szimulációkra:

* Escape-time algoritmus és Julia-halmazok: A Mandelbrot-halmaz megjelenítése során minden pixelhez egy escape-time algoritmus számolja ki, hány iteráció alatt derül ki, hogy az adott komplex pont része-e a halmaznak vagy sem. Ennek elméleti hátterét képezi a Julia- és a Fatou-halmaz megjelenítő is, amely egy komplex rekurziós sorozat konvergenciatartományát vizsgálja (a Mandelbrot-halmaz ennek egy speciális esete), lehetővé téve a lehetséges Julia-halmazok interaktív generálását.
* Áttérés a gyakorlati szimulációkra: Az oktató megjegyzi, hogy bár ezek a fraktálprogramok látványosak (és tartós futtatással akár túl is terhelhetik a GPU-t), gyakorlati szempontból ennél sokkal hasznosabb feladat a valós fizikai folyamatok szimulációja – és el is indít egy újabb demonstrációs programot.


Az oktató egy valós tudományos együttműködés keretében készült, GPU-n futó plazmafizikai szimulációt mutat be:

* Argon plazma ionizációs szimulációja: A demonstrációs program egy kétdimenziós tartályban lévő argongáz viselkedését modellezi, amelyet középen röntgensugárral ionizálnak, miközben az edény négy oldala földelt, az egyik oldalon pedig elektromos áramot vezetnek bele.
* Nanoszekundumos időskála és valós idejű vizualizáció: A képernyőn az elektronsűrűség térbeli és időbeli változása látható – bár a megjelenítés folyamatossága valós idejűnek tűnik, a szimulált fizikai folyamatok valójában néhány nanoszekundumos időskálán zajlanak.
* Kutatási háttér (KFKI együttműködés): A szimulátor egy budapesti kutatócsoporttal (KFKI) közös munka eredménye, amelyhez az oktató egy vizuális demonstrációs ablakot készített, így a kutatók élőben követhetik a plazmagolyó kialakulását és az elektron–ion tömeg kaotikussá válását.


Az oktató a plazmafizikai szimuláció tudományos jelentőségét, a GPU-s gyorsítással elért futásidő-csökkenést és a korai számítástechnikai előzményeket ismerteti:

* Hónapokból órák a GPU és a Komondor segítségével: A bemutatott képsorok a szimuláció tranziens (átmeneti) fázisát mutatják, mielőtt a plazma állapota stacionáriussá válna. A KFKI kutatócsoportjának korábban egyetlen ilyen szimuláció lefuttatása hónapokig (akár fél évig) tartott hagyományos PC-ken; a GPU-s implementációval viszont már az oktató laptopja is kvázi valós időben számolja a lépéseket, a debreceni Komondor szuperszámítógépen pedig 8 GPU használatával 2,5 órára rövidült a teljes futási idő.
* Nemzetközi validáció: A fejlesztett GPU-s szimulátor pontosságát egy nagyobb nemzetközi együttműködés keretében 12 másik szimulációs program eredményeivel is összevetették és validálták.
* Történeti visszatekintés (Commodore 64): A számítási teljesítmény fejlődésének érzékeltetésére az oktató egy 1985-ös tudományos eredményt hoz fel: akkoriban egy Commodore 64-en (MOS 6510-es processzorral) egy hasonló jellegű fizikai szimuláció 32 200 iterációs lépése 23,5 órán át futott megszakítás nélkül.


### A CUDA programozási modell és fejlesztői eszközök


Az oktató lezárja a történeti és demonstrációs részt a Mandelbrot-halmaz első számítógépes kirajzolásának érdekességével, majd áttér a CUDA programozási modell bemutatására:

* Az első Mandelbrot-vizualizáció története: Megemlíti, hogy Benoit Mandelbrot volt az első, aki egy IBM mainframe számítógépen sikeresen kiszámította és kinyomtatta a róla elnevezett halmazt. Az alacsony felbontású nyomat szélein megjelenő apró, elszigetelt pontokat a laborasszisztensek eleinte egyszerű nyomtatóhibának (kosznak) hitték, és lekapargatták a papírról, mire rájöttek, hogy azok valójában a fraktál finom részletei.
* Áttérés a CUDA programozási modellre: A demonstrációk után visszatér az előadás elméleti anyagához, és elkezdi a CUDA (Compute Unified Device Architecture) bemutatását.
* Hardverfüggetlenség és PTX köztes nyelv: Elmagyarázza, hogy a CUDA lényege a hardveres generációk közötti egységesítés: ahelyett, hogy minden új NVIDIA GPU-architektúrára újra kellene írni a kódot, a CUDA egy koncepcionális modell és verziószám (compute capability) mögé rejti a fizikai eltéréseket. A fordítás során a program egy köztes assembly-szerű reprezentációra (PTX – Parallel Thread Execution) fordul le, amelyből az adott gép drivere állítja elő a konkrét GPU-ra optimalizált gépi kódot.


Az oktató a CUDA programozási modell fordítási folyamatát, a nyelvi kiterjesztéseket, valamint a driver-kezelés elfedését részletezi:

* Köztes reprezentáció (PTX) és Compute Capability: Amikor CUDA-programot írunk, a kód nem közvetlenül egy adott fizikai kártya gépi kódjára, hanem egy köztes assembly-szerű utasításkészletre (PTX – Parallel Thread Execution) fordul le. A kártya generációját jelző compute capability verziószám határozza meg, hogy a driver ebből a köztes reprezentációból hogyan állítja elő a konkrét GPU-n futó natív gépi kódot.
* Nyelvi kiterjesztések és dedikált fordító: A CUDA egy egységes koncepcionális architektúraként írja le az NVIDIA GPU-kat, amely C++-ban és Pythonban nyelvi kiterjesztések (language extensions – új kulcsszavak és szemantika) formájában jelenik meg. Emiatt a kódot egy szabványos C++ fordító nem képes lefordítani; ehhez az NVIDIA saját fordítójára (nvcc) van szükség.
* Driver-absztrakció és alacsony szintű kontroll: A CUDA elrejti a folyamatosan változó GPU-driverek közvetlen kezelését (például a memóriaallokációs és adatmozgatási hívásokat), miközben mégis kellően alacsony szintű hozzáférést biztosít a hardverhez ahhoz, hogy ki lehessen préselni belőle a kívánt számítási teljesítményt.


Az oktató a CUDA programozási modell alappilléreit – a hardveres felépítést, a szálkezelési hierarchiát, a memóriarendszert és a SIMT-alapú kernelvégrehajtást – foglalja össze:

* A modell „2+1” architektúra-pillére: A CUDA programozási modell három fő szempontra épül:
   * Fizikai hardverarchitektúra: Hogyan tagozódnak be a chipen belül különböző végrehajtó egységekbe az aritmetikai egységek (ALU-k).
   * Szálkezelési rendszer: Hogyan képzeljük el a párhuzamos rendszert, milyen szálakból áll, és hogyan szervezzük őket logikai egységekbe.
   * Memóriahierarchia: Hogyan viszonyulunk a chipen belüli gyorsítótárakhoz (cache), a programozható gyorsítótárhoz (shared memory), valamint a kártyán található, chipen kívüli videómemóriához (DRAM/VRAM).
* SIMT, warp és kernel függvények: A végrehajtás alapja a SIMT (Single Instruction, Multiple Threads) modell, amely 32 szálankénti csoportokban (ún. warp-okban) hajtja végre az utasításokat. Egyetlen szál működését pedig a kernel függvény írja le: ezt programozóként egy egyszerű szekvenciális függvényként írjuk meg, amelyet a hardver párhuzamosan futtat rengeteg GPU-szálon anélkül, hogy közvetlen ráhatásunk lenne a pontos fizikai ütemezésre.
* A CUDA szoftveres rétegei: A modell több absztrakciós rétegre épül: legalul a hardveres képességeket (pl. dinamikus párhuzamosság, GPU-direkt memória, Tensor-magok) rejti el, erre épül a fejlesztői réteg (fordítók, profilozók, IDE-eszközök), legfelül pedig a kész, magas szintű könyvtárak találhatók.


Az oktató a CUDA fejlesztői rétegének eszközeit, valamint a GPU-gyorsítás három fő megközelítési szintjét ismerteti:

* Fejlesztői réteg és kész könyvtárak (Drop-in Libraries): A hardveres képességekre épül a fejlesztői környezet (fordítók, profilozók, Microsoft Visual C++ integráció), erre pedig a kész, magas szintű könyvtárak rétege. Az oktató kiemeli, hogy a standard algoritmusokat (például egy gyors Fourier-transzformációt) ma már senkinek sem kell magának leimplementálnia, mivel az NVIDIA kész, magasra optimalizált könyvtárakat biztosít hozzájuk.
* A GPU-használat három megközelítése:
   1. Drop-in gyorsítás (Drop-in Acceleration): A meglévő szekvenciális kód megfelelő pontjaira egyszerűen beszúrunk egy-egy GPU-s könyvtárfüggvényt. Ez akkor kifizetődő, ha a számítási feladat (például egy nagyméretű mátrixművelet) elég nagy ahhoz, hogy megérje átmásolni az adatokat a PCI Express buszon a GPU-ra és vissza.
   2. Direktíva-alapú párhuzamosítás és C++ STL párhuzamosság: Megemlíti az OpenACC / OpenCL direktívákat, valamint azt az újabb lehetőséget, hogy az NVIDIA saját fordítójával (nvc++) szabványos C++ STL algoritmusoknak is átadhatunk egy GPU-s végrehajtási politikát (execution policy), amivel minimális kódátírással gyorsíthatók a meglévő algoritmusok.
   3. Közvetlen, alacsony szintű GPU-programozás (a kurzus fő fókusza): Amikor közvetlenül hozzáférünk a GPU erőforrásaihoz C, C++ vagy Python nyelven, és saját kerneleket írva, teljes kontroll mellett vezéreljük a végrehajtást.


Az oktató lezárja a GPU-programozási megközelítések áttekintését, és bemutatja a kurzushoz ajánlott szakirodalmat, valamint a Python-alapú CUDA fejlesztés online erőforrásait:

* Közvetlen, alacsony szintű programozás: Hangsúlyozza, hogy a kurzus fő fókuszában a harmadik megközelítés áll: amikor közvetlenül hozzáférünk a GPU erőforrásaihoz C, C++ vagy Python nyelven, és saját kerneleket írva, teljes kontroll alatt futtatjuk a kódunkat.
* Ajánlott könyvek: Áttekinti a Moodle-be feltöltött szakirodalmakat:
   * CUDA Programming (Shane Cook) és CUDA by Example – ezeket kifejezetten ajánlja, utóbbi egyszerű, oktató jellegű feladatokon keresztül vezeti be a C++-os CUDA-programozást.
   * GPU Computing Gems – ez kevésbé kötelező tananyag, inkább valós esettanulmányokat és sikertörténeteket gyűjt össze arról, hogyan gyorsítottak fel komoly kutatói szimulációkat GPU-val.
* CUDA Python források: Mivel a fenti könyvek megírásakor a Python-támogatás még nem volt ilyen kiforrott, a Python-alapú fejlesztéshez (például a CUDA Core és a Numba CUDA csomagokhoz) hivatalos online dokumentációkat és telepítési útmutatókat linkelt be az előadásba.


Az oktató a Python-alapú CUDA csomagokat, a helyi CUDA Toolkit telepítésének kockázatait, valamint a kurzuson használt Google Colab környezetet mutatja be:

* CUDA Python komponensek: Áttekinti a Pythonos ökoszisztéma fő építőelemeit, kiemelve a CUDA Core és a Numba CUDA csomagokat, amelyekkel a félév során dolgozni fognak, valamint a különböző csomagkezelőkkel történő konfigurálási útmutatókat.
* Helyi CUDA Toolkit telepítésének buktatói: Figyelmeztet, hogy aki saját gépre szeretné telepíteni a teljes CUDA Toolkitet (amely a saját drivert is magával hozza), az csak saját felelősségre tegye. Saját tapasztalatként említi, hogy egy elrontott driver-frissítés akár kétnapos hibakeresést és képernyő nélküli rendszert is okozhat, amikor a gép hirtelen nem látja a PCI-eszközt.
* Google Colab és a hivatalos Programming Guide: Ehelyett a kurzuson a Google Colab böngészős környezetét használják majd a Python kódblokkok futtatásához. Végül felhívja a figyelmet a hivatalos CUDA Programming Guide-ra: bár a 13-as verzióval az oldal átláthatatlanul hierarchikussá vált a korábbi egylapos elrendezéshez képest, tartalmilag ez képezi a tárgy hivatalos elméleti tananyagát.


Az oktató a hivatalos dokumentáció elméleti súlyát, valamint a helyi fejlesztői környezetek (Visual Studio és Linux) eszközeit és tipikus bosszúságait ismerteti:

* CUDA Programming Guide mint hivatalos tananyag: Az oktató megerősíti, hogy az órán elhangzó elméleti ismeretek – sőt olyan részletek is, amelyekre az előadáson nem jut idő – mind megtalálhatók a hivatalos CUDA Programming Guide-ban (amelyben külön Pythonos bevezető fejezet is szerepel).
* C++ fejlesztés Visual Studióval vs. Linuxon: Aki saját gépen, C++-ban szeretne dolgozni, annak Windows alatt a Nsight Visual Studio Edition kiegészítőre lesz szüksége; Linuxon ez a bővítmény nem támogatott, ott a VS Code és a make marad a bevált eszköz.
* A Visual Studio IntelliSense hibajelzései: Felhívja a figyelmet egy ismert IDE-hibára: a Visual Studio kódellenőrzője (IntelliSense) nem ismeri fel a CUDA egyedi kernelhívási szintaxisát (<<<...>>>), ezért hibásan szintaktikai hibaként jelöli meg az összes kernelindítást, és telepakolja a szerkesztőt piros aláhúzásokkal – amire az NVIDIA hivatalos támogatása is csak annyit reagált, hogy ez „így szokott működni”.


Az oktató lezárja a fejlesztői környezetek bemutatását, még egyszer figyelmeztet a helyi telepítés kockázataira, majd kávészünetre engedi a csoportot:

* Visual Studio IntelliSense hibajelzések folytatása: Az előző gondolatot lezárva megismétli, hogy a Visual Studio kódellenőrzője (IntelliSense) hibásan szintaktikai hibaként jelzi a CUDA kernelhívásokat, telepakolva a szerkesztő oldalsávját piros jelzésekkel – amit az NVIDIA hivatalos támogatása is csak egy „ez ilyen” válasszal tudott le.
* A CUDA Toolkit telepítésének kockázatai: Bemutatja a hivatalos CUDA Toolkit letöltőoldalát, ahol operációs rendszer és verzió szerint kiválasztható a telepítőcsomag. Ugyanakkor megoszt egy figyelmeztető történetet is: egy másik kurzuson egy hallgató az egész félévet azzal töltötte, hogy a driver-telepítés miatt teljesen újratelepítette a GPU-környezetét a nulláról, ezért továbbra is hangsúlyozza, hogy a helyi telepítést mindenki csak saját felelősségre végezze.
* Kávészünet és az első videó vége: Ezzel az oktató elérkezettnek látja az időt a 15 perces kávészünetre, jelezve, hogy a szünet alatt a teremben marad, és szívesen válaszol az esetleges kérdésekre.


### Az első előadásrész eredeti összefoglalója

GPU Programozás – 1. Előadás (1. rész) Jegyzet
Forrás: GPU202627 class1 1 ([http://www.youtube.com/watch?v=eck4gQuX6g0](http://www.youtube.com/watch?v=eck4gQuX6g0))

#### 1. Adminisztráció, követelmények és fejlesztői környezet

* Oktatói háttér és nyelv: Az oktató párhuzamos numerikus algoritmusokkal és fizikai szimulációkkal foglalkozik (alapvetően C++ környezetben). Az angol nyelvű diasorokat magyarul adja elő.
* Számonkérés:
   * Aláírás feltétele: Egy félév végi beadandó feladat elkészítése (választható témákkal, pl. egyszerű adattranszformáció vagy képtanuló algoritmus az AI-irányultságú hallgatóknak).
   * Vizsga: Papíralapú, írásbeli, kifejtős elméleti vizsga a vizsgaidőszakban (nincs helyszíni kódolás).
* Gyakorlati környezet: Mivel a kari gépekben nincs dedikált GPU (és a hazai Komondor szuperszámítógépes hozzáférést csak a nappali tagozat kapta meg), a gyakorlatok Google Colab környezetben futnak (CUDA Core és Numba CUDA Python-csomagokkal, illetve az elején C++ fordításra is használva a virtuális gépet).
* Helyi telepítés buktatói: A teljes helyi CUDA Toolkit telepítése saját driver-verziót hoz magával, ami driver-ütközéshez és akár képernyő nélküli rendszerhibához vezethet – csak saját felelősségre ajánlott. Windows alatt a Nsight Visual Studio Edition (ahol az IntelliSense hibásan pirossal aláhúzza a <<<...>>> kernelhívásokat), Linux alatt a VS Code + make használatos.
* Kötelező és ajánlott irodalom:
   * Shane Cook: CUDA Programming (legfontosabb elméleti alapmű a vizsgához).
   * CUDA by Example (gyakorlati, tutoriál jellegű C++ példatár).
   * GPU Computing Gems (esettanulmányok, sikertörténetek).
   * NVIDIA CUDA Programming Guide (hivatalos online referencia, külön Pythonos bevezető résszel).

#### 2. Motiváció és a párhuzamosítás korlátai

* Fetch–Decode–Execute ciklus korlátai: Egy hagyományos CPU működése az utasítások betöltéséből, dekódolásából, végrehajtásából és a memóriába történő visszaírásából áll, amelyet az órajel ciklusideje korlátoz.
* Moore-törvény megtorpanása: Az órajel nem emelhető tovább a hőtermelés és a fizikai hűtési korlátok miatt, a tranzisztorok sűrítése pedig eléri az atomi lépték határait. A megoldás a párhuzamosítás (több műveletvégző egység alkalmazása).
* FPGAs és célhardverek: Maximális hatékonyság hardveresen huzalozott FPGA-kkal érhető el, de ezek fejlesztése túl drága és lassú. Az NVIDIA ehelyett általános célú GPU-kba integrál speciális célhardvereket (pl. Tensor-magok hardveres mátrixszorzáshoz).
* Teljesítménymérés (FLOPS): A számítási teljesítményt lebegőpontos művelet/másodperc (FLOPS) egységben mérjük, ahol egy művelet jellemzően egy FMA (Fused Multiply-Add: a×b+c).
   * Elméleti csúcsteljesítmény: A hardveregységek számának és maximális sebességének szorzata.
   * Gyakorlati (mért) teljesítmény: Szintetikus tesztekkel (sorozatos összeadások, FMA-k) mért érték. Valós programoknál már a tizenegynéhány százalékos hardverkihasználtság is kiváló eredménynek számít.

#### 3. Szuperszámítógépek és az Exascale korszak


| Rendszer / Kezdeményezés | Helyszín / Háttér | Teljesítmény és műszaki jellemzők |
| --- | --- | --- |
| Frontier | USA (Oak Ridge) | Az első Exascale (>1018 FLOPS) szuperszámítógép. |
| El Capitan | USA | Korábbi csúcstartó (~2,7 exaFLOPS elméleti csúcs). |
| Kínai Exascale gép | Sencsen (Kína) | 2,2 exaFLOPS mért teljesítmény; 100%-ban saját tervezésű GPU-k, hálózati összeköttetés és operációs rendszer (megtörve a nyugati hardvermonopóliumot). |
| JUPITER | Jülich (Németország) | Európa első Exascale gépe (EuroHPC); AI, okosgyárak és digital twin projektek számára épült. |
| Komondor | Debrecen (Magyarország) | 5 petaFLOPS; félig töltött HPE Cray kabinet NVIDIA A100 GPU-kkal. |
| Levente | Budapest, KFKI (tervezett) | Előkészített infrastruktúrával rendelkező jövőbeli magyar rendszer. |

	* Exascale szűk keresztmetszet: Míg ~10–15 petaFLOPS-ig a feladat egyszerű szétosztása is jól skálázódik, Exascale szinten a több ezer GPU közötti hálózati kommunikációs késleltetés (a rengeteg switchen és hálózati elemen átfutó adatátvitel akkumulálódása) válik a fő korláttá.

#### 4. Párhuzamos végrehajtási stratégiák és szoftveres paradigmák

Végrehajtási modellek (Flynn-taxonómia és csővezeték)
1. SIMD (Single Instruction, Multiple Data): Egyetlen utasítással egy vektor több elemén hajtunk végre ugyanazt a műveletet ciklus írása nélkül (pl. Intel CPU AVX utasításkészlet).
2. SIMT (Single Instruction, Multiple Threads): A CUDA végrehajtási modellje, amely az SIMD szálalapú kiterjesztése (32 szálas csoportokban, warp-okban hajtja végre ugyanazt az utasítást).
3. MIMD (Multiple Instruction, Multiple Data): Klasszikus konkurens programozás, ahol eltérő szálak vagy folyamatok különböző feladatokat végeznek különböző adatokon (pl. C++ std::thread), ami komoly szinkronizációs kihívásokat vet fel.
4. Pipelining (futószalagos feldolgozás): Az egymást követő munkafázisok (adatbeolvasás, számítás, kiírás) időbeli átfedése eltérő hardveregységeken – a CUDA-ban a streamek alapja.
Szoftveres paradigmák
* OpenMP (közös memóriás / Shared Memory): Többmagos CPU-k közös memóriájára épül. Fordítói direktívákkal (#pragma omp) párhuzamosítja a ciklusokat; megfelelő szinkronizáció nélkül versenyhelyzet (memory corruption) léphet fel.
* MPI (Message Passing Interface – elosztott memóriás): Olyan rendszerekhez és szuperszámítógépes fürtökhöz használják, ahol a csomópontok nem látnak bele egymás memóriájába. Szabványos pont-pont és kollektív üzenetküldési műveletekkel szinkronizálja az adatcserét (pl. GPU-fürtökön a CPU-k MPI-vel koordinálják a csomópontok közötti kommunikációt).
* OpenCL: Heterogén rendszerek (CPU + GPU) egységes programozására szolgáló keretrendszer, de az automatizált fordítás teljesítményveszteséggel jár.

#### 5. CPU vs. GPU architektúra és GPGPU

* GPGPU (General-Purpose computing on GPU): A GPU-kat eredetileg 3D-s csúcspontok (vertexek) transzformálására és képpontok árnyalására (shading, blending) tervezték. A kutatók felismerték, hogy ezek mátrix- és lineáris algebrai műveletek, így a grafikus futószalag „eltérítésével” (hijacking) tudományos számításokra is befoghatók.
* Platformok: A kurzus az NVIDIA CUDA modelljét használja; az AMD kártyák ekvivalens megoldása a HIP (amely szintaktikailag szinte azonos, csak a cuda előtagot hip váltja fel).


| Szempont | CPU (Host) | GPU (Device) |
| --- | --- | --- |
| Tervezési cél | Alacsony késleltetés (Low Latency) – egyetlen feladat minél gyorsabb befejezése. | Magas áteresztőképesség (High Throughput) – minél több művelet egyidejű elvégzése. |
| Chipfelület | Kevés (4–16), rendkívül komplex mag, nagy vezérlőlogika és hatalmas gyorsítótár (cache). | Több száz/ezer egyszerűsített ALU (alapműveletekre optimalizálva), jóval kevesebb cache. |
| Önállóság | Önállóan vezérli saját működését (utasításmutatók, operációs rendszer). | Alárendelt célhardver, önálló működésre képtelen; a CPU vezérli a PCI Express buszon keresztül. |


#### 6. Élő demonstrációk és teljesítménybeli tanulságok

1. N-body (többtest-probléma) szimuláció (CUDA Samples):
   * CPU: 4096 részecskénél ~20 FPS (6,2 GFLOPS); 16 000 részecskénél 1,3 FPS-re lassul.
   * GPU: 16 000 részecskénél ~400 FPS (2,3 TFLOPS); 65 000 részecskénél 3+ TFLOPS.
   * Alulterhelés és Latency Hiding: Ha a részecskeszámot visszavesszük 4096-ra, a GPU teljesítménye ~300 GFLOPS-ra esik vissza, mert nincs elég párhuzamos munka az összes végrehajtó egység leterheléséhez. A GPU akkor hatékony, ha „beterítjük” feladattal: ilyenkor a szálcsoportok közötti kontextusváltás (context switch) ideje elrejthető (latency hiding).
2. Mandelbrot- és Julia-halmaz megjelenítő:
   * CUDA–OpenGL interoperabilitás: A GPU közvetlenül a saját videómemóriájába számolja ki a pixeleket (a CPU-ra való visszamásolás nélkül), így valós idejű nagyítás érhető el több száz FPS mellett (egyszeres pontosságú float esetén a mély nagyításnál elfogy a lebegőpontos felbontás).
3. Argon plazma ionizációs szimuláció (KFKI együttműködés):
   * Nanoszekundumos időskálán zajló 2D plazmafizikai szimuláció, amely hagyományos PC-n hónapokig (akár fél évig) futott; a Komondor szuperszámítógépen 8 GPU-val 2,5 órára csökkent a futási idő.

#### 7. A CUDA programozási modell alapjai

* Hardverfüggetlenség (PTX és Compute Capability): A CUDA a különböző GPU-generációkat egy egységes programozási modell és a kártya képességeit jelző Compute Capability verziószám mögé rejti. A fordító (nvcc) először egy köztes, assembly-szerű kódra (PTX – Parallel Thread Execution) fordítja a programot, amelyből futáskor a driver állítja elő a konkrét kártyára optimalizált natív gépi kódot.
* Host és Device kód szétválasztása: A program két részből áll: a CPU-n futó host-oldali vezérlőkódból (amely a CUDA runtime könyvtárakon keresztül memóriát foglal, adatot másol és elindítja a számításokat), valamint a GPU-n párhuzamosan végrehajtódó kernel függvényekből.
* A modell „2+1” pillére:
   1. Fizikai hardverarchitektúra: A számítóegységek (ALU-k) elrendezése a chipen.
   2. Szálkezelési hierarchia: A logikai szálak szervezése és ütemezése.
   3. Memóriahierarchia: A regiszterek, a chipen belüli gyorsítótárak (beleértve a programozható shared memory-t) és a kártyán lévő globális DRAM/VRAM kezelése.
* A GPU-programozás 3 szintje:
   1. Drop-in könyvtárak (kész, optimalizált algoritmusok, pl. FFT, lineáris algebra).
   2. Direktíva-alapú / C++ STL párhuzamosítás (nvc++ execution policy).
   3. Alacsony szintű, saját kernelek írása C/C++ vagy Python nyelven (a kurzus fő fókusza).
---

## 2. rész – GPU1B Architektúra Elemzés


### GPU-hardver és Streaming Multiprocessor


Az oktató a GPU belső hardverarchitektúrájának alapvető felépítését és hierarchikus logikáját vezeti fel:

* Hierarchikus felépítés: Egy modern GPU rendkívül összetett rendszer, amelyet az NVIDIA mérnökei hierarchikus szintekre bontva terveztek meg, hogy mindegyik réteg a saját szintjén legyen kezelhető és skálázható.
* TPC és Streaming Multiprocessor (SM): A régebbi (pl. G80) architektúrákban a magasabb szintű blokkokat Texture Processor Cluster-nek (TPC) nevezték. Ennek a rendszernek a központi eleme az SM (Streaming Multiprocessor), amely a hardveres ütemezés alapvető egysége — ez fogja kezelni és ütemezni a végrehajtásra váró szálakat.
* Szál vs. SM (fogalmi különbség): Az alapvető programozási/végrehajtási egység a szál (thread), amit nem szabad összekeverni magával az SM-mel (az SM a hardveres ütemező és végrehajtó egység).
* Számítási magok (CUDA cores): Az SM belsejében találhatók a konkrét számítási magok (az ábrán kis zöld négyzetekként jelölve). Egyszerűsítve ezeket egy-egy aritmetikai-logikai egységként (ALU) érdemes elképzelni, amelyek a konkrét egész számos (INT) vagy lebegőpontos (FP) műveleteket hajtják végre.


Az oktató a Streaming Multiprocessor (SM) belső komponenseit, a skálázhatóság elvét és a shared memory szerepét fejti ki:

* Számítási magok típusai: Az SM-ben található magokat egyszerűsítve egy-egy aritmetikai egységként (ALU) érdemes kezelni, amelyek egész számos (INT) vagy lebegőpontos (FP) műveleteket végeznek. A modernebb architektúrákban ezeket kiegészítik a speciális tenzormagok és az integrált neurális gyorsítók is.
* Skálázhatóság: Bár logikailag a Texture Processor Cluster (TPC) réteget nem feltétlenül szükséges külön figyelembe venni, a GPU skálázhatóságának alapja az, hogy rengeteg ilyen SM-et helyeznek el egymás mellett különböző rétegekben. Minden réteghez tartozik egy vezérlőegység (control unit), amely ezek kooperációját irányítja.
* További belső egységek: Az SM-eken és azok rétegein belül helyezkednek el a grafikus műveletekhez szükséges textúramemóriák és vezérlők, valamint a speciális matematikai függvényeket gyorsító Special Function Unit (SFU) egységek.
* Shared Memory (megosztott memória): Az SM egyik legfontosabb eleme a shared memory, amely lehetővé teszi, hogy az egyazon SM-en belül futó magok programozottan, egy közös memóriás párhuzamos rendszerként működjenek együtt. Segítségével az egyik mag által kiszámolt információ gyorsan átadható a másiknak közvetlenül a chipen belül (hasonlóan egy programozható L1 gyorsítótárhoz), anélkül, hogy a lassabb L2 cache-hez vagy a különálló dedikált videómemóriához (VRAM/DRAM) kellene fordulni.


Az oktató lezárja a hardverhierarchia áttekintését, és áttér a műveletvégrehajtás (warp-szintű ütemezés) alapjaira:

* Shared Memory vs. L2/VRAM: A shared memory területileg és sebességben egy programozható L1 gyorsítótárnak felel meg, így az SM-en belüli szálak anélkül cserélhetnek adatot, hogy a lassabb L2 cache-hez vagy a chipen kívüli dedikált grafikus memóriához (VRAM/DRAM) kellene fordulniuk.
* Szálblokkok futtatása és skálázhatóság: A Streaming Multiprocessor (SM) fogja futtatni a logikai szálblokkokat (thread blocks). Az egész GPU architektúra hierarchikusan épül fel: a számítási magokból áll össze az SM, az SM-ek sokaságából pedig maga a skálázható GPU rendszer.
* Az SM vezérlőegységei és a 32-es végrehajtás (Warp): Az utasítások végrehajtását az SM irányítja a saját programszámlálójával (program counter), regisztereivel és vezérlőegységével. Nem az SM összes magja hajtja végre egyszerre ugyanazt a műveletet, hanem 32 szálból álló csoportok (warpok) mennek végig pontosan ugyanazon a gépi kódú utasításon egy időben.
* Diák sorrendje: Az oktató a szakasz végén észreveszi, hogy a prezentáció átszerkesztése miatt két dia felcserélődött a memóriahierarchia bemutatása előtt.


### Memóriahierarchia, adatmozgatás és lokalitás


Az oktató a GPU memóriahierarchiáját és a különböző memóriaterületek hozzáférési szabályait ismerteti:

* Memóriaterületek áttekintése: A hardveren többféle memória érhető el, amelyek közül a kurzuson gyakorlatban a regisztereket, a shared memory-t és a globális memóriát (global memory) fogják használni. Emellett létezik még a grafikus műveletekhez tartozó texture memória, a csak olvasható globális constant memória, valamint a lokális memória (amelynek a globálistól való megkülönböztetését a következő órára halasztja).
* Regiszterek (Registers): A regiszterfájl a shared memory-hoz hasonlóan közvetlenül a Streaming Multiprocessoron (SM) belül helyezkedik el. A regisztereket a számítási magok egyesével foglalják le: a regiszterbankban minden magnak (szálnak) saját kijelölt regisztersávja van, és nem férhetnek hozzá egymás regisztereihez. Ezek elérése a leggyorsabb, viszont nagyon kevés áll rendelkezésre belőlük.
* Globális memória (Off-chip DRAM / VRAM): A hierarchia másik végpontja a chipen kívüli (off-chip) DRAM, amelyből hatalmas mennyiség áll rendelkezésre — az oktató példaként az általa is használt NVIDIA A100-as kártyákat (40 GB) és a nagyobb adatközponti gyorsítókat (80–128 GB) említi, ahol a nagy memóriakapacitás lehetővé teszi sokparaméteres modellek betöltését és gyorsabb tréningelését.


Az oktató összegzi a hardverhierarchia és a memóriaszintek közötti megfeleltetést, valamint kitér az SM belső gyorsítótáraira:

* Memóriahierarchia összefoglalása (hardverszinten):
   * Regiszter: Egyetlen számítási maghoz van hozzárendelve, kizárólag az adott mag (szál) éri el.
   * Shared Memory: A magokból felépülő Streaming Multiprocessorhoz (SM) tartozik, így az egyazon SM-en belüli összes mag közösen éri el.
   * Globális memória (DRAM): Az SM-ekből felépülő teljes GPU-hoz tartozik, így az egész kártyán minden egyes mag globálisan hozzáfér.
* Táblás felírás és technikai megjegyzés: Az oktató rövid szünetet tart, miközben megpróbál a táblára rajzolni, de megjegyzi, hogy a teremben lévő táblák kényesek, és csak bizonyos filctollak fognak rajtuk, ezért inkább nem vesztegeti erre az időt.
* Visszatérés az SM belső felépítéséhez (Instruction Cache): Az SM ábrájára visszatérve az oktató rámutat a további belső memóriakomponensekre, mint például az utasítás-gyorsítótárra (instruction cache), amely a végrehajtandó gépi kódú utasításokat tárolja az SM-en belül.


Az oktató a shared memory és az L1 gyorsítótár fizikai kapcsolatát, valamint a memória méretbeli korlátait fejti ki:

* Shared Memory és L1 cache fizikai egysége: A shared memory fizikailag ugyanazon a chipterületen található az L1 gyorsítótárral (egyben vannak az SM-en belül). Különböző CUDA runtime hívásokkal programozottan szabályozható, milyen arányban osztódjon meg ez a terület az automatikus L1 cache és a programozó által vezérelt shared memory között.
* Méretbeli korlátok (kapacitás): Ez a memória rendkívül gyors, de a mérete erősen korlátozott — jellemzően csak néhány kilobájt (pl. 64 KB nagyságrend, vagy modernebb adatközponti GPU-kon sem több néhány megabájtnál), így nagy adatmennyiség nem fér el benne. A hallgatói kérdésre válaszolva az oktató megerősíti, hogy ez az egyik legfontosabb hardveres limitáció a GPU-programozásban.
* Hardveres lekérdezés Colabon és architektúra-ábra: A pontos értékek eszközönként eltérnek, és a későbbi Google Colabos (Tesla T4) példaprogram ki is fogja írni a kártya pontos shared memory kapacitását. Az oktató megjegyzi, hogy a dián látható konkrét belső magelosztási ábra csak szemléltető jellegű logikai architektúra — vizsgán nem a konkrét kártyatípusok belső elrendezését, hanem az alapvető memóriahierarchia-elveket kérdezi majd.


Az oktató a vizsgakövetelmények érintése után a párhuzamos memóriahozzáférésből adódó késleltetési (latencia) problémákat és a három szintű memóriarendszer közötti adatmozgatást ismerteti:

* Sarokkövek vs. vizsgakérdések: Az oktató tisztázza, hogy a dián szereplő konkrét architektúra-elosztás csak szemléltetés, míg maga a memóriahierarchia és az ütemezés az anyag alapvető sarokköve. Emellett jelzi, hogy a szünet előtti részben elhangzott gyakorlati tapasztalatok (mint a korábbi CUDA C++ kurzusélmények) tipikusan olyan témák, amelyekből vizsgakérdések is előkerülhetnek.
* Memóriakonfliktusok és latencia-optimalizálás: A GPU-programozás egyik legkritikusabb optimalizálási feladata, hogy egyszerre nagyon sok szál és mag próbál hozzáférni ugyanahhoz a memóriasávhoz. Ha több különböző SM-ről érkező mag ugyanazt a memóriaterületet célozza, egymásra kell várniuk, ami súlyos késleltetési (latency) problémákat okoz. Ezért az adatokat úgy kell leképezni a szálstruktúrára, hogy a magok lehetőleg ne akadályozzák egymást.
* A három memóriaszint közötti kapcsolat: Egy hallgatói kérdésre válaszolva az oktató rendszerezi a három fő memóriaterületet:
   1. Az SM-en belüli shared memory,
   2. A GPU kártyán elhelyezkedő dedikált DRAM (global memory),
   3. A számítógép rendszermemóriája (host RAM / CPU memória).
* Host és Device közötti másolás: Alapértelmezés szerint a GPU a saját shared memory-ját és dedikált DRAM-ját éri el közvetlenül, a CPU memóriaterét azonban nem. Ahhoz, hogy az adatok a gép RAM-jából a GPU-ra kerüljenek, a programozónak a CPU (host) oldalról explicit másolást kell inicializálnia a PCI Express buszon keresztül.


Az oktató a host (CPU) és a device (GPU) közötti memóriakezelés korlátait, a Managed Memory fogalmát, valamint a shared memory gyakorlati felhasználási logikáját fejti ki:

* Host RAM elérhetetlensége és Unified/Managed Memory: Alapértelmezés szerint a GPU-ról nem érhető el közvetlenül a számítógép alaplapján lévő rendszermemória (host RAM). Bár a CUDA támogatja az egységes virtuális memóriateret (Unified Memory) és az úgynevezett Managed Memory-t — amely a runtime segítségével automatikusan felismeri, mikor van szükség az adatokra a host vagy a device oldalon, és elvégzi a háttérben a másolást —, alaphelyzetben a programozónak kell a host vezérlőkódból explicit módon elindítania az adatátvitelt.
* A három memóriaszint adatáramlása: Nagy mennyiségű adat feldolgozásakor az adatok egy része betöltődik a számítógép memóriájába, onnan a releváns szeletet átmásoljuk a grafikus kártya dedikált memóriájába (VRAM/DRAM). Az SM-en belüli shared memory viszont nem nagy adattömegek tárolására szolgál.
* A lokalitási elv alkalmazása a Shared Memory-ban: A shared memory hatékony kihasználásához a lokalitási elvet kell követni: azokat a szálakat, amelyek koncepcionálisan egymáshoz közeli, összefüggő adatokon dolgoznak, egy szálblokkba (thread block) kell szervezni, hogy a közös számításaikhoz használhassák az SM gyors belső memóriáját.


Az oktató a shared memory programozói kezelésének sajátosságait és egy gyakorlati optimalizálási példát (párhuzamos redukciót / vektorösszegzést) ismertet:

* Kézi adatkezelés (szemben a CPU cache-sel): Mivel a shared memory mérete kicsi, például egy teljes neurális hálózat paraméterei nem férnek bele, csak azok egy kis szelete. A CPU L1/L2 gyorsítótárával ellentétben – amely automatikusan, hardveresen pipeline-olja és menedzseli az adatokat –, a GPU shared memory-jába a programozónak kell explicit módon bemásolnia az adatokat, gondoskodva arról, hogy ez a lehető legnagyobb sávszélességgel történjen.
* Gyakorlati példa – Vektor sorszummázása (párhuzamos redukció): Olyan adatokat érdemes a shared memory-ban tartani, amelyeken sok egymást követő műveletet kell elvégezni. Ha például egy vektor elemeit párhuzamosan szeretnénk összeadni (amely téma a következő órán részletesebben is előkerül), rendkívül lassú lenne minden részösszeget kiírni a lassabb off-chip DRAM-ba (globális memóriába), majd a következő lépésben visszaolvasni. Ehelyett a blokkon belüli elemeket betöltjük a shared memory-ba, ott végezzük el a részösszegek összeadását, ami nagyságrendekkel gyorsabb eredményt ad.


Az oktató megválaszol egy hallgatói kérdést a virtuális memóriatérrel kapcsolatban, lezárja a memóriapiramis elvét, és rátér a CUDA szálmodellre:

* Logikai vs. virtuális memóriakezelés: Egy hallgatói kérdésre válaszolva az oktató pontosítja, miért kerüli a „virtuális memória” kifejezést az egységes memóriatér kapcsán. A hagyományos operációs rendszerek és GPU-k esetében a virtuális memóriakezelés lapozást (paging) és szegmentálást jelent. Ha a programozó nem a CUDA runtime automatikus memóriamenedzsmentjét használja, hanem saját logikai memóriateret képez le (mapel) a host oldalról, attól még a programozó számára nem látszik közvetlenül az átvitel, hanem a háttérben az adott futtatókörnyezetnek kell elvégeznie a másolást.
* A memóriapiramis alapszabálya: Akárcsak a CPU-k esetében, a GPU-knál is igaz, hogy minél messzebb kerül egy memóriaszint a műveletvégző egységtől (a magtól), annál több időbe telik az adatok betöltése. Ezért a gyakran használt, lokális adatokat érdemes a lehető legközelebb (regiszterekben, shared memory-ban) tárolni.
* Bevezetés a CUDA szálmodellbe (szálarchitektúra): A CUDA programozási modell harmadik fő pillére a szálarchitektúra, amely közvetlenül leköveti a korábban bemutatott hardverfelépítést. Általános alapelv, hogy egy szál egy adatelem műveleteit végzi el — bár a gyakorlatban előfordulhat, hogy hatékonyabb egyszerre például négy elemet feldolgozni egyetlen szálon, attól függően, hogy a rendszert a memória-sávszélesség (memory bottleneck) vagy a számítási kapacitás korlátozza-e.


### Kernel, grid, blokkok, warpok és ütemezés


Az oktató a GPU kernel függvények működését, a szálblokkok hardveres leképezését, valamint a grid felépítését ismerteti:

* GPU kernel függvények és fordítás: A végrehajtás legkisebb egysége a szál (thread), amelynek működését egy úgynevezett GPU kernel függvénnyel adjuk meg. Ez szintaktikailag hasonló egy hagyományos C++ vagy Python függvényhez, amelyet speciális kulcsszóval (C++-ban __global__, Pythonban pl. Numba/Triton JIT annotációval) jelölünk meg. A CUDA fordító a kernelt nem hagyományos CPU gépi kódra fordítja, hanem egy speciális köztes formátumba (PTX / bytecode), amely szöveges/bináris formában ágyazódik be a futtatható állományba.
* Szálblokkok (Thread Blocks) és SM leképezés: A szálak logikailag blokkokba szerveződnek, amelyek egyenként maximum 1024 szálat tartalmazhatnak. Hardveres szempontból egy teljes szálblokk egy Streaming Multiprocessor (SM) munkaterhelését (workload) adja — míg egyetlen szál egy konkrét magon (core) fut, a blokkon belüli összes szál közösen hozzáfér az adott SM shared memory-jához.
* Többdimenziós szervezés és a Grid: Egy szálblokk lehet 1, 2 vagy 3 dimenziós (például vektorokhoz 1D, mátrixokhoz 2D, térbeli adatokhoz 3D elrendezésben). Ezekből a blokkokból épül fel a teljes feladatot lefedő grid, amelyből célszerű minél több blokkot létrehozni a GPU hatékony kihasználása érdekében.


Az oktató a hardveres blokkütemezés mechanizmusát, a latency hiding elvét és a blokkok függetlenségének szabályát ismerteti:

* Hardveres blokkütemezés és Latency Hiding: A szálblokkokat a GPU saját hardveres ütemezője (scheduler) dinamikusan osztja ki az egyes Streaming Multiprocessorokra (SM). Ha egy blokk várakozásra kényszerül (például memóriaműveletre vár), az ütemező azonnal félreteszi, és helyette egy másik, számításra kész blokkot tesz be az SM-re. Ezt a jelenséget latency hiding-nak (késleltetés-elrejtésnek) hívják: ha elegendő blokk áll rendelkezésre (mint amikor a korábbi N-body példában megnövelte a részecskék számát), a kontextusváltási idő elhanyagolhatóvá válik, és a GPU folyamatosan terhelve marad.
* A blokkok szigorú függetlensége: Alapvető tervezési elv, hogy a blokkok egymástól teljesen függetlenül futnak le a GPU-n. Egy blokk programkódja soha nem alapozhat arra, hogy egy másik blokk már végzett-e a számításaival vagy éppen hol tart a végrehajtásban.
* Szinkronizációs korlátok: Míg egyetlen blokkon belül lehetőség van a szálak szinkronizálására, két különálló blokk között ez nem lehetséges — egy CUDA kernelen belül nem tudhatjuk, hogy például a 0-s blokk szálai már befejezték-e a munkát, miközben az 1-es blokk szálai még futnak.


Az oktató a blokkszám-ajánlásokról és a warp-szintű végrehajtás (SIMT) részleteiről beszél:

* Optimális blokkszám és méretkorlát: A GPU hatékony kihasználásához minél több blokkra van szükség, hogy ha egy blokk várakozásra kényszerül, mindig legyen legalább 10–15 másik várakozó blokk, amely azonnal átveheti a helyét. Emellett ismét hangsúlyozza, hogy egyetlen blokkban legfeljebb 1024 szál lehet.
* A 32-es warp és a SIMT párhuzamosság: A blokk szálai 32-es csoportokban (warpokban) képződnek le az SM számítási magjaira. Egy warpon belül minden szál minden órajelütésnél pontosan ugyanazt az utasítást hajtja végre — ezzel valósul meg a tökéletes SIMT (Single Instruction, Multiple Threads) párhuzamosság, amely a hardveres párhuzamosság legalsó, garantált szintje.
* Rész-warp szinkronizáció és aktív szálak csökkenése: Bár a modernebb compute capability verziókban már léteznek fél- és negyed-warp szintű szinkronizációs mechanizmusok, előrevetíti a következő óra témáját (például a párhuzamos redukciót): ha egy 32-es warpon belül a számítás előrehaladtával már csak néhány (például 4) aktív szál dolgozik, a többi szál tétlenül várakozik, ami kihasználatlanságot eredményez.


Az oktató egy hallgatói kérdés nyomán részletesen elmagyarázza, hogyan kezeli a hardver a feltételes elágazásokat (if-else) egy warpon belül, vagyis a warp divergencia mechanizmusát:

* Vizsgaszintű alapelv vs. valós hardverműködés: Vizsgaszinten és tankönyvi egyszerűsítésként elegendő azt tudni, hogy egy 32 fős warp minden szála egyszerre lép és ugyanazt az utasítást hajtja végre. Egy hallgató azonban rákérdez, mi történik akkor, ha egy if-else elágazás miatt a warpon belül csak néhány szál fut az egyik ágon, míg a többiek a másikon.
* Aktív maszkok (Active Mask) és az utasításszámláló működése: Amikor a közös utasításszámláló (instruction counter) egy feltételes elágazáshoz ér, a hardver a warpon belül kiszámít egy aktív maszkot:
   * 1-essel jelöli meg azokat a szálakat, amelyekre a feltétel igaz (aktívak az if ágban), és 0-ssal azokat, amelyekre hamis.
   * Az utasításszámláló végiglépked az if ág utasításain: az 1-es maszkkal rendelkező szálak végrehajtják a műveleteket, míg a 0-s maszkú szálak tétlenül várakoznak.
   * Az if ág végén a hardver invertálja a maszkot, majd végiglépked az else ág utasításain — ekkor a másik szálcsoport dolgozik, miközben az előző csoport várakozik.
* Szekvencializáció veszélye: Ez a mechanizmus gyakorlatilag kiszekvencializálja a párhuzamos végrehajtást, ezért a GPU-programozásban kerülni kell a feltételes elágazásokat (if-eket) a kernelekben, és helyettük különféle trükkökkel (pl. aritmetikai kifejezésekkel) érdemes megoldani a műveleteket.


Az oktató a warp scheduler működésével zárja a mélyebb hardveres kitérőt, majd összefoglalja a logikai szálhierarchia és a fizikai hardver közötti leképezést:

* Kétszintű ütemezés (Block Scheduler vs. Warp Scheduler): A GPU-n két szinten zajlik az ütemezés: a globális block scheduler osztja ki a szálblokkokat az egyes Streaming Multiprocessorokra (SM), míg magán az SM-en belül a warp scheduler irányítja a végrehajtást. Egy SM egyszerre több warpot is képes futtatni és váltogatni közöttük — amikor warp-szintű kontextusváltás történik, egyszerűen egy másik utasításszámláló lép működésbe, miközben a regiszterállapotok a helyükön maradnak.
* Hallgatói interakció: Az oktató megjegyzi, hogy általában nem szokott ennyire mély hardveres részletekbe belemenni az első órán, de kifejezetten örül az aktív, szakmai hallgatói kérdéseknek.
* A logikai-hardveres leképezés összegzése: CUDA programozáskor mindig a következő négyszintű megfeleltetést kell szem előtt tartani:
   1. Szál (Thread): Egy konkrét CUDA magon (core) futó alapegység.
   2. Szálblokk (Thread Block): Legfeljebb 1024 szálból álló csoport, amely egy Streaming Multiprocessorra (SM) képződik le.
   3. Grid: A blokkok összessége, amely leképezi a teljes programozási feladatot az adatok szintjén.
   4. Ütemezés: Maga a GPU hardveres ütemezője végzi a blokkok elosztását és váltogatását az SM-ek között.


### CUDA C++ programozás és Runtime API


Az oktató a vektorösszeadás egyszerű példáján keresztül mutatja be a szekvenciális és a GPU-s (szálalapú) megközelítés közötti különbséget:

* Szekvenciális vektorösszeadás: Ha két vektort szeretnénk összeadni egy harmadik vektorba, hagyományos szekvenciális megközelítésben egy egyszerű for ciklust írunk, amely egyesével végigmegy az elemeken (bár a modern fordítók ezt természetesen képesek vektorizálni és párhuzamosítani).
* Áttérés a GPU-s szálmodellre: GPU programozáskor ezt a for ciklust egyetlen szál műveletének leírására cseréljük le. A programozási konvenció az, hogy megfogalmazzuk, mit kell elvégeznie egyetlen szálnak az adott elemen, majd a vektor minden egyes elemére külön-külön elindítunk egy darab szálat.
* Különbség a többmagos CPU-s felosztástól: A szemlélet nem az, hogy két CPU-mag esetén kettéosztjuk a tömböt, és mindkét magon futtatunk egy-egy kisebb ciklust — ehelyett minden egyes vektorelemhez saját szál tartozik, amely elvégzi az egyetlen összeadást, és beírja az eredményt a memóriába.


Az oktató a GPU-n futó programok alapvető végrehajtási folyamatát (adatmozgatás és számítás életciklusát) ismerteti, majd rátér annak C/C++ kódszintű megvalósítására:

* A GPU programvégrehajtás 4 alapvető lépése: Amikor egy programot GPU-n futtatunk, a vezérlés a host (CPU) oldalról indul:
   1. Adatok átmásolása: A host memóriából (main memory) átmásoljuk a bemeneti adatokat a GPU dedikált memóriájába.
   2. Kernel indítása: A CPU utasítja a GPU-t a számítási művelet (kernel) végrehajtására.
   3. Számítás a GPU-n: A GPU végrehajtja a műveleteket, és az eredményt a saját dedikált memóriájába írja ki.
   4. Eredmények visszamásolása: A kész eredményt visszamásoljuk a GPU memóriájából a host oldali memóriába.
* Áttérés a C/C++ kódexemre: Az oktató ezután egy egyszerűsített hardveres felépítésre (egy PCI Expressen összekötött CPU és GPU) alapozva bemutatja, hogyan jelennek meg ezek a lépések C/C++ programkódban.


Az oktató a GPU-oldali memóriafoglalás (cudaMalloc), a host és device pointerek megkülönböztetése, valamint a CUDA runtime réteg szerepe mellett az adatok átmásolásának (cudaMemcpy) első lépéseit ismerteti:

* Memóriafoglalás a GPU-n (cudaMalloc): Feltételezve, hogy a host oldalon már lefoglaltuk a memóriát, a következő lépés a GPU oldali memóriaterület lefoglalása a cudaMalloc függvénnyel. Ennek paramétereként adjuk meg a célpointer címét és a lefoglalni kívánt bájtok számát.
* Host és Device pointerek elnevezési konvenciója: A GPU memóriára mutató pointerek szintaktikailag pontosan ugyanúgy néznek ki C/C++-ban, mint a CPU-oldali memóriamutatók — semmi nem különbözteti meg őket a fordító számára. Mivel a CUDA programozási hibák jelentős része ezek összekeveréséből adódik, az oktató javasolja a d_ (device) és h_ (host) előtagok használatát, illetve megemlíti, hogy léteznek olyan C++ absztrakciók (okosmutatók), amelyek automatikusan kezelik az átvitelt.
* CUDA Runtime vs. Driver réteg: A cuda előtaggal kezdődő függvények (mint a cudaMalloc) a CUDA Runtime API részét képezik. Ez egy magasabb szintű réteg a GPU driver felett, amely a háttérben a driveren keresztül elvégzi az alacsony szintű memóriafoglalást.
* Memóriaátmásolás elindítása (cudaMemcpy): A lefoglalás után következik az adatok átmásolása a host oldalról a device oldalra a megszokott memcpy-hez hasonló cudaMemcpy függvénnyel, ahol első paraméterként a cél (device), második paraméterként pedig a forrás (host) pointert adjuk meg.


Az oktató a cudaMemcpy irányparamétereit, a CUDA C++ kernelindítás speciális szintaxisát (<<<...>>>), valamint a kernelhívás aszinkron természetét ismerteti:

* Memóriamásolás iránya (cudaMemcpyHostToDevice): A cudaMemcpy függvényben a célpointer (device), a forráspointer (host) és a bájtokban megadott adatméret mellett egy kiemelt iránykonstanssal – cudaMemcpyHostToDevice – adjuk meg az adatátvitel irányát. Ugyanez az API függvény használható a visszamásoláshoz (cudaMemcpyDeviceToHost), illetve két GPU-memóriaterület közötti másoláshoz (cudaMemcpyDeviceToDevice) is.
* Kernelindítás a tripla kacsacsőr (<<<...>>>) operátorral: Miután az adatok átkerültek a GPU-ra, elindítjuk a kernelt a CUDA C++ egyedi <<<...>>> konfigurációs operátorával. A példában látható <<<1, 64>>> paraméterek nem véletlenszerűek: az első szám a gridben lévő blokkok számát (1 blokk), a második szám pedig az egy blokkon belüli szálak számát (64 szál) határozza meg.
* Aszinkron végrehajtás: A kernelhívás a host (CPU) szempontjából aszinkron művelet: a CPU csak kiadja az indítási utasítást a GPU-nak, és azonnal visszatér a következő utasításra anélkül, hogy megvárná a GPU-számítás befejeződését.


Az oktató a visszamásolás szinkronizációs hátterét, a kernelkonfiguráció dinamikus állíthatóságát, valamint a kernel függvény definícióját (__global__) ismerteti:

* Visszamásolás és implicit szinkronizáció a streamen: Bár a kernelindítás a CPU felé aszinkron, az utána következő visszamásolás (cudaMemcpy a cudaMemcpyDeviceToHost irányjelzővel) nem rontja el az eredményt, mert a CUDA műveletek egy alapértelmezett logikai streamen (pipeline-on) futnak. Ezen a streamen a műveletek szekvenciálisan bevárják egymást, így a visszamásolás csak akkor indul el a GPU oldalán, amikor a kernel végzett a számítással.
* A konfigurációs paraméterek (blokk- és szálszám) módosíthatósága: Egy hallgatói kérdésre válaszolva az oktató tisztázza, hogy a <<<...>>> közötti blokk- és szálszámok az adott indítás idejére rögzítettek, de nem fordítási idejű konstansok (constexpr), így futás közben, dinamikusan is változtathatók.
* A kernel függvény felépítése és a __global__ kulcsszó: Maga a kernel szintaktikailag úgy néz ki, mint egy hagyományos C/C++ függvény, azonban a visszatérési típus (void) előtt szerepel a __global__ kulcsszó. Ezt kizárólag a CUDA fordító (nvcc) értelmezi (hagyományos C++ fordítóval fordítási hibát adna), és ezzel jelöljük meg a GPU-n futó belépési pontot — a félév során ezeket a kerneleket majd Pythonban (Numba CUDA) is megírják.


Az oktató a kernel belsejében történő szálazonosítást (threadIdx.x), a fordítási mechanizmust és a hibakeresési (debugging) lehetőségeket ismerteti:

* Szálazonosítás a threadIdx.x segítségével: A kernelben a szál saját indexét a threadIdx.x beépített változóval kérdezzük le, amely a hagyományos for ciklusok i ciklusváltozójának felel meg. Ezt a változót a CUDA fordító illeszti be, futásidőben pedig az SM speciális hardveres regisztereiből olvassa ki az aktuális végrehajtási konfigurációt.
* Köztes kódra fordítás és C++ nyelvi elemek: A kernel függvény nem hagyományos CPU gépi kódra fordul le, hanem egy speciális köztes formátumra (bytecode / PTX). A törzsén belül szinte bármilyen C++ konstrukció használható (például template paraméterek vagy objektumok átadása érték szerint).
* Paraméterátadás és printf alapú hibakeresés: Mivel a GPU csak a saját memóriáját éri el, a nagy adatstruktúrákat a GPU-memóriára mutató pointereken keresztül adjuk át a kernelnek (emellett egyszerű érték típusok, pl. int, float is átadhatók). Hibakereséshez az oktató megemlíti, hogy bár a Google Colabon használt Tesla T4 architektúrán ez még korlátozottabb, az újabb GPU-architektúrákon közvetlenül a kernelből is lehet printf segítségével kiíratni a konzolra, ha nincs kéznél teljes értékű debugger.


Az oktató a kernelen belül elérhető beépített koordináta-változókat, a warpSize konstanst, valamint a CUDA C/C++ függvénymódosító kulcsszavakat ismerteti:

* Beépített dimenzió- és indexváltozók (amelyek Pythonban/Numbában is ugyanígy működnek): Ezek a CUDA runtime beépített 3 komponensű (x, y, z) vektortípusai (dim3 / uint3):
   * gridDim: Megadja, hogy a teljes grid dimenziónként hány blokkból áll.
   * blockIdx: Megmutatja, hogy a griden belül éppen hányadik blokkban járunk.
   * blockDim: Az adott szálblokk méretét adja meg x, y, z irányokban.
   * threadIdx: Az adott blokkon belüli saját szálindexünket adja meg x, y, z koordinátákkal.
* warpSize konstans: Értéke fixen 32. Bár elméletileg a specifikáció nem kényszeríti ki örökre ezt a számot, a gyakorlatban minden NVIDIA architektúrán 32, azonban jó programozási gyakorlatként érdemes a warpSize változót használni a 32-es szám kódba égetése helyett.
* Függvénymódosító kulcsszavak (Execution Space Specifiers):
   * __global__: GPU kernel függvényt jelöl; egyetlen szál működését írja le, a host (CPU) oldalról hívható meg, és nem fordul belőle CPU-oldali kód.
   * __device__: Olyan segédfüggvényt jelöl, amely kizárólag a GPU-n fut és csak a GPU-ról (egy __global__ kernelből vagy másik __device__ függvényből) hívható meg, ugyanúgy viselkedve, mint egy hagyományos szubrutin.


Az oktató befejezi a függvénymódosítók (__host__) bemutatását, és rátér a változómódosító kulcsszavakra (__shared__), valamint a blokkszintű szinkronizáció fontosságára:

* __host__ és kombinált (__host__ __device__) függvények: A __host__ kulcsszó azt jelzi a fordítónak, hogy az adott függvényből CPU-oldali (host) gépi kód készüljön — ez az alapértelmezett viselkedés minden normál C/C++ függvénynél. Gyakorlati haszna akkor van, ha egy segédfüggvényt __host__ __device__ módon együtt jelölünk meg: ilyenkor a fordító mind CPU-ra, mind GPU-ra lefordítja a függvényt, így nem kell kétszer megírni ugyanazt a kódot.
* Változómódosítók és a __shared__ kulcsszó: A C++ változódeklarációk elé helyezett módosítókkal adhatjuk meg, melyik memóriatípusban jöjjön létre az adott változó vagy tömb. Ha egy kernelen belül egy tömböt __shared__ kulcsszóval jelölünk meg, akkor az a Streaming Multiprocessor (SM) gyors, közös memóriájában foglal helyet.
* Blokkszintű szinkronizáció (__syncthreads()): Mivel a __shared__ memóriát a blokk összes szála látja és eléri, és a blokkon belüli warpok egymástól független ütemezéssel haladnak, a szálakat szinkronizálni kell, valahányszor adatot írunk a shared memory-ba, mielőtt más szálak kiolvasnák azt.
* Dinamikus Shared Memory és mutatóaritmetika: Ha a shared memory méretét dinamikusan (indításkor) adjuk meg, egyetlen közös mutatót kapunk az SM teljes megosztott memóriaterületére. Ilyenkor a fordító nem választja szét helyettünk a különböző tömböket — a programozónak kell kézzel (mutatóeltolással / offsetekkel) kiszámolnia, melyik változó melyik memóriatartományt használja.


Az oktató a dinamikus shared memory kézi indexeléséből adódó veszélyeket (data race), valamint a __device__ és __constant__ memóriamódosítók működését ismerteti:

* Kézi memóriaosztás és Data Race veszély: Miután a hallgatók kérésére hangosabban megismétli, az oktató tisztázza: ha egy kernelen belül dinamikusan foglalunk __shared__ memóriát, a kapott pointeren keresztül az SM teljes lefoglalt shared memory területe elérhető. A hardver és a fordító nem korlátozza, hogy melyik szál melyik memóriacímet írja vagy olvassa — a programozónak kell pontosan kiszámolnia a belső eltolásokat (offseteket), különben a párhuzamos írás-olvasás könnyen versenyhelyzethez (data race) vezet.
* __device__ változómódosító: A változó elé írt __device__ kulcsszóval a GPU globális memóriájában (device global memory) hozhatunk létre változókat. A lokális és a globális memória közötti pontos különbségeket az oktató a következő órára halasztja.
* __constant__ memória és dedikált gyorsítótár: A __constant__ kulcsszóval a GPU logikai memóriafelosztásának különálló, csak olvasható konstans memóriaterületére helyezhetünk adatokat. Bár a kernelből ez a terület nem írható (a host oldalról tölthető fel), fő előnye, hogy az SM-en belül saját, dedikált gyorsítótárral (constant cache) rendelkezik, így az előre ismert konstansok villámgyorsan elérhetők.


### Indexelés, kernelkonfiguráció és streamek


Az oktató a __constant__ memória gyorsítótárának megmaradását, valamint az 1D-s és 2D-s globális szálindexelés számítási képleteit ismerteti:

* Konstans gyorsítótár (Constant Cache) megőrzése: A __constant__ memóriába másolt értékek egyik legnagyobb előnye, hogy az SM-en található dedikált konstans cache-ben a teljes program futása alatt megmaradnak. Új szálblokkok ütemezésekor a hardver nem dobja ki és nem tölti újra ezeket az értékeket, így fixen és azonnal elérhetők maradnak.
* Globális szálindex kiszámítása 1D-ben (vektoroknál): A blockIdx, blockDim és threadIdx változókból általános leképezés építhető a többdimenziós struktúrák egydimenziós memóriaterületre való kilapításához:
   * Az egydimenziós globális index képlete: idx = blockIdx.x * blockDim.x + threadIdx.x.
   * A blockIdx.x * blockDim.x szorzat megadja, hogy hány szál (vektorelem) előzte meg az aktuális blokkunk kezdetét, ehhez adjuk hozzá a blokkon belüli saját threadIdx.x sorszámunkat.
* Kétdimenziós indexelés (mátrixoknál): Kétdimenziós adatok (például mátrixok) esetén ugyanezt az elvet alkalmazzuk mindkét tengelyen (x és y irányban is). Az így kapott (x, y) koordinátákból a szokásos sorfolytonos kilapítással kapjuk meg a lineáris memóriaindexet: y * mátrix_szélessége + x (amelyre a következő órán részletes kódpéldát is mutat).


Az oktató egy konkrét számpéldán mutatja be a globális szálindex kiszámítását, majd rátér a kernelindítás teljes, négyparaméteres konfigurációs szintaxisára:

* Konkrét indexelési számpélda: Ha 8 elemű blokkokkal dolgozunk (blockDim.x = 8), és a második blokk (blockIdx.x = 1, mivel nullától indul az indexelés) negyedik szálát (threadIdx.x = 3) nézzük, akkor a globális elemindex: 1 * 8 + 3 = 11. Ez a képlet képezi minden CUDA memóriacímzés alapját.
* A kernelkonfiguráció 4 paramétere (<<<Dg, Db, Ns, S>>>): A tripla kacsacsőr operátor közötti részt nevezzük a kernel konfigurációjának, amely teljes formájában négy paramétert fogad el:
   1. Dg (Grid dimenzió): Háromdimenziós érték (dim3), amely megadja, hogy a grid hány blokkból áll x, y, z irányban.
   2. Db (Block dimenzió): Háromdimenziós érték (dim3), amely meghatározza, hogy egy blokk hány szálból áll x, y, z irányban.
   3. Ns (Dinamikus Shared Memory mérete): Opcionális paraméter, amely bájtokban adja meg, mennyi dinamikusan foglalt shared memory-t kapjon egy-egy blokk. Mivel a kernel törzsén belül nem lehet dinamikusan memóriát foglalni, ezt indításkor itt kell megadni (ha a kernelben extern __shared__ tömböt használunk).


Az oktató befejezi a kernelkonfiguráció 4. paraméterének (CUDA stream) ismertetését, és rövid elméleti összefoglalót ad a gyakorlati rész előtt:

* A 4. konfigurációs paraméter – CUDA Stream (S): A kernelindítás utolsó, opcionális paramétere a stream azonosítója. Mivel a kernelhívás aszinkron (a CPU csak beteszi a feladatot a driver végrehajtási sorába, és azonnal visszatér), több különálló végrehajtási sor – úgynevezett stream – is fenntartható párhuzamosan. Segítségükkel egyszerre több független kernel, illetve memóriamásolás és számítás futtatható átfedésben.
* Technikai megszakítás (projektor/gép újraindítása): A gép képe rövid időre lefagy/elállítódik, ezért az oktató elindít egy gyors újraindítást (power cycle).
* Az elméleti rész 3 pillérének összefoglalása: Amíg a rendszer újraindul, az oktató összegzi a CUDA programozási modell három fő elemét, amelyek mind ugyanazt a hierarchiát követik:
   1. Hardver architektúra (számítási mag → Streaming Multiprocessor → teljes GPU).
   2. Szálarchitektúra (szál → szálblokk → grid).
   3. Memória architektúra (dedikált regiszter a szálnak → közös shared memory az SM-en belüli blokknak → dedikált globális DRAM a teljes GPU-nak).


### Gyakorlati környezet: Colab, fordítás és példaprogramok


Az oktató áttér a gyakorlati rész előkészítésére, és elindítja a laboratóriumi gépeken a Google Colab környezet beállítását:

* Áttérés a Google Colab gyakorlati környezetre: A elméleti összefoglaló lezárásaként az oktató kéri a hallgatókat, hogy akik szeretnék élőben végigpróbálni a példákat Google Colabban, most kapcsolják be a laborgépeket.
* A laborgépek hálózati és bejelentkezési környezete: Amíg a gépek elindulnak, az oktató megemlíti, hogy a géptermi infrastruktúrát az utóbbi időben egységesítették és központosították (pl. az egyetemi Neptun-azonosítós / címtáras belépéssel).
* Bejelentkezés segítése: A szakasz hátralévő részében az oktató a teremben lévő hallgatókkal egyezteti a gépekre történő bejelentkezési adatokat és jelszavakat, amíg mindenki sikeresen belép a rendszerbe.


Az oktató a laborgépes bejelentkezések befejezése után a CUDA ökoszisztéma szoftveres felépítését és a CUDA Runtime API szerepét fejti ki:

* Saját gépes fejlesztés vs. online alapok: A bejelentkezések lezárultával az oktató megjegyzi, hogy aki otthoni saját laptopon vagy asztali gépen szeretne dolgozni, arra is van lehetőség, de a gyakorlaton az online környezet alapjait nézik meg.
* CUDA Runtime API vs. CUDA Driver API: Az oktató hangsúlyozza, mennyire fontos megkülönböztetni a GPU drivert a CUDA Runtime-tól. A runtime feladata, hogy magasabb szinten elfedje a driver alacsony szintű műveleteit, így a programozónak nem kell közvetlenül a driverrel kommunikálnia.
* Alacsony szintű kernelindítás (cuLaunchKernel) elkerülése: Példaként említi, hogy közvetlen Driver API használat esetén egy cuLaunchKernel nevű függvényt kellene meghívni, ahol az összes paramétert void* pointertömbként, manuálisan összecsomagolva kellene átadni. Ezzel szemben a CUDA Runtime API kényelmes és biztonságos absztrakciót nyújt a memóriakezeléshez és a kernelindításhoz.


Az oktató lezárja a CUDA Runtime elméleti áttekintését, és előkészíti a Google Colab gyakorlati környezetet:

* A CUDA Runtime összetettsége: A CUDA Runtime API nem csupán a kernelindításra korlátozódik, hanem a teljes alacsony szintű driver-menedzsmentet lefedi — ideértve a hibakezelést, az objektumkezelést, az interoperabilitást, a streamek és események irányítását, valamint a profilozást (profiler) is.
* Áttérés a gyakorlati kódolásra: Az oktató elnézést kér a hallgatóktól, amiért az elméleti bevezető hosszabbra nyúlt a tervezettnél, de indoklása szerint az alapvető fogalmak és a CUDA C++ szintaxis ismerete nélkül a programkód nehezen lett volna érthető.
* Google Colab munkafüzet megnyitása: Megnyitja a Google Colabot, létrehoz egy új jegyzetfüzetet, és átállítja a felület megjelenését magas kontrasztúra (sötét/kontrasztos módra), hogy a terem hátuljából is jobban olvasható legyen a kivetített kép.


Az oktató a Moodle-ből letölthető gyakorlati példakódokat mutatja be, és elkezdi a Google Colab futtatókörnyezet GPU-ra történő átállítását:

* Moodle példafájlok (probe.cu és hello_kernel.cu): Az oktató jelzi, hogy a kurzus Moodle felületére feltöltött két CUDA forráskódot (probe és hello_kernel), amelyeket letöltve be kell majd húzni a Colab munkakörnyezetébe.
* A probe program működése: Elmagyarázza, hogy a probe egy egyszerű CUDA Runtime program, amely a cudaGetDeviceCount és a cudaGetDeviceProperties függvények segítségével lekérdezi és kiírja a rendszerben lévő GPU hardveres tulajdonságait (például a PCI-eszközazonosítót, az egy blokkra jutó shared memory méretét, a gyorsítótárakat és a maximális grid-dimenziókat).
* Csatlakozás a Google Colab runtime-hoz: A szakasz végén az oktató elindítja a csatlakozást a Colab futtatókörnyezethez, és megkezdi a környezet átállítását az alapértelmezett CPU-ról a dedikált GPU-s futtatásra.


Az oktató a Google Colab futtatókörnyezetének NVIDIA T4 GPU-ra történő átállítását és a munkamenet ideiglenes fájlrendszerének kezelését mutatja be:

* T4 GPU futtatókörnyezet kiválasztása: A Colab Change runtime type (Futtatókörnyezet módosítása) menüpontjában kiválasztja a T4 GPU hardveres gyorsítót. Kiemeli, hogy ez egy kritikus lépés: ha az alapértelmezett CPU-s környezet marad beállítva, a CUDA-programok nem fognak lefutni.
* A laboratóriumi IP-cím és az erőforrás-kiosztás megjegyzése: Megjegyzi, hogy mivel az egész gépterem ugyanazon a kifelé látszó IP-címen keresztül csatlakozik a Google szervereihez, egyszerre nagyszámú GPU-példány igénylése esetenként átmeneti korlátozást válthat ki a Google oldalán.
* Ideiglenes fájlrendszer vs. Google Drive csatolása: Miután a jobb felső sarokban megjelenik a csatlakozást jelző RAM/lemez mutató, megnyitja a bal oldali fájlkezelő panelt. Felhívja a figyelmet arra, hogy a Colab alapértelmezett tárhelye ideiglenes — a munkamenet bontásakor minden feltöltött vagy létrehozott fájl elvész. Ezért az órai munkákhoz és beadandókhoz erősen ajánlja a Google Drive csatolását (Mount Drive), hogy a forráskódok megmaradjanak.


Az oktató a forráskódok feltöltését, az alternatív online fordítófelületeket, valamint a Google Colab parancssori elérésének módjait mutatja be:

* Példafájlok feltöltése Colabba: Mivel ezen az órán csak gyors tesztelésre használja a fájlokat, az oktató egyszerűen fogd-és-vidd (drag and drop) módszerrel behúzza a probe.cu és a hello_kernel.cu fájlokat a Colab fájlkezelőjébe, kihasználva, hogy a Colab hátterében egy teljes értékű C/C++ környezet fut.
* Alternatív online GPU-futtatófelület (Compiler Explorer / Godbolt): Megemlíti, hogy a Google Colab mellett a Compiler Explorer (godbolt.org) felületén is lehet közvetlenül böngészőből CUDA C++ kódot fordítani és futtatni, mivel az oldal maga is telepíti a CUDA eszközkészletet és T4-es GPU-kon futtatja a példakódokat.
* Parancssori elérés (Terminál vs. ! shell parancsok): Megnyitja a probe.cu fájlt, majd bemutatja, hogyan adhatók ki Linux shell parancsok a Colabban: egyrészt megnyitható az oldal alján található beépített terminál (amely egy tmux munkameneten keresztül ad shell hozzáférést), másrészt közvetlenül a jegyzetfüzet kódcelláiból is futtathatók rendszerparancsok a felkiáltójel (!) operátor használatával.


Az oktató a parancssori GPU-ellenőrzést (nvidia-smi) és a CUDA C++ fordító (nvcc) működését teszteli a Google Colab jegyzetfüzetben:

* Notebook cellák használata terminál helyett: Miután a beépített Colab terminál nem nyílik meg megfelelően és a böngésző nagyítása is nehezíti a láthatóságot, az oktató úgy dönt, hogy közvetlenül a notebook kódcelláiba írja be a rendszerparancsokat felkiáltójellel (!).
* A GPU és a driver ellenőrzése (!nvidia-smi): Elsőként lefuttatja az nvidia-smi parancsot annak ellenőrzésére, hogy valóban elérhető-e NVIDIA GPU a munkamenet mögött. A kimenet megerősíti, hogy a környezetben elérhető a GPU, és a rendszeren CUDA 13.0-s verzió, valamint 580-as driver fut (ha ez a táblázat nem jelenne meg, az azt jelentené, hogy még nincs GPU-s futtatókörnyezetre állítva a notebook).
* Online segédanyag ígérete: Megjegyzi, hogy a most bemutatott Colab-os munkafolyamatot egy vágott, lépésről lépésre követhető oktatóvideó formájában is fel fogja tölteni a Moodle-be, hogy bárki könnyedén visszanézhesse, ha elakadna.
* A CUDA fordító ellenőrzése (!nvcc --version): A szakasz végén lefuttatja az nvcc --version parancsot, amely visszaigazolja a CUDA fordító (Release 12.8) meglétét. Hangsúlyozza, hogy az nvcc parancssori kezelése és kapcsolói pontosan úgy működnek, mint a hagyományos GCC fordítóé.


Az oktató bemutatja az nvcc fordító alapvető kapcsolóit, majd lefordítja és lefuttatja a probe.cu programot, amely kiírja a Google Colabban kapott Tesla T4 GPU pontos hardveres paramétereit:

* Az nvcc fordító alapvető kapcsolói: Megmutatja, hogy a CUDA fordítási parancs ugyanúgy működik, mint a hagyományos GCC fordítóé: a -o kapcsolóval adható meg a kimeneti futtatható állomány neve (ennek hiányában alapértelmezetten a.out keletkezik), a -arch kapcsolóval állítható be a célarchitektúra (compute capability), és működnek a szokásos optimalizációs kapcsolók is (pl. -O2).
* A probe.cu fordítása és futtatása: A !nvcc -o probe probe.cu paranccsal lefordítja a programot (megjegyezve, hogy a megjelenő fordítási warningokkal most nem kell foglalkozni), majd a !./probe paranccsal elindítja a létrejött futtatható fájlt.
* A Tesla T4 hardveres jellemzői a kimenet alapján: A program 1 darab CUDA-képes eszközt észlel (Tesla T4, 7.5-ös compute capability verzióval), és a következő konkrét hardveres korlátokat listázza:
   * 40 darab Streaming Multiprocessor (SM) található a chipen.
   * 48 KB shared memory áll rendelkezésre egyetlen szálblokk számára.
   * 65 536 regiszter tartozik egy blokkhoz.
   * Maximális blokkméret: dimenziónként legfeljebb (1024, 1024, 64) szál adható meg, de összesen egy blokkban továbbra is legfeljebb 1024 szál futhat (tehát például egy 2D-s négyzetes blokk legfeljebb 32×32-es lehet).


Az oktató lezárja a probe.cu kapcsán tett gyakorlati megjegyzéseket, és bemutatja a hello_kernel.cu vektorösszeadó példaprogram felépítését:

* Hardverellenőrzés saját gépen: Megjegyzi, hogy ha valaki otthon saját PC-re vagy laptopra telepíti a CUDA eszközkészletet, a probe program kiválóan használható arra, hogy pontosan lekérdezze az adott grafikus kártya képességeit és korlátait.
* A hello_kernel.cu feladatfájl bemutatása: Megnyitja a hello_kernel.cu fájlt, amely egy vektorösszeadó példa hiányzó kódrészekkel (fill-in-the-gap stílusban, ahol a hallgatóknak kell kiegészíteniük a kulcsfontosságú sorokat).
* A program alapstruktúrája és a kernel szerepe: Végigmegy a kód főbb elemein: a fájl elején található a kernel függvény definíciója (amelyből még hiányzik a __global__ kulcsszó), amelynek feladata, hogy az A vektor elemeihez hozzáadja a B vektor elemeit — ehhez minden szálnak ki kell számítania a saját globális elemindexét.
* Host oldali inicializálás és GPU memóriafoglalás (cudaMalloc): A main függvényben először statikus tömbökben létrejönnek a host oldali adatok, majd a cudaMalloc segítségével lefoglalják a megfelelő méretű GPU-oldali memóriaterületeket (data_length * sizeof(int) bájtban). Kiemeli, hogy minden CUDA Runtime API függvény hibakóddal (cudaError_t) tér vissza, ami lehetővé teszi az automatizált (pl. makróalapú) hibakezelést, valamint elmagyarázza, miért kell void** pointer-címként átadni a célmutatót a cudaMalloc függvénynek.


Az oktató kitölti a hello_kernel.cu hiányzó részeit, lefordítja és lefuttatja a programot, majd összegzi a kurzus további menetét:

* Adatmozgatás és szinkronizáció a main függvényben: Folytatja a kód áttekintését: a bemeneti tömböket a cudaMemcpy (cudaMemcpyHostToDevice) másolja fel a GPU-ra, a kernelhívásnál pedig kizárólag a device oldali pointereket (d_a, d_b) szabad átadni. Megemlíti a cudaDeviceSynchronize() függvényt (amely megvárja a kernel befejeződését), majd a cudaMemcpyDeviceToHost hívással visszamásolja és kiírja az eredményt.
* A hiányzó részek (fill-in-the-gap) kitöltése:
   * A kernel függvény elé beírja a __global__ kulcsszót.
   * Mivel a tömb hossza 16 elem (data_length = 16), a szálindexet egyszerűen a threadIdx.x változóval kéri le, a kernel indításakor pedig 1 blokkot és data_length (16) szálat (<<<1, data_length>>>) konfigurál be.
* Fordítás és futtatás: Az nvcc fordítóval lefordítja a módosított hello_kernel.cu fájlt, majd lefuttatja — a program helyesen hozzáad 1-et minden egyes elemhez a 0-tól 15-ig terjedő tartományban.
* Óravégi zárszó és folytatás Pythonban: Az időkeret lejártával az oktató összegzi, hogy aki szeretné, a félév során CUDA C++-ban is kidolgozhatja a feladatokat, de a következő óráktól már Pythonban (Numba CUDA) fognak dolgozni, ahol nem kell manuális memóriamásolással és pointerekkel bajlódni. Végül megadja az elérhetőségeit (e-mail, 409-es iroda) a felmerülő kérdésekhez.


### A két előadásrész eredeti összefoglalója

A GPU202627 1. előadás (mindkét rész) törzsanyagát három egymásra épülő pillér fogja össze: a fizikai hardverhierarchia, a logikai szálmodell és a memóriaarchitektúra.

#### 1. Architektúra és a háromszintű CUDA leképezés

A CUDA programozási modell teljes egészében a fizikai szilícium felépítését tükrözi vissza. A CPU-val szemben (amely alacsony késleltetésre és komplex elágazáskezelésre optimalizált) a GPU magas áteresztőképességre (throughput) és tömeges párhuzamosságra épül.


| Hierarchia szintje | Fizikai hardver (GPU) | Logikai szálmodell | Memóriaarchitektúra |
| --- | --- | --- | --- |
| 1. Alapegység | CUDA mag (Core / SP) – ALU-egység (INT, FP, Tensor, SFU) | Szál (Thread) – egyetlen adatelem műveletét végzi | Regiszter (Register) – szálanként privát, leggyorsabb, szűkös |
| 2. Csoportos egység | Streaming Multiprocessor (SM) – saját vezérlő, programszámláló, regiszterbank | Szálblokk (Thread Block) – max. 1024 szál, 1D/2D/3D elrendezés | Shared Memory – az SM-en belül a blokk minden szála közösen eléri (L1-gyel osztozik a fizikai chipen) |
| 3. Teljes rendszer | Teljes GPU (SM-ek és TPC-k sokasága) | Grid – az összes blokk összessége (1D/2D/3D) | Globális memória (VRAM / DRAM) – minden blokk és szál eléri, nagy kapacitás, nagy késleltetés |

	* Kiegészítő memóriatípusok:
   * Constant memory (__constant__): Csak olvasható globális memória, amelyhez az SM-en belül dedikált constant cache tartozik (a teljes program futása alatt megőrzi a gyorsítótárazott értékeket).
   * Host memória: A CPU főmemóriája, amelyet a GPU közvetlenül nem ér el; az adatokat a PCI Express buszon keresztül kell másolni.

#### 2. Végrehajtási modell és ütemezés

* SIMT és Warp végrehajtás: Egy blokk szálai 32-es csoportokban (warpokban) képződnek le az SM számítási magjaira (warpSize = 32). Egy warpon belül minden szál ugyanazon órajelütésnél pontosan ugyanazt a gépi utasítást hajtja végre (Single Instruction, Multiple Threads).
* Warp divergencia (if-else kezelése): Ha egy warpon belül feltételes elágazás történik, a hardver egy aktív maszkot (active mask) számol: először végiglépked az if ágon az igaz feltételű szálakkal (a többi várakozik), majd invertálja a maszkot, és végiglépked az else ágon. Ez kiszekvencializálja a futást, ezért a kernelekben kerülni kell a szálanként eltérő elágazásokat.
* Kétszintű ütemezés és Latency Hiding:
   * A Block Scheduler osztja ki a szálblokkokat az egyes SM-ekre. A blokkok szigorúan függetlenek egymástól (blokkok között nincs szinkronizáció).
   * A Warp Scheduler az SM-en belül váltogatja a futásra kész warpokat. Ha egy warp memóriára várakozik, az ütemező azonnal átvált egy másik warpra, miközben a regiszterállapotok a helyükön maradnak — ez a latency hiding, amelyhez minél több aktív blokkra és szálra van szükség.
* Teljesítménymetrikák (Roofline szemlélet): A programok hatékonyságát a számítási teljesítmény (FLOPS) és a memória-sávszélesség (GB/s) együttesen határozza meg (compute-bound vs. memory-bound feladatok).

#### 3. Globális szálindexelési képletek

A GPU memóriájában a többdimenziós struktúrák lineárisan (kilapítva) helyezkednek el. A beépített dim3 / uint3 változók (gridDim, blockIdx, blockDim, threadIdx) segítségével minden szál saját maga számítja ki, melyik adatelemen dolgozik:
* 1D globális index (vektorokhoz):
idx=blockIdx.x×blockDim.x+threadIdx.x
* 2D globális koordináták és lineáris memóriaindex (mátrixokhoz):
x=blockIdx.x×blockDim.x+threadIdx.x
y=blockIdx.y×blockDim.y+threadIdx.y
linear_idx=y×width+x

#### 4. CUDA C++ kulcsszavak és Runtime API

A CUDA Runtime API magasabb szintű absztrakciót nyújt a GPU driver (Driver API, pl. cuLaunchKernel) felett, és az nvcc fordító dolgozza fel (PTX köztes kódra fordítva a kerneleket).
Függvény- és változómódosítók
   * __global__: GPU-n futó kernel függvény (CPU-ról hívható, visszatérési értéke mindig void, Python/Numba megfelelője: @cuda.jit).
   * __device__: Csak GPU-n futó és csak GPU-ról hívható segédfüggvény.
   * __host__: CPU-n futó függvény (kombinálható: __host__ __device__ mindkét architektúrára lefordul).
   * __shared__: Az SM közös memóriájában létrejövő változó/tömb (használatakor blokkon belüli __syncthreads() szinkronizáció szükséges a data race elkerülésére).
   * __constant__: Csak olvasható, gyorsítótárazott konstans memória.
Tipikus CUDA program életciklusa (Host vezérlés)
   1. Memóriafoglalás a GPU-n: cudaMalloc((void**)&d_a, size) (érdemes a h_ és d_ előtagokkal elkülöníteni a host és device pointereket).
   2. Adatok másolása GPU-ra: cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice)
   3. Kernel indítása (aszinkron):
kernel<<<Dg, Db, Ns, S>>>(d_a, d_b);

      * Dg: Grid dimenziója (blokkok száma x, y, z irányban).
      * Db: Block dimenziója (szálak száma x, y, z irányban, szorzatuk ≤1024).
      * Ns (opcionális): Dinamikusan foglalt shared memory mérete bájtokban (extern __shared__ tömbökhöz).
      * S (opcionális): CUDA stream azonosító párhuzamos végrehajtási sorokhoz.
      4. Szinkronizáció és visszamásolás: cudaDeviceSynchronize() (szükség esetén), majd cudaMemcpy(h_a, d_a, size, cudaMemcpyDeviceToHost) (az alapértelmezett streamen a másolás implicit módon megvárja a kernel befejezését).
      5. Memória felszabadítása: cudaFree(d_a).

#### 5. Gyakorlati környezet (Google Colab & NVCC)

      * Colab beállítás: A futtatókörnyezetet T4 GPU-ra kell állítani (Tesla T4, Compute Capability 7.5, 40 SM, 48 KB shared memory/blokk, 65 536 regiszter/blokk). A munkamenet fájlrendszere ideiglenes, ezért tartós munkához célszerű a Google Drive-ot csatolni (Mount Drive).
      * Alapvető parancsok:
      * !nvidia-smi – elérhető GPU, driver- és CUDA-verzió ellenőrzése.
      * !nvcc -o kimenet forras.cu – CUDA C++ kód fordítása (a -arch=sm_75 kapcsolóval megadható a célarchitektúra).


### CUDA C++ és Python Numba CUDA megfeleltetések

A GPU202627 1. előadásán bemutatott vektorösszeadó példa (hello_kernel.cu), a 2D-s indexelés, valamint a C++ vs. Numba CUDA szintaktikai megfeleltetések Pythonban az alábbiak szerint néznek ki.

#### 1. Szintaktikai megfeleltetések (CUDA C++ vs. Numba CUDA)


| Fogalom | CUDA C++ | Python (numba.cuda) |
| --- | --- | --- |
| Kernel jelölése | __global__ void kernel(...) | @cuda.jit dekorátor + def kernel(...): |
| Device segédfüggvény | __device__ float helper(...) | @cuda.jit(device=True) + def helper(...): |
| Szál- és blokkindexek | threadIdx.x, blockIdx.x, blockDim.x, gridDim.x | cuda.threadIdx.x, cuda.blockIdx.x, cuda.blockDim.x, cuda.gridDim.x |
| 1D globális index gyorsító | blockIdx.x * blockDim.x + threadIdx.x | cuda.grid(1) (vagy a kézi képlet) |
| 2D globális index gyorsító | Kézi számítás x és y irányban | x, y = cuda.grid(2) (vagy a kézi képlet) |
| Memóriafoglalás + másolás | cudaMalloc + cudaMemcpy(..., HostToDevice) | d_a = cuda.to_device(h_a) |
| Üres kimeneti tömb GPU-n | cudaMalloc((void**)&d_c, size) | d_c = cuda.device_array(n, dtype=np.int32) |
| Kernel indítása | kernel<<<Dg, Db, Ns, S>>>(...) | kernel[blocks_per_grid, threads_per_block, stream, shared_mem](...) |
| Visszamásolás és szinkronizáció | cudaDeviceSynchronize() + cudaMemcpy(..., DeviceToHost) | cuda.synchronize() + h_c = d_c.copy_to_host() |
| Blokkszintű szinkronizáció | __syncthreads() | cuda.syncthreads() |
| Shared Memory foglalás | __shared__ float tile[256]; | tile = cuda.shared.array(256, dtype=numba.float32) |


#### 2. Az 1. órai vektorösszeadó példa (hello_kernel) Numba CUDA-ban

Az előadás végén bemutatott 16 elemű, egyblokkos (<<<1, data_length>>>) verzió mellett érdemes rögtön az általános, többblokkos (math.ceil(n / threads_per_block)) kialakítást és a határellenőrzést (if idx < a.size:) is alkalmazni:

```python
import math
import numpy as np
from numba import cuda


# 1. Kernel definíció (__global__ megfelelője)
@cuda.jit
def vector_add_kernel(d_a, d_b, d_c):
   # Kézi globális index számítás (ugyanaz, mint C++-ban):
   idx = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x

   # Alternatív Numba beépített rövidítés 1D gridre:
   # idx = cuda.grid(1)

   # Határellenőrzés: ha N nem osztható a blokkmérettel, a felesleges szálak ne írjanak túl
   if idx < d_a.size:
       d_c[idx] = d_a[idx] + d_b[idx]


def main():
   # --- A) Az előadáson szereplő 16 elemű, 1 blokkos példa ---
   n_small = 16
   h_a = np.arange(n_small, dtype=np.int32)  # [0, 1, ..., 15]
   h_b = np.ones(n_small, dtype=np.int32)  # [1, 1, ..., 1]

   # Host -> Device másolás (egyesíti a cudaMalloc és cudaMemcpy H2D lépéseket)
   d_a = cuda.to_device(h_a)
   d_b = cuda.to_device(h_b)
   d_c = cuda.device_array_like(h_a)

   # Kernel indítása: <<<1, 16>>> megfelelője
   vector_add_kernel[1, n_small](d_a, d_b, d_c)

   # Device -> Host visszamásolás (implicit szinkronizációval a default streamen)
   h_c = d_c.copy_to_host()
   print("16 elemű eredmény:", h_c)

   # --- B) Általános méretezés (több blokkal, pl. N = 100 000) ---
   n_large = 100_000
   h_a_large = np.arange(n_large, dtype=np.float32)
   h_b_large = np.full(n_large, 2.5, dtype=np.float32)

   d_a_large = cuda.to_device(h_a_large)
   d_b_large = cuda.to_device(h_b_large)
   d_c_large = cuda.device_array(n_large, dtype=np.float32)

   # Blokkméret (32 többszöröse, max. 1024) és rácsdimenzió felfelé kerekítése
   threads_per_block = 256
   blocks_per_grid = math.ceil(n_large / threads_per_block)

   vector_add_kernel[blocks_per_grid, threads_per_block](
       d_a_large, d_b_large, d_c_large
   )
   cuda.synchronize()

   h_c_large = d_c_large.copy_to_host()
   print(
       "Ellenőrzés (np.allclose):",
       np.allclose(h_c_large, h_a_large + h_b_large),
   )


if __name__ == "__main__":
   main()

```


#### 3. 2D indexelés (mátrixokhoz) Numba CUDA-ban

Az előadáson említett kétdimenziós koordinátaszámítás és lineáris memóriaindex (y * width + x) Numba CUDA-ban közvetlenül 2D-s NumPy tömbökkel is használható, de az alacsony szintű memóriakilapítás így néz ki:

```python
@cuda.jit
def matrix_op_flat_kernel(d_mat, width, height):
   # 2D koordináták kiszámítása
   x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
   y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

   # Numba rövidítés ugyanerre: x, y = cuda.grid(2)

   if x < width and y < height:
       # Sorfolytonos (row-major) lineáris index az 1D memóriában
       linear_idx = y * width + x
       d_mat[linear_idx] *= 2.0


# 2D kernel indítási konfiguráció (pl. 16x16 = 256 szál/blokk):
# threads_per_block_2d = (16, 16)
# blocks_per_grid_2d = (math.ceil(width / 16), math.ceil(height / 16))
# matrix_op_flat_kernel[blocks_per_grid_2d, threads_per_block_2d](d_mat, width, height)

```


#### 4. Fontos Numba CUDA gyakorlati különbségek

      * Konfigurációs sorrend 4 paraméter esetén: Míg C++-ban a sorrend <<<Dg, Db, Ns, S>>>, addig Numba CUDA-ban a stream megelőzi a dinamikus shared memory méretét: kernel[grid_dim, block_dim, stream, shared_mem_bytes](...).
      * In-place módosítás: A hello_kernel.cu-hoz hasonlóan külön kimeneti tömb nélkül, helyben is módosíthatod a bemeneti tömböt (d_a[idx] += d_b[idx]), ilyenkor nem szükséges harmadik device_array tömböt foglalni.
      * Típusok és Fordítás (JIT): A @cuda.jit az első meghíváskor fordítja le a Python függvényt PTX-re (Just-In-Time kompiláció) a bemeneti tömbök dtype típusai alapján — benchmarkolásnál ezért mindig érdemes egy „bemelegítő” (warm-up) futtatást végezni az időmérés előtt.

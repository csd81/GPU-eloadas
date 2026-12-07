# GPU programozás – 5. óra

## Források

- `GPU202627_class5_1.txt.md` – GPU5A Teljesítménymérés Összefoglaló ([Gemini](https://gemini.google.com/app/5ff480689026d13f), [előadás](https://www.youtube.com/watch?v=MuATXNPq-sI))
- `GPU202627_class5_2.txt.md`

> A két forrás teljes tartalmi anyaga, az eredeti sorrendben, tematikus címekkel. Az időbélyegek és a megismételt prompt-/válaszbevezetők nélkül; a záró összefoglalók és az eredeti állítások is megmaradtak. A forrásból származó képletek és szakmai állítások nem estek külön ellenőrzés alá.

## I. Teljesítménymérés, optimalizálás és memóriakezelés

### Párhuzamos teljesítménymetrikák és Amdahl-törvény

* Témafelvezetés: Ez az ötödik (a harmadik elmaradt alkalom miatt negyedikként számolt) GPU programozás óra, amelynek fő témája a teljesítménymérés, becslés, valamint a GPU programok teljesítményének növelése különböző optimalizációs ajánlásokon keresztül.
* Alapvető teljesítménymetrikák: Az előadó egy rövid elméleti bevezetővel indít azok számára, akiknek az alapszakon nem volt párhuzamos programozás tárgyuk. Az elsődleges alapmodell az Amdahl-törvény.
* Végrehajtási idők és gyorsulás (S): A méréshez két alapvető változót használunk, amelyeket azonos konfiguráción, tesztadattal mérünk: a szekvenciális végrehajtási időt és a párhuzamos végrehajtási időt. A gyorsulást (S) a két idő hányadosaként számoljuk ki:

S=Tpaˊrhuzamos​Tszekvenciaˊlis​​

(Megjegyzés: ezt az értéket a gyakorlatban gyakran százalékos formában is megadják.)
* Rövid hangtechnikai megszakítás: Egy rövid kommunikációs és hanghiba (zúgás) történik az online közvetítésben, mielőtt az előadó folytatja a gondolatmenetet.
* Ideális párhuzamos végrehajtási idő: Matematikailag az ideális esetben elérhető minimális párhuzamos végrehajtási időt úgy kapjuk meg, ha a szekvenciális végrehajtási időt elosztjuk a párhuzamos végrehajtási egységek (processzormagok) számával (P):

Tideaˊlis​=PTszekvenciaˊlis​​

* Ideális gyorsulás (SP​): Ha ezt behelyettesítjük a gyorsulási képletbe, az elméletileg elérhető maximális gyorsulás maga a processzorok száma (P) lenne:

SP​=Tszekvenciaˊlis​/PTszekvenciaˊlis​​=P

* Gyakorlati korlátok és overhead: A gyakorlatban ez az érték nem érhető el a párhuzamos végrehajtás járulékos költségei (overhead) miatt: a szálakat el kell indítani, a végén egyesíteni (merge) kell őket, illetve a szálak közötti kommunikáció és szinkronizáció is időt vesz igénybe.
* Párhuzamosítási overhead: Az előadó lezárja az előző gondolatot azzal, hogy a szálak indítása, egyesítése (merge), valamint a szálak közötti kommunikáció és szinkronizáció többletköltségei miatt az ideális (P-szeres) gyorsulás a gyakorlatban elérhetetlen.
* Amdahl-törvény paramétere (α): A törvény pontosabb modellezéséhez bevezetjük az α∈[0,1] értéket, amely a program eredendően szekvenciális, nem párhuzamosítható hányadát jelöli.
* Párhuzamos végrehajtási idő felbontása: Ennek alapján a párhuzamos futási idő két részből áll össze: az eredendően szekvenciális részből (α⋅Tszekvenciaˊlis​), amely mindenképpen megmarad, valamint a párhuzamosítható részből, amely ideális esetben P egység között oszlik meg:

Tpaˊrhuzamos​=α⋅Tszekvenciaˊlis​+P(1−α)⋅Tszekvenciaˊlis​​

* Elméleti maximális gyorsulás (Smax​): Ha a párhuzamos végrehajtási egységek számát a végtelenbe növeljük (P→∞), a képlet párhuzamos tagja nullához tart, így az elérhető elméleti maximális gyorsulást alapvetően az eredendően szekvenciális rész reciproka korlátozza:

P→∞lim​SP​=α1​

* Az Amdahl-korlát gyakorlati jelentése: Ahogy a processzormagok számát (P) a végtelenbe növeljük, a gyorsulás előbb-utóbb megáll az α1​ értéknél, így további egységek hozzáadásával már nem nő a teljesítmény. Sőt, a valóságban a folyamat meg is fordulhat: a magok számának kritikus mértékű növelésekor a szinkronizációs és kommunikációs többletköltségek miatt a szekvenciálisnál is rosszabb futási időt kaphatunk.
* A határérték levezetése: A SP​=Tpaˊrhuzamos​Tszekvenciaˊlis​​ képletbe behelyettesítve a Tpaˊrhuzamos​ kifejezést, majd P-vel bővítve és átrendezve a nevezőben P1​ típusú tagok jelennek meg. Amikor P→∞, ezek nullához tartanak, így marad a α⋅Tszekvenciaˊlis​Tszekvenciaˊlis​​=α1​ határérték.
* Átmenet a Gustafson-törvénybe: Az Amdahl-törvény azt feltételezi, hogy a szekvenciális hányad (α) egy állandó konstans. A valóságban azonban α nem konstans, hanem a problémaméret (N) függvénye (α(N)), amire a Gustafson-törvény épít: a feladat méretének növelésével a szekvenciális arány megváltozik.

### Gustafson-törvény és skálázódás

* Gustafson-törvény alapelve (α(N)): A Gustafson-törvény azt mondja ki, hogy a program szekvenciális hányada nem konstans, hanem a problémaméret (N) függvénye. Ha a feladat méretét nagyon nagyra növeljük (N→∞), akkor a szekvenciális arány nullához tart (limN→∞​α(N)=0).
* Gyakorlati példa (N-test szimuláció): Az előadó egy sokrészecskés (N-body) szimulációval szemlélteti ezt: minden részecskét külön szálon, párhuzamosan számolunk, de van egy olyan kollektív (eredendően szekvenciális) művelet is, amelyhez minden részecske részeredménye szükséges.
* Kevés részecske esetén: A szekvenciális kollektív rész aránya nagy a teljes futási időhöz képest.
* Drasztikusan megnövelt részecskeszám esetén: A futási időt egyre inkább a párhuzamos részecskeszámítás dominálja, így a szekvenciális rész relatív aránya elhanyagolhatóvá csökken.
* Visszatérés az ideális gyorsuláshoz: Ha a gyorsulási képletbe α helyére α(N)-t helyettesítünk be (amely N→∞ esetén nullához tart), a határérték ismét kiadja az ideális gyorsulást (S≈P), tehát megfelelően nagy problémamérettel mégis elérhető az elméleti maximumot megközelítő gyorsulás.
* Gustafson-törvény lezárása és tananyag: Miután az α(N) függvény N→∞ esetén nullához tart, a képlet visszaadja az ideális (P-szeres) gyorsulást, így megfelelően nagy problémaméret mellett elérhető a közel ideális skálázódás. Az előadó megemlíti, hogy az egyetemi párhuzamos programozás jegyzetben (Moodle-ön) ezek a levezetések részletesen megtalálhatók.
* Gyorsulás és futási idő grafikus ábrázolása: A teljesítmény és a futási idő alakulását jellemzően logaritmikus skálán ábrázolják. A bemutatott ábrán (amely az előadó egy korábbi, több-GPU-s méréséből származik) a szaggatott vonal az ideális végrehajtási időt (Tszekvenciaˊlis​/P) jelöli, amely logaritmikus skálán egyenesként jelenik meg.
* Valós görbék kilapulása: Az ideális egyeneshez képest a valós mérések görbéi egy ponton túl jellegzetesen kilapulnak – ahogy a párhuzamos egységek (itt a GPU-k) számát növeljük, egy idő után a futási idő már nem csökken tovább.

### GPU-specifikus teljesítménymutatók

* Több-GPU-s skálázás vs. egyetlen GPU: Az előadó tisztázza, hogy az előző dián látható képlet (Tszekvenciaˊlis​/P) és görbe nemcsak egyetlen CPU magról több CPU magra történő skálázásra, hanem több-GPU-s rendszerek karakterizálására is alkalmazható, ahol a P érték a GPU-k számát jelöli.
* Miért nem használjuk az SP​ modellt egyetlen GPU-n belül? Egyetlen GPU kártyán belül ezt a megközelítést ritkábban alkalmazzák két okból:
* Egy GPU több ezer maggal rendelkezik, és nem garantált, hogy minden Streaming Multiprocessor (SM) és minden mag folyamatosan aktív.
* A blokkokat az ütemező (scheduler) dinamikusan pakolja ki és be a különböző SM-ekre, így nem egyértelmű, hogy pontosan mekkora P értékkel kellene számolni.
* GFLOPS és a csúcsteljesítmény százaléka: A GPU-s algoritmusok teljesítményét jellemzően az elért GFLOPS értékkel jellemzik, amely viszonylag stabil mérőszám. Önmagában azonban félrevezető lehet (például 1 TFLOPS kiváló egy kisebb kártyán, de gyenge egy szuperszámítógépen), ezért inkább az elméleti csúcsteljesítmény százalékos kihasználtságát (% of peak performance) szokás megadni.
* Miért elérhetetlen a 100%-os csúcsteljesítmény? A gyártók a GPU-k elméleti benchmark sebességét (TFLOPS) úgy mérik, hogy minden órajelciklusban egyszeres pontosságú (single precision) lebegőpontos számokon végeznek egymás után FMA (Fused Multiply-Add) utasításokat. Mivel a valódi algoritmusok ennél összetettebbek, a gyakorlatban sosem közelítjük meg ezt a 100%-os elméleti határt.
* Kihasználtság (Peak Utilization) és profilozók: A számítási és memória-átviteli teljesítményt (throughput) az elméleti maximum százalékos kihasználtságával (peak utilization) adjuk meg. Ezeket az értékeket a gyakorlatban közvetlenül kiolvashatjuk az Nsight Compute (és részben az Nsight Systems) profilozó eszközökből.
* Elméleti becslés profilozó nélkül: Ha nincs jogosultságunk a profilozó futtatásához (például egy szerveren sudo jog hiányában), a csúcsteljesítmény a hardverparaméterekből is kiszámolható:
* Számítási kapacitás: az órajelből és az elérhető párhuzamos magok számából.
* Memória-sávszélesség: a memóriabusz szélességéből és az órajelfrekvenciából.

### Memóriasávszélesség és pinned memory

* Dia átugrása: Az előadó említést tesz az instruction-to-byte ratio (aritmetikai intenzitás) fogalmáról, majd gyorsan továbblép, mivel ez az adott dia véletlenül maradt a prezentáció ezen pontján, és később (a Roofline modellnél) tér vissza rá részletesen.
* Memóriasávszélesség-korlát (Memory Bound): A legtöbb mai GPU-s alkalmazás memóriakorlátos, ami azt jelenti, hogy a memória sávszélessége limitálja a számítási sebességet. Ha a memóriából nem érkezik be elegendő adat a számítási egységekhez, a magoknak várakozniuk kell a következő adatadagra.
* Két kulcsfontosságú optimalizációs koncepció: Ezzel összefüggésben az előadó bevezeti az óra két fő gyakorlati témáját, amelyekkel részletesebben foglalkozni fognak: a pinned memory (rögzített/nem lapozható memória) és a CUDA stream használatát.
* Adatcsomag-méret és sávszélesség-telítődés: Az aktuális dián szereplő grafikon azt szemlélteti, hogy a beolvasott/átvitt adatcsomagok (chunk) méretének növelésével az átviteli sebesség (adat/másodperc) eleinte meredeken emelkedik, mivel kisebb csomagoknál még nem használjuk ki a busz teljes kapacitását.
* Sávszélesség-telítődés (ellaposodás): A grafikonon látható, hogy az adatcsomag-méret növelésével egy bizonyos szint után a görbe ellaposodik (ki-flatel), mert elértük a memóriabusz maximális fizikai sávszélességét. Mivel a legtöbb GPU-s alkalmazás memóriakorlátos, ez a sávszélesség-limit a fő tényező, ami lassítja a programokat.
* Host–Device adatcsere minimalizálása: Az előadó kiemeli az első fontos gyakorlati ajánlást: a host (CPU) és a device (GPU) közötti adatmozgatást minimalizálni kell, mert az a lassú PCI Express buszon keresztül zajlik.
* Pinned memory (Page-locked memory) bevezetése: A host memória jelentős része lapozható (pageable), azaz az operációs rendszer virtuális memóriakezelője cserélheti a fizikai memória lapjait. Ezzel szemben a pinned memory (más néven page-locked memory) a host memóriának egy olyan lefoglalt része, amelyet az operációs rendszer nem lapozhat ki a lemezre.
* Miért lassú a lapozható (pageable) memória átvitele? Az operációs rendszer virtuális memóriakezelése miatt a fizikai memória lapjai folyamatosan cserélődhetnek. A GPU kizárólag pinned memory-ból tud közvetlenül adatot átmásolni, ezért ha az adatunk a host oldalon hagyományos lapozható memóriában van, a rendszernek először át kell másolnia azt egy ideiglenes pinned memória pufferbe, és csak onnan indulhat meg az átvitel a device-ra.
* CPU vs. DMA vezérlés: Míg a lapozható memória (pageable/paged-out) CPU–GPU közötti átvitelét maga a processzor (CPU) vezérli, addig a pinned memory átvitelét közvetlenül a DMA engine (Direct Memory Access) végzi a CPU terhelése nélkül. A C++ és Python implementációkat, valamint a CUDA streamek használatát (amelyekkel a számítás és a memóriaolvasás átlapolható) az óra második felében nézik meg részletesen.
* Átvezetés a Roofline teljesítési modellhez: A sávszélesség-telítődés görbéjéhez hasonló logikára épül a Roofline teljesítési modell, amely az adott algoritmus és a futtató hardver viszonyát ábrázolja. Ennek megértéséhez vezeti be az előadó az operational intensity (aritmetikai intenzitás) fogalmát.

### Roofline modell és profilozási példák

* Roofline diagram felépítése: A diagramon az egyes kernelek (vagy algoritmusok) egy-egy pontként (marker-ként) jelennek meg, míg maga a modell a nevét a tetőszerűen megtörő határvonalról (egy meredek ferde és egy vízszintes egyenesből) kapta.
* X-tengely – Aritmetikai intenzitás (Operational Intensity): Mértékegysége a FLOP/byte, amely megmutatja, hogy a kernel hány lebegőpontos műveletet végez el a memóriából ki- és bemozgatott összes adatmennyiséghez (bájtban mérve) viszonyítva:

Operational Intensity=ByteFLOP​

* Y-tengely – Elért teljesítmény: A grafikonon jellemzően GFLOPS mértékegységben szerepel, és a kernel által ténylegesen elért számítási teljesítményt jelzi.
* A két korlát (tetővonal):
   * Meredek szakasz: A memória-sávszélesség korlátot (bandwidth bound) reprezentálja.
   * Vízszintes vonal: A hardver aritmetikai/számítási csúcsteljesítményét (GFLOPS/s) jelöli.
* Compute-bound vs. Memory-bound tartományok: A Roofline diagram két fő régióra oszlik:
* Memóriakorlátos (memory-bound) rész: A meredek ferde egyenes alatti tartomány. Itt a kernel sebességét a memória-sávszélesség korlátozza.
* Számításkorlátos (compute-bound) rész: A vízszintes egyenes alatti tartomány. Itt a hardver aritmetikai csúcsteljesítménye a szűk keresztmetszet.
* Fizikai korlátok a diagramon: A kerneleket jelölő pontok (markerek) soha nem léphetnek a Roofline vonala fölé, mivel az azt jelentené, hogy a program túllépte a GPU maximális memóriasávszélességét vagy elméleti számítási csúcsteljesítményét.
* Nsight Compute profilozás és gyakorlati példa: Az előadó megjegyzi, hogy ezek az értékek manuálisan is becsülhetők, de az Nsight Compute automatikusan kiszámolja és kirajzolja a Roofline diagramot. Egy konkrét példán (amely feltehetően egy Poisson-egyenlet megoldó projektből származik) bemutat egy copy kernelt: ez csak egyszerű adatmozgatást és skálázást végez, így nagyon alacsony az aritmetikai intenzitása, és mélyen a memóriakorlátos zónában helyezkedik el.
* Copy kernel kiértékelése a Roofline-on: Az előadó folytatja a copy kernel elemzését: bár a pont magához a ferde tetővonalhoz képest jól megközelíti az adott alacsony aritmetikai intenzitás mellett elérhető maximális sávszélességet, a tényleges számítási teljesítménye mégis nagyon gyenge. Ahhoz, hogy érdemben jobb teljesítményt érjünk el, a markert jobbra és felfelé (a magasabb aritmetikai intenzitás és nagyobb GFLOPS irányába) kell elmozdítani.
* A Roofline modell két fő gyakorlati haszna:
1. Szűk keresztmetszet azonosítása: Azonnal megmutatja, hogy a programunk memóriakorlátos (memory-bound) vagy számításkorlátos (compute-bound).
2. Az ideális célállapot („töréspont”) megtalálása: Arra törekszünk, hogy a kernel markere minél magasabban, és lehetőleg a két határvonal találkozásánál lévő töréspont közelében helyezkedjen el – ez jelzi a jól kiegyensúlyozott algoritmust, amelyet egyforma mértékben korlátoz a memóriasávszélesség és a GPU számítási csúcsteljesítménye.
* Optimalizálás nyomon követése: A diagram kiválóan alkalmas arra, hogy a kód módosítása és különböző konfigurációk tesztelése során vizuálisan kövessük, milyen irányba mozdul el a kernel teljesítménye a Roofline görbéhez képest.
* cuFFT (Fourier-transzformáció) példa az Nsight Compute-ban: Az előadó egy jól optimalizált könyvtári kernelt (a cuFFT könyvtárból származó Fourier-transzformációt) mutat be a Roofline diagramon:
* A diagramon két vízszintes tetővonal is látható: az alsó a dupla pontosságú (double precision), míg a felső az egyszeres pontosságú (float precision) lebegőpontos számítási csúcsteljesítményt jelöli.
* Az FFT kernel magas aritmetikai intenzitással rendelkezik, és a jelölője közvetlenül a felső vonal közelében helyezkedik el, szemben a korábban vizsgált, alacsony teljesítményű copy kernellel.
* Roofline kiterjesztései: A modell nemcsak egyetlen GPU elemzésére alkalmas, hanem léteznek kiterjesztései teljes GPU-klaszterek és szuperszámítógépek jellemzésére és profilozására is.
* Összefoglaló szabályok a Roofline olvasásához: A diagram alsó (ferde) szakasza a memóriakorlátos, felső (vízszintes) szakasza a számításkorlátos tartomány; az algoritmust egyetlen pont jelképezi, amelyet minél magasabbra szeretnénk feljuttatni, de fizikailag sosem lépheti át a tetővonalat.
* cuFFTDx optimalizálási példa a Roofline-on: Az előadó egy saját projektjéből hoz példát arra, hogyan látszik a Roofline diagramon a kód optimalizálása: egy korábbi, több különálló kernelből álló megoldást alakított át egyetlen, a cuFFTDx könyvtárat használó kernellé. Ennek eredményeként az alsó, gyengébben teljesítő régióban szétszórt kernelek helyett egyetlen, jóval magasabb teljesítményt elérő pont jelent meg a diagramon.
* Nsight Compute metrikák áttekintésének lezárása: Az Nsight Compute-ban természetesen több mint 1500 egyéb metrika és részletes leírás is elérhető, de az előadó most az alapvető elméleti keretrendszert és a grafikus kiértékelés lényegét foglalta össze.
* Mi rontja el a GPU programok teljesítményét? Megkezdődik egy részletes áttekintés arról, milyen tényezők húzhatják le egy GPU-s alkalmazás sebességét:
* Maga az algoritmus (eredendően szekvenciális lépések): Ha egy algoritmus alapvetően szekvenciális lépésekből épül fel, hiába próbáljuk párhuzamosítani vagy több processzormagot bevetni, nem fogunk tudni belőle hatékony GPU implementációt készíteni.

### Algoritmusok, függőségek és kommunikáció

* Klasszikus ellenpélda: A Thomas-algoritmus: Az előadó a tridiagonális lineáris egyenletrendszerek megoldására használt Thomas-algoritmust (a Gauss-elimináció speciális, egyszerűsített változatát) hozza fel „állatorvosi ló” példaként.
* Szekvenciális hatékonyság: CPU-n egy lefelé és egy felfelé irányuló menettel (pass), a mátrix méretével lineáris (O(N)) időben, rendkívül gyorsan lefut.
* Miért nem párhuzamosítható? Minden egyes számítási lépés közvetlenül az eggyel korábbi lépés részeredményére épül kiindulási alapként, így a lépések nem hajthatók végre egyszerre.
* Megoldás: Másik algoritmus választása: Ha egy ilyen feladatot mindenképpen GPU-n szeretnénk futtatni, nem a szekvenciális algoritmust kell erőltetni, hanem egy olyan alternatív módszert kell választani és implementálni, amelyben több az eredendő párhuzamosság.
* Aszimptotikus futásidő vs. GPU-s párhuzamosság: Érdekes jelenség a GPU programozásban, hogy bizonyos esetekben egy GPU-ra jól implementált, nagyobb műveletigényű párhuzamos algoritmus a gyakorlatban gyorsabb eredményt érhet el, mint a papíron jobb aszimptotikus futási idővel rendelkező szekvenciális társa (bár továbbra is alapvető cél a matematikai és algoritmikus optimalizálás).
* Belső függőségek (internal dependencies) és rekurzió: Ahogy a Thomas-algoritmus példájában is látszott, ha minden lépés az előző lépés eredményére épül, a feladat nem párhuzamosítható. Ugyanezen okból a rekurzív algoritmusok is csak akkor vihetők át hatékonyan GPU-ra, ha előbb (amennyire csak lehetséges) elimináljuk belőlük a rekurziót.
* Adat- és vezérlési függőségek (Data & Control Dependency):
* Data dependency: Arra utal, hogy egy adott számítási érték elérhető-e már a GPU Streaming Multiprocessor regiszterében, vagy még nem állítottuk elő.
* Control dependency: A program vezérlési szerkezetéből (elágazásokból) fakadó függőség.
* Gyakori szinkronizációs igény: Ha a szálaknak gyakran be kell várniuk egymást (például egy barrier pontnál), az algoritmus hiába párhuzamos elvileg, a gyakorlatban a szálak tétlen várakozása lelassítja a futást.
* Több-GPU-s és több-CPU-s adatfüggőség: Hasonló adatfüggőségi korlát jelentkezik több GPU-ból vagy több CPU-ból álló rendszereknél is, amikor a szükséges adat egy másik processzor vagy eszköz saját memóriájában található, ami kommunikációs többletköltséget okoz.
* Kommunikációs távolság és csatornák: Nemcsak host és device között, hanem több GPU vagy több host között is kommunikálhatunk; minél messzebbre utazik az adat és minél több kommunikációs csatornán kell áthaladnia, annál lassabb lesz az elérés.
* Adatszerkezetek és memóriaelérési mintázatok: A teljesítmény nagyban múlik az adatszerkezeten és a memóriaelérés mintázatán (memory access pattern) – a GPU azt preferálja, ha az egymást követő szálak egymást követő memóriaterületeket olvasnak be.
* Kernel karakterisztikák és Kernel Fusing: A Roofline modell alapján meg kell határozni, hogy a kernel memóriakorlátos (memory-bound) vagy számításkorlátos (compute-bound), mert ez szabja meg az optimalizálás irányát. Ha az algoritmus memóriakorlátos, hiába gyorsítunk a számításokon, ha továbbra is rossz mintázatban rengeteg memóriát mozgat; erre megoldás a kernel fusing (kernelek összevonása), amivel később részletesebben is foglalkoznak.
* Hardverarchitektúrák hatása: Nem mindegy, milyen GPU-n futtatjuk a kódot: míg a modern architektúrák (pl. Ada, Grace Hopper, Blackwell) már hardveresen gyorsított neurális hálós egységekkel is rendelkeznek, egy régebbi generációs kártyán (pl. Fermi vagy Kepler architektúra) ugyanaz az algoritmus jóval gyengébben teljesíthet.

### Branch divergence és elágazásmentes programozás

* Mi az a Branch Divergence? A GPU-n egy warp 32 szálból áll, amelyek közös utasításszámlálóval (instruction counter) rendelkeznek, így egyszerre mindig ugyanazt az utasítást hajtják végre. Ha egy feltételes elágazás (if-else) mentén a 32 szál szétválik (divergál), a hardver először végrehajtja azt az ágat, amelyen a feltétel igazra értékelődött ki (miközben a többi szál tétlen), majd utána a hamis ágat.
* Teljesítményromlás hatása: A branch divergence miatt a párhuzamos végrehajtás implicit módon szekvenciálissá válik. Emiatt kerülni kell a sok, egymásba ágyazott if-else szerkezetet a GPU kernelekben, mert a divergenciákból adódó szekvenciális lépések akkumulálódnak és fokozatosan rontják a program sebességét.
* Branchless programming (elágazásmentes programozás): A branch divergence elkerülésére szolgáló módszer, amelynek lényege, hogy ha a feltételes elágazást (if-else) matematikailag is meg tudjuk fogalmazni, akkor logikai tesztekből származó 0 vagy 1 értéket felvevő szorzóváltozókként építjük be a számítási képletbe. Bár nem minden helyzetben alkalmazható, ahol működik, ott kiküszöböli a warp szétválásából adódó szekvenciális végrehajtást.
* Blokkszinkronizáció (__syncthreads()) veszélye elágazásokban: Rendkívül fontos szabály, hogy ha egy if-else szerkezeten belül blokkszintű szinkronizációt (__syncthreads()) használunk, akkor azt mindkét ágon meg kell hívni. Ha csak az egyik ágon szerepel a hívás, akkor a másik ágon futó szálak anélkül térnek vissza a fő programfolyamba, hogy elérték volna a szinkronizációs pontot (barrier) – így a 32 szál sosem találkozik a gátnál, ami hibás működéshez vagy fagyáshoz vezet.

### Memóriaelérési mintázatok és bankkonfliktusok

* Device memóriaelérés és 128 bájtos tranzakciók: A GPU memóriabusza úgy lett megtervezve, hogy egy warp (32 szál) egyszerre, egyetlen tranzakcióval olvas a memóriából, ami mindig 128 bájtos blokkokban történik (például 32 darab 4 bájtos int vagy float típusú adat esetén).
* Coalesced memory access (összevont memóriaelérés): A maximális hatékonyság érdekében az adatokat úgy kell elrendezni a memóriában, hogy az egymást követő szálak egymás után következő memóriahelyeket olvassanak be. Ha egy szál egy másik szál sávjában lévő memóriahelyet kér le, ezek összeakadnak, ami tovább lassítja a memóriaelérést.
* Miért kritikus a memóriaelérés optimalizálása? Mivel a legtöbb modern GPU-s alkalmazás eleve memóriakorlátos (memory-bound), ha még a memóriaelérési mintázatban is fennakadást okozunk, az halmozottan fogja rontani az algoritmus futási idejét.
* Memory bank alignment (globális memóriabankok igazítása): A globális memória bankjai 128 bájtosak. Ha egy warp úgy olvas adatot, hogy az több memóriabank határán átnyúlva több bankhoz is tartozik, a memóriaművelet lassabbá válik.
* Shared memory architektúra és a 32 bank: A megosztott memória (shared memory) hardveresen a regiszterfájl mellett, az L1 gyorsítótárral közös egységben helyezkedik el, és 32 memóriabankra van felosztva. Ezt is úgy tervezték, hogy az egymás melletti szálak egymás után következő bankokból olvassanak ki értékeket.
* Bank konfliktusok (bank conflicts) és újabb architektúrák: Bár a dián a memory bank padding megoldásáról nincs részletes szöveg, az előadó kiemeli, hogy az újabb GPU-architektúrák hardveresen és a fordító (kódgenerálás) szintjén is sokat fejlődtek e téren, így ma már kisebb teljesítményveszteséget okoz a nem tökéletes elérés. Régebbi GPU-kat azonban teljesen le tudott sokkolni, ha ugyanazt a memóriabankot egyszerre két szál próbálta írni vagy olvasni, mivel ilyenkor a hardver kénytelen volt szekvenciálissá alakítani a memóriaelérést.

### Teljesítménymérés és optimalizálási ajánlások

* Folyamatos mérés és komponensszintű modellezés: A fejlesztés minden egyes fázisában folyamatosan teljesítményt kell mérni, külön-külön a program részegységeire (ahogy a féléves beadandó feladatban is elvárás). Példaként egy 255×255-ös rácson Jacobi-iterációval futó parciális differenciálegyenlet-megoldót (2D stencil számítást) említ: külön mérhető a memóriabetöltés és egyetlen iterációs lépés ideje, amelyekből összeadással és skálázással modellezhető a teljes futásidő.
* A Roofline egyensúlyának figyelése: Profilozás közben folyamatosan figyelni kell, merre billen a program a Roofline modellen:
* Magas memóriabusz-kihasználtság (pl. 60% felett): Már ideje elgondolkodni a memóriaelérés optimalizálásán.
* Számítási dominancia: Ennek általában örülünk, mert azt jelzi, hogy több párhuzamos végrehajtási egységgel (SM-mel) az algoritmus hatékonysága tovább skálázható.
* Latency-problémák (ha minden kihasználtsági mutató alacsony): Ha sem a számítási, sem a memória-sávszélességi kihasználtság nem magas, akkor latencia (késleltetési) problémával állunk szemben. Ez akkor fordul elő, ha a program nagyon kevés adatot olvas be, elindít egy rövid kernelt, ami kevés műveletet végez – ilyenkor a kernelindítási és memóriaolvasási késleltetések kumulatíve összeadódnak, és rendkívül hatékonytalanná teszik a futást.
* Szűk keresztmetszetek (bottlenecks) kezelése:
* Memóriakorlátos program esetén: Minél több számítást kell belesűríteni egyetlen memóriaolvasási keretbe (növelve az aritmetikai intenzitást). Ha az algoritmusban nagy a lokalitás, a shared memory használatával az értékeket a számítási egységek közelében tarthatjuk, így nem kell minden egyes elemért újra az off-chip globális memóriához fordulni.
* Kernel fusing (kernelek összevonása): Több különálló kernelből álló műveletsorozatot egyetlen közös kernelbe olvasztunk össze. Így a program az elején beolvassa a globális memóriából az adatokat, a köztes eredményeket végig a gyors regiszterekben, a shared memoryban, valamint az L1/L2 gyorsítótárakban (persistent L2 cache) tartja, és csak a legvégén írja vissza a végeredményt a globális memóriába.
* Számításkorlátos (compute-bound) eset kezelése: Ha a Roofline modell azt mutatja, hogy nincs elég számítási kapacitásunk (vagyis rendkívül magas a program aritmetikai intenzitása), akkor a párhuzamos végrehajtási egységek számát kell növelni – például több GPU bevonásával.
* Optimalizálási ajánlások (ökölszabályok): Az előadó áttekinti a prezentáción szereplő főbb teljesítménynövelő irányelveket:
* Memóriamásolás minimalizálása és Kernel Fusing: Az alapvető ökölszabály szerint a felesleges memóriamásolásokat minden áron el kell kerülni. Ennek része a kernel fusing (vagy kernel merging), amikor a load/store műveletek csökkentése érdekében több különálló lépést egyetlen kernelbe olvasztunk össze.
* Shared memory használata: A lokális adat-újrafelhasználás gyorsítására a megosztott memóriát érdemes előnyben részesíteni.
* Warp-szintű műveletek (warp-level operations): Olyan alacsony szintű (intrinszikus, assembly-jellegű) kollektív utasítások, amelyekben egy warp mind a 32 szála egyszerre vesz részt (pl. beépített redukciós művelet modern CUDA GPU-kon, amely egyetlen utasítással elvégzi a redukciót és a kijelölt szál regiszterébe helyezi az eredményt). Ezzel a témával a következő órán foglalkoznak részletesebben.
* Szinkronizáció minimalizálása: Az optimalizálási ajánlások folytatásaként az előadó hangsúlyozza, hogy kerülni kell a szinkronizálást – különösen az egész GPU gridre kiterjedő szinkronizációt, mert az a gyakorlatban egy új kernel elindítását igényli. Emellett a blokkon belüli szinkronizálási lépéseket is érdemes minimalizálni, mivel minden egyes szinkronizációs pontnál bizonyos szálak tétlen várakozásra kényszerülnek.
* Streamek és ciklus-kihajtogatás (loop unrolling):
* CUDA streamek: Az óra második felében tárgyalt streamek a konkurens kernelfuttatásra, valamint a memóriaátvitel és a számítás átlapolására szolgálnak.
* Instruction-level parallelism (ILP): Bizonyos esetekben növelhető az utasításszintű párhuzamosság egy ciklus kihajtogatásával (loop unrolling) – ha a ciklus adott indexén végzett művelet nem függ az előző iteráció eredményétől, a for ciklus implicit módon párhuzamosítható.
* Áttérés a Python memória-menedzsmentre: Az előadó lezárja az általános teljesítményoptimalizálási áttekintést, és rátér arra, hogyan történik a memóriakezelés Pythonban. Megemlíti, hogy két órával korábban csak röviden érintették a CuPy (cp.asarray) és a Numba (cuda.to_device) alapvető függvényeit, amelyek egyszerű példákhoz elegendőek voltak, de komolyabb algoritmusoknál már nem mindig célravezetőek.

### Python CUDA memóriakezelés

* Miért korlátozott az egyszerű cuda.to_device() hívás? A cuda.to_device() alapértelmezett formájában egyetlen műveleten belül foglal le memóriát a GPU oldalon és másolja át rá az adatot. Komolyabb algoritmusoknál azonban gyakran szükségünk van arra, hogy egy már meglévő memóriabufferbe töltsük be az új értékeket az ismételt allokáció költsége nélkül.
* A Python CUDA ökoszisztéma felépítése: A hagyományos C/C++ CUDA-val ellentétben Pythonban történelmileg nem a saját kernelek fordítása volt az elsődleges, hanem a kész C/C++ könyvtárak bindingjainak elérése; a kézi kernelírás (például Numbában) csak később jelent meg.
* Különböző keretrendszerek memóriakezelése: Emiatt a Python CUDA ökoszisztéma számos csomagból áll, amelyek mind saját device memória- és stream-kezeléssel rendelkeznek:
* Numba és cuda.core: Mindkettőben létezik stream objektum; ezek kompatibilisek egymással, de eltérően működnek.
* CuPy: Mind a host, mind a device oldalon saját készítésű memory poolokat (bump allocator) használ a memóriakezeléshez.
* Moodle segédanyag (GTC előadás): A féléves beadandóhoz más memóriakezelési módszer is választható, és az előadó felhívja a figyelmet a Moodle-re feltöltött GTC-előadásra („Az 1001 módja a CUDA kernel készítésének Pythonban”), amely részletesen bemutatja a lehetőségeket.
* Numba memóriakezelési alapok (device_array): Az előadó a saját preferenciája, a Numba memóriakezelési mechanizmusának áttekintésével kezdi a gyakorlati részt:
* cuda.device_array(...): Lefoglalja a memóriát a GPU (device) oldalon anélkül, hogy inicializálná vagy adatot másolna bele.
* cuda.to_device(host_array, to=device_array): Ezzel a függvénnyel kézzel másolhatjuk át egy NumPy tömb tartalmát a már korábban lefoglalt device memóriabufferbe (a to kulcsszavas argumentummal megadva a célterületet).
* copy_to_host() metódus a Numba-ban: A GPU memóriabufferéből (device array) a copy_to_host() metódussal másolhatjuk vissza az eredményeket a host oldalra:
* Meglévő pufferbe másolás: Ha paraméterként átadunk egy már lefoglalt host oldali tömböt, közvetlenül abba másolja az adatokat (elkerülve az újrafoglalást).
* Új puffer foglalása: Ha nem adunk meg paramétert, a metódus új memóriaterületet foglal le a host oldalon, és visszatérési értékként egy új NumPy tömböt ad vissza.
* Megfeleltetés a C++ CUDA Runtime API-val: Az előadó kiemeli, hogy bár ez a megközelítés igényli a legtöbb gépelést Pythonban, ez a munkafolyamat feleltethető meg egy az egyben a natív C++ CUDA Runtime API (és Driver API) működésének:
* cuda.device_array() ↔ cudaMalloc() (kizárólag memóriát foglal).
* cuda.to_device(..., to=...) és copy_to_host(...) ↔ cudaMemcpy() (nem foglal új memóriát, hanem másol a megadott irányban: H2D = Host-to-Device, D2H = Device-to-Host).
* Miért előnyös ez a kontroll? Ez a módszer adja a legnagyobb ráhatást arra, hogy pontosan hol és mekkora memóriaterületen helyezkednek el az adataink, biztosítva a korábban tárgyalt szegmenshatár- és memóriabank-igazítást (bank alignment).
* cuda.device_array_like() metódus: Ha nem szeretnénk manuálisan, változókból megadni a tömb dimenzióit és adattípusát, ezzel a metódussal közvetlenül egy meglévő host oldali NumPy tömbből (vagy array view-ból) nyerhetjük ki a méret- és típusinformációkat a GPU oldali memóriafoglaláshoz.
* Többdimenziós tömbök és tárolási sorrend (C vs. F contiguous): Míg C/C++-ban a cudaMalloc csak egy egydimenziós, nyers (void*) folytonos memóriaszeletet ad vissza, addig Numbában közvetlenül foglalhatunk többdimenziós tömböket is. A device tömböknek léteznek F_CONTIGUOUS (oszlopfolytonos / Fortran-elrendezés) és C_CONTIGUOUS (sorfolytonos / C-elrendezés) metódusai, így pontosan szabályozható az adatok memóriabeli elhelyezkedése.
* A cuda.to_device() két működési módja:
* to argumentummal: kizárólag másol egy már előre lefoglalt device memóriapufferbe (nem allokál).
* to argumentum nélkül: allokál és másol egyszerre.
* Dinamikus memóriafoglalás elkerülése: Több kernelből álló programoknál minden áron el kell kerülni, hogy a futás közben folyamatosan új memóriaterületek foglalódjanak le. Az ideális munkamenet:
1. A program elején egyszer lefoglaljuk a szükséges memóriabuffereket.
2. A továbbiakban ezekkel a pufferekkel gazdálkodunk (legfeljebb adatot másolunk beléjük), de soha nem allokálunk dinamikusan futás közben, mert az rendkívül időigényes.
3. Ugyanez igaz a visszamásolásra is: ha a copy_to_host() metódusnak nem adunk meg előre lefoglalt célbuffert, akkor minden híváskor új host oldali memóriát foglal, ami tovább lassítja a programot.
* Managed Memory (Unified Memory): A CUDA egy alacsony szinten megvalósított, lapozó memóriakezelési könnyítést (facility) is kínál. Ha a kernelkód egy managed memory területhez nyúl, a rendszer automatikusan, memórialaponként áttölti azt a GPU-ra; ha pedig a host oldal használja, menet közben visszamásolja a CPU memóriába.
* Prototipizálás vs. éles teljesítmény: Bár a managed memory kényelmes a gyors fejlesztéshez és prototipizáláshoz, a csúcsteljesítmény elérését nem támogatja. Az előadó saját példát is hoz az előző félévből: egy szimulációs programban a managed memory lecserélése explicit host/device memóriafoglalásra és minimalizált, kézi másolásra drasztikus gyorsulást hozott (tizenvalahány óráról bőven 10 óra alá csökkentve a futási időt).

### Pinned memory, cuda.core és CuPy

* Pinned Memory (page-locked memory) szerepe: A pinned memory a host (CPU) oldalon lefoglalt, nem lapozható memóriaterület, amelynek a GPU-ra történő átmásolását közvetlenül a hardveres DMA engine vezérli. Használata két fő okból kritikus:
1. Általánosságban felgyorsítja a host–device adatátvitelt (elkerülve az operációs rendszer lapozható memóriájából történő köztes átmásolást).
2. Elengedhetetlen előfeltétele annak, hogy a későbbiekben CUDA streameken keresztül aszinkron módon tudjunk memóriát másolni.
* Elérése C++-ban és Numba-ban:
* C++ CUDA: A cudaMallocHost() függvénnyel foglalható le.
* Numba (Python): Kétféleképpen használható:
* Meglévő tömb rögzítése (cuda.pinned()): Egy már létező host oldali NumPy tömböt (array view) jelölhetünk meg pinned-ként (ilyenkor a háttérben történik egy másolás a rögzített területre).
* Közvetlen foglalás (cuda.pinned_array() és cuda.pinned_array_like()): Eleve a pinned memóriaterületen foglalunk le új host oldali puffert a megadott mérettel és típussal, vagy egy meglévő tömb paraméterei alapján.
* cuda.core csomag áttekintése: A cuda.core a teljes CUDA Runtime API-ra épülő alacsony szintű, objektumorientált Python frontend. Jóval kevesebb kényelmi funkciót nyújt, mint a Numba, és több kézi konfigurációt igényel a memóriakezeléshez.
* A cuda.core memóriafoglalási munkafolyamata:
1. Típus és eszköz (Device) kiválasztása: Az adattípust egy NumPy dtype objektummal kell definiálni, majd a Device objektummal lekérjük és aktuálisnak állítjuk be a használni kívánt GPU-t.
2. Host oldali Pinned Memory foglalása: Létrehozunk egy PinnedMemoryResource objektumot, amelynek az allocate() metódusával foglalunk területet. Itt – a C++-hoz hasonlóan – manuálisan, bájtokban kell megadni a lefoglalandó méretet (tömb_méret * bájt_méret), valamint kötelezően át kell adni egy streamet (például a default streamet).
3. Átalakítás NumPy tömbbé (from_dlpack): Mivel az allokáció nyers memóriapuffert ad, a np.from_dlpack() metódussal készíthetünk rá egy közvetlen array view-t (NumPy tömböt), így a rajta végzett műveletek (pl. np.arange) már közvetlenül a lefoglalt pinned memóriaterületre írnak.
* cuda.core device pufferek és adatmozgatás: A device oldali memóriafoglalás ugyanazzal a paraméterezéssel történik (méret bájtokban és stream megadásával), aminek eredménye egy Buffer típusú objektum. A device oldali objektumnak saját .copy_from() és .copy_to() metódusai vannak, amelyekkel közvetlenül a bufferek között másolhatunk adatot.
* Mikor használjuk a cuda.core-t? Ez egy jóval alacsonyabb szintű és bonyolultabb memóriakezelési mód, amely lényegében a teljes C++ CUDA Runtime API-t teszi elérhetővé Pythonból. A hivatalos dokumentációk ajánlása szerint alapértelmezetten a magasabb szintű megoldásokat (pl. Numba) érdemes választani, és csak akkor kell a cuda.core-hoz nyúlni, ha valóban a rendszer legmélyére kell lemenni.
* CuPy röviden: A CuPy mind a host, mind a device oldalon saját memóriapoolt tart fenn, és ezek között mozgatja az adatokat. Célja, hogy a NumPy jelentős részhalmazát CUDA-val gyorsítva, hardveragnosztikus (CPU/GPU-független) módon, drop-in replacement-ként használhassuk – tehát nem a kézi allokáció a fő profilja, bár arra is ad lehetőséget.
* Szünet előtti lezárás: Mivel az előadó ezzel a blokkal végzett, 5 perccel előrébb hozza a szünetet, és a szünet után folytatják az óra második felével (a streamekkel).

### Vizsgára kész strukturált összefoglaló

#### 1. Párhuzamos teljesítménymetrikák és gyorsulási törvények

##### Alapfogalmak és gyorsulás (SP​)

* Végrehajtási idők: A méréseket azonos konfiguráción és tesztadaton kell elvégezni:
* Tseq​ (T1​): szekvenciális végrehajtási idő.
* Tpar​ (TP​): párhuzamos végrehajtási idő P darab végrehajtási egységen (magok / GPU-k száma).
* Gyorsulás (Speedup, SP​):

SP​=Tpar​Tseq​​

* Ideális eset: Ha nincs párhuzamosítási veszteség (overhead), akkor Tpar, ideaˊlis​=PTseq​​, amiből az elméleti maximális gyorsulás SP,ideaˊlis​=P. A valóságban ez sosem érhető el a szálindítás, szinkronizáció, kommunikáció és eredmény-összefésülés (merge) költségei miatt.

##### Amdahl törvénye (fix problémaméret)

* Legyen α∈[0,1] a program eredendően szekvenciális (nem párhuzamosítható) hányada, (1−α) pedig a párhuzamosítható része.
* A párhuzamos futási idő ekkor:

Tpar​=α⋅Tseq​+P(1−α)⋅Tseq​​

* Elméleti gyorsulási korlát (P→∞):

Smax​=P→∞lim​α⋅Tseq​+P(1−α)⋅Tseq​​Tseq​​=α1​

* Következmény: A program szekvenciális hányada alapvetően behatárolja a skálázhatóságot; sőt, a magok/egységek számának túlzott növelésével a kommunikációs és szinkronizációs overhead miatt a futásidő akár romolhat is.

##### Gustafson törvénye (skálázódó problémaméret)

* A valóságban α nem konstans, hanem a problémaméret (N) függvénye: α(N).
* Ha a feladat méretét növeljük (N→∞), a párhuzamosan végezhető munka dominálni kezd, így a szekvenciális arány nullához tart: limN→∞​α(N)=0.
* Behelyettesítve visszakapjuk, hogy nagy problémaméreteknél a gyorsulás megközelítheti az ideális P értéket (pl. N-test szimulációnál sok részecske esetén).

##### GPU-specifikus teljesítménymutatók

* Miért nem használjuk a klasszikus SP​-t egyetlen GPU-n? Egy GPU több ezer magot tartalmaz, amelyeket a scheduler dinamikusan oszt ki az SM-ekre (Streaming Multiprocessor), így a pontos aktív P érték nem egyértelmű. (Több-GPU-s rendszerek jellemzésére viszont alkalmas, logaritmikus skálán ábrázolva.)
* GFLOPS / TFLOPS és Peak Utilization (%):
* A kártyák névleges csúcsteljesítményét (pl. TFLOPS) ideális, egyszeres pontosságú (FP32) FMA (Fused Multiply-Add) utasítások folyamatos futtatásával mérik.
* Valódi algoritmusoknál a Peak Performance százalékos kihasználtságát (Compute / Memory Peak Utilization) figyeljük, amely közvetlenül kiolvasható az Nsight Compute profilozóból (vagy becsülhető órajelből, magszámból, memóriabusz-szélességből).

#### 2. Memória-sávszélesség korlát és a Roofline modell

##### Memóriakorlát és PCIe adatátvitel

* A legtöbb modern GPU-s alkalmazás memóriakorlátos (memory-bound): a számítási egységek gyorsabban dolgoznának, mint ahogy a memóriából az adat beérkezik.
* Chunk méret hatása: Kis adatblokkok másolásakor a busz sávszélessége nincs kihasználva; a blokkméret növelésével az átviteli sebesség nő, majd a maximális sávszélességnél ellaposodik (flat-out).
* Host–Device forgalom minimalizálása: A PCI Express buszon keresztüli másolás rendkívül lassú. A normál (lapozható / pageable) host memóriát a CPU előbb átmásolja egy nem lapozható pufferbe, és csak onnan jut el a GPU-ra. Ezzel szemben a Pinned Memory (page-locked) közvetlenül a hardveres DMA engine által másolható, és elengedhetetlen a streamek aszinkron átlapolásához.

##### A Roofline teljesítménymodell

A Roofline modell az algoritmus és a hardver viszonyát ábrázolja egy log-log grafikonon:

| Tengely / Elem | Jelentés és mértékegység | Képlet / Magyarázat |
| --- | --- | --- |
| X-tengely | Aritmetikai intenzitás (Operational Intensity) [FLOP/Byte] | OI=Memoˊriaˊboˊl mozgatott adatmennyiseˊg (Byte)Lebego˝pontos mu˝veletek szaˊma (FLOP)​ |
| Y-tengely | Elért számítási teljesítmény [GFLOPS] | A kernel által ténylegesen produkált műveleti sebesség. |
| Meredek egyenes | Memória-sávszélesség korlát (Bandwidth roof) | Az ez alatti tartomány a memory-bound zóna. |
| Vízszintes vonal | Számítási csúcsteljesítmény (Compute roof) | Az ez alatti tartomány a compute-bound zóna (külön vonal van FP32-re és FP64-re). |
| Töréspont (Ridge point) | Ideális egyensúlyi pont | Itt a programot egyforma mértékben korlátozza a memória és a számítás. |

* Értelmezés és optimalizálás: A kernelek egy-egy pontként (marker) jelennek meg (pl. az Nsight Compute automatikusan kirajzolja). A pont fizikailag soha nem lépheti át a tetővonalat.
* Rossz példa: Egy egyszerű copy kernel nagyon alacsony aritmetikai intenzitású (csak másol, alig számol), így mélyen a memory-bound zóna alján helyezkedik el.
* Jó példa: Egy optimalizált cuFFT vagy összevont cuFFTDx kernel magas aritmetikai intenzitással közvetlenül a felső tetővonal alatt fut.

#### 3. Teljesítményt rontó tényezők és optimalizálási ajánlások

##### Fő szűk keresztmetszetek (Bottlenecks)

1. Eredendően szekvenciális algoritmusok és belső függőségek:
* Példa: Thomas-algoritmus (tridiagonális mátrixok Gauss-eliminációja). CPU-n O(N) időben rendkívül gyors, de minden lépés az előző lépés eredményére épül (internal dependency), így nem párhuzamosítható. GPU-n egy másik, nagyobb eredendő párhuzamosságot tartalmazó algoritmust kell helyette választani (még ha annak rosszabb is az aszimptotikus lépésszáma).
* Rekurzió: GPU-ra vitel előtt iteratívvá kell alakítani / eliminálni kell.
* Data & Control dependency: Regiszterben még el nem készült értékekre vagy elágazásokra való várakozás.
2. Branch Divergence (elágazási divergencia):
* Egy warp 32 szála közös utasításszámlálóval (Instruction Counter) egyszerre ugyanazt az utasítást hajtja végre.
* Ha egy if-else feltétel mentén a szálak szétválnak, a GPU először az igaz ágat hajtja végre (a többi szál tétlen), majd utána a hamis ágat → implicit szekvencializáció.
* Megoldás: Egymásba ágyazott elágazások kerülése, illetve branchless programming (a feltételek 0/1 értékű szorzóváltozókká alakítása matematikai képletben).
* Kritikus szabály __syncthreads() esetén: Elágazáson belül a blokkszinkronizációt minden ágon meg kell hívni, különben a kimaradó szálak nem érik el a barriert, ami hibás működéshez vagy holtpont-szerű fagyáshoz vezet.
3. Memóriaelérési mintázatok és bank konfliktusok:
* Coalesced memory access: Egy warp memóriahívása 128 bájtos tranzakciókban zajlik (pl. 32×4 byte float/int). Az egymást követő szálaknak egymás után következő memóriahelyeket kell olvasniuk.
* Global memory bank alignment: A globális memóriabankok 128 bájtosak; a bankhatárokon átnyúló olvasás lassít.
* Shared memory bank konfliktus: A shared memory az L1 cache mellett helyezkedik el és 32 memóriabankra oszlik. Ha egy warp két szála ugyanazt a bankot próbálja egyszerre írni/olvasni, a művelet szekvenciálissá válik (újabb architektúrákon ezt a hardver és a fordító részben enyhíti).
4. Latencia-problémák: Ha minden kihasználtsági mutató alacsony, túl sok apró kernelindítás és kis memóriaolvasás késleltetése adódik össze.

##### Optimalizálási ökölszabályok

* Memóriamásolás minimalizálása: Host–device adatmozgatás visszaszorítása, adat helyben tartása a GPU-n.
* Kernel Fusing (Kernel Merging): Több egymást követő kernel összevonása egyetlen kernelbe. Az adatot egyszer olvassuk be a globális memóriából, a köztes eredményeket végig regiszterekben, shared memory-ban és L1/L2 cache-ben tartjuk, és csak a végén írjuk ki.
* Shared memory és Warp-level műveletek: Lokális adatok gyorsítása shared memory-val; warp-szintű kollektív intrinszikus utasítások használata (pl. egyutasításos warp-redukció).
* Szinkronizáció kerülése: Globális grid-szinkronizáció (új kernelindítás) és blokkon belüli __syncthreads() hívások minimalizálása.
* Ciklus-kihajtogatás (Loop unrolling): Egymástól független ciklusiterációk kibontása az utasításszintű párhuzamosság (ILP) növelésére.
* Streamek használata: Konkurens kernel-futtatás és adatátvitel–számítás átlapolása.

#### 4. Python CUDA memóriakezelés a gyakorlatban

Az egyszerű cuda.to_device(arr) hívás minden alkalommal új memóriát foglal és másol is egyszerre. Komolyabb algoritmusoknál a program elején egyszer kell allokálni, és futás közben soha nem szabad dinamikusan újrafoglalni.

##### 1. Numba (Ajánlott, C++ Runtime API-val egyenértékű kontroll)

* Device foglalás (allokáció másolás nélkül):
* d_arr = cuda.device_array(shape, dtype=...) (↔ cudaMalloc)
* d_arr = cuda.device_array_like(h_arr) – méret és típus átvétele meglévő NumPy tömbből.
* Kényszeríthető a memóriabeli elrendezés: C_CONTIGUOUS (sorfolytonos) vagy F_CONTIGUOUS (oszlopfolytonos).
* Másolás meglévő pufferbe (allokáció nélkül):
* Host → Device (H2D): cuda.to_device(h_arr, to=d_arr) (↔ cudaMemcpy meglévő pointerre). Ha elhagyjuk a to= paramétert, új területet is foglal.
* Device → Host (D2H): d_arr.copy_to_host(h_arr) – meglévő host pufferbe másol (paraméter nélkül új NumPy tömböt allokál).
* Pinned (Page-Locked) Memory:
* h_pinned = cuda.pinned_array(shape, dtype=...) vagy cuda.pinned_array_like(h_arr) (↔ cudaMallocHost).
* cuda.pinned(h_arr) – meglévő tömb rögzítése (a háttérben másolással jár).
* Managed Memory (Unified Memory):
* Automatikus, laponkénti mozgatás a CPU és GPU között. Prototipizálásra kényelmes, de éles teljesítményhez le kell cserélni explicit host/device foglalásra.

##### 2. cuda.core (Alacsony szintű objektumorientált CUDA Runtime frontend)

* Akkor használjuk, ha a rendszer legmélyebb szintjéig kell lemenni (egyébként a magasabb szintű Numba ajánlott).
* Lépései: Device kiválasztása → PinnedMemoryResource.allocate(bytes, stream) (nyers bájtméret és stream megadásával) → np.from_dlpack() segítségével NumPy array view készítése → device Buffer foglalása és .copy_from() / .copy_to() használata.

##### 3. CuPy

* Saját memory poolt tart fenn mind a host, mind a device oldalon.
* Elsődleges célja, hogy a NumPy jelentős részhalmazát drop-in replacement módon, hardveragnosztikus kóddal gyorsítsa GPU-n, nem pedig a kézi memóriakezelés.

## II. CUDA streamek, eventek és gráfok

### Párhuzamossági modellek és CUDA streamek

* Témafelvetés: A GPU programozás 5. órájának második fele a CUDA streamek és gráfok szoros összefüggését járja körbe.
* Párhuzamossági modellek áttekintése: Az előadó feleleveníti az első órán tárgyalt párhuzamossági stratégiákat:
   * SIMD / SIMT (Single Instruction, Multiple Threads): A CUDA programozási modell alapját adó adatpárhuzamos végrehajtás.
   * MIMD (Multiple Instruction, Multiple Data): Általános konkurens szálkezelés (például asztali vagy grafikus alkalmazásokban).
* Pipelining működése: Egymásra épülő, függőségi sorrendben lévő műveletek átlapolt végrehajtása. Egy háromlépcsős példán keresztül (memóriaolvasás → számítás → memóriaírás) bemutatja, hogy miközben a GPU egy adaton számítást végez, párhuzamosan már beolvashatja a következő egység adatait és kiírhatja az előző eredményét.
* CUDA streamek bevezetése: A pipelining egyik fő megvalósítási eszköze a CUDA-ban a stream, amely egy olyan műveleti sorként (work queue) fogható fel, amelyben a GPU-műveletek egymás után, szigorú sorrendben hajtódnak végre.
* Több stream konkurens futtatása: Egyetlen stream önmagában csak soros végrehajtást jelent, viszont több stream párhuzamos indításával kihasználhatók a szabadon maradó GPU-erőforrások (SM), ha egy adott feladat nem telíti teljesen a kártyát.
* Látencia és másolási overhead elrejtése: Több stream együttes használata drasztikusan növeli a GPU kihasználtságát, és lehetővé teszi az adatmozgatás (memory copy) és a számítás átlapolását (latency hiding / copy overhead hiding).
* Blokkoló (szinkron) műveletek alapértelmezés szerint: Alapesetben a CUDA-hívások szinkronizáltak és blokkolók: például a hagyományos cudaMemcpy addig nem adja vissza a vezérlést a CPU-nak, amíg az adatátvitel teljesen le nem zajlott a PCI buszon, megelőzve ezzel, hogy egy kernel hiányos adatokon induljon el.
* GPU-architektúrák fejlődése (Fermi és Kepler):
   * A Fermi előtti architektúráknál még nem volt lehetséges két stream párhuzamos számítása; a Fermi megjelenésével ez már akár 16 egyidejű kernel futtatására bővült.
   * A Kepler architektúra óta több hardveres műveleti sor (work queue) áll rendelkezésre, így a streamek valóban függetlenül működhetnek egymástól.
* Aszinkron CPU-oldali vezérlés: Ahhoz, hogy a GPU-n konkurens végrehajtást érjünk el, a host (CPU) oldali hívásoknak nem blokkolónak kell lenniük — az aszinkron műveletek csupán bekerülnek a stream sorába, a vezérlés pedig azonnal visszatér a CPU-hoz, a GPU runtime pedig akkor hajtja végre őket, amikor az erőforrások engedik.
* FIFO végrehajtás és a blokkokhoz való hasonlóság: Egy streamen belül a műveletek szigorú FIFO (First-In, First-Out) sorrendben hajtódnak végre, ugyanakkor a különálló streamek alapértelmezetten egymástól függetlenül, tetszőleges sorrendben futnak — hasonlóan a CUDA szálblokkjaihoz (blocks), azzal a különbséggel, hogy a streamek között lehetséges explicit szinkronizációt végezni.
* Streamek létrehozása C++ és Python (CUDA Core) alatt:
   * C++: A cudaStreamCreate API-hívással hozható létre stream (memóriacímmel átadva a stream változót).
   * Python (cuda.core): Bár a Numbának is van saját cuda.stream() metódusa, az előadó a cuda.core modul stream-kezelését használja (a későbbi event- és gráfkezelés miatt). Itt először egy Device objektumot példányosítunk és állítunk be aktuálisnak (dev.set_current()), majd ebből hozzuk létre a streamet a dev.create_stream() hívással.

### Aszinkron másolás és kernelindítás

* Streamek felszabadítása (C++ és Python):
   * C++: A lefoglalt stream a cudaStreamDestroy hívással szüntethető meg.
   * Python (cuda.core): A stream.close() metódussal szabadítható fel a stream, amely a háttérben megsemmisíti azt; ugyanakkor alapértelmezés szerint akkor sem okozunk erőforrás-szivárgást (resource leak), ha nem zárjuk le manuálisan.
* Aszinkron memóriamásolás (cudaMemcpyAsync) és pinned memory:
   * C++ alatt a stream-alapú aszinkron adatmozgatáshoz a cudaMemcpyAsync függvényt használjuk, amelynek extra paraméterként át kell adni a cél-streamet (emellett page-locked, azaz pinned host-memóriát foglalunk hozzá, például cudaMallocHost segítségével).
   * Az aszinkron hívás nem várja meg az átvitel végét: a függvény azonnal visszatér, így a CPU már a másolás befejezése előtt sorba állíthatja a következő műveletet (például a kernelindítást).
* Aszinkron kernelindítás C++ és Numba alatt:
   * C++: A <<<grid, block, shared_mem, stream>>> indítási konfigurációban a negyedik paraméterként kell megadni a cél-streamet (ha elhagyjuk, a kernel a cudaStreamDefault alapértelmezett, 0-s streamen fut).
   * Numba (Python): A szögletes zárójeles [grid, block, stream] konfigurációban a shared memory és a stream paraméterek sorrendje fel van cserélve a C++-hoz képest, így itt harmadik paraméterként szerepel a stream (alapértelmezésben itt is a 0-s streamen indul a kernel).
* Aszinkron visszamásolás (Device-to-Host) és pipeline-felépítés: A kernelindítás után egy újabb cudaMemcpyAsync hívással indítjuk el az eredmények visszamásolását a host memóriába ugyanazon a streamen — ezzel zárul a teljes háromlépcsős (Host-to-Device → Kernel → Device-to-Host) átlapolt pipeline-lánc.
* Python (Numba) pinned memory használata: Az előadó rátér a Python-implementációra, hangsúlyozva, hogy az aszinkron másoláshoz itt is pinned (lapozhatatlan) memóriát kell használni — egyrészt az átvitel alatti memóriacím-stabilitás garantálása miatt, másrészt mert a normál (lapozható) host-memóriából nem végezhető közvetlen aszinkron DMA-másolás.
* Aszinkron Host-to-Device másolás Pythonban (to_device): A Numba cuda.to_device() metódusában a stream= kulcsszavas argumentummal (keyword argument) kell megadni a cél-streamet, hogy az adatátvitel aszinkron módon induljon el.
* Kernelindítás Pythonban ([grid, block, stream]): A szögletes zárójeles indítási konfigurációban a grid és a block méret után a harmadik paraméterként szerepel a stream objektum, amelyen a kernel futni fog.
* Aszinkron Device-to-Host másolás (copy_to_host): Az eredmények visszamásolásánál szintén a stream= kulcsszavas paraméterrel irányítjuk a műveletet a megfelelő streambe.
* Átlapolt végrehajtás (execution track) és gyorsulás: Ahelyett, hogy egyetlen nagy adattömböt másolnánk át, dolgoznánk fel, majd másolnánk vissza szekvenciálisan, a kisebb szeletekre bontott odamásolás → kernel → visszamásolás lépések átlapolásával mérhető gyorsulás (speedup) érhető el.
* GPU-szaturáció és a streaming korlátai: A streamekkel elérhető gyorsulás nem automatikus — ha egyetlen kernel már önmagában teljesen leköti a GPU összes streaming multiprocesszorát (SM), az aszinkron átlapolás nem hoz további teljesítménynyereséget, mert nincs szabad számítási erőforrás a többi stream számára.
* DMA (Direct Memory Access) és pinned memory szerepe: A page-locked (pinned) host-memória teszi lehetővé, hogy a GPU DMA-vezérlője közvetlenül, a CPU bevonása nélkül végezze el az aszinkron adatátvitelt, ami jóval gyorsabb másolást eredményez.
* Pinned memory foglalása Pythonban:
   * Numba: A cuda.pinned_array() függvénnyel hozható létre lapozhatatlan tömb.
   * CUDA Core: A PinnedMemoryResource osztály használható a pinned memória allokációjára és kezelésére.

### Implicit és explicit szinkronizáció, CUDA eventek

* Default stream (0-s stream) viselkedése: Az alapértelmezett (default / nullás) streamen mindig szinkronizált végrehajtás zajlik.
* Implicit szinkronizációt kiváltó műveletek: Bár a különálló streamek között alapvetően explicit szinkronizációra van szükség, bizonyos műveletek automatikusan (implicit módon) szinkronizálják az összes streamet a GPU-n:
   * Nem aszinkron memóriafoglalás (cudaMalloc), memóriamásolás (cudaMemcpy) vagy memóriabeállítás (cudaMemset).
   * Bármilyen művelet elindítása a 0-s (default) streamen.
   * Az L1 cache és a shared memory arányának (konfigurációjának) módosítása, mivel a GPU-nak ilyenkor garantálnia kell, hogy minden futó blokk azonos cache-beállítással dolgozzon.
* Explicit szinkronizációs metódusok C++ és Python alatt: A CUDA runtime négy fő explicit szinkronizációs mechanizmust kínál:
   * cudaDeviceSynchronize
   * cudaStreamSynchronize
   * cudaStreamWaitEvent
   * cudaStreamQuery (megjegyzés: ennek az előadó szerint nincs közvetlen megfelelője a Python dokumentációban).
* Teljes eszköz-szinkronizáció (cudaDeviceSynchronize / cuda.synchronize): Ez a leglassabb megoldás, mivel blokkolja a host oldali szálat mindaddig, amíg a GPU összes streamjének minden futó kernele és művelete be nem fejeződik.
* Egyetlen stream szinkronizálása (cudaStreamSynchronize): Ennél gyorsabb és célzottabb módszer, amely kizárólag addig várakoztatja a CPU-oldali főprogramot, amíg a megadott stream be nem fejezi az összes rá ütemezett műveletet.
* Streamek közötti szinkronizáció (cudaStreamWaitEvent): Ezzel a hívással egyszerű barrier (korlát) szinkronizáció valósítható meg két stream között: ha az S1​ streamen rögzítünk egy eventet, akkor az arra várakozó S2​ stream csak azután folytatja a munkát, hogy az S1​ elérte ezt a pontot.
* CUDA Eventek szerepe és kezelése C++-ban:
   * Az eventek a streambe helyezhető jelölők (markerek / eseménytikkek), amelyek a cudaEventCreate, cudaEventRecord és cudaEventSynchronize függvényekkel kezelhetők.
   * Két fő feladatuk van: egyrészt szinkronizációs pontként szolgálnak, másrészt megszámlálásukkal követhető egy háttérben futó számítás előrehaladása (progress).
* Event típusok és Python konfiguráció: Az eventek viselkedése többféle lehet (blokkoló, időzíthető/timed, illetve interprocess), amelyet Pythonban egy konfigurációs szótárral (config dictionary) lehet megadni.
* Időmérés eventekkel C++ és Python alatt:
   * Míg a standard C++ CUDA-ban az eventek időmérő (timing) funkciója alapértelmezetten be van kapcsolva, Pythonban ezt külön engedélyezni kell.
   * Mérési folyamat: Létrehozunk egy start és egy end eventet, majd stream.record(start) hívással beütemezzük a kezdő jelölőt a streambe. Ezután elindítjuk a mérendő kerneleket és memóriamásolásokat, végül rögzítjük a záró eventet (stream.record(end)). Ha szinkronizálunk a záró eventre, a két időbélyeg különbségéből megkapjuk a pontos futási időt.
* Implicit streamen belüli sorrendiség: A stream.record() maga is aszinkron módon csak sorba állítja az event rögzítését. Azért működik megbízhatóan az időmérés, mert egy adott streambe ütemezett műveletek (legyen az 10 vagy 20 lépés) garantáltan szigorú sorrendben, átlapolás nélkül hajtódnak végre egymás után (kivéve a legújabb CUDA-verziókban megjelent „dependent launch” funkciót).
* Event létrehozása flagekkel vs. EventOptions:
   * C++: A cudaEventCreateWithFlags függvény segítségével klasszikus, bitenkénti VAGY (|) operátorral összefűzött flag-maszkokból állíthatók össze az event tulajdonságai.
   * Python (cuda.core): Ezzel szemben egy strukturáltabb megoldást, az EventOptions objektumot adjuk át a create_event() metódusnak, ahol külön kapcsolható be az időzíthetőség (timing), a blokkoló viselkedés (blocking), valamint az interprocess használat.
* Esettanulmány: Plazmaszimuláció gyorsítása streamekkel: Az előadó egy saját kutatási projektjén, egy elektronokat és ionokat modellező plazmaszimuláción keresztül mutatja be a streamek gyakorlati alkalmazását. A szimuláció felépítése:
   * Minden egyes részecske (elektron és ion is) külön-külön egy-egy GPU-szálon fut, saját dedikált kernelekkel.
   * A folyamatban bizonyos műveletek párhuzamosíthatók az ionokra és az elektronokra, ugyanakkor az ionszámítás elindítása előtt kötelező egy Host-to-Device memóriamásolást végrehajtani — itt lép be a több streamet és eventeket kombináló átlapolás.

### Plazmaszimuláció: compute és copy streamek

* Kétstream-es átlapolás az elektron- és ionszámítás között:
   * A szimuláció során, miközben az egyik streamen az elektronokra vonatkozó számítás (elektronsűrűség / elektron-kernel) fut, egy második, különálló streamen párhuzamosan végrehajtható az eredmények memóriamásolása (az előadó megjegyzi, hogy a dián szereplő ábrán a nyíl iránya el van írva, ott valójában egy Device-to-Host másolásnak kellene szerepelnie).
   * Szekvenciális vs. konkurens végrehajtás: A hagyományos, egystream-es megoldásban a számítás befejezése után meg kell várni a hosszú adatátvitelt, és csak utána indulhat az ionokat feldolgozó kombinált kernel. Két stream használatával viszont a másolás és a számítás egyszerre zajlik.
* Függetlenség biztosítása eventekkel: Ez a streamek másik tipikus felhasználási esete, ahol az egyes ágak közötti szükséges függőségeket eventekkel és a cudaStreamWaitEvent szinkronizációs hívásokkal tartjuk kézben.
* C++ aszinkron hívások áttekinthetősége: Az előadó meghagyta a példakódot az eredeti C++ nyelven. Megjegyzi, hogy mivel a C++-ban nincs az aszinkronitásnak olyan explicit szintaktikai jelölése, mint például a JavaScriptben az await, ezért első ránézésre nehezebb követni, hogy az egymás után leírt hívások valójában milyen sorrendben és hogyan futnak le a GPU-n.
* A compute és copy streamek összehangolása eventekkel:
   * Miután egy szinkronizáló függvény megvárja, hogy az ionok Host-to-Device adatátvitele befejeződjön, elindul a munka a compute streamen.
   * A compute streamre beütemezik a kernelt, majd közvetlenül utána egy electron_done eventet rögzítenek — ez jelzi, amint az elektron-kernel végzett.
   * Eközben a párhuzamos copy streamet várakoztatják erre az eventre. Amint az electron_done jelzés megérkezik, a két ág szétválik: a számítási ágon továbbindul az elektronsűrűség (electron density) számítása, míg a copy streamen aszinkron módon megkezdődik az eredmények visszamásolása.
* Szinkronizáció az idővonalon (cudaStreamWaitEvent): A kód második részében a végrehajtás az ionokkal kapcsolatos másolás befejezésére vár — ezt a cudaStreamWaitEvent hívás biztosítja, amely az ábrán is jelölt szinkronizációs pontnak felel meg.
* Szekvenciális vs. streames futás összehasonlítása:
   * A streameket nem használó (szekvenciális) változatban a memóriamásolások jelentős holtidőt és várakozást vezetnek be a rendszerbe.
   * Ezzel szemben a streames megoldásban az event kiváltásának pillanatában azonnal elindul az aszinkron másolás, miközben a másik ágon párhuzamosan fut a kernel; az újabb kernel indítása előtt pedig csupán annyit ellenőrzünk, hogy az ionok adatátvitele befejeződött-e, majd léphetünk is tovább a következő szimulációs lépésre.
* Élő kódolási demó felvezetése és beadandó-tanácsok: Az előadó áttér a gyakorlati részre, ahol egy Pythonos pipeline példát fog bemutatni. Megjegyzi, hogy a féléves beadandó feladat elkezdéséhez már az előző órán tanult redukció és shared memory ismeretek is elegendőek; a streamek használata témaválasztástól függően lehet hasznos, de egy egyszerű példán keresztül mindenképp bemutatja a programozását.

### Google Colab és CUDA Python környezet

* Google Colab notebook megnyitása: Az előadó megnyitja a gyakorlati demóhoz előre elkészített Google Colab munkafüzetet (a környezet betöltése zajlik, beszéd nélkül).
* Numba CUDA állapotváltozás (maintenance mode): Megjegyzi, hogy a Google Colab frissült, és az órára készülve a dokumentációban egy fontos figyelmeztetéssel találkozott: a klasszikus numba.cuda csomag karbantartási módba (maintenance mode) került.
* Átállás a Numba CUDA ML csomagra: Az előadó folytatja a dokumentációs figyelmeztetés ismertetését: a karbantartási módba került klasszikus numba.cuda helyett megjelent a Numba CUDA ML csomag (jelenleg korai, 0.x-es verzióban), és az NVIDIA azt javasolja, hogy a fejlesztők mielőbb frissítsenek erre. Megjegyzi, hogy a CUDA Python ökoszisztéma rendkívül gyorsan fejlődik, így a most tanult szintaxis néhány hónapon belül módosulhat.
* Google Colab futtatókörnyezet és profilozó eszközök (nvprof vs. Nsight Systems):
   * A demó során T4 GPU futtatókörnyezetet használ. Megemlíti, hogy a Colab régebbi (2026.07-es) futtatókörnyezet-verziójában még működik a hagyományos, terminálos nvprof profilozó.
   * Ebben az órában azonban a legújabb környezetet (latest) használja, mivel az nvprof helyett a modernebb NVIDIA Nsight Systems profilozóval fogja megvizsgálni a streamek futását.
* Helyi Nsight Systems telepítés szükségessége: Az előadó felhívja a figyelmet arra, hogy a Google Colabban rögzített Nsight Systems profilozó riportok megnyitásához és elemzéséhez szükséges a fejlesztői és profilozó eszközök helyi gépre való telepítése.
* Colab munkamenet indítása és alapcsomagok importálása: Miközben a Colab futtatókörnyezet csatlakozik a GPU-hoz, az előadó elkezdi felépíteni a kód környezetét a numba.cuda és a numpy modulok importálásával.

### Kétstream-es Python/Numba pipeline demó

* Kódolási környezet és a stream_test függvény előkészítése: Az előadó megnöveli a Google Colab betűméretét a jobb láthatóság érdekében, majd megkezdi egy stream_test nevű demóprogram megírását.
* Tömb felosztása és a kétstream-es pipeline felvázolása:
   * A feladat célja, hogy egy kiindulási tömböt kisebb adagszeletekre bontva két különálló streamre (stream 1 és stream 2) osszon szét.
   * Az idővonalon minden streamen egymást követi a három lépés: a memóriamásolás (Host-to-Device), a kernel végrehajtása, majd az eredmények visszamásolása (Device-to-Host), amelyek két stream használatával átlapolva futnak majd.
* Végrehajtási idővonal pontosítása: Az előadó véglegesíti a demó célját: az idővonalon mindkét streamen a Host-to-Device másolás → kernel → Device-to-Host visszamásolás hármasát szeretné átlapoltan látni, amelyet a végén az Nsight Systems profilozóval fog ellenőrizni.
* Alapparaméterek és a grid/block konfiguráció definiálása:
   * A demonstrációhoz egy kisméretű példát állít be (N elemszám, n_streams = 2), ahol a tömb elemeit két egyenlő részre osztja.
   * A kernel indítási paramétereit grid = 1-re és block = N // n_streams méretre állítja (megjegyezve, hogy nagyobb elemszám esetén a blokkméretet és a gridet a streamenkénti elemszámhoz igazítva kell kiszámítani).
* GPU-eszköz kiválasztása és inicializálása (cuda.core / Device): Az előadó létrehoz egy Device objektumot, majd beállítja aktuális eszközként (set_current()), hogy a további CUDA-műveletek és streamek ezen a GPU-n jöjjenek létre.
* Eszköz tulajdonságainak ellenőrzése (device.name): A device.name tulajdonság lekérdezésével és kiíratásával ellenőrzi, hogy a Colab környezet valóban a várt fizikai GPU-hoz (Tesla T4) csatlakozott-e.
* GPU típusának visszaigazolása (Tesla T4): Az előadó lefuttatja az inicializáló cellát, amely sikeresen felismeri és kiírja a Colab környezethez rendelt Tesla T4 videókártyát.
* Host-oldali pinned tömb foglalása (cuda.pinned_array):
   * Létrehoz egy N elemű, lapozhatatlan (page-locked) host-tömböt (host_pinned_array), amelyből később aszinkron DMA-másolással tud adatot küldeni a GPU-ra.
   * Az egyszerűség és a tisztább konzolkiírás érdekében 32 bites egész (int32) adattípust választ lebegőpontos számok helyett.
* Tömb feltöltése értékekkel ([:] szeletelő indexelés): A pinned tömböt kezdőértékekkel tölti fel, és külön felhívja a figyelmet arra, hogy nézetet (view / arr[:] = ...) kell feltölteni ahelyett, hogy egy új NumPy tömbobjektummal írnánk felül a változót (mivel az utóbbi esetben elveszne a pinned memória-allokáció).
* Vágási indexek (index tömb) előállítása: A host-oldali pinned tömb feldarabolásához az előadó először egy range segítségével legenerálja a határindexeket a blokkméretnek megfelelő lépésközzel (menet közben korrigálva a paraméterek sorrendjét).
* Tömb szeletelése np.array_split segítségével:
   * A megadott indexek mentén az np.array_split függvénnyel vágja fel a kiindulási tömböt kisebb részekre (array_slices).
   * NumPy view-k megőrzése: Kiemeli, hogy az np.array_split nem másolja le az adatokat, hanem memórianézeteket (NumPy view) készít, így az eredeti, pinned memóriaterület érintetlen marad — szemben a C++-szal, ahol ugyanez egyszerű pointer-aritmetikával (a kezdőcím eltolásával) oldható meg.
* Streamek létrehozása ciklusban (dev.create_stream()): Az előadó egy for ciklussal végighalad a szeleteken, és mindegyikhez létrehoz egy-egy különálló stream objektumot, amelyeket egy streams listába gyűjt össze.
* Device-oldali tömbszeletek foglalása (cuda.device_array_like):
   * A GPU-memóriában is létrehoz egy listát (device_array_slices) a részfeladatok tárolására.
   * Ehhez a cuda.device_array_like(array_slices[i]) függvényt használja, így minden egyes GPU-oldali tömbszelet automatikusan a megfelelő host-oldali szelet pontos méretével és adattípusával jön létre, elkerülve a kézi méretezésből adódó hibákat.
* Nem osztható tömbméretek kezelése (np.array_split): Az előadó megjegyzi, hogy az np.array_split az előre megadott vágási indexek mentén darabolja fel a tömböt, így akkor is hibátlanul kezeli a szeletelést, ha a teljes elemszám nem osztható maradék nélkül a streamek számával.
* Aszinkron Host-to-Device másolás elindítása (cuda.to_device):
   * A fő végrehajtási ciklusban minden i-edik szeletet átmásol a megfelelő i-edik GPU-oldali tömbbe (device_array_slices[i]).
   * A stream=streams[i] paraméter megadásával a másolás nem blokkoló, hanem aszinkron módon, az adott stream munkasorába kerül be.
* Aszinkron visszamásolás (copy_to_host): A (helyben még üresen hagyott) kernelhívás után rögtön beütemezi az eredmények visszamásolását is a device_array_slices[i].copy_to_host(array_slices[i], stream=streams[i]) hívással, szintén a megfelelő i-edik streamet megadva.
* Globális szinkronizáció és eredmény-ellenőrzés: A streames másolási és számítási ciklus lefutása után az előadó egy globális szinkronizációt (cuda.synchronize()) illeszt be, hogy megvárja az összes aszinkron művelet befejezését, majd kiíratja a frissített host-oldali pinned tömböt.
* Egyszerű tesztkernel (dummy_kernel) megírása:
   * A demóhoz létrehoz egy @cuda.jit dekorátorral ellátott, minimalista kernelt (dummy_kernel), amely a tömbszeletet (array) és diagnosztikai célból a stream azonosítóját (stream_id) kapja paraméterként.
   * A kernelben egy egyszerűsített globális szálindex-számítás (i = cuda.grid(1)) és a tömbhatár-ellenőrzés (if i < array.size:) után minden elem értékét eggyel megnöveli (array[i] += 1).
* Kernel meghívása a ciklusban és futtatás: Az előadó beilleszti a dummy_kernel[grid, block, streams[i]](device_array_slices[i], i) hívást a ciklusba, majd lefuttatja a kódot.
* Eredmények ellenőrzése és Numba figyelmeztetés:
   * A program hiba nélkül lefut, és a kiíratott tömbben minden elem értéke sikeresen eggyel megnőtt, igazolva a többstream-es végrehajtást.
   * A Numba csupán egy teljesítményre vonatkozó figyelmeztetést (performance warning) dob, amiért egyetlen szálblokkból álló gridet (grid = 1) használt.
* Kód exportálása és nsys profile előkészítése: Annak érdekében, hogy az Nsight Systems profilozóval vizuálisan is ellenőrizze a két stream párhuzamos működését, a notebook cellájának tartalmát kiírja egy stream.py fájlba, és megkezdi a terminálos nsys profile parancs összeállítását.

### Nsight Systems profilozás

* Nsight Systems profilozó riport legenerálása és letöltése: Az előadó lefuttatja az nsys profile parancsot a stream.py szkriptre, amely elkészíti a .nsys-rep riportfájlt, majd letölti azt a helyi gépére, hogy megnyissa az asztali Nsight Systems alkalmazásban.
* Két stream vizuális azonosítása az idővonalon:
   * A megnyitott trace-ben a CUDA HW / All Streams nézetre fókuszálva jól látható a két különálló stream, amelyek közel fele-fele arányban osztoznak a számítási és memóriaműveleteken.
   * Az idővonal elején megjelenik a Host-to-Device adatfeltöltés, majd később (két külön sávban) a két streamen futó kernelek (kék jelölők) és a Device-to-Host visszamásolások (magenta jelölők).
* Miért nincs még látványos átlapolódás?: Mivel a tesztpélda rendkívül kisméretű adatokkal dolgozott, a műveletek között itt még nem látszik nagy időbeli átfedés, de a trace egyértelműen igazolja, hogy a végrehajtás valóban két független hardveres streamen zajlott.
* Önálló kísérletezés és Moodle-feltöltés: Az előadó megjegyzi, hogy a demóban látott példakódot feltölti a Moodle rendszerbe. Javasolja, hogy otthon érdemes nagyobb feladatmérettel, több streammel és a kernel aritmetikai intenzitásának módosításával kísérletezni, hogy kimérhető legyen, mekkora mérettől válik valóban kifizetődővé a streaming.
* CUDA Gráfok bevezetése (dependency graphs): Megkezdődik az óra utolsó témája, a CUDA Gráfok ismertetése (hangsúlyozva, hogy itt nem klasszikus gráfalgoritmusokról, hanem művelet-végrehajtási és függőségi gráfokról, azaz egy workload konfigurációról van szó).
* Miért jobbak a gráfok, mint a puszta streamek?:
   * Míg egy stream csupán egymás után futó műveletek sora, a gráfokban egyedi függőségeket (dependencies) definiálhatunk az egyes műveletek között, így a CUDA runtime implicit módon, optimálisan tudja ütemezni és párhuzamosan futtatni a kerneleket és memóriaműveleteket.

### CUDA gráfok és kernelindítási overhead

* Kernelindítási overhead csökkentése CUDA Gráfokkal:
   * Minden egyes kernelindításnak van egy fix szoftveres/hardveres indítási költsége (launch overhead).
   * Ha sok (például 10 darab) nagyon rövid futásidejű kernelt indítunk gyors egymásutánban, az indítási költség akár hosszabb is lehet, mint maga a számítás.
   * Mivel egy teljes végrehajtási gráf (execution graph) indítási overhead-je nagyjából megegyezik egyetlen kernelével, a kernelek gráfba szervezésével ez a többletköltség szinte teljesen kiküszöbölhető.
* A CUDA Gráf felépítése: csúcspontok (nodes) és élek (edges):
   * Csúcspontok (nodes): Valamilyen önálló műveletet reprezentálnak — lehet GPU-s kernel, host-oldali (CPU) függvényhívás, memóriaművelet, event record, feltételes (conditional) csomópont, vagy akár egy másik, teljes egészében beágyazott algráf.
   * Élek (edges): A műveletek közötti függőségeket (dependencies) írják le (egy csúcs egyszerre több másik csúcsra is támaszkodhat).
* Programmatic Dependent Launch (PDL):
   * A gráfon belüli élekhez csatolható mechanizmus, amely tovább gyorsítja a végrehajtást azáltal, hogy engedi két egymástól függő kernel átlapolását.
   * Ha a második kernel az indulásakor még nem használ olyan adatot, amelyet az első állít elő, a két kernel részben párhuzamosan futhat (vezérlési/utasítás-szintű függőség).
* A gráf életciklusa: leírás, példányosítás és indítás:
   * Leíró (descriptor): Maga a gráf csupán a munkafolyamat és a lépések közötti függőségek absztrakt leírása — önmagában még nem futtatható.
   * C++ megoldás: A leíróból először egy futtatható példányt (cudaGraphExec_t) kell példányosítani (instantiate), és ezt a példányt lehet elindítani úgy, mint egy hagyományos kernelt.
   * Python (cuda.core) megoldás: A cuda modulban elérhető Graph és GraphBuilder objektumokkal építhetők fel és kezelhetők a gráfok és a feltételes csomópontok (conditional nodes).

### CUDA gráfok létrehozása és futtatása

* Stream Capture mechanizmus C++-ban:
   * A gráfépítés első módszere a stream capture, amelynek lényege, hogy egy streamen elindított aszinkron műveleteket a futtatókörnyezet (runtime) nem hajtja végre azonnal a GPU-n, hanem csak rögzíti azokat egy végrehajtási gráf csomópontjaiként.
   * Lépései: A rögzítés a cudaStreamBeginCapture és a cudaStreamEndCapture hívások között zajlik. Az EndCapture adja vissza a gráf leíróját, amelyet a cudaGraphInstantiate segítségével példányosítunk (cudaGraphExec), majd a cudaGraphLaunch hívással egy megadott streamen elindíthatunk.
   * Fontos szabály: A rögzítést (begin/end capture) soha nem szabad a default (nullás) streamen végezni, mindig egy dedikált, nem alapértelmezett streamet kell használni.
* C++ Explicit Graph API és annak nehézségei:
   * A stream capture alternatívája a C++-ban elérhető manuális gráfépítő API, ahol a csomópontokat (node) és a függőségeket egyenként, programozottan kell összerakni.
   * Ez rendkívül körülményes: még egy teljesen egyszerű gráf összeállítása is több száz sornyi sablonkódot (boilerplate) igényel (a műveletek típusát tagged union struktúrákkal kell megadni).
* C++ Explicit Graph API részletei és nehézségei:
   * A manuális C++ gráfépítés során a csomópont (node) típusát egy tagged union struktúrával kell megadni (például kernel típusként), magát a kernelt pedig függvénypointerként kell átadni.
   * A kernel valódi argumentumait cím szerint, egy void* (void csillag) tömbben kell becsomagolni, ami rendkívül kényelmetlen és hibalehetőségekkel teli — így még egy minimális gráf összeállítása is több száz sornyi sablonkódot igényel.
* Python GraphBuilder (cuda.core) megoldás:
   * Pythonban nincs szükség erre a bonyolult alacsony szintű API-ra: a cuda.core csomag GraphBuilder objektuma egységesen támogatja mind a stream capture-t, mind a programozott gráfépítést.
   * A GraphBuilder-t egy adott streamből kell létrehozni, majd a begin_building() és end_building() metódusai közé illeszthetők be a különböző kernel- és memóriaműveletek.
* Gráf lezárása és indítása Pythonban (GraphBuilder → Graph):
   * A begin_building() és end_building() blokk után a builder tervezési mintát (builder pattern) követve a complete() metódussal hozható létre maga a Graph objektum.
   * Pythonban nincs különválasztva a gráf leírója és a futtatható példány: a Graph egy objektumorientált wrapper, amelyet az upload() metódussal tölthetünk fel egy streamre (ez felel meg a példányosításnak), a launch() metódussal pedig elindíthatjuk a végrehajtását.
* Beágyazott domain-specifikus nyelvek (Embedded DSL) szemlélete:
   * A begin_building() / end_building() szerkezet egy egyszerűbb beágyazott DSL-ként (Domain-Specific Language) működik: egy olyan függvény-API, amely a gazdanyelv szintaxisát használva egy különálló vezérlési nyelv benyomását kelti.
   * Hasonló elven működik maga a @cuda.jit Numba-dekorátor is, amely a Python szintaktikai elemeit használja fel arra, hogy a háttérben alacsony szintű PTX-reprezentációra fordítsa le a kernelt.
* Feltételes csomópontok (Conditional Nodes) felvezetése: A GraphBuilder segítségével egyszerűen létrehozhatók feltételes csomópontok is, amelyek egy viszonylag új (alig másfél éve támogatott) funkciót jelentenek a CUDA-ban.

### Feltételes gráfcsomópontok és Poisson-megoldó

* GPU-oldali feltételes változó (condition variable):
   * A feltételes csomópontok (conditional nodes) működésének alapja egy GPU-oldalon tárolt feltétel-változó (condition variable), amelyet magából a kernelből állíthatunk be.
   * A feltételes csomópont kiértékeli ezt a változót, és annak értéke alapján dönt egy beágyazott algráf (subgraph) lefuttatásáról.
* Iteratív numerikus algoritmusok gyorsítása:
   * Az iteratív numerikus módszerek (például közelítő egyenletmegoldók) egyik legnagyobb teljesítménybeli akadálya a konvergenciavizsgálat: hagyományosan minden iterációs lépés után vissza kell másolni a hibanormát (error norm) a host (CPU) oldalra, globálisan szinkronizálni kell a GPU-t, és a CPU dönti el, hogy szükséges-e újabb iteráció.
   * A GPU-oldali feltételes gráfokkal a megállási feltétel közvetlenül a videókártyán kiértékelhető, így elkerülhető a drága host-device kommunikáció és a globális szinkronizáció.
* Feltétel-változó beállítása kernelből (cudaGraphSetConditional):
   * A feltételes végrehajtás alapja a condition variable, amelyet a kernel kódjából a cudaGraphSetConditional függvénnyel állíthatunk be (ehhez a feltétel-változót paraméterként át kell adni a kernelnek).
   * A CUDA háromféle feltételes vezérlési csomópontot támogat: if (és if-else), switch-case, valamint while.
* Elágazások felépítése algráfokkal (GraphBuilder):
   * if / if-else csomópont: A GraphBuilder metódusai (if_cond, if_else) olyan beágyazott algráf-objektumokat (subgraph) adnak vissza, amelyeket külön-külön tölthetünk fel kernelekkel és memóriaműveletekkel — ezek akkor futnak le, ha a feltétel igaz (vagy hamis az else ágon).
   * switch-case csomópont: Hasonló elven működik, ahol az egész típusú (integer) feltétel-változó értéke dönti el, melyik algráf-ágba fusson bele a végrehajtás.
* Ciklusok a GPU-n (while csomópont):
   * A while csomópont egy olyan algráfot reprezentál, amely mindaddig ismétlődik a GPU-n, amíg a condition variable igaz marad — amint hamisra vált, az iteráció leáll. Ezzel gyorsíthatók meg látványosan az iteratív numerikus módszerek.
* Esettanulmány: Iteratív Poisson-egyenlet megoldó multigrid módszerrel:
   * Az előadó egy saját kutatási feladatán mutatja be a feltételes gráfok erejét: egy iteratív Poisson-egyenlet megoldót, amely egy multigrid V-ciklusra épül.
   * A V-ciklus lépései egy beágyazott algráfban futnak, amelyet egy while feltételes csomópont vezérel: a rendszer minden körben a GPU-n végzi el a konvergenciavizsgálatot, így nincs szükség arra, hogy a CPU-oldalról irányítsuk és szinkronizáljuk az iterációkat — ezzel jelentős gyorsulást értek el.
* Óra végi összegzés és tananyag-megosztás:
   * Mivel már csak körülbelül 10 perc maradt az órából, az élő kódolási demóba itt nem kezd bele.
   * A gráfok kezeléséhez előkészített példakódot feltölti a Moodle rendszerbe, hogy otthon mindenki kipróbálhassa, továbbfejleszthesse, és beépíthesse a féléves beadandó feladatába, majd kérdések hiányában lezárja az előadást.

### Vizsgára kész strukturált összefoglaló

A GPU202627 class5 2 című előadás a CUDA aszinkron programozási modelljét, a streamek és szinkronizációs eventek működését, valamint a CUDA Gráfok felépítését és használatát mutatja be elméleti, gyakorlati (C++ és Python/Numba) és esettanulmányi szinten.

#### 1. Párhuzamossági stratégiák és a CUDA Streamek alapjai

* Párhuzamossági modellek: A GPU-s SIMT végrehajtás és az általános szálkezelés mellett kulcsszerepe van a pipelining technikának, ahol az adatbeolvasás, a számítás és a kiírás időben eltolva, egymást átfedve fut.
* Stream mint munkasor (work queue): A CUDA stream a GPU-ra küldött műveletek sorozata, amelyek egyetlen streamen belül szigorúan sorrendben (FIFO) hajtódnak végre.
* Hardveres fejlődés és konkurencia: Míg a Fermi előtti GPU-k nem tudtak egyszerre több streamen számolni, a Fermi utáni architektúrák már több kernelek egyidejű futtatását is támogatják, a Kepler óta pedig több független hardveres munkasor áll rendelkezésre. Ezzel kihasználhatók a szabadon maradt SM erőforrások, és elrejthető a memóriamásolások késleltetése (latency hiding).
* Létrehozás és felszabadítás: C++-ban a cudaStreamCreate és cudaStreamDestroy, Pythonban (cuda.core) pedig a dev.create_stream() és stream.close() hívásokkal kezelhetők.

#### 2. Aszinkron memóriamásolás és Pinned Memory

* Blokkoló vs. aszinkron hívások: A hagyományos cudaMemcpy blokkolja a CPU-szálat az adatátvitel végéig. A streameken belüli átlapoláshoz aszinkron másolásra (cudaMemcpyAsync C++-ban; cuda.to_device(..., stream=...) és copy_to_host(..., stream=...) Pythonban) van szükség, amely azonnal visszatér, csak beütemezi a feladatot.
* Lapozhatatlan (page-locked / pinned) memória: Aszinkron adatátvitel kizárólag pinned host-memóriából lehetséges (cudaMallocHost / cuda.pinned_array). Mivel az operációs rendszer nem lapozhatja ki ezt a memóriaterületet, a GPU DMA vezérlője közvetlenül és jóval gyorsabban képes adatot mozgatni.

#### 3. Szinkronizáció és CUDA Eventek

* Implicit szinkronizáció: A default (nullás) stream minden művelete szinkronizált. Emellett bizonyos műveletek (pl. nem aszinkron memóriafoglalás, L1 cache / shared memory konfigurációváltás) globálisan megállítják és szinkronizálják a futó streameket.
* Explicit szinkronizációs szintek:
   * cuda.synchronize() / cudaDeviceSynchronize(): A teljes GPU összes streamjére vár (leglassabb).
   * stream.synchronize() / cudaStreamSynchronize(): Csak egy adott stream befejezésére várakoztatja a hostot.
   * stream.wait(event) / cudaStreamWaitEvent(): Streamek közötti barrier szinkronizáció — egy stream bevár egy másik streamen rögzített jelölőt anélkül, hogy a CPU-t blokkolná.
* CUDA Eventek: A streamekbe beütemezhető jelölők (stream.record(event)), amelyekkel egyrészt streamek közötti függőségek építhetők, másrészt nagy pontosságú GPU-időmérés végezhető (Pythonban az EventOptions objektummal engedélyezhető a timing funkció).
* Esettanulmány (Plazmaszimuláció): Az előadó egy elektronokat és ionokat modellező szimuláción mutatta be, hogyan lehet két stream (compute és copy) és eventek (electron_done) kombinálásával átlapolni az eredmények Device-to-Host visszamásolását a következő számítási lépéssel.

#### 4. Élő Python/Numba demó és Nsight Systems profilozás

* Ökoszisztéma-változás: A klasszikus numba.cuda csomag karbantartási módba (maintenance mode) került, helyét fokozatosan a Numba CUDA ML és a cuda.core veszi át.
* Kétstream-es pipeline felépítése:
   1. Host-oldali pinned tömb foglalása (cuda.pinned_array) és feltöltése nézeten keresztül (arr[:] = ..., hogy megmaradjon a pinned allokáció).
   2. Tömb feldarabolása np.array_split segítségével (amely másolás nélkül NumPy view-kat hoz létre), majd azonos méretű GPU-szeletek foglalása (cuda.device_array_like).
   3. Cikluson belül minden streamre beütemezve a Host-to-Device másolás, a kernelhívás (dummy_kernel[grid, block, streams[i]]) és a Device-to-Host visszamásolás, végül globális szinkronizáció.
* Nsight Systems elemzés: Az nsys profile segítségével generált .nsys-rep fájlban a CUDA HW / All Streams sávon vizuálisan is igazolható, hogy a műveletek két külön hardveres streamen futnak.

#### 5. CUDA Gráfok és feltételes végrehajtás

* Miért van szükség gráfokra? Sok rövid futásidejű kernel egymás utáni indításakor a kernelindítási overhead jelentős lassulást okoz. Egy teljes végrehajtási gráf (execution graph) indítási költsége nagyjából egyetlen kernelével egyezik meg, ráadásul a futtatókörnyezet a csúcsok (nodes: kernelek, másolások, eventek, algráfok) és élek (edges: függőségek) ismeretében optimalizálja az ütemezést (pl. Programmatic Dependent Launch segítségével).
* Gráfok létrehozása:
   * Stream Capture: Egy nem alapértelmezett streamen végrehajtott műveletek rögzítése gráfként (cudaStreamBeginCapture / EndCapture C++-ban; GraphBuilder begin_building() / end_building() és complete() Pythonban).
   * Explicit API vs. Python: Míg a manuális C++ gráfépítés több száz sornyi sablonkódot igényel, a Python cuda.core GraphBuilder egységes, beágyazott DSL-szerű felületet nyújt, és a létrehozott Graph objektum az upload() és launch() metódusokkal egyszerűen futtatható.
* Feltételes csomópontok (Conditional Nodes): Kernelből módosítható GPU-oldali feltétel-változó (cudaGraphSetConditional) segítségével if, if-else, switch-case és while elágazások építhetők a gráfba.
* Esettanulmány (Iteratív Poisson-megoldó): Egy multigrid V-ciklust egy while gráfcsomópontba ágyazva a konvergenciavizsgálat közvetlenül a GPU-n fut le, kiküszöbölve a drága CPU–GPU szinkronizációs köröket.

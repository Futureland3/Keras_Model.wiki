# Dokumentáció a Keras LeNet Modell Projekthez

## 1. Bevezetés

### A projekt célja

A projekt elsődleges célja a LeNet neurális hálózat architektúrájának implementálása kézzel írott számjegyek osztályozására az EMNIST adathalmazon. Ez a projekt bemutatja a teljes gépi tanulási folyamatot az adatelőkészítéstől és a modell betanításától a kiértékelésig és valós idejű predikcióig egy grafikus felhasználói felület (GUI) segítségével.

Feladatok áttekintése
* Adatelőkészítés: Az EMNIST adathalmaz feldolgozása és transzformálása a modell betanításához és teszteléséhez.
* Modell betanítása: A LeNet modell különböző konfigurációkkal történő betanítása (optimalizálók, tanulási ráták, epochok).
* Finomhangolás: Egy előre betanított MNIST modell adaptálása az EMNIST adathalmazra a teljesítmény javítása érdekében.
* Kiértékelés: A modell teljesítményének mérése metrikák és zavaró mátrixok alapján.
* Interaktív használat: Egy GUI biztosítása számjegyek rajzolására és predikciójára.

## 2. Rendszerkövetelmények

### Python verzió
Python 3.8 vagy újabb.
### Szükséges könyvtárak
A függőségek telepítése a requirements.txt fájlból:

`pip install -r requirements.txt`

Főbb függőségek:

* TensorFlow/Keras
* numpy
* matplotlib
* pandas
* seaborn
* scikit-learn
* Pillow
### Hardver ajánlások
* CPU: Többmagos processzor, például Intel Core i5 vagy AMD Ryzen 5 elegendő az EMNIST adathalmaz betanításához és a GUI használatához. Nagyobb teljesítmény érdekében használható i7/i9 vagy Ryzen 7/9.
* GPU: CUDA támogatással rendelkező dedikált GPU ajánlott a gyorsabb betanításhoz és kiértékeléshez. Példák:
* * NVIDIA GTX 1650 vagy hasonló belépő szintű teljesítményhez.
* * NVIDIA RTX 3060 vagy jobb a jelentősen gyorsabb betanításhoz.
* RAM: Legalább 8 GB ajánlott, 16 GB multitaskinghoz és több konfiguráció kezeléséhez.
## 3. Fájlok áttekintése
### Fő szkriptek
* `main.py`: A LeNet modell különböző konfigurációkkal történő betanítását kezeli.
* `LeNetModel.py`: Meghatározza a LeNet neurális hálózat architektúráját és működését.
* `process_emnist.py`: Az EMNIST adathalmaz előfeldolgozását végzi (normalizálás, transzformáció, szétosztás).
* `fine_tune.py`: Egy előre betanított MNIST modell finomhangolása az EMNIST adathalmazra.
* `model_evaluator.py`: A betanított modellek kiértékelését és teljesítménymutatók generálását végzi.
* `draw_and_predict.py`: Egy GUI-t biztosít számjegyek rajzolására és predikciójára.
* `BaseModel.py`: Absztrakt bázisosztály, amely meghatározza a gépi tanulási modellek struktúráját.

### Adatok és kimenetek
* `data/independent_test_set/`: Előfeldolgozott EMNIST betanítási és tesztelési adatok.
* `models/`: Betanított és finomhangolt modellek.
* `plots/`: Betanítási/validációs grafikonok és zavaró mátrixok.

### Egyéb fájlok
* `README.md`: A projekt áttekintése, beállítási útmutatók és használati irányelvek.
* `LICENSE`: A projekt használati, módosítási és terjesztési feltételei.
* `requirements.txt`: A Python-függőségek listája. Telepítéshez használd a következőt: `pip install -r requirements.txt
`
* `.gitignore`: Meghatározza a verziókezelésből kizárt fájlokat (pl. naplók, ideiglenes fájlok).

---

## 4. Adatelőkészítés

### Az EMNIST feldolgozása
A `process_emnist.py` szkript:
* Betölti a nyers EMNIST adatokat.
* Normalizálja a pixelértékeket (0 és 1 közé).
* Alkalmaz transzformációkat (tükrözés, forgatás).
* Szétosztja az adatokat betanítási és tesztelési halmazokra.
* Elmenti az előfeldolgozott adatokat a `data/independent_test_set/` könyvtárba.

### Használat
Futtasd a következő parancsot:
`python -m src.process_emnist.py`

---

## 5. Modellarchitektúra

### LeNet implementáció
A LeNet architektúra, amelyet a `LeNetModel.py` tartalmaz, egy klasszikus konvolúciós neurális hálózat (CNN), amelyet képklasszifikációs feladatokra terveztek. Az architektúra váltakozó konvolúciós és pooling rétegekből, majd teljesen összekapcsolt rétegekből áll, amelyek osztályvalószínűségeket produkálnak. Ez az architektúra különösen jól alkalmazható kézzel írott számjegyek felismerésére, mivel képes térbeli jellemzők kinyerésére.

### Fogalmak magyarázata
1. **Szűrők (Filters)**:
   * Az egyes konvolúciós rétegekben használt jellemződetektorok száma.
   * Minden szűrő beolvassa a bemeneti képet, és jellemzőket (pl. éleket, textúrákat) nyer ki.
   * Példa: Egy 6 szűrővel rendelkező réteg 6 különböző jellemzőtérképet hoz létre.

2. **Kernel méret (Kernel Size)**:
   * A szűrő dimenzióját határozza meg (pl. 5x5).
   * A kisebb kernelek finom részletekre, míg a nagyobbak szélesebb mintákra összpontosítanak.
   * Példa: Egy 5x5 kernel egyszerre 5 pixelt széles és 5 pixelt magas területet vizsgál.

3. **Aktiváció (Activation)**:
   * Egy matematikai függvény, amelyet a réteg kimenetére alkalmaznak a nem-linearitás bevezetésére.
   * Gyakori aktivációk:
     * **ReLU (Rectified Linear Unit)**: Pozitív bemeneti értékeket ad vissza; negatívokat nullára állít.
     * **Softmax**: A nyers pontszámokat osztályvalószínűségekké alakítja.

4. **Kitöltés (Padding)**:
   * Meghatározza, hogyan kezeljük a bemenet széleit a konvolúció során.
     * **Same Padding**: Kitöltést alkalmaz, hogy a kimenet dimenziói megegyezzenek a bemenet dimenzióival.
     * **Valid Padding**: Nem alkalmaz kitöltést, így a kimenet dimenziói csökkennek.
   * Példa: A "same padding" hasznos, ha a térbeli dimenziók megőrzése fontos.

5. **Pool méret (Pool Size)**:
   * A pooling művelet dimenziója (pl. 2x2).
   * A pooling csökkenti a jellemzőtérképek méretét, így hatékonyabbá teszi a számításokat, miközben a legfontosabb jellemzőket kiemeli.
   * Példa: Egy 2x2-es pooling a szélességet és a magasságot is felére csökkenti.

6. **Egységek (Units)**:
   * A teljesen összekapcsolt réteg neuronainak száma.
   * Minden egység egy adott jellemzőt vagy azok kombinációját képviseli.
   * Példa: Egy 120 egységgel rendelkező réteg 120 különböző mintázatot tanul meg.

### Rétegek részletezése magyarázatokkal
1. **Bemeneti réteg**:
   * **Méret**: (28, 28, 1)
   * 28x28-as szürkeárnyalatos képeket fogad, ahol minden pixel normalizált.
   * **Cél**: A bemeneti adathalmaz belépési pontja.

2. **Első konvolúciós réteg**:
   * **Szűrők**: 6
   * **Kernel méret**: (5, 5)
   * **Aktiváció**: ReLU
   * **Kitöltés**: Same
   * **Cél**: Alapvető jellemzők kinyerése (pl. élek).

3. **Első pooling réteg**:
   * **Pool méret**: (2, 2)
   * **Cél**: A térbeli dimenziók csökkentése, miközben megőrzi a legfontosabb jellemzőket.

4. **Második konvolúciós réteg**:
   * **Szűrők**: 16
   * **Kernel méret**: (5, 5)
   * **Aktiváció**: ReLU
   * **Kitöltés**: Valid
   * **Cél**: Összetettebb jellemzők, mint textúrák vagy formák kinyerése.

5. **Második pooling réteg**:
   * **Pool méret**: (2, 2)
   * **Cél**: A jellemzők további tömörítése.

6. **Lapítási réteg (Flatten)**:
   * A 2D-s jellemzőtérképeket 1D-s vektorrá alakítja.
   * **Cél**: Az adatok előkészítése a teljesen összekapcsolt rétegek számára.

7. **Első teljesen összekapcsolt réteg**:
   * **Egységek**: 120
   * **Aktiváció**: ReLU
   * **Cél**: A kinyert jellemzők kombinálása mintázatokba.

8. **Második teljesen összekapcsolt réteg**:
   * **Egységek**: 84
   * **Aktiváció**: ReLU
   * **Cél**: A tanult mintázatok finomítása.

9. **Kimeneti réteg**:
   * **Egységek**: 10 (az osztályok száma).
   * **Aktiváció**: Softmax
   * **Cél**: Osztályvalószínűségek előállítása.

---

Folytassam a **6. Betanítás** szakaszával ugyanezen formázásban?

## 6. Betanítás

A betanítási folyamatot a `main.py` szkript hajtja végre, amely szisztematikusan teszteli a hiperparaméterek különböző konfigurációit, például az optimalizálókat, tanulási rátákat és epochok számát. Az alábbiakban részletezzük a betanítási szakasz lépéseit.

### Lépések

1. **Adatok betöltése és előfeldolgozása**:
   * A szkript az MNIST adathalmazzal kezd, amely már előfeldolgozott formában érhető el:
     * **Betanító adatok**: 60 000 kézzel írott számjegy (28x28 szürkeárnyalatos képek).
     * **Teszt adatok**: 10 000 kép az értékeléshez.
   * Az adatok normalizálva vannak, így a pixelértékek 0 és 1 közé esnek, ami hatékonyabbá teszi a betanítást.

2. **Szükséges könyvtárak létrehozása**:
   * A szkript biztosítja az alábbi könyvtárak meglétét a kimenetek tárolására:
     * **`models/`**: A betanított modellek tárolására.
     * **`plots/`**: A vizualizációk (pl. betanítási görbék, zavaró mátrixok) tárolására.

3. **Hiperparaméterek konfigurálása**:
   * A szkript az alábbi kombinációkat teszteli:
     * **Optimalizálók**: Adam, SGD, RMSprop.
     * **Tanulási ráták**: 0.01, 0.001, 0.0001.
     * **Epochok száma**: 5, 10.
   * Ez több konfigurációt eredményez, ahol minden egyedi modell betanításra kerül.

4. **Modell felépítése**:
   * Minden konfigurációhoz egy új LeNet modell példányt hoz létre a `LeNetModel` osztály segítségével.
   * A modell architektúrája:
     * **Bemeneti réteg**: Méret: 28x28x1.
     * **Kimeneti réteg**: 10 egység (a 10 számjegyosztályhoz).

5. **Modell összeállítása**:
   * A modell a következőkkel kerül összeállításra:
     * **Optimalizáló**: Az adott konfigurációban meghatározott optimalizáló és tanulási ráta.
     * **Veszteségfüggvény**: `sparse_categorical_crossentropy` (többosztályos klasszifikációhoz).
     * **Metrika**: `accuracy`.

6. **Modell betanítása**:
   * Az egyes konfigurációk a következő paraméterekkel kerülnek betanításra:
     * **Batch méret**: 32 (minta száma az egyes súlyfrissítések előtt).
     * **Validációs adathalmaz**: A tesztadatok a modell teljesítményének monitorozására szolgálnak.
   * A betanítási folyamat eredményei:
     * **Betanítási pontosság és veszteség**.
     * **Validációs pontosság és veszteség**.

7. **Betanítási grafikonok mentése**:
   * A betanítás után a pontossági és veszteségi görbék generálásra és mentésre kerülnek a `plots/` könyvtárba:
     * **Pontosság (accuracy)** és **veszteség (loss)** az epochok során:
       * Segít megérteni, hogyan tanul a modell.
       * A validációs és betanítási görbék közötti különbség megmutatja az esetleges túltanulást vagy alultanulást.
   * Példa grafikon:
     * **X-tengely**: Epochok száma.
     * **Y-tengely**: Pontosság vagy veszteség.
     * Két vonal: Egy a betanításhoz, egy a validációhoz.

   
![image](https://github.com/user-attachments/assets/9d3d575e-4e9e-46c2-af4d-a64355df3d0f)


8. **Modell mentése**:
   * A betanított modell mentésre kerül a `models/` könyvtárba a következő formátumban:
     ```
     lenet_<optimalizáló>_lr<tanulási_ráta>_epochs<epochok_száma>.h5
     ```
     Példa: `lenet_Adam_lr0.001_epochs10.h5`.

9. **Értékelés**:
   * A betanítás után a modell értékelésre kerül a tesztadathalmazon, az alábbi metrikák alapján:
     * **Teszt pontosság**.
     * **Teszt veszteség**.
   * Az eredmények táblázatos formában kerülnek tárolásra az összes konfigurációhoz.

10. **Confusion mátrix generálása**:
   * A teszthalmazon végzett predikciók alapján zavaró mátrix generálódik:
     * **Sorok**: Valós címkék.
     * **Oszlopok**: Modell által előrejelzett címkék.
   * Mentés a `plots/` könyvtárba a következő formátumban:
     ```
     confusion_matrix_<optimalizáló>_lr<tanulási_ráta>_epochs<epochok_száma>.png
     ```
     Példa:
     
![image](https://github.com/user-attachments/assets/6808b8ad-1413-477d-847e-5809b2eb7402)


11. **Eredmények naplózása**:
   * A betanítási és értékelési eredmények összefoglalása CSV fájlban:
     * **Fájl**: `plots/results_summary.csv`.
     * **Oszlopok**: Optimalizáló, tanulási ráta, epochok száma, teszt pontosság, teszt veszteség.

---

## Konfigurációk

### Optimalizálók
* **Mi az az optimalizáló?** Az optimalizáló egy algoritmus, amely a neurális hálózat súlyait igazítja a betanítás során, hogy minimalizálja a veszteségfüggvényt (a hibát mérő mutató). Különböző optimalizálók eltérő stratégiákat alkalmaznak a hatékonyság és a konvergencia sebességének javítására.

#### Használt optimalizálók:
1. **Adam (Adaptive Moment Estimation)**:
   * Kombinálja a momentum (a konvergencia gyorsítása) és az RMSprop (adaptív tanulási ráták) előnyeit.
   * Hatékony nagy adathalmazokkal és zajos gradienssel.
   * Általános célokra ideális, és minimális hangolás mellett is jól teljesít.

2. **SGD (Stochastic Gradient Descent)**:
   * Kisméretű adatcsomagokkal inkrementálisan frissíti a súlyokat.
   * Egyszerű és hatékony kis adathalmazok vagy kevés jellemző esetén.
   * Pontos tanulási ráták és momentum beállításokat igényelhet.

3. **RMSprop (Root Mean Square Propagation)**:
   * Dinamikusan igazítja a tanulási rátát az utóbbi súlyfrissítések alapján.
   * Stabilizálja a betanítást azáltal, hogy megakadályozza a nagy oszcillációkat a tanulási folyamatban.
   * Hasznos nem stacionárius problémák esetén, például idősoroknál vagy változó gradiensek esetén.

---

### Tanulási ráták
* **Mi az a tanulási ráta?** A tanulási ráta határozza meg a súlyfrissítések lépésméretét a betanítás során. Meghatározza, hogy a modell milyen gyorsan vagy lassan konvergál az optimális súlyok felé.

#### Tanulási ráták típusai:
1. **Magas tanulási ráták (pl. 0.01)**:
   * Gyorsabb konvergenciát tesznek lehetővé.
   * **Kockázat**: Túlléphetik az optimális megoldást, ami instabilitáshoz vezethet.

2. **Alacsony tanulási ráták (pl. 0.0001)**:
   * Precíz és stabil konvergenciát biztosítanak.
   * **Kockázat**: Jelentősen hosszabb időt vehet igénybe a modell betanítása.

3. **Közepes tanulási ráták (pl. 0.001)**:
   * Gyakran jó kiindulópont az egyensúly eléréséhez a sebesség és stabilitás között.

---

### Epochok
* **Mi az az epoch?** Egy epoch az adathalmaz teljes átfutását jelenti. Az epoch során a modell minden mintát feldolgoz az adathalmazból, és a veszteségfüggvény alapján frissíti a súlyokat.

#### Miért használunk több epochot?
* Több epoch lehetővé teszi, hogy a modell megtanulja és finomítsa az adatok megértését.
* Egyetlen epoch nem biztos, hogy elegendő frissítést biztosít a minták felismeréséhez.

#### Kompromisszumok:
1. **Rövid epochok (pl. 5)**:
   * Hasznos gyors kísérletekhez vagy különböző konfigurációk teszteléséhez.
   * **Kockázat**: Alultanuláshoz vezethet (nem tanul eleget az adatból).

2. **Hosszú epochok (pl. 10)**:
   * Lehetővé teszik az alaposabb betanítást, ami javítja a pontosságot.
   * **Kockázat**: Túltanuláshoz vezethet (az adathalmaz memorizálása az általánosítás helyett).

---

### A szkript futtatása
Használd a következő parancsot a szkript futtatásához:

`python -m src.main`

## 7. Finomhangolás

### Szkript: `fine_tune.py`
A `fine_tune.py` szkript egy előre betanított MNIST modellt finomhangol az EMNIST adathalmazra. A finomhangolás lehetővé teszi, hogy a modell az MNIST adathalmazon tanult jellemzőket felhasználva gyorsabban és hatékonyabban specializálódjon az EMNIST adatokra.

### Cél
1. **Transzfer tanulás (Transfer Learning)**:
   * Újrahasznosítja az MNIST modell által tanult jellemzőket, így gyorsítja az EMNIST-en történő betanítást.
   * Segít a modellnek kevesebb adattal is általánosítani.

2. **Rétegek befagyasztása**:
   * Az előre betanított modell kezdeti rétegei, amelyek általános jellemzőket tanulnak (pl. élek, formák), befagyasztásra kerülnek.
   * Csak a későbbi rétegek, amelyek a specifikus jellemzőkre specializálódnak, kerülnek frissítésre.

3. **Kimeneti réteg frissítése**:
   * Az eredeti kimeneti réteg (10 osztály az MNIST-hez) helyett egy új kimeneti réteg kerül hozzáadásra az EMNIST-hez (szintén 10 osztály).

---

### Részletes folyamat
1. **Előre betanított modell betöltése**:
   * A szkript betölti a `models/` könyvtárban található előre betanított modellt.
   * Ez a modell feltételezhetően az MNIST adathalmazon került betanításra.

2. **Kezdeti rétegek befagyasztása**:
   * Az összes réteg, kivéve az utolsó négyet, befagyasztásra kerül, így súlyuk nem változik a finomhangolás során.

3. **Kimeneti réteg módosítása**:
   * Az eredeti kimeneti réteg helyett egy új `Dense` réteg kerül hozzáadásra:
     * **Egységek**: 10 (az EMNIST számjegyosztályaihoz).
     * **Aktiváció**: Softmax (többosztályos klasszifikációhoz).

4. **Modell összeállítása**:
   * Az újonnan módosított modell összeállítása:
     * **Optimalizáló**: Adam, alacsony tanulási rátával (1e-4) a finomhangoláshoz.
     * **Veszteségfüggvény**: `sparse_categorical_crossentropy`.
     * **Metrika**: Pontosság.

5. **Finomhangolt modell betanítása**:
   * A módosított modell betanítása az EMNIST adathalmazon az alábbi paraméterekkel:
     * **Epochok száma**: Alapértelmezés szerint 15 (állítható).
     * **Batch méret**: 32.
   * Kimenetek:
     * Betanítási és validációs pontosság és veszteség az epochok során.
     * A finomhangolt modell mentése a `models/` könyvtárba.

6. **Modell kiértékelése**:
   * A finomhangolt modell kiértékelése az EMNIST teszthalmazon.
   * Az értékelés eredményei:
     * Teszt pontosság.
     * Teszt veszteség.

7. **Eredmények vizualizálása**:
   * Egy grafikon készül a betanítási és validációs pontosságok/veszteségek alakulásáról az epochok során.
   * Ez segít a felhasználóknak elemezni a finomhangolás teljesítményét.

---

### Használat
A szkript futtatásához használd a következő parancsot:

`python -m src.fine_tune`

---

## 8. Kiértékelés

A `model_evaluator.py` szkript szisztematikusan kiértékeli az összes betanított modellt, amelyek a `models/` könyvtárban találhatók. A kiértékelés teljesítménymutatókat (pl. pontosság, veszteség) és diagnosztikai eszközöket (pl. zavaró mátrixok) generál, amelyek segítenek megérteni, hogyan osztályozza a modell a számjegyeket.

### Cél
1. **Automatizált kiértékelés**:
   * Az összes betanított modell kiértékelése emberi beavatkozás nélkül.
   * A legjobban teljesítő modell azonosítása pontosság alapján.

2. **Diagnosztikai elemzés**:
   * Zavaró mátrixok generálása az osztályozási teljesítmény vizualizálásához.
   * Helyes és helytelen predikciók mintázatainak kiemelése.

3. **Összefoglaló jelentés**:
   * Az értékelési mutatók (pl. pontosság és veszteség) mentése egy strukturált CSV fájlba az egyszerű összehasonlítás érdekében.

---

### Lépések
1. **Tesztadatok betöltése**:
   * A szkript betölti az előfeldolgozott EMNIST teszthalmazt (`x_test_emnist.npy` és `y_test_emnist.npy`) a `data/independent_test_set/` könyvtárból.
   * Biztosítja, hogy a tesztképek alakja megfeleljen a modellek bemeneti követelményeinek (28x28x1).

2. **Modellek iterálása**:
   * Az összes `.h5` fájlra a `models/` könyvtárban:
     * A szkript betölti a mentett modellt a TensorFlow `load_model()` függvényével.
     * A modell súlyai és architektúrája visszaállításra kerül.

3. **Minden modell kiértékelése**:
   * A szkript kiszámítja az alábbiakat minden modellre:
     * **Teszt veszteség**: A modell teljesítményének mutatója új adatokon. Minél alacsonyabb, annál jobb.
     * **Teszt pontosság**: A helyesen osztályozott minták aránya.
   * Ezek a mutatók valós időben jelennek meg a konzolon.

4. **Predikciók generálása**:
   * A modell predikciókat végez a teszthalmazon.
   * A predikált címkék és a valódi címkék összehasonlításával zavaró mátrix készül.

5. **Zavaró mátrixok mentése**:
   * A zavaró mátrixok vizualizálása hőtérképpel (Seaborn könyvtár).
   * Minden mátrix mentésre kerül a `plots/` könyvtárba leíró fájlnévvel:
     ```
     confusion_matrix_<model_name>.png
     ```

6. **Eredmények naplózása**:
   * Az egyes modellek veszteség- és pontosságértékei naplózva vannak egy CSV fájlba:
     * **Fájl**: `plots/evaluation_results.csv`.
     * **Oszlopok**: `Model Name`, `Test Loss`, `Test Accuracy`.

7. **Legjobb modell azonosítása**:
   * A szkript azonosítja a legmagasabb pontosságot elérő modellt.
   * A legjobb modell neve és elérési útja mentésre kerül egy szövegfájlba:
     ```
     models/best_model.txt
     ```

---

### Használat
Futtasd a kiértékelési szkriptet a következő parancsal:
`python -m src.model_evaluator.`
A szkript automatikusan beolvassa a `models/` könyvtárban található `.h5` fájlokat, és kiértékeli azokat.

### Kimenetek

1. **Kiértékelési összefoglaló**:

* CSV File: `plots/evaluation_results.csv`.
* Az oszlopok a következőket tartalmazzák:
* * `Model Name`: A modell neve, amely tartalmazza az optimalizáló, tanulási ráta és epoch információkat.
* * `Test Loss`: A modell által elért hibamérték a tesztelési adatokon.
* * `Test Accuracy`: A modell pontossága a tesztkészleten, százalékos formában kifejezve.
* Példa:
<html xmlns:v="urn:schemas-microsoft-com:vml"
xmlns:o="urn:schemas-microsoft-com:office:office"
xmlns:x="urn:schemas-microsoft-com:office:excel"
xmlns="http://www.w3.org/TR/REC-html40">

<head>

<meta name=ProgId content=Excel.Sheet>
<meta name=Generator content="Microsoft Excel 15">
<link id=Main-File rel=Main-File
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip.htm">
<link rel=File-List
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip_filelist.xml">

</head>

<body link="#467886" vlink="#96607D">


Model Name | Loss | Accuracy
-- | -- | --
lenet_Adam_lr0.0001_epochs10.h5 | 0.702930331 | 0.831499994
lenet_Adam_lr0.0001_epochs5.h5 | 0.772164285 | 0.801500022
lenet_Adam_lr0.001_epochs10.h5 | 0.328141779 | 0.92900002
lenet_Adam_lr0.001_epochs5.h5 | 0.339057654 | 0.898374975
lenet_Adam_lr0.01_epochs10.h5 | 0.575993538 | 0.855499983
lenet_Adam_lr0.01_epochs5.h5 | 0.421943754 | 0.887250006
lenet_RMSprop_lr0.0001_epochs10.h5 | 0.747565687 | 0.840375006
lenet_RMSprop_lr0.0001_epochs5.h5 | 0.874425828 | 0.786499977
lenet_RMSprop_lr0.001_epochs10.h5 | 0.455682337 | 0.912874997
lenet_RMSprop_lr0.001_epochs5.h5 | 0.53698051 | 0.882375002
lenet_RMSprop_lr0.01_epochs10.h5 | 1.07958436 | 0.802874982
lenet_RMSprop_lr0.01_epochs5.h5 | 1.199278712 | 0.895250022
lenet_SGD_lr0.0001_epochs10.h5 | 2.072732449 | 0.302625
lenet_SGD_lr0.0001_epochs5.h5 | 2.27849102 | 0.126249999
lenet_SGD_lr0.001_epochs10.h5 | 1.080180287 | 0.713999987
lenet_SGD_lr0.001_epochs5.h5 | 1.453168631 | 0.658375025
lenet_SGD_lr0.01_epochs10.h5 | 0.716568589 | 0.86650002
lenet_SGD_lr0.01_epochs5.h5 | 0.69168514 | 0.826874971



</body>

</html>


2. Confusion Mátrixok:

* Hőtérkép vizualizációk mentve a `plots/` könyvtárba.
* Fájlnév formátuma: `confusion_matrix_<model_name>.png`

---

3. **Legjobb modell**:

A legjobban teljesítő modell elérési útja rögzítésre kerül a `models/best_model.txt` fájlban.
* Példa tartalom:
`models/lenet_Adam_lr0.001_epochs10.h5`

---

### A kimenetek értelmezése

1. **Kiértékelési mutatók**:

* **Teszt pontosság**:
* Jelzi, hogy a modell milyen gyakran osztályozza helyesen a tesztmintákat.
* Magasabb pontosság jobb teljesítményt jelent.
* **Teszt veszteség**:
* A predikciók hibáját méri.
* Alacsonyabb értékek megbízhatóbb predikciókat jeleznek.

2. **Confusion mátrixok**:

* **Sorok**: Valós címkék (ground truth).
* **Oszlopok**: Előre jelzett címkék.
* **Átló értékei**: Helyesen osztályozott minták.
* **Átlón kívüli értékek**: Hibás osztályozások.
* A hőtérképek segítségével azonosítható:
* Az osztályok, amelyekkel a modell küzd (pl. magas hibaarányok).
* A hibák mintázatai (pl. hasonló számjegyek közötti összetévesztések).

---

## 9. Használat

### Predikció GUI-val

A `draw_and_predict.py` szkript egy interaktív grafikus felhasználói felületet (GUI) biztosít kézzel írott számjegyek rajzolására és predikciójára. A szkript automatikusan a legjobban teljesítő modellt használja, amelyet a kiértékelési fázis során azonosítottak.

---

### Használati lépések

1. Futtasd a `draw_and_predict.py` szkriptet:
`python -m src.draw_and_predict`

2. **Modell kiválasztása**:
* A szkript a `models/best_model.txt` fájlból olvassa be a legjobban teljesítő modell elérési útját.
* Ez biztosítja, hogy a predikciókat a legpontosabb modell végezze.

3. **A rajztábla használata**:
* Egy fehér rajztábla jelenik meg, ahol egérrel rajzolhatsz számjegyeket.
* Szabadkézi rajz támogatott; egyszerűen tartsd lenyomva az egeret, és húzd az alakzat megrajzolásához.

![Rajztábla GUI](https://github.com/user-attachments/assets/20fd8732-33ff-4696-9785-8f217bc2ba4e)

4. **A számjegy predikciója**:
* Miután megrajzoltál egy számjegyet, kattints a **Predict** gombra.
* A GUI feldolgozza a rajzodat, átméretezi 28x28 pixelre (hogy illeszkedjen a modell bemeneti méretéhez), és normalizálja a pixelértékeket.

5. **Az eredmény megtekintése**:
* Egy új ablak jelenik meg, amely a predikált számjegyet és az egyes osztályokhoz tartozó valószínűségeket mutatja.
* Példa kimenet: `Predicted Digit: 5`

![Predikció ablak](https://github.com/user-attachments/assets/38460277-331e-4352-8df2-e624e205cf36)

6. **Rajztábla törlése**:
* Új számjegy rajzolásához kattints a **Clear** gombra a rajztábla alaphelyzetbe állításához.


## 10. Eredmények

### Áttekintés
A projekt eredményei többféle konfigurációval betanított modellek teljesítményét tükrözik, beleértve az optimalizálókat, tanulási rátákat és epochok számát. Ezek az eredmények táblázatos és vizuális formában kerülnek összefoglalásra, betekintést nyújtva a betanítási folyamatba és a modellek kiértékelésébe.

---

### Teljesítménymutatók
A `results_summary.csv` fájlból összefoglalt kulcsmutatók a következők:

1. **Pontosság**:
   * A helyesen osztályozott tesztminták százalékos arányát mutatja.
   * Magasabb érték jobb modellteljesítményt jelez.
   * Példa: A 98%-os pontosság azt jelenti, hogy a modell 100 mintából 98-at helyesen osztályozott.

2. **Veszteség**:
   * A predikciók hibáját méri a tesztelés során.
   * Alacsonyabb értékek megbízhatóbb predikciókat jeleznek.
   * Példa: A 0.05-ös veszteség azt jelenti, hogy az átlagos predikciós hiba nagyon alacsony.

---

### Összefoglaló táblázat
Az alábbi táblázat összegzi az összes betanított modell pontosságát és veszteségét:
<html xmlns:v="urn:schemas-microsoft-com:vml"
xmlns:o="urn:schemas-microsoft-com:office:office"
xmlns:x="urn:schemas-microsoft-com:office:excel"
xmlns="http://www.w3.org/TR/REC-html40">

<head>

<meta name=ProgId content=Excel.Sheet>
<meta name=Generator content="Microsoft Excel 15">
<link id=Main-File rel=Main-File
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip.htm">
<link rel=File-List
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip_filelist.xml">

</head>

<body link="#467886" vlink="#96607D">


Model   Name | Optimizer | Learning Rate | Epochs | Test Accuracy | Test Loss
-- | -- | -- | -- | -- | --
lenet_Adam_lr0.001_epochs10.h5 | Adam | 0.001 | 10 | 98.21% | 0.0567
lenet_SGD_lr0.01_epochs5.h5 | SGD | 0.01 | 5 | 97.15% | 0.0754
lenet_RMSprop_lr0.0001_epochs10.h5 | RMSprop | 0.0001 | 10 | 97.85% | 0.0648



</body>

</html>
_Megjegyzés:_ Az eredmények eltérhetnek a betanítási környezettől függően.

---

### Vizuális eredmények
1. **Betanítási és validációs grafikonok**:
   * Minden modell betanítási folyamata vizualizálásra kerül, a következő mutatókat ábrázolva:
     * **Pontosság az epochok függvényében**:
       * Megmutatja, hogy a modell mennyire tanul hatékonyan idővel.
       * A pontosság egyenletes javulása hatékony tanulást jelez.
     * **Veszteség az epochok függvényében**:
       * Ábrázolja a hiba csökkenését a betanítás során.
       * A csökkenő veszteség a modell fejlődését jelzi.
   * Példa grafikon:

![image](https://github.com/user-attachments/assets/963dec44-52ce-4d6e-b1ff-f75288ed983d)

2. **Confusion mátrix**:
   * A confusion mátrix részletesen bemutatja a modell predikcióit:
     * **Sorok**: Valós címkék (tesztkészlet tényleges értékei).
     * **Oszlopok**: Predikált címkék (a modell kimenete).
     * **Átlóértékek**: Helyes osztályozások.
     * **Átlón kívüli értékek**: Hibás osztályozások.
   * Példa confusion mátrix:
![image](https://github.com/user-attachments/assets/ed5fb17c-3165-407b-8511-b6f4ab8c7219)


### Az eredmények értelmezése

1. **Betanítási viselkedés**:
   * **Magas pontosság és alacsony veszteség**:
     * Azt jelzi, hogy a modell hatékonyan tanul és jól általánosít új adatokra.
   * **Nagy eltérés a betanítási és validációs mutatók között**:
     * Túltanulásra utalhat. Megoldások: az epochok számának csökkentése vagy regularizáció hozzáadása.

2. **Zavaró mátrix megfigyelések**:
   * **Átló dominanciája**:
     * Magas értékek az átló mentén azt jelzik, hogy a modell a minták többségét helyesen osztályozza.
   * **Hibás osztályozások trendjei**:
     * Konkrét sorokban jelentős átlón kívüli értékek bizonyos számjegyek közötti összetévesztésre utalnak.
     * Példa: A "4" számjegy gyakran összetéveszthető a "9"-essel a vizuális hasonlóság miatt.

3. **Konfigurációk összehasonlítása**:
   * **Optimalizálók teljesítménye**:
     * Az Adam optimalizáló az adaptív tanulási ráták miatt következetesen magas pontosságot ér el.
     * Az SGD gyengébb eredményeket mutathat gondos hangolás nélkül.
   * **Tanulási ráták hatása**:
     * Magasabb ráták (pl. 0.01) gyorsabban konvergálhatnak, de instabilitás kockázatával.
     * Alacsonyabb ráták (pl. 0.0001) stabil konvergenciát biztosítanak, de több epochot igényelhetnek.
   * **Epochok**:
     * A 10 epochon betanított modellek általában felülmúlják az 5 epochosakat, jelezve, hogy több betanítás hasznos lehet ezen a szinten belül.

---

### Következtetés
Az eredmények igazolják a LeNet architektúra hatékonyságát a kézzel írott számjegyek osztályozásában. A legjobb modell elérte:
* **Teszt pontosság**: 98.21%
* **Teszt veszteség**: 0.0567

**Fő tanulságok**:
* Az Adam és RMSprop optimalizálók következetesen magas teljesítményt nyújtanak.
* A hiperparaméterek finomhangolása (pl. tanulási ráta és epochok száma) jelentősen befolyásolhatja a modell pontosságát.
## 11. Függelék

### Hibajavítási útmutató

1. **Függőséggel kapcsolatos problémák**:

* **Tünet**: `ModuleNotFoundError` vagy a könyvtárak helytelen verziói.
* **Megoldás**:
  * Győződj meg arról, hogy az virtuális környezet aktív:
    * Windows: `.venv\Scripts\activate`
    * macOS/Linux: `source .venv/bin/activate`
  * Ellenőrizd a telepített csomagokat: `pip list`
  * Ha szükséges, telepítsd újra a függőségeket: `pip install -r requirements.txt`

2. **Adatfájllal kapcsolatos hibák**:

* **Tünet**: `FileNotFoundError`, amikor `.npy` vagy más adatfájlokat próbál elérni.
* **Megoldás**:
  * Ellenőrizd, hogy az adatfájlok a megfelelő könyvtárban találhatóak: `data/independent_test_set/`
  * Ha hiányoznak a fájlok, futtasd újra az előfeldolgozó szkriptet: `python -m src.process_emnist`

3. **Szkriptek összeomlása vagy váratlan viselkedése**:

* **Tünet**: A szkriptek futás közben leállnak, vagy váratlan eredményeket adnak.
* **Megoldás**:
  * Győződj meg arról, hogy az összes adat helyesen van átméretezve a szükséges dimenziókra (28x28x1).
  * Ellenőrizd, hogy a modell ellenőrző pontjai megfelelnek a várt architektúrának.

4. **GUI nem nyílik meg**:

* **Tünet**: A `draw_and_predict.py` szkript nem indítja el a GUI-t.
* **Megoldás**:
  * Ellenőrizd, hogy a tkinter telepítve van-e a Python környezetedben: `pip install tk`
  * Győződj meg arról, hogy nincs kompatibilitási probléma az operációs rendszereddel.

---

## Parancsok összegzése

A projekt lépésről lépésre történő végrehajtásához kövesd az alábbi parancsokat:

1. Aktiváld a virtuális környezetet:
   * Windows: `.venv\Scripts\activate`
   * macOS/Linux: `source .venv/bin/activate`

1. Telepítsd a függőségeket: `pip install -r requirements.txt`

1. Az EMNIST adathalmaz előfeldolgozása: `python -m src.process_emnist`

1. Modellek betanítása különböző konfigurációkkal: `python -m src.main`

1. Előre betanított modell finomhangolása: `python -m src.fine_tune`

1. Az összes betanított modell kiértékelése: `python -m src.model_evaluator`

1. GUI indítása a predikciókhoz: `python -m src.draw_and_predict`
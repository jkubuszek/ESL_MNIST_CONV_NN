### Projektowanie systemów cyfrowych przy pomocy języków wysokiego poziomu ESL - zajęcia projektowe

| **Data oddania projektu:** | **Tytuł projektu:**| **Prowadzący:** |
| :--- | :---: | :--- |
|  08.12.2026 | Sieć splotowa rozpoznająca cyfry 0-9 | mgr inż. Szymon Mazurek |
| **Wykonali:** | | **Wydział, kierunek:** |
| Jakub Kubuszek<br>Stanisław Mazurski | | WIEiT, EiT, sem 7 |

# Cel projektu

Celem projektu było stworzenie akceleratora dla konwolucyjnej sieci
neuronowej rozpoznającej cyfry 0-9 ze zbioru
[MNIST](https://en.wikipedia.org/wiki/MNIST_database).

# Wstęp teoretyczny

Obliczanie wyniku dla splotowej sieci neuronowej opiera się na
wykonywaniu serii następujących po sobie mnożeń i akumulacji wyników.
Zgodnie z prawem Amdahla, najbardziej opłaca się przyśpieszać proces
trwający najdłużej. Dla CPU wykonanie serii mnożeń i dodawań jest
związane z koniecznością pobierania i wysyłania danych do pamięci;
dodatkowo wykonanie funkcji aktywacji zatrzymuje potok. Sposobem na
przyśpieszenie może być wykorzystanie sprzętowych mnożarek z
akumulatorami (MAC), będących częścią akceleratorów, pozwalających
potokowo przetwarzać dane. Jednostka MAC wykonuje mnożenie, akumulację
wyniku oraz pobranie nowych danych w każdym cyklu zegara. Pozwala to
znacznie przyśpieszyć czas uzyskania wyniku od sieci.

# Etapy przygotowania kodu

## Wytrenowanie modelu Mnist

Gotowy model MNIST został pobrany ze [strony
Keras](https://keras.io/examples/vision/mnist_convnet/), następnie
wytrenowany na naszym sprzęcie. Wyniki treningu zostały zapisane w pliku
mnist_convnet.keras.

## Kwantyzacja modelu do int_8 i int_4

Wytrenowana sieć (wagi oraz biasy) została skwantowana do int_8 oraz
int_4, aby mogła być zaimplementowana w sprzęcie - o wiele łatwiej
liczyć sprzętowo na liczbach całkowitych niż na zmiennoprzecinkowych.
Wadą tego rozwiązania są błędy zaokrągleń, wynikające z kwantyzacji.

## Stworzenie modelu odniesienia (golden model)

Model referencyjny (golden model) był konieczny ze względu na to, że
obliczenia sprzętowe w docelowym typie liczbowym int_8 wiążą się z
błędami zaokrągleń wynikającymi z kwantyzacji modelu float, więc
porównywanie wyników predykcji modelu zaimplementowanego w sprzęcie z
modelem Keras byłoby błędem. Wspomniane zaokrąglenia mogą wpłynąć na
zmianę wyniku, dlatego potrzebny był model, który \"myśli\" tak samo jak
projektowany przez nas sprzęt.

### Sprawdzenie dokładności modelu odniesienia

Dokładność modelu odniesienia została porównana z modelem Keras,
ponieważ symulacja modelu sprzętowego zajmuje bardzo dużo czasu, co
utrudnia symulację rozpoznawania wielu obrazów.

## Stworzenie akceleratora sprzętowego (jedna jednostka MAC)

Został stworzony akcelerator, zawierający jedną jednostkę MAC
(mnożąco-akumulującą). Powstały akcelerator został porównany z innymi
implementacjami modelu.

# Wyniki

## Porównanie działania modeli z wykorzystaniem akceleratora

Poniższe zrzuty ekranu przedstawiają wynik działania testbencha
porównującego wynik przetworzenia tego samego obrazu wejściowego dla
akceleratora sprzętowego (int_8/int_4), golden modelu (int_8/int_4),
kerasa (float), oczekiwanego wyniku oraz wyniku sprawdzenia tożsamosci
wag dla golden modelu i akceleratora. W każdym przypadku policzenie
modeli zajęło 2 053 900 cykli zegara.

<figure data-latex-placement="H">
<img src="images/wyniki_int8.png" style="width:90.0%" />
<figcaption>Wynik testbencha dla int_8</figcaption>
</figure>

<figure data-latex-placement="H">
<img src="images/wyniki_int4.png" style="width:90.0%" />
<figcaption>Wynik testbencha dla int_4</figcaption>
</figure>

## Testy modeli na zbiorze testowym MNIST

<figure data-latex-placement="H">
<img src="images/keras_float_test.png" style="width:90.0%" />
<figcaption>Wyniki dla modelu Keras (float)</figcaption>
</figure>

<figure data-latex-placement="H">
<div class="minipage">
<img src="images/keras_int8_test.png" style="width:90.0%" />
</div>
<div class="minipage">
<img src="images/keras_int_4_test.png" style="width:90.0%" />
</div>
<figcaption>Wyniki dla modelu Keras skwantowanego do int_4</figcaption>
</figure>

## Implementacja kodu w sprzęcie

### Wykorzystane zasoby

<figure id="fig:placeholder" data-latex-placement="H">
<img src="images/wymiary_int_4.png" style="width:100.0%" />
<figcaption>Wykorzystanie zasobów dla akceleratora int_4</figcaption>
</figure>

<figure id="fig:placeholder2" data-latex-placement="H">
<img src="images/wymiary_int_8.png" style="width:100.0%" />
<figcaption>Wykorzystanie zasobów dla akceleratora int_8</figcaption>
</figure>

### Graficzny rozkład jednostek

<figure id="fig:placeholder" data-latex-placement="H">
<img src="images/implementacja_w_sprzęcie_int_4.png"
style="width:100.0%" />
<figcaption>Graficzny rozkład zasobów dla akceleratora
int_4</figcaption>
</figure>

<figure id="fig:placeholder" data-latex-placement="H">
<img src="images/implementacja_w_sprzęcie_int_8.png"
style="width:100.0%" />
<figcaption>Graficzny rozkład zasobów dla akceleratora
int_8</figcaption>
</figure>

## Test golden modelu (int_8)

Emulowanie układu FPGA na zwykłym komputerze osobistym jest bardzo
czasochłonne, dlatego korzystając z tego, że wykazaliśmy całkowitą
zgodność wyników obliczeń modelu int_8 z akceleratorem i golden modelu,
dokładność przewidywania zweryfikowaliśmy używając golden modelu,
którego test zajmuje znacznie mniej czasu.

Z uwagi na długi czas wykonywania programu obliczenia zostały wykonane
na serwerach kaggle a następnie odczytano wyniki z logów.

<figure id="fig:placeholder" data-latex-placement="H">
<img src="images/golden_model_int_8_test.png" style="width:100.0%" />
<figcaption>Wyniki dla golden modelu (int_8) - wykonane na serwerze
kaggle</figcaption>
</figure>

<figure id="fig:placeholder" data-latex-placement="H">
<img src="images/golden_model_int_4_test.png" style="width:100.0%" />
<figcaption>Wyniki dla golden modelu (int_4) - wykonane na serwerze
kaggle</figcaption>
</figure>

# Podsumowanie

Zastosowanie akceleratora skraca czas wykonaywania splotu w porówaniu do
zwykłego komputera około 10 krotnie (czas na obrazek dla komputera
$\approx 300 ms$. Ilość tatków dla jednej predyckcji na FPGA to 2053900,
co przy zegarze $100MHz$ trwa około 20,5ms).

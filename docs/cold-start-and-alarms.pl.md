# Zimny start, alarmy i długość anomalii

## Co się zmieniło od poprzedniego etapu

W poprzednim etapie porównaliśmy wszystkie metody na 22 serwerach SMD, a LSTM i GRU były trenowane na całej części treningowej każdego serwera. W tym etapie stawiamy cztery kolejne pytania. Ile historii potrzebują LSTM i GRU, żeby dorównać wstępnie wytrenowanym modelom, które nie potrzebują jej wcale? Jak zachowują się metody z progiem alarmowym ustalonym bez etykiet? Czy różnią się na krótkich i długich anomaliach? Czy wynik wstępnie wytrenowanych modeli zmienia się, gdy prognozują jedną minutę do przodu, tak jak LSTM, zamiast dziesięciu? Przy pierwszym pytaniu dodaliśmy też jeszcze jedną prostą metodę, odległość od normy.

## Odległość od normy

Po skalowaniu każda wartość metryki mówi, o ile odchyleń standardowych leży od średniej tej metryki w części treningowej. Odległość od normy dla minuty to średnia z kwadratów jej 38 przeskalowanych wartości. Wynosi 0 dla minuty, która wygląda dokładnie jak przeciętna minuta treningowa, i rośnie, im dalej któraś metryka odchodzi od swojego zwykłego poziomu, a podnoszenie do kwadratu sprawia, że duże odchylenia ważą dużo więcej niż małe. Metoda nie wymaga trenowania. Porządkuje minuty tak samo jak prosta metoda L2-norma z pracy Sarfraza i in. (ICML 2024), która mierzy wielkość wektora wszystkich przeskalowanych metryk w każdej minucie.

Dodaliśmy ją, bo LSTM, która nie była w ogóle trenowana i miała losowe wagi, osiągnęła prawie takie samo średnie VUS-PR jak wytrenowana, 0,445 wobec 0,448 na 22 serwerach, i tak samo jest z GRU. Niewytrenowana sieć przewiduje dla każdej minuty prawie tę samą wartość, bliską 0, a po skalowaniu 0 to średnia części treningowej. Jej błąd predykcji mierzy wtedy tylko, jak daleko minuta jest od tej średniej, czyli to, co odległość od normy liczy bezpośrednio.

Odległość od normy osiąga średnie VUS-PR 0,444, między LSTM i GRU (0,448) a wariancją w oknie (0,418), i jest najlepszą metodą na 4 serwerach. Na jednym serwerze różni się od LSTM średnio o 0,017, a korelacja ich wyników na 22 serwerach wynosi 0,993 (0,990 dla GRU). Ich alarmy i wyniki na krótkich i długich anomaliach, podane niżej, też są prawie takie same. Na SMD ocena LSTM i GRU zachowuje się więc jak miara tego, jak daleko minuta jest od średniej części treningowej, a to, czego sieć się uczy, niewiele do niej dodaje.

## Zimny start

Nowy serwer ma tylko swoje pierwsze minuty danych. LSTM i GRU trenujemy ponownie tylko na pierwszych 250, 500, 1 000 i 2 000 minutach każdego serwera, czyli około 4, 8, 17 i 33 godzinach, oraz na całej części treningowej, a każdą wersję testujemy na tej samej części testowej. Żeby porównywać to samo z tym samym, wyniki poniżej obejmują 13 serwerów, których część treningowa ma co najmniej 2 000 minut.

Każda metoda potrzebuje też średniej i odchylenia standardowego każdej metryki do skalowania, a nowy serwer zna je tylko ze swoich pierwszych minut. Dlatego uruchomiliśmy dwa warianty. W pierwszym skalowanie też pochodzi tylko z pierwszych minut, tak jak byłoby dla prawdziwego nowego serwera. W drugim pochodzi z całej części treningowej, więc skraca się tylko zbiór, na którym uczą się sieci. Drugi wariant nie jest realistyczny, ale oddziela wpływ trenowania od wpływu skalowania.

![Zimny start](figures/coldstart.png)

Skalowanie tylko z pierwszych minut (średnie VUS-PR, 13 serwerów):

| Metoda | 250 | 500 | 1 000 | 2 000 | Cała |
|---|---|---|---|---|---|
| LSTM | 0,374 | 0,380 | 0,431 | 0,459 | 0,479 |
| GRU | 0,374 | 0,381 | 0,432 | 0,458 | 0,478 |
| Odległość od normy | 0,374 | 0,379 | 0,434 | 0,458 | 0,476 |
| Wariancja w oknie | 0,437 | 0,433 | 0,473 | 0,468 | 0,474 |
| TiRex-2 | 0,376 | 0,378 | 0,422 | 0,391 | 0,379 |
| Toto 2.0 | 0,361 | 0,355 | 0,399 | 0,377 | 0,365 |

W realistycznym wariancie LSTM i GRU są na równi z TiRex-2 przy 250 i 500 minutach, nieco lepsze przy 1 000 i wyraźnie lepsze od 2 000 minut, więc wyprzedzają go po około 17 do 33 godzinach historii. Odległość od normy idzie za nimi w każdym punkcie, a Toto 2.0 jest nieco poniżej TiRex-2. Niskie wartości LSTM, GRU i odległości od normy na początku wynikają ze skalowania. W pierwszych godzinach niektóre metryki prawie się nie ruszają, więc ich odchylenie standardowe jest bardzo małe, a w części testowej ich przeskalowane wartości stają się bardzo duże, na jednym serwerze do około 234 000 odchyleń standardowych. Te kilka metryk decyduje wtedy o ich ocenie, a TiRex-2 i Toto 2.0 osiągają mniej więcej tyle samo co przy całej części treningowej.

Przy skalowaniu z całej części treningowej, pokazanym na prawej połowie wykresu, zmieniają się tylko LSTM i GRU, i to bardzo niewiele. LSTM trenowana na 250 minutach osiąga 0,477, na całej części treningowej 0,479, a bez żadnego trenowania 0,476. GRU zachowuje się tak samo. Obie nadal uzyskują wyższy wynik niż TiRex-2 i Toto 2.0 na 11 z 13 serwerów przy każdej długości historii. Nowemu serwerowi brakuje więc nie danych do trenowania sieci, ale wiedzy o zwykłym poziomie i rozrzucie każdej metryki.

## Próg alarmowy i fałszywe alarmy

Próg metody na danym serwerze to poziom, który przekracza tylko 1% jej ocen na ostatnich 20% części treningowej, więc nie używamy żadnych etykiet. Każda minuta testowa powyżej progu to alarm, a minuty alarmowe następujące po sobie tworzą jedno zdarzenie alarmowe. Anomalię uznajemy za wykrytą, jeśli co najmniej jedna jej minuta jest w alarmie. Metoda, która jest w alarmie cały czas, wykrywa każdą anomalię, więc podajemy też udział czasu testowego w alarmie i udział minut alarmowych, które są anomalne (precyzja). Części testowe 22 serwerów zawierają 194 anomalie.

| Metoda | Czas w alarmie | Wykryte anomalie | Fałszywe zdarzenia na dobę | Precyzja |
|---|---|---|---|---|
| LSTM | 40,2% | 99,0% | 30,4 | 16,4% |
| GRU | 39,3% | 99,0% | 32,0 | 16,8% |
| Odległość od normy | 39,0% | 99,5% | 25,7 | 16,4% |
| Wariancja w oknie | 25,3% | 94,3% | 3,6 | 19,3% |
| TiRex-2 | 4,6% | 97,9% | 27,1 | 31,2% |
| Toto 2.0 | 4,5% | 97,4% | 28,6 | 31,7% |
| Last-3 | 4,7% | 96,4% | 22,8 | 34,0% |
| Isolation Forest | 16,4% | 51,3% | 15,0 | 20,1% |

LSTM, GRU i odległość od normy porównują każdą minutę z poziomem części treningowej. Serwery powoli od tego poziomu odchodzą, więc te metody są w alarmie przez około 40% czasu, na 10 z 22 serwerów przez ponad połowę czasu, a tylko 16% ich minut alarmowych jest anomalnych. TiRex-2, Toto 2.0 i Last-3 porównują minutę z niedawną przeszłością, modele wstępnie wytrenowane z ostatnimi 512 minutami, a Last-3 z ostatnimi trzema. Są w alarmie tylko przez około 5% czasu, ale ich alarmy są krótkie i częste, więc nadal dają ponad 20 fałszywych zdarzeń alarmowych na dobę. Wariancja w oknie daje najmniej fałszywych zdarzeń, 3,6 na dobę, ale jest w alarmie przez jedną czwartą czasu. Przy tak prostym progu każda metoda albo daje dziesiątki fałszywych zdarzeń alarmowych na dobę, albo pozostaje w alarmie przez dużą część czasu.

## Krótkie i długie anomalie

194 anomalie podzieliliśmy na 61 krótkich (do 10 minut), 63 średnie (od 11 do 60 minut) i 70 długich (ponad 60 minut). Dla każdej anomalii mierzymy prawdopodobieństwo, że losowa minuta anomalii ma wyższą ocenę niż losowa normalna minuta tego samego serwera. 1 oznacza zawsze, 0,5 oznacza nie lepiej niż przypadek, a próg nie jest potrzebny.

| Metoda | Krótkie | Średnie | Długie |
|---|---|---|---|
| LSTM | 0,738 | 0,757 | 0,809 |
| GRU | 0,743 | 0,758 | 0,806 |
| Odległość od normy | 0,728 | 0,761 | 0,802 |
| Wariancja w oknie | 0,847 | 0,843 | 0,866 |
| TiRex-2 | 0,829 | 0,806 | 0,797 |
| Toto 2.0 | 0,826 | 0,799 | 0,790 |
| Last-3 | 0,929 | 0,793 | 0,768 |
| Isolation Forest | 0,570 | 0,767 | 0,795 |

Metody, które porównują minutę z niedawną przeszłością, Last-3, TiRex-2 i Toto 2.0, dużo lepiej oddzielają krótkie anomalie niż LSTM, GRU i odległość od normy, które tylko nieco lepiej radzą sobie z długimi. Żeby sprawdzić, czy TiRex-2 przyzwyczaja się do anomalii, która trwa, porównaliśmy też pierwszą i drugą połowę długich anomalii: średnio druga połowa wyróżnia się tak samo jak pierwsza. Wariancja w oknie dobrze radzi sobie z każdą długością.

## Dwa serwery z bliska

Każdy wykres pokazuje część testową jednego serwera: na górze trzy metryki, które najbardziej zmieniają się w czasie anomalii, pod nimi oceny metod w skali logarytmicznej, z progiem z poprzedniej sekcji jako linią przerywaną i zacieniowanymi oznaczonymi anomaliami.

![Serwer 071](figures/server_071.png)

Na serwerze 071 TiRex-2 uzyskał 0,65, a LSTM 0,39. Anomalie są tu krótkimi skokami. TiRex-2 i wariancja gwałtownie w nich rosną i są powyżej progu tylko przez 1% i 2% czasu. Ocena LSTM powoli rośnie w trakcie części testowej i jest powyżej progu przez 56% czasu, bo serwer oddala się od swojego poziomu treningowego.

![Serwer 065](figures/server_065.png)

Na serwerze 065 TiRex-2 uzyskał 0,23, a LSTM 0,73. Główna anomalia jest długa: dwie metryki skaczą na nowy poziom i pozostają na nim prawie przez dobę. Ocena LSTM pozostaje wysoka przez całą anomalię. TiRex-2 reaguje tylko na jej początek, bo kilka minut później nowy poziom jest już w 512 minutach, na które patrzy model, i prognozuje ten poziom. LSTM płaci za to alarmami poza anomaliami, na tym serwerze to 80% jej minut alarmowych. GRU wygląda prawie tak samo jak LSTM, a Toto 2.0 prawie tak samo jak TiRex-2. Średnio TiRex-2 nie przyzwyczaja się do długich anomalii, więc serwer 065 pokazuje, co może się zdarzyć, a nie to, co zdarza się zwykle.

## Ten sam horyzont prognozy

TiRex-2 i Toto 2.0 prognozowały 10 minut do przodu, a LSTM i GRU jedną minutę, więc porównanie mogło faworyzować trenowane modele. Uruchomiliśmy oba wstępnie wytrenowane modele ponownie z prognozą na jedną minutę.

| Metoda | Prognoza | Średnie VUS-PR | Krótkie | Długie | Czas w alarmie |
|---|---|---|---|---|---|
| TiRex-2 | 10 minut | 0,360 | 0,829 | 0,797 | 4,6% |
| TiRex-2 | 1 minuta | 0,318 | 0,875 | 0,779 | 4,2% |
| Toto 2.0 | 10 minut | 0,352 | 0,826 | 0,790 | 4,5% |
| Toto 2.0 | 1 minuta | 0,310 | 0,861 | 0,772 | 3,8% |

Oba modele wypadły gorzej, a nie lepiej, i poprawiły się tylko na jednym lub dwóch serwerach. Prognoza na następną minutę prawdopodobnie trzyma się bliżej kilku ostatnich wartości, więc krótkie anomalie wyróżniają się bardziej, a długie mniej. Ich dystans do trenowanych modeli nie wynika więc z dłuższej prognozy.

## Czy SMD było w danych do wstępnego trenowania?

Gdyby wstępnie wytrenowany model widział SMD, jego wyniki na SMD byłyby zbyt optymistyczne. TiRex-2 jest wstępnie trenowany na kolekcji Chronos (Ansari i in., 2024), archiwum LOTSA (Woo i in., 2024), części GIFT-Eval do wstępnego trenowania (Aksu i in., 2024) i szeregach syntetycznych, zgodnie z listą w artykule o TiRex-2 (NX-AI, 2026). Żadne z tych źródeł nie zawiera SMD ani pokrewnych benchmarków PSM, MSL i SMAP. Zawierają za to trzy zbiory z chmury, Azure, Borg i Alibaba, więc metryki serwerów prawdopodobnie nie są dla TiRex-2 całkiem nowe.

Toto 2.0 jest wstępnie trenowane tylko na wewnętrznych metrykach obserwowalności firmy Datadog i szeregach syntetycznych, bez danych publicznych (Khwaja i in., 2026). Raport mówi to o modelach bazowych ogólnie i nie wymienia osobno użytego przez nas modelu 313M. Toto 2.0 także więc nie widziało SMD, ale prawie połowę jego danych do wstępnego trenowania stanowią metryki serwerów. Mimo to nie radzi sobie na SMD lepiej niż TiRex-2, więc takie wstępne trenowanie nie dało mu tu przewagi.

## Porównanie z wcześniejszymi pracami

| Praca | Co ustalili | Co widzimy my |
|---|---|---|
| Sarfraz i in. (ICML 2024) | Proste metody bazowe, w tym L2-norma, są na poziomie głębokich modeli, także na SMD | To samo: odległość od normy, która porządkuje minuty jak L2-norma, jest prawie równa LSTM i GRU |
| Audibert i in. (Pattern Recognition 2022) | Na 16 metodach i 5 zbiorach danych głębokie sieci nie są lepsze od metod klasycznych | To samo: sieci niewiele dodają do prostego wzoru |
| Liu i Paparrizos (TSB-AD, NeurIPS 2024) | Proste metody statystyczne często wygrywają z sieciami neuronowymi, a wstępnie wytrenowane modele dobrze radzą sobie z anomaliami punktowymi | To samo: TiRex-2 i Toto 2.0 lepiej oddzielają krótkie anomalie niż LSTM i GRU |
| Zhu i in. (ICLR 2026) | Wstępnie wytrenowane modele nie są lepsze od prostych metod | To samo, także przy zimnym starcie i z prognozą na jedną minutę |

Te prace porównują metody głównie po końcowych wynikach. Nasze badanie różni się od nich w czterech punktach. Wyjaśnia, dlaczego na SMD prowadzą trenowane modele: niewytrenowana sieć i odległość od normy dają ten sam wynik, więc przewaga bierze się z porównywania każdej minuty z poziomem treningowym, a nie z uczenia się. Sprawdza wstępnie wytrenowane modele z 2026 roku przy zimnym starcie, gdzie brak potrzeby trenowania powinien im pomóc najbardziej, i pokazuje, że nowemu serwerowi brakuje znajomości zwykłego poziomu metryk, a nie danych do trenowania. Ocenia metody z progiem ustalonym bez etykiet, a nie tylko przy najlepszym progu wybranym na części testowej. Sprawdza dwa możliwe zniekształcenia porównania, dłuższą prognozę modeli wstępnie wytrenowanych i obecność SMD w ich danych do wstępnego trenowania, i nie znajduje żadnego z nich.

## Wnioski

1. Na SMD LSTM i GRU działają jak odległość od normy. Bez żadnego trenowania osiągają 0,445, po trenowaniu 0,448. Ich przewaga nad wstępnie wytrenowanymi modelami bierze się z porównywania każdej minuty z poziomem części treningowej, a nie z tego, czego uczą się sieci.
2. Nowemu serwerowi bardziej niż danych do trenowania potrzebna jest wiedza o zwykłym poziomie i rozrzucie jego metryk. Przy realistycznym skalowaniu LSTM i GRU są na początku na równi z TiRex-2 i wyprzedzają go po 17 do 33 godzinach historii. Gdy skalowanie jest znane z góry, wystarcza 250 minut trenowania albo nawet żadne.
3. Metody dzielą się na dwie grupy. Te, które porównują minutę z częścią treningową (LSTM, GRU, odległość od normy), nieco lepiej oddzielają długie anomalie, ale reagują na powolny dryf serwera i są w alarmie przez około 40% czasu. Te, które porównują ją z niedawną przeszłością (TiRex-2, Toto 2.0, Last-3), lepiej oddzielają krótkie anomalie i są w alarmie przez około 5% czasu, ale przy długim przejściu na nowy poziom mogą przestać reagować, jak na serwerze 065.
4. Przy progu ustalonym bez etykiet każda metoda albo daje dziesiątki fałszywych zdarzeń alarmowych na dobę, albo pozostaje w alarmie przez dużą część czasu.
5. Prognoza na jedną minutę pogorszyła oba wstępnie wytrenowane modele, więc ich dystans do LSTM i GRU nie wynika z dłuższej prognozy.
6. Żaden z wstępnie wytrenowanych modeli nie widział SMD podczas wstępnego trenowania. Toto 2.0 widziało znacznie więcej metryk serwerowych niż TiRex-2, a mimo to pozostało nieco poniżej niego.

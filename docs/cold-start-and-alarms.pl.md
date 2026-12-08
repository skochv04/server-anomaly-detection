# Zimny start, alarmy i długość anomalii

## Co się zmieniło od poprzedniego etapu

W poprzednim etapie porównaliśmy wszystkie metody na 22 serwerach SMD, a LSTM i GRU były trenowane na całej części treningowej każdego serwera. W tym etapie stawiamy cztery kolejne pytania. Ile historii potrzebują LSTM i GRU, żeby dorównać wstępnie wytrenowanym modelom, które nie potrzebują jej wcale? Jak zachowują się metody z progiem alarmowym ustalonym bez etykiet? Czy różnią się na krótkich i długich anomaliach? Czy wynik wstępnie wytrenowanych modeli zmienia się, gdy prognozują jedną minutę do przodu, tak jak LSTM, zamiast dziesięciu? Przy pierwszym pytaniu dodaliśmy też jeszcze jedną prostą metodę, odległość od normy.

## Odległość od normy

Po skalowaniu każda wartość metryki mówi, o ile odchyleń standardowych leży od średniej tej metryki w części treningowej. Wartość 0 to dokładnie średnia, a wartość 6 to sześć odchyleń standardowych powyżej niej. Odległość od normy dla minuty to średnia z kwadratów jej 38 przeskalowanych wartości. Wynosi 0 dla minuty, która wygląda dokładnie jak przeciętna minuta treningowa, i rośnie, im dalej któraś metryka odchodzi od swojego zwykłego poziomu. Podnoszenie do kwadratu sprawia, że duże odchylenia ważą dużo więcej niż małe. Metoda nie wymaga trenowania, potrzebuje tylko średniej i odchylenia standardowego każdej metryki. Porządkuje minuty tak samo jak prosta metoda L2-norma z pracy Sarfraza i in. (ICML 2024), która mierzy wielkość wektora wszystkich przeskalowanych metryk w każdej minucie.

Dodaliśmy ją z powodu eksperymentu z zimnym startem. LSTM, która nie była w ogóle trenowana i miała losowe wagi, osiągnęła prawie takie samo średnie VUS-PR jak wytrenowana, 0,445 wobec 0,448 na 22 serwerach. Niewytrenowana sieć przewiduje dla każdej minuty prawie tę samą wartość, bliską 0, a po skalowaniu 0 to średnia części treningowej. Jej błąd predykcji mierzy wtedy tylko, jak daleko minuta jest od tej średniej. Odległość od normy liczy to samo bezpośrednio, bez sieci.

| Metoda | Średnie VUS-PR | Mediana VUS-PR | Najlepsza na | Średnie miejsce | Średnie F1 |
|---|---|---|---|---|---|
| LSTM (3 ziarna) | 0,448 | 0,402 | 2 | 3,68 | 0,505 |
| GRU (3 ziarna) | 0,448 | 0,398 | 2 | 3,98 | 0,507 |
| Odległość od normy | 0,444 | 0,375 | 4 | 3,84 | 0,502 |
| Wariancja w oknie | 0,418 | 0,398 | 8 | 3,36 | 0,482 |
| TiRex-2 | 0,360 | 0,280 | 0 | 5,18 | 0,386 |
| Toto 2.0 | 0,352 | 0,254 | 0 | 5,55 | 0,379 |
| Last-3 | 0,343 | 0,260 | 3 | 5,09 | 0,393 |
| Isolation Forest (5 ziaren) | 0,298 | 0,260 | 3 | 5,32 | 0,453 |

VUS-PR i F1 liczymy tak jak w poprzednim etapie. Średnie miejsce jest teraz liczone wśród ośmiu metod (1 to najlepsze, 8 najgorsze), a niektóre serwery, na których wcześniej najlepsza była LSTM lub GRU, przypadają teraz odległości od normy.

Na jednym serwerze LSTM i odległość od normy różnią się średnio o 0,017 i najwyżej o 0,085, a korelacja ich wyników na 22 serwerach wynosi 0,993. Ich alarmy i wyniki na krótkich i długich anomaliach, podane niżej, też są prawie takie same. Na SMD ocena LSTM zachowuje się więc jak miara tego, jak daleko minuta jest od średniej części treningowej, a to, czego sieć się uczy, niewiele do niej dodaje. GRU pokazuje to samo: bez trenowania uzyskało 0,445, po trenowaniu 0,448, a GRU i odległość od normy różnią się na jednym serwerze średnio o 0,020 i najwyżej o 0,092, przy korelacji 0,990.

TiRex-2 uzyskał wyższy wynik niż odległość od normy na 7 serwerach: 058, 064, 067, 068, 071, 077 i 078.

## Zimny start

Nowy serwer ma tylko swoje pierwsze minuty danych. LSTM trenujemy ponownie tylko na pierwszych 250, 500, 1 000 i 2 000 minutach każdego serwera, czyli około 4, 8, 17 i 33 godzinach, oraz na całej części treningowej, z trzema ziarnami, a każdą wersję testujemy na tej samej części testowej. Historię podajemy w minutach, a nie w procentach, bo części treningowe są krótkie. Daną długość historii stosujemy tylko na serwerach, których część treningowa jest co najmniej tak długa: na wszystkich 22 serwerach dla 250 i 500 minut, na 18 dla 1 000 i na 13 dla 2 000. Żeby porównywać to samo z tym samym, tabele i wykres poniżej obejmują tylko 13 serwerów, które mają każdą długość historii.

W TSB-AD ostatnie 20% danych treningowych jest odkładane, żeby zdecydować, kiedy zatrzymać trening. Przy 250 lub 500 minutach ta część jest krótsza niż 100 minut, na które patrzy LSTM, więc nie da się z niej zbudować żadnego przykładu i trening kończy się po kilku epokach. Dlatego pozwalamy, żeby odłożone przykłady brały swój 100-minutowy kontekst z minut wcześniejszych, a minuty, które przewidują, zostają w ostatnich 20%. Przy całej części treningowej wyniki zgadzają się z główną tabelą z dokładnością do 0,004.

Każda metoda potrzebuje też średniej i odchylenia standardowego każdej metryki do skalowania, a nowy serwer zna je tylko ze swoich pierwszych minut. Dlatego uruchomiliśmy dwa warianty. W pierwszym skalowanie też pochodzi tylko z pierwszych minut, tak jak byłoby dla prawdziwego nowego serwera. W drugim pochodzi z całej części treningowej dla każdej metody, więc skraca się tylko zbiór, na którym uczy się LSTM. Drugi wariant nie jest realistyczny, ale oddziela wpływ trenowania od wpływu skalowania. TiRex-2 i Toto 2.0 nie były uruchamiane ponownie. Ich zapisane błędy przeliczyliśmy na nowe statystyki, co jest równoważne ponownemu uruchomieniu, bo oba modele same normalizują swoje wejście.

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

W tym wariancie LSTM i TiRex-2 są na równi przy 250 i 500 minutach. Przy 1 000 minut LSTM jest nieco lepsza, 0,431 wobec 0,422, a od 2 000 minut wyraźnie lepsza, 0,459 wobec 0,391. LSTM uzyskała wyższy wynik niż TiRex-2 na 7 z 13 serwerów przy 250 minutach, na 6 przy 500, 7 przy 1 000, 9 przy 2 000 i 11 przy całej części treningowej. LSTM dogania więc TiRex-2 po około 1 000 do 2 000 minut, czyli po 17 do 33 godzinach historii. Odległość od normy idzie za LSTM w każdym punkcie. Wariancja w oknie wyprzedza je wszystkie przy 250 i 500 minutach.

GRU daje przy każdej długości historii prawie te same średnie co LSTM, różniące się najwyżej o 0,001. Toto 2.0 jest przy każdej długości historii nieco poniżej TiRex-2 i uzyskało wyższy wynik niż on tylko na 3 do 5 z 13 serwerów. GRU uzyskało wyższy wynik niż Toto 2.0 na 7 z 13 serwerów przy 250 minutach, na 7 przy 500, 8 przy 1 000, 9 przy 2 000 i 11 przy całej części treningowej, prawie tyle samo co wobec TiRex-2.

Niskie wartości na początku wynikają ze skalowania. W pierwszych godzinach niektóre metryki prawie się nie ruszają, więc ich odchylenie standardowe jest bardzo małe. W części testowej ich przeskalowane wartości stają się wtedy bardzo duże, na jednym serwerze do około 234 000 odchyleń standardowych, i te kilka metryk decyduje o ocenie każdej metody. Przy 250 minutach trzy ziarna LSTM dały dokładnie to samo VUS-PR na 8 z 22 serwerów, bo przy takich wartościach sieć nie miała już znaczenia. Sam TiRex-2 nie potrzebuje historii, ale jego ocena jest średnią po metrykach przeskalowanych w ten sam sposób, więc też się zmienia.

Skalowanie z całej części treningowej (średnie VUS-PR, 13 serwerów):

| Metoda | Bez trenowania | 250 | 500 | 1 000 | 2 000 | Cała |
|---|---|---|---|---|---|---|
| LSTM | 0,476 | 0,477 | 0,481 | 0,474 | 0,486 | 0,479 |
| GRU | 0,477 | 0,478 | 0,483 | 0,482 | 0,487 | 0,478 |
| Odległość od normy | 0,476 | 0,476 | 0,476 | 0,476 | 0,476 | 0,476 |
| Wariancja w oknie | 0,474 | 0,474 | 0,474 | 0,474 | 0,474 | 0,474 |
| TiRex-2 | 0,379 | 0,379 | 0,379 | 0,379 | 0,379 | 0,379 |
| Toto 2.0 | 0,365 | 0,365 | 0,365 | 0,365 | 0,365 | 0,365 |

Tutaj zmienia się tylko LSTM i to bardzo niewiele. LSTM trenowana na 250 minutach jest tak samo dobra jak trenowana na całej części treningowej, 0,477 wobec 0,479, a niewytrenowana LSTM osiąga 0,476. LSTM trenowana na 250 minutach przechodziła średnio 49 epok, więc wynik nie bierze się z treningu zatrzymanego za wcześnie. LSTM uzyskała wyższy wynik niż TiRex-2 na 11 z 13 serwerów przy każdej długości historii. Nowemu serwerowi brakuje więc nie danych do trenowania sieci, ale wiedzy o zwykłym poziomie i rozrzucie każdej metryki.

GRU zachowuje się tak samo: 0,477 bez trenowania, 0,478 po 250 minutach i 0,478 przy całej części treningowej, średnio 49 epok przy 250 minutach. Uzyskało wyższy wynik niż TiRex-2 i niż Toto 2.0 na 11 z 13 serwerów przy każdej długości historii.

## Próg alarmowy i fałszywe alarmy

Próg metody na danym serwerze to poziom, który przekracza tylko 1% jej ocen na ostatnich 20% części treningowej. LSTM nie jest trenowana na tej części, używa jej tylko do decyzji, kiedy przerwać trening. Nie używamy żadnych etykiet. Każda minuta testowa powyżej progu to alarm, a minuty alarmowe następujące po sobie tworzą jedno zdarzenie alarmowe. Anomalię uznajemy za wykrytą, jeśli co najmniej jedna jej minuta jest w alarmie, a zdarzenie alarmowe za trafne, jeśli nakłada się na anomalię. Metoda, która jest w alarmie cały czas, wykrywa każdą anomalię, więc podajemy też udział czasu testowego w alarmie oraz, minuta po minucie, jaki udział minut alarmowych jest anomalny (precyzja) i jaki udział minut anomalnych jest w alarmie (czułość). Części testowe 22 serwerów zawierają 194 anomalie.

| Metoda | Czas w alarmie | Wykryte anomalie | Trafne zdarzenia alarmowe | Fałszywe zdarzenia na dobę | Precyzja minutowa | Czułość minutowa |
|---|---|---|---|---|---|---|
| LSTM | 40,2% | 99,0% | 7,8% | 30,4 | 16,4% | 69,4% |
| GRU | 39,3% | 99,0% | 7,4% | 32,0 | 16,8% | 68,7% |
| Odległość od normy | 39,0% | 99,5% | 9,7% | 25,7 | 16,4% | 69,3% |
| Wariancja w oknie | 25,3% | 94,3% | 15,5% | 3,6 | 19,3% | 80,7% |
| TiRex-2 | 4,6% | 97,9% | 14,6% | 27,1 | 31,2% | 39,9% |
| Toto 2.0 | 4,5% | 97,4% | 14,5% | 28,6 | 31,7% | 39,9% |
| Last-3 | 4,7% | 96,4% | 13,6% | 22,8 | 34,0% | 40,7% |
| Isolation Forest | 16,4% | 51,3% | 7,1% | 15,0 | 20,1% | 54,0% |

LSTM i odległość od normy są w alarmie przez około 40% czasu, a na 10 z 22 serwerów przez ponad połowę czasu. Obie porównują każdą minutę z poziomem części treningowej, a serwery powoli od tego poziomu odchodzą, więc w części testowej ich oceny są często wyższe niż cokolwiek, co pojawiło się pod koniec części treningowej. Wykrywają prawie każdą anomalię, ale tylko 16% ich minut alarmowych jest anomalnych. TiRex-2 i Last-3 porównują minutę z minutami tuż przed nią. Są w alarmie tylko przez około 5% czasu, a mniej więcej jedna trzecia ich minut alarmowych jest anomalna, ale ich alarmy są krótkie i częste, więc nadal dają ponad 20 fałszywych zdarzeń alarmowych na dobę. Wariancja w oknie daje najmniej fałszywych zdarzeń, 3,6 na dobę, ale jej zdarzenia są długie i razem zajmują jedną czwartą czasu testowego. GRU zachowuje się jak LSTM: jest w alarmie przez 39,3% czasu, także na 10 z 22 serwerów przez ponad połowę czasu, a 16,8% jego minut alarmowych jest anomalnych. Toto 2.0 zachowuje się jak TiRex-2: 4,5% czasu w alarmie, 31,7% minut alarmowych anomalnych i 28,6 fałszywego zdarzenia alarmowego na dobę. Przy tak prostym progu każda metoda albo daje dziesiątki fałszywych zdarzeń alarmowych na dobę, albo pozostaje w alarmie przez dużą część czasu.

## Krótkie i długie anomalie

194 anomalie podzieliliśmy według długości na 61 krótkich (do 10 minut), 63 średnie (od 11 do 60 minut) i 70 długich (ponad 60 minut). Dla każdej anomalii mierzymy, jak bardzo jej minuty wyróżniają się na tle normalnych minut testowych tego samego serwera: prawdopodobieństwo, że losowa minuta anomalii ma wyższą ocenę niż losowa normalna minuta. 1 oznacza zawsze, 0,5 oznacza nie lepiej niż przypadek. Próg nie jest potrzebny. Dla długich anomalii porównujemy też pierwszą i drugą połowę, żeby sprawdzić, czy metoda przyzwyczaja się do anomalii, która trwa.

| Metoda | Krótkie | Średnie | Długie | Długie, pierwsza połowa | Długie, druga połowa |
|---|---|---|---|---|---|
| LSTM | 0,738 | 0,757 | 0,809 | 0,808 | 0,810 |
| GRU | 0,743 | 0,758 | 0,806 | 0,805 | 0,807 |
| Odległość od normy | 0,728 | 0,761 | 0,802 | 0,800 | 0,805 |
| Wariancja w oknie | 0,847 | 0,843 | 0,866 | 0,851 | 0,881 |
| TiRex-2 | 0,829 | 0,806 | 0,797 | 0,793 | 0,801 |
| Toto 2.0 | 0,826 | 0,799 | 0,790 | 0,791 | 0,789 |
| Last-3 | 0,929 | 0,793 | 0,768 | 0,771 | 0,766 |
| Isolation Forest | 0,570 | 0,767 | 0,795 | 0,793 | 0,797 |

Last-3 i TiRex-2, które porównują minutę z minutami tuż przed nią, dużo lepiej oddzielają krótkie anomalie niż LSTM i odległość od normy, 0,929 i 0,829 wobec 0,738 i 0,728. LSTM i odległość od normy radzą sobie lepiej z długimi anomaliami niż z krótkimi. Średnio TiRex-2 nie przyzwyczaja się do długich anomalii: ich druga połowa wyróżnia się co najmniej tak samo jak pierwsza. Wariancja w oknie dobrze radzi sobie z każdą długością, a Isolation Forest prawie nie odróżnia krótkich anomalii od normalnych minut. GRU daje prawie te same wartości co LSTM, a Toto 2.0 prawie te same co TiRex-2: 0,826 na krótkich anomaliach wobec 0,790 na długich i te same wartości w pierwszej i drugiej połowie długich anomalii, 0,791 i 0,789.

## Dwa serwery z bliska

Każdy wykres pokazuje część testową jednego serwera. Trzy górne panele to metryki, które najbardziej zmieniają się w czasie anomalii, w odchyleniach standardowych od średniej treningowej. Pod nimi są oceny metod (dla LSTM i GRU pierwsze ziarno) w skali logarytmicznej, w której każdy kolejny krok jest wielokrotnie większy od poprzedniego. Linia przerywana to próg z poprzedniej sekcji, a zacieniowane są oznaczone anomalie.

![Serwer 071](figures/server_071.png)

Na serwerze 071 TiRex-2 uzyskał 0,65, a LSTM 0,39. Anomalie są tu krótkimi skokami, na przykład około 3. i 18,6. dnia. TiRex-2 i wariancja gwałtownie w nich rosną i prawie wszędzie indziej pozostają poniżej progu, powyżej niego tylko przez 1% i 2% czasu. Ocena LSTM powoli rośnie w trakcie części testowej i od 3. dnia przez większość czasu jest powyżej progu, łącznie przez 56% czasu. Serwer oddala się od swojego poziomu treningowego, a LSTM porównuje każdą minutę z tym poziomem.

![Serwer 065](figures/server_065.png)

Na serwerze 065 TiRex-2 uzyskał 0,23, a LSTM 0,73. Główna anomalia jest długa: mniej więcej od 1,5. do 2,4. dnia dwie metryki skaczą na nowy poziom i pozostają na nim prawie przez dobę. Ocena LSTM pozostaje wysoka przez całą anomalię. TiRex-2 reaguje tylko na jej początek. Kilka minut później nowy poziom jest już w 512 minutach, na które patrzy model, więc prognozuje ten poziom, a jego błąd wraca do normy. Wariancja, która reaguje na skoki, a nie na stałe przesunięcie, też pomija większą część tej anomalii. Na tym serwerze LSTM nadal jest powyżej progu przez 51% czasu, a 80% jej minut alarmowych przypada poza anomaliami, na przykład 6. dnia, kiedy jest w alarmie przez 98% czasu bez żadnej anomalii. GRU daje prawie ten sam obraz co LSTM, 0,73 i 51% czasu powyżej progu, a Toto 2.0 prawie ten sam co TiRex-2, 0,23 i 8%, więc oba rodzaje modeli zachowują się tak samo także na tym serwerze. Średnio TiRex-2 nie przyzwyczaja się do długich anomalii, więc serwer 065 pokazuje, co może się zdarzyć, a nie to, co zdarza się zwykle.

## Ten sam horyzont prognozy

W poprzednim etapie TiRex-2 i Toto 2.0 prognozowały 10 minut do przodu, a LSTM i GRU jedną minutę. Prognoza na dalej jest trudniejsza, więc porównanie mogło faworyzować trenowane modele. Tutaj oba wstępnie wytrenowane modele uruchamiamy ponownie z prognozą na jedną minutę i krokiem jednej minuty, bez innych zmian.

| Metoda | Prognoza | Średnie VUS-PR | Mediana VUS-PR | Krótkie | Średnie | Długie | Czas w alarmie |
|---|---|---|---|---|---|---|---|
| TiRex-2 | 10 minut | 0,360 | 0,280 | 0,829 | 0,806 | 0,797 | 4,6% |
| TiRex-2 | 1 minuta | 0,318 | 0,223 | 0,875 | 0,774 | 0,779 | 4,2% |
| Toto 2.0 | 10 minut | 0,352 | 0,254 | 0,826 | 0,799 | 0,790 | 4,5% |
| Toto 2.0 | 1 minuta | 0,310 | 0,218 | 0,861 | 0,756 | 0,772 | 3,8% |

Krótkie, średnie i długie to miary z sekcji o długości anomalii, a czas w alarmie liczymy z progiem z sekcji o alarmach.

Z prognozą na jedną minutę TiRex-2 wypadł gorzej, a nie lepiej. Jego średnie VUS-PR spadło z 0,360 do 0,318, poprawił się tylko na jednym serwerze, 067, a największy spadek był na serwerze 071, o 0,147. Prognoza na następną minutę prawdopodobnie trzyma się bliżej kilku ostatnich wartości, więc model zachowuje się bardziej jak Last-3: krótkie anomalie wyróżniają się bardziej, średnie i długie mniej. Nadal uzyskał wyższy wynik niż lepsza z LSTM i GRU na tych samych sześciu serwerach co wcześniej. Prognoza na 10 minut nie stawiała więc TiRex-2 w gorszej sytuacji, a jego dystans do trenowanych modeli nie wynika z innego horyzontu. Obliczenia trwały też od 33 do 46 minut na serwer na jednej karcie V100 zamiast około 6, bo model jest wywoływany dla każdej minuty osobno.

Toto 2.0 zmieniło się tak samo. Jego średni VUS-PR spadł z 0,352 do 0,310, poprawił się tylko na dwóch serwerach, 061 i 067, a największy spadek był znowu na serwerze 071, o 0,171. Krótkie anomalie wyróżniają się bardziej, 0,861 wobec 0,826, a średnie i długie mniej. Z prognozą na jedną minutę uzyskało wyższy wynik niż lepszy z LSTM i GRU na sześciu serwerach, tych samych co TiRex-2 (064, 067, 068, 071, 077, 078), i już nie na 058. Także w przypadku Toto 2.0 prognoza na 10 minut nie była więc przyczyną jego dystansu do trenowanych modeli.

## Czy SMD było w danych do wstępnego trenowania?

Gdyby wstępnie wytrenowany model widział SMD podczas wstępnego trenowania, jego wyniki bez trenowania na SMD byłyby zbyt optymistyczne. Dlatego sprawdziliśmy źródła danych podane dla każdego modelu.

TiRex-2 jest wstępnie trenowany na zbiorze treningowym Chronos (Ansari i in., 2024), archiwum LOTSA (Woo i in., 2024), części GIFT-Eval przeznaczonej do wstępnego trenowania (Aksu i in., 2024), syntetycznych szeregach z procesów gaussowskich oraz niewielkiej domieszce syntetycznych układów chaotycznych (Gilpin, 2021), zgodnie z listą w artykule o TiRex-2 (NX-AI, 2026). Jego przykłady wielowymiarowe nie pochodzą z prawdziwych danych, tylko powstają przez łączenie szeregów jednowymiarowych. Przeszukaliśmy 174 podzbiory LOTSA, zbiory Chronos i część GIFT-Eval do wstępnego trenowania pod kątem SMD oraz pokrewnych benchmarków wykrywania anomalii PSM, MSL i SMAP i nie znaleźliśmy żadnego z nich.

TiRex-2 mógł jednak widzieć metryki serwerów innych firm. LOTSA i część GIFT-Eval do wstępnego trenowania zawierają trzy zbiory z chmury: ślady maszyn wirtualnych Azure z 2017 roku, dane klastra Borg z 2011 roku i ślad klastra Alibaba z 2018 roku. Artykuł oznacza dane Azure i Borg jako użyte dla jednego ze swoich wariantów modelu i nie podaje dokładnie, na jakich danych trenowano domyślny wariant, którego użyliśmy. TiRex-2 nie widział więc SMD, ale metryki serwerów prawdopodobnie nie są dla niego całkiem nowe.

Toto 2.0 jest opisane w raporcie technicznym (Khwaja i in., 2026). Jego modele bazowe są wstępnie trenowane tylko na dwóch źródłach: wewnętrznych metrykach obserwowalności firmy Datadog, 42,5% danych, i szeregach syntetycznych, 57,5%. Raport stwierdza, że Toto 2.0 nie widzi podczas wstępnego trenowania żadnych publicznych danych do prognozowania. Publiczne zbiory, w tym część GIFT-Eval do wstępnego trenowania i kolekcja Chronos, służą tylko do dotrenowania osobnego modelu 2.5B, którego nie używaliśmy. Strona modelu zalicza użyty przez nas model 313M do pięciu modeli bazowych. SMD, PSM, MSL i SMAP nie są w raporcie wymienione. Toto 2.0 także więc nie widziało SMD. Widziało jednak znacznie więcej metryk serwerowych niż TiRex-2: prawie połowa jego danych do wstępnego trenowania to metryki obserwowalności, próbkowane co 10 sekund, co minutę i co 5 minut lub rzadziej. Mimo to nie radzi sobie na SMD lepiej niż TiRex-2, więc wstępne trenowanie na takich danych nie dało mu tu przewagi. Raport mówi o wykluczeniu danych publicznych dla modeli bazowych ogólnie i nie wymienia osobno modelu 313M.

## Porównanie z wcześniejszymi pracami

| Praca | Co ustalili | Co widzimy my |
|---|---|---|
| Sarfraz i in. (ICML 2024) | Proste metody bazowe, w tym L2-norma, są na poziomie głębokich modeli, także na SMD | To samo: odległość od normy, która porządkuje minuty jak L2-norma, jest prawie równa LSTM i GRU |
| Audibert i in. (Pattern Recognition 2022) | Na 16 metodach i 5 zbiorach danych głębokie sieci nie są lepsze od metod klasycznych | To samo: sieci niewiele dodają do prostego wzoru |
| Liu i Paparrizos (TSB-AD, NeurIPS 2024) | Proste metody statystyczne często wygrywają z sieciami neuronowymi, a wstępnie wytrenowane modele dobrze radzą sobie z anomaliami punktowymi | To samo: TiRex-2 i Toto 2.0 lepiej oddzielają krótkie anomalie niż LSTM i GRU |
| Zhu i in. (ICLR 2026) | Wstępnie wytrenowane modele nie są lepsze od prostych metod | To samo, także przy zimnym starcie i z prognozą na jedną minutę |

Te prace porównują metody głównie po końcowych wynikach. Nasze badanie różni się od nich w czterech punktach. Wyjaśnia, dlaczego na SMD prowadzą trenowane modele: niewytrenowana sieć i odległość od normy dają ten sam wynik, więc przewaga bierze się z porównywania każdej minuty z poziomem treningowym, a nie z uczenia się. Sprawdza wstępnie wytrenowane modele z 2026 roku przy zimnym starcie, gdzie brak potrzeby trenowania powinien im pomóc najbardziej, i pokazuje, że nowemu serwerowi brakuje znajomości zwykłego poziomu metryk, a nie danych do trenowania. Ocenia metody z progiem ustalonym bez etykiet, przez czas w alarmie i fałszywe alarmy na dobę, a nie tylko przy najlepszym progu wybranym na części testowej. Sprawdza dwa inne wyjaśnienia słabszego wyniku wstępnie wytrenowanych modeli, horyzont prognozy i dane do wstępnego trenowania, i wyklucza oba.

## Wnioski

1. Na SMD LSTM i GRU działają jak odległość od normy. Bez żadnego trenowania osiągają 0,445, po trenowaniu 0,448, a ich wyniki ściśle podążają za odległością od normy, z korelacją 0,993 dla LSTM i 0,990 dla GRU. Ich przewaga nad wstępnie wytrenowanymi modelami bierze się z porównywania każdej minuty z poziomem części treningowej, a nie z tego, czego uczą się sieci.
2. Nowemu serwerowi bardziej niż danych do trenowania potrzebna jest wiedza o zwykłym poziomie i rozrzucie jego metryk. Gdy skalowanie też pochodzi z pierwszych minut, LSTM i GRU są na równi z TiRex-2 po 250 i 500 minutach i wychodzą na prowadzenie po 1 000 do 2 000 minut, czyli po 17 do 33 godzinach. Gdy skalowanie pochodzi z całej części treningowej, wystarcza 250 minut trenowania albo nawet żadne.
3. Metody dzielą się na dwie grupy. LSTM, GRU i odległość od normy porównują minutę z częścią treningową. Lepiej oddzielają długie anomalie, ale reagują na powolny dryf serwera i są w alarmie przez około 40% czasu. TiRex-2, Toto 2.0 i Last-3 porównują minutę z minutami tuż przed nią. Lepiej oddzielają krótkie anomalie i są w alarmie przez około 5% czasu, ale przy długim przejściu na nowy poziom mogą po kilku minutach przestać reagować, jak na serwerze 065.
4. Przy progu ustalonym bez etykiet na końcu części treningowej każda metoda albo daje dziesiątki fałszywych zdarzeń alarmowych na dobę, albo pozostaje w alarmie przez dużą część czasu. Wariancja w oknie daje najmniej fałszywych zdarzeń, 3,6 na dobę, ale jest w alarmie przez jedną czwartą czasu.
5. Prognoza na jedną minutę pogorszyła oba wstępnie wytrenowane modele, TiRex-2 z 0,360 do 0,318, a Toto 2.0 z 0,352 do 0,310. Ich dystans do LSTM i GRU nie wynika z dłuższej prognozy.
6. Żaden z wstępnie wytrenowanych modeli nie widział SMD podczas wstępnego trenowania, więc ich wyniki nie są przez to zawyżone. Toto 2.0 widziało znacznie więcej metryk serwerowych niż TiRex-2, a mimo to pozostało nieco poniżej niego, zarówno w głównym porównaniu, jak i przy każdej długości historii.

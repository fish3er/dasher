# AI Dasher

Aplikacja do wpisywania tekstu samym wskaźnikiem (myszą), bez klawiatury i bez klikania.
Model językowy podpowiada kolejne tokeny w drzewie sterowanym jak w Dasherze i w pasku
propozycji, a pojedyncze litery wybiera się z paska na dole.

## Wymagania

- Python 3.11 lub nowszy z tkinterem (sprawdzone na 3.14),
- karta graficzna ze sterownikiem Vulkan (wszystkie warstwy modelu idą na GPU),
- llama-cpp-python zbudowany z obsługą Vulkana oraz numpy:

```
CMAKE_ARGS="-DGGML_VULKAN=on" pip install -r requirements.txt
```

Jeśli llama-cpp-python jest już zainstalowany bez Vulkana, dodaj `--force-reinstall --no-cache-dir`.

`beam_search.py` korzysta z API `llama_memory_*` i z pola `kv_unified` w parametrach kontekstu,
więc starsze wydania llama-cpp-python nie wystarczą, mimo że `requirements.txt` dopuszcza
`>=0.3.0`. Sprawdzone na llama-cpp-python 0.3.28 i numpy 2.4.6. Przy zbyt starej wersji
aplikacja kończy się błędem „llama-cpp-python bez llama_memory_…”.

## Model

Gemma 4 E4B it w formacie GGUF, kwantyzacja Q4_K_M. Plik
`google_gemma-4-E4B-it-Q4_K_M.gguf` umieść w katalogu `models/` obok `main.py`.

## Uruchomienie

```
python3 main.py
python3 main.py --gguf sciezka/do/modelu.gguf
```

Bez `--gguf` aplikacja bierze z `models/` plik `google_gemma-4-E4B-it-Q4_K_M.gguf`.
Gdy go nie ma, bierze jedyny plik `.gguf` w tym katalogu. Jeśli w `models/` jest kilka innych
modeli albo żaden, kończy się komunikatem i trzeba podać `--gguf`.

Model ładuje się przed otwarciem okna. Pierwsze podpowiedzi przychodzą z opóźnieniem,
bo pierwsze wywołania kompilują shadery Vulkana.

## Obsługa

Okno od góry: wpisany tekst z polem czułości, pasek propozycji, pasmo z drzewem tokenów,
pasek liter.

- Pasmo: kursor na prawo od celownika przybliża widok, a pole, w które widok wjedzie, zostaje
  wybrane. Kursor na lewo od celownika oddala widok i cofa ostatni wpisany fragment. Ruch
  w górę i w dół przesuwa widok.
- Martwa strefa (okrąg wokół celownika): kursor w niej zatrzymuje widok i nic nie wybiera.
- Paski: wybór przez przytrzymanie kursora nad polem, propozycje 700 ms, litery 1050 ms.
  Postęp pokazuje pierścień. Pasek propozycji pokazuje do 5 kontynuacji na 3 tokeny do przodu.
- Czułość: pole 1–10 w prawym górnym rogu, zmienia tempo ruchu widoku.
- Przy pustym tekście pasmo jest puste: pierwszą literę wybiera się z dolnego paska.

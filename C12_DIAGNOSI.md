# C12. DSpark contro DFlash2 su NariQ 3.0 bpw

## Artefatto e compatibilita

Qwen3.8-27B-DSpark-Q4_K_M.gguf, 1104595648 byte, revisione 77843de41a67edb1c6294d641ea38fa78f9c8124. SHA-256 verificato: 02307a130d58ad478996c640753f2fe5f813f548c48e1881b7df56506ca7d545. Il file resta in spec/c2-results. [GGUF di Anbeeld](https://huggingface.co/Anbeeld/Qwen3.8-27B-DSpark-GGUF/tree/main), [checkpoint RadixArk](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark).

I due GGUF espongono tokenizer gpt2/qwen35. Le sezioni con 248320 voci del vocabolario e 247587 merge BPE hanno SHA-256 identici fra bozza e target. L'architettura del GGUF della bozza e dflash, con testa Markov DSpark e blocco di 7. La build 8f642c748 carica il modello con draft-dspark. La prova iniziale produce get_weather per Roma in gradi Celsius, con 66/144 token di bozza accettati.

## Confronto

Stessa RX 9070, stesso server HIP, contesto 114688, FA, KV Q4_0 per target e bozza, batch e microbatch 512, sei token di bozza, temperatura bozza 0,8, campionamento probabilistico e thread di batch 1. Stessi prompt e seed per ciascun protocollo. Una prova alla volta con gpu.lock. Il runner locale c2-results/c12-bench.py riusa i due script di misura passando il GGUF DSpark e il tipo draft-dspark solo per la candidata.

| g1 | DFlash2 t/s | DSpark t/s | Accettati DFlash2 | Accettati DSpark | DFlash2 ms/ciclo | DSpark ms/ciclo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat seed 42 | 64,55 | 49,17 | 273/658 | 253/764 | 54,11 | 61,17 |
| Chat seed 173 | 61,87 | 50,83 | 271/668 | 249/795 | 55,60 | 56,87 |
| 32K seed 42 | 49,04 | 50,05 | 279/618 | 285/585 | 75,83 | 78,49 |
| Media semplice t/s | 58,48 | 50,02 | | | | |

Tempo per ciclo stimato come predicted_ms / (draft_n / 6) per continuita con g1. Prefill lungo 35,56 -> 35,62 s. I contatori WDDM in questa sessione danno 11,4034 + 2,5118 GiB -> 12,1331 + 2,4877 GiB (dedicata + condivisa), circa 0,706 GiB in piu. Il confronto usa misure contemporanee e non la VRAM storica C9. Il log attribuisce la differenza soprattutto alla cache KV della bozza, 12,66 -> 630,00 MiB, e al buffer compute della bozza, 212,74 -> 466,50 MiB. DFlash2 usa la finestra a 2048 token su cinque strati, con 2304 celle riservate. DSpark usa cinque strati di attenzione piena e tutte le 114688 celle. I pesi della bozza DSpark allocano 1042,98 MiB, contro 1079,61 MiB per DFlash2.

## Tools bench

Otto seed e due richieste per seed. Valori medi per richiesta. In entrambe le prove tutte le otto richieste call producono get_weather per Roma in Celsius.

| Caso | DFlash2 t/s | DSpark t/s | Delta | Accettazione DFlash2 | Accettazione DSpark |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answer | 58,78 | 44,94 | -23,5% | 38,4% | 29,4% |
| Call | 100,91 | 68,26 | -32,4% | 79,9% | 57,3% |
| Media delle 16 richieste | 79,84 | 56,60 | -29,1% | 59,2% | 43,3% |

Tempo CPU del server 70,6 -> 80,5 s, tempo di parete 106,8 -> 130,8 s. Le sequenze generate hanno lunghezze diverse. Le medie sono per richiesta e il conteggio totale e quasi uguale (4666 -> 4650 token).

## Esito

DSpark carica e funziona sulla build HIP, ma a sei token e temperatura 0,8 perde il 14,5% su g1 e il 29,1% su tools_bench. Il solo caso g1 a 32K guadagna circa il 2,1%, con maggiore occupazione GPU e ciclo piu lungo. Esito sotto il margine richiesto del 5% in entrambe le suite e oltre il tetto VRAM. DFlash2 resta il profilo di riferimento di produzione.


I file g1 sono in c2-results/c6-g1/c12-*.json e *.log. Le richieste di tools_bench e gli output del server sono in c2-results/Codex_c12-*-tools.log e tools_bench-c12-*-tools.log.


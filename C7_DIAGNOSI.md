# C7. Lettura HIP degli embedding dalla RAM bloccata

28/11/2026. Base 83bc8b1e2, fast-forward di nariq-hip-spec e ricompilazione HIP riuscita. La modifica locale C6 era già archiviata in c2-results/c6-ordered.patch. RX 9070 gfx1201, Windows, driver 32.0.32029.2010, toolchain TheRock ROCm 10.2.0. Preflight 14,78 GiB di VRAM libera per entrambe le prove, con lock esclusivo.

## Prototipo del punto 2

Il prototipo carica dal GGUF la tabella effettiva token_embd.weight TRL2, 5120 x 248320, a offset 9794180576. I 317849600 byte (303,125 MiB) vengono letti direttamente in RAM allocata con hipHostMalloc. Sono state provate due modalità: hipHostMallocDefault, usata già da ROCm_Host, e hipHostMallocMapped. In entrambe hipHostGetDevicePointer riesce e restituisce lo stesso indirizzo virtuale del puntatore host. Il kernel HIP accede tramite quel puntatore alle tile necessarie per ogni ID. Non esegue una copia della tabella sul dispositivo.

Il test confronta ogni finestra Trellis di 16 bit con l'estrazione seriale bit per bit sulla CPU. Passano 6/6 casi per modalità: 1, 7 e 512 righe, sia sull'intera tabella sia su una sottovista di prova con righe fuori banda lasciate intatte. Le prove includono estremi del vocabolario e confini delle tile e della banda. La sottovista usa una banda contigua artificiale, con gli ID già risolti. Decodifica in FP32, Hadamard, scale e lookup della bozza sono fuori dal perimetro di questo test.

| Righe | Default, ID fissi | Default, 32 set di ID | Mapped, ID fissi | Mapped, 32 set di ID |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3,84 us | 4,00 us | 3,87 us | 3,84 us |
| 7 | 8,60 us | 8,93 us | 8,45 us | 8,61 us |
| 512 | 403,20 us | 403,18 us | 402,75 us | 403,18 us |

Mediana di nove misure da 64 lanci via eventi HIP, con ID già sul dispositivo. Il tempo include lancio, lettura delle parole codificate, estrazione della finestra e scrittura del risultato. La variante con 32 set ruota gli ID per ridurre il riuso rispetto al caso con ID fissi. La geometria Trellis raggruppa 16 righe per tile: la quantità di dati trasferita sul bus può superare la dimensione logica delle righe richieste. I tempi non stimano da soli il costo di TRELLIS_GET_ROWS completo.

In entrambe le modalità hipMemGetInfo segna 16918970368 byte liberi dopo il workspace di test, dopo l'allocazione e il caricamento della tabella, e dopo la lettura GPU. I soli hipMalloc espliciti sono gli ID e l'output del test, in totale 5308416 byte, già allocati prima della prima lettura del contatore. La prova non misura i buffer di llama-server.

## Esito e punto di arresto

La strada provata per C7 è il buffer ROCm_Host già esistente con hipHostMallocDefault, popolato solo per il tensore codificato. Il prototipo legge dal file nel buffer bloccato, senza registrare pagine del mmap. Per l'integrazione rimangono da verificare il caricamento selettivo, il riuso nella bozza, i logits FP32 identici al ripiego CPU e il confronto della VRAM dedicata e condivisa nel server. Il requisito di una sola partizione del grafo e le prestazioni g1 restano da misurare.

Punto 2 completato. Scheduler e backend di produzione invariati. Kernel di prodotto Trellis e flash attention invariati rispetto a 83bc8b1e2.

## Riproduzione locale

- Sorgente: c2-results/c7-host-read.hip. Build: c2-results/c7-build.cmd.
- Prima di eseguire, fare preflight dei processi e della VRAM e acquisire gpu.lock.
- Eseguire c2-results/c7-host-read.exe default <GGUF> 9794180576. Ripetere sostituendo default con mapped, con AMD HIP 10.2.0 del venv sul PATH della shell.
- Log: c2-results/Codex_C7_build.log, c2-results/Codex_C7_probe_build.log, c2-results/Codex_C7_host_default.log, c2-results/Codex_C7_host_mapped.log.

## Integrazione HIP RDNA4

Unito nariq-hip a 197082504 nel merge 422fe03dd. Ricompilazione HIP riuscita. Il candidato 69f04c9e9 abilita TRELLIS_GET_ROWS con GGML_TRELLIS_HIP_EMBED=1. Senza variabile e con =0 resta attivo il ripiego CPU. I file del prototipo fc14ab1a1 restano sotto c2-results e il build di produzione non li usa.

Il backend accetta ROCm_Host come input di questa sola operazione per tabella, scale e indici di banda. L'operazione non è offloadabile per euristica: se il buffer non è accessibile o la forma non è supportata, la tabella resta sulla CPU. Con mmap, il loader lascia il resto del modello sul percorso abituale e copia i 304,09 MiB della tabella e delle scale dalla mappa direttamente nel buffer host all'avvio. La bozza riusa la tabella già caricata dal modello principale. Il kernel legge le tile delle righe richieste, applica le trasformazioni in FP32 con l'ordine della CPU e conserva le righe già scritte dalle bande precedenti.

### Correttezza e costo CPU

- TRELLIS_GET_ROWS su ROCm0: 42/42 con confronto FP32 byte per byte, inclusi i sei casi TRL2 5120 x 248320, 1/7/512 righe con e senza bande. CTest test-backend-sched: 1/1, confermato sotto lock dopo una prima esecuzione del test scheduler senza lock.
- test-trellis-model: base CPU per gli embedding e candidato HIP, stesso prompt, ubatch 7, teacher forcing e 36 vettori di logits identici byte per byte. SHA-256 a79f5f3ce4d987e029c51066dd8089dd0d1896a4024f85678b404d2d0baff162.
- tools_bench, 8 richieste answer da 512 token e -tb 1: tempo CPU del processo 74,2 -> 69,2 s (-6,7%), tempo reale 87,3 -> 86,9 s. Stessi conteggi di accettazione dai log nelle 8 richieste (lo stdout li arrotonda a tre decimali).
- Primo g1 esplorativo senza GPU_RESOURCE_CACHE_SIZE=0: VRAM dedicata 13,6520 -> 13,6525 GiB, condivisa 0,4275 -> 0,6854 GiB. Dato riportato per spiegare la verifica successiva con il profilo del riferimento.

Log in spec/c2-results/Codex_C7_ops_1-bitwise.log, Codex_C7_sched_1.log, Codex_C7_logits_0.log, Codex_C7_logits_1.log e Codex_C7_tools_*.log. I primi binari locali riportavano nel metadato di versione il vecchio hash 638a9662b rimasto dalla configurazione CMake. Le build contenevano i sorgenti dopo il merge a 197082504, come attestano il registro di build e la prova dei grafi. Il pacchetto ricompilato e verificato da stage_hip_backend.ps1 espone invece 69f04c9e9.

### Suite g1 del pacchetto per OpenClaw

Stesso pacchetto 69f04c9e9 con C7 attivo e disattivo, GPU_RESOURCE_CACHE_SIZE=0, -tb 1, log -lv 4, 114688 di contesto, KV q4_0, DFlash2 a 6 token con rigetto e temperatura 0,8. Il ciclo nella tabella è predicted_ms / (draft_n / 6), calcolato dai JSON. La riga del runner che scrive "ciclo stimato" usa un divisore a 3 token e non è il dato confrontato qui.

| Caso g1 | Riferimento 197082504, ms/ciclo | Ripiego CPU, ms/ciclo | C7 GPU, ms/ciclo | Accettati/proposti, entrambi |
| --- | ---: | ---: | ---: | ---: |
| Chat 42 | 50,40 | 51,95 | 51,98 | 273/658 |
| Chat 173 | 48,30 | 50,79 | 50,50 | 271/668 |
| 32K | 51,50 | 53,82 | 53,72 | 279/618 |

Sullo stesso binario il tempo per ciclo è sostanzialmente pari. Sia il ripiego di questa sessione sia C7 sono sopra il riferimento storico. Il prefill di 32145 token è 33,62 -> 32,53 s nella coppia misurata. Velocità di generazione in t/s: 67,22 -> 67,19 / 67,73 -> 68,13 / 69,09 -> 69,23. Hash dei prompt, numero di token e conteggi di accettazione sono uguali.

| Voce | Ripiego CPU | C7 GPU |
| --- | ---: | ---: |
| Split modello, prefill/generazione | 2/2 | 1/1 |
| Split bozza, prefill/generazione | 2/2 | 1/1 |
| Buffer host di calcolo, modello iniziale | 152,02 MiB | 132,02 MiB |
| Buffer host di calcolo, bozza | 1,53 MiB | 0,28 MiB |
| Buffer device dei pesi, modello | 9339,94 MiB | 9339,94 MiB |
| Buffer device dei pesi, bozza | 1079,61 MiB | 1079,61 MiB |
| Buffer device di calcolo, modello dopo prenotazione | 294,02 MiB | 294,03 MiB |
| Picco dedicato g1 | 13,3717 GiB | 13,3722 GiB |
| Picco condiviso g1 | 0,2656 GiB | 0,5430 GiB |

La tabella resta in RAM. Windows attribuisce al processo 284,09 MiB in più di memoria GPU condivisa con C7 attivo, mentre il picco dedicato cambia di 0,51 MiB. Il budget condiviso di 0,27 GiB è superato. Il guadagno CPU è verificato, mentre il target sul tempo per ciclo rispetto a 197082504 resta aperto. C7 rimane sperimentale con attivazione esplicita. Il percorso CPU resta predefinito nel pacchetto.

Pacchetto da 332 MB creato con stage_hip_backend.ps1 in D:/Progetti/openclaw/runtime/backends/llama.cpp-nariq-hip-win-x64-69f04c9e9. La selezione del backend OpenClaw è rimasta quella configurata. Log comparativi in c2-results/Codex_C7_g1_0-stage.log, Codex_C7_g1_1-stage.log e c2-results/c6-g1/g1-hip-n6-t0.8_c7_*stage.log.

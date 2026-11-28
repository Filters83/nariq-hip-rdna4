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

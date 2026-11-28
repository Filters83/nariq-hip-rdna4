# C5. Attenzione della verifica a contesto lungo

28/11/2026, Codex. Diagnosi del passo 1 e progetto per il passo 2. Ramo nariq-hip-spec aggiornato con fast-forward da 08fd66e87 a 638a9662b. Build Windows 12869, ROCm 10.2.0, RX 9070 gfx1201. Il kernel di produzione non è stato modificato e le sonde sono state rimosse dopo la misura.

## Baseline riprodotta

FLASH_ATTN_EXT, testa 256/256, quattro teste KV, GQA 6, K e V q4_0, maschera attiva, una sequenza. Microsecondi per operazione, run prolungati con test-backend-ops perf. La matrice misura il percorso abituale con l'ottimizzazione dei grafi attiva e senza sonde. Valori per il caso sintetico, una sessione per la matrice.

| Lunghezza KV | 3 token | 4 token | 5 token | 6 token | 7 token | 8 token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8.192 | 67,61 | 68,88 | 90,31 | 90,62 | 91,91 | 94,95 |
| 32.768 | 174,02 | 175,52 | 251,24 | 253,09 | 256,16 | 258,44 |
| 98.304 | 517,81 | 521,24 | 725,13 | 729,54 | 729,22 | 736,99 |
| 114.688 | 597,29 | 601,12 | 836,06 | 836,85 | 840,65 | 849,82 |

A 32K il passaggio da 4 a 5 token aumenta il costo del 43%, mentre da 5 a 8 aumenta del 2,9%. Lo scatto coincide con il dispatch 4x8 -> 8x8 in fattn.cu. Con 7 token il tile tratta 64 colonne fisiche per 42 utili (65,6%). Con 5 token ne usa 30 su 64. Il costo torna a crescere in maniera quasi lineare con i token KV, circa 7,3 µs ogni 1.024 token tra 32K e 112K.

A 7 token si leggono logicamente 36/108/126 MiB di K/V q4_0 a 32/96/112K, contando ciascun byte KV una sola volta. Il rapporto tra bytes e durata è 147/155/157 GB/s, circa il 23–25% del riferimento teorico di 640 GB/s. È banda effettiva dell'operazione comprensiva di calcolo e sincronizzazioni. Il traffico DRAM effettivo richiederebbe contatori hardware, qui non raccolti.

llama-bench pp7, ROCm0, FA, q4_0/q4_0, ub 512, r 5, NariQ 3.0 bpw. Profondità zero 150,95 ± 3,62 t/s (46,37 ms per batch), profondità 32.768 115,48 ± 1,64 t/s (60,62 ms per batch). Riferimenti del piano 157/117 HIP, 167/133 Vulkan. La suite g1 _tb1 già archiviata usa questo esatto commit 638a9662b e la configurazione OpenClaw prescritta. Riferimento 68,11 / 71,37 / 63,27 t/s, prefill lungo 32,984 s, 13,38 GiB di picco dedicato e 0,27 GiB condivisi. Il passo 1 riutilizza il risultato g1 esistente.

## Lancio e Stream-K

Eventi HIP in un avvio diagnostico con grafi disattivati, sincronizzazione e nove campioni dopo il warm-up. La colonna del kernel principale è adatta al confronto interno con la combinazione nella stessa sonda. Il riferimento di throughput resta la matrice senza sonda.

| KV | Principale 3 token, µs | Fixup 3 token, µs | Principale 7 token, µs | Fixup 7 token, µs |
| ---: | ---: | ---: | ---: | ---: |
| 8.192 | 129,08 | 2,40 | 129,74 | 1,70 |
| 32.768 | 228,09 | 3,10 | 320,56 | 4,30 |
| 98.304 | 625,71 | 2,60 | 814,06 | 3,50 |
| 114.688 | 717,90 | 2,50 | 942,54 | 2,80 |

Il lancio ha quattro tile d'uscita, 84 blocchi Stream-K, ciascuno da 256 thread (otto wave32), e tile da 64 righe KV. Le 28 unità di scheduling che HIP espone in questa configurazione sono riempite fino al limite riportato di tre blocchi residenti per unità. Questo è il limite calcolato dal runtime, non una misura di wave attive. La combinazione è quella uniforme, 21 blocchi per tile d'uscita. LDS dinamica 34.816 byte (4x8) e 34.944 byte (8x8). HIP riporta 256 registri e 128 -> 352 byte di memoria locale per thread. L'aumento indica pressione sulle risorse, ma questo dato non misura il traffico di spill. Il fixup è circa 1,3% del tempo principale a 32K e meno dell'1% a 96/112K.

## Dentro il tile

Contatore wall_clock64 su un lane del blocco zero, secondo tile KV nominale, 8–9 campioni per forma. Percentuali mediane degli intervalli campionati. Caricamento include indirizzamento, dequantizzazione q4_0, scrittura LDS e la sincronizzazione pertinente. KQ e PV includono letture LDS oltre a WMMA. La sonda modifica il codice generato, e il compilatore può spostare parte del lavoro fra marker contigui. Le percentuali individuano il peso relativo dei gruppi, senza trasformarsi in microsecondi dell'intero kernel.

| KV, 7 token | Maschera | Caricamento K | KQ | Softmax | Caricamento V | PV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8.192 | 3,8% | 16,7% | 23,6% | 2,7% | 16,7% | 36,4% |
| 32.768 | 3,4% | 20,0% | 21,9% | 1,8% | 17,4% | 34,8% |
| 98.304 | 2,8% | 23,9% | 19,4% | 2,5% | 20,0% | 30,4% |
| 114.688 | 2,8% | 26,4% | 18,2% | 2,3% | 19,7% | 28,9% |

A 32K la combinazione KQ/PV è il gruppo più grande (circa 57%). Il caricamento e la dequantizzazione di K/V rappresentano circa il 37%, salendo a circa il 46% a 112K. A 3 token il carico relativo K/V è circa il 53% a 32K e il 65% a 112K. Il limite è quindi dentro il tile e varia con forma e profondità. I piccoli intervalli softmax e il fixup hanno priorità minore. I numeri non permettono di attribuire in modo separato il costo globale al bus, alla dequantizzazione e ai conflitti LDS.

Punti del codice: fattn.cu, ggml_cuda_flash_attn_ext e specializzazione flash_attn_load_tile_impl per q4_0. fattn-mma-f16.cuh, flash_attn_ext_f16_iter per caricamento K, prodotto KQ, softmax e caricamento/prodotto V. fattn-common.cuh, launch_fattn e flash_attn_stream_k_fixup_uniform per geometria e combinazione.

## Progetto per il passo 2

1. **Prima prova, tile specializzato FP16 WMMA.** Per una sola sequenza, RDNA4, testa 256/256, GQA 6, K/V q4_0, maschera e configurazione compatibili e 2–8 token, appiattire (token, testa del gruppo) in blocchi logici da 16 colonne. Con 7 token bastano tre gruppi (48 colonne, 87,5% utili), con 5 ne bastano due. Il tile esistente carica K/V una volta per blocco e li condivide fra wave. Il candidato deve conservare quel riuso evitando letture e accumulatori per le colonne superflue. Mantenere il prodotto FP16 WMMA, la normalizzazione stabile e la combinazione in FP32 come riferimento numerico. Provare separatamente dimensioni KV 32 e 64 e controllare registri, memoria locale, LDS e blocchi residenti. Partire dalla geometria attuale di Stream-K come controllo.
2. **Seconda prova, caricamento cooperativo della riga q4_0.** Ogni riga da 256 elementi ha otto blocchi da 18 byte. Per righe e stride compatibili, leggere porzioni allineate da 16 byte, ripartire i byte fra lane e separare scala e nibble, mantenendo i fallback di allineamento e maschera. Misurare la modifica da sola. Se il vantaggio dal riempimento delle colonne è insufficiente a 96/112K, questo è l'altro punto con margine misurato.
3. **Opzione successiva, KQ INT8 per blocco.** Da provare soltanto dopo l'isolamento della geometria e dei caricamenti. I blocchi q4_0 hanno scale differenti lungo la testa. Un accumulatore INT32 unico e un'unica scala finale darebbero risultati errati. Occorre accumulare in FP32 i parziali riscalati per blocco e misurare il costo della quantizzazione di Q e della conversione/scalatura. Tenere V e PV FP16 nel primo confronto. Verificare KL, top-1, logits e accettazione oltre ai test d'operatore prima di mantenerlo.
4. **Criteri.** Opt-in iniziale, con dispatch esplicito e confronto dei casi di controllo. Ripetere la matrice e test CPU/HIP FLASH_ATTN_EXT, inclusi GQA 6, nb 3–512, KV 1–32K e casi di bordo, poi pp7 e suite g1. Obiettivi 150 µs a 32K e 450 µs a 96K con 7 token, pp7 a 32K ≥125 t/s e g1 a 32K ≥65 t/s, senza peggiorare chat/prefill o aumentare la VRAM di _tb1.

Con il riferimento fresco di 256,16 µs a 32K, scendere a 150 µs sui 16 strati farebbe risparmiare circa 1,70 ms per ciclo nella stima a costi additivi. Sul ciclo g1 di circa 58 ms sarebbe compatibile con circa 65 t/s a pari accettazione. Da 115,48 a 125 t/s nel pp7 servono invece circa 4,62 ms per batch. Il solo risparmio di 1,70 ms non chiude quel divario. Sono stime, da verificare con A/B e da tenere separate dagli altri lavori sulla verifica.

## Riproducibilità e incidenti

c2-results conserva i log Codex_C5_*.log, il riassunto c5-summary.txt, il runner con lock c5-measure.ps1, la patch temporanea c5-perf-cases.patch e il generatore della sonda c5-fa-probe.py. Il primo tentativo della matrice è stato rinviato perché il lock era di Claude. La prima build della sonda interna ha rifiutato s_memrealtime su gfx1201. Con wall_clock64 la prova è riuscita. Un campione tile a 96K/7 token è stato escluso perché troncato. Il risultato g1 _tb1 è nel file build/g1/g1-hip-n6-t0.8_tb1.json del worktree Vulkan.

Fine del passo 1. Il progetto viene consegnato prima di introdurre il nuovo kernel.

# C3, costo della bozza DFlash2 su HIP

27/11/2026. RX 9070, NariQ 3,0 bpw, prompt da 31.479 token, output da 192, cache Q4_0, DFlash2 con sei proposte, temperatura della bozza 0,8, seed 42. HIP sul dispatch C2 equivalente a c778d281a con Trellis b6b5e83f8 e sonde temporanee, fork Vulkan 5362b54a6. Una prova separata per le fasi del server e una per i timestamp GPU su ciascun backend.

## Fasi del server

| Fase | HIP, ms | Fork Vulkan, ms |
| --- | ---: | ---: |
| Invio della bozza | 1,416 | 0,314 |
| Attesa del lattice | 6,961 | 4,403 fino a draft_done |
| Lettura e scelta sulla CPU | 0,006 | inclusa fino a draft_done |
| Bozza | 8,396 | circa 4,72 |
| Invio iniezione feature sul device | 0,407 | 0,155 |

HIP usa la mediana di 47 cicli a regime, escluso il primo. Vulkan usa la mediana delle tre finestre complete con una bozza per ciclo. Il totale Vulkan è approssimato sommando le mediane delle fasi. Iniezione separata dalla bozza, con 716.800 byte logici a ciclo su HIP, senza trasferimento delle feature al processo host nel percorso device. La bozza legge 143.360 byte di lattice per ciclo. L'attesa comprende esecuzione GPU, coda e lettura. Invio è il tempo della chiamata host, inclusi eventuali attese e allocazioni.

## Gruppi di lanci nella bozza

| Famiglia | HIP, ms | Vulkan, ms | Gruppi HIP / Vulkan |
| --- | ---: | ---: | ---: |
| Convoluzioni DFlash2 | 2,943 | 0,030 | 180 / 20 |
| Moltiplicazioni standard | 5,177 | 2,197 | 68 / 68 |
| Testa Trellis condivisa | 1,805 | 1,725 | 2 / 16 |
| Flash Attention | 0,348 | 0,018 | 5 / 5 |
| Top-k | 0,109 | 0,037 | 1 / 1 |
| Totale per grafo | 12,461 | 4,730 | 341 / 216 |

48 grafi HIP e 55 Vulkan dopo esclusione del primo. Gli eventi HIP delimitano gruppi di lanci e disattivano cattura e concorrenza nei grafi di bozza selezionati. I timestamp Vulkan provengono dal logger integrato. Le misure strumentate alterano la schedulazione e possono includere attese della coda fra invii. Il totale HIP con eventi supera la latenza della bozza misurata separatamente. I delta per famiglia servono a scegliere gli interventi e non si sommano come guadagni attesi.

C3 osserva 0/47 riusi del grafo di bozza su HIP e 100% sulle finestre Vulkan a regime. Il master richiede che il grafo sia anche quello attivo in src/llama-context.cpp:1845–1881. La bozza DFlash2 e l'iniezione alternano topologie, selezionate dallo stesso stato di schedulazione. Il fork scambia fra due scheduler in src/llama-context.cpp:1635–1664 di 5362b54a6. Il divario osservato nell'invio della bozza è circa 1,1 ms. Quello nell'iniezione è circa 0,25 ms.

La convoluzione HIP è costruita da copie, repeat, padding, moltiplicazioni e somme per tap in src/models/dflash2.cpp:53–119. Sul fork il nodo unico entra da src/models/dflash.cpp:428, commit 4a37b3ae6. È il primo candidato C3 per quantità di dispatch eliminabili. Le moltiplicazioni standard mostrano un divario analogo nel profilo GPU e richiedono una misura mirata per tipo, dimensione e kernel. La testa condivisa proviene da src/models/dflash.cpp:566–570 e src/llama-graph.cpp:1846. Le due misure strumentate sono vicine e i gruppi HIP includono fusioni, quindi questa prova non mette il kernel Trellis in cima alla lista C3.

Traguardo C3, 5 ms per ciclo. Log, aggregazione e patch delle sonde in c2-results. Build pulita verificata, version: 1.1.0-dev (build 12865, commit c778d281a) built with Clang 24.0.0 for Windows AMD64. Diagnosi pronta per la decisione prima del porting.


## C3, convoluzione fusa su HIP

Commit locale f552a63ef e build 12866. Il nodo DFLASH_CONV calcola la convoluzione causale in una chiamata per sito. Usa i coefficienti di gruppo e le viste con stride per il lato attivo. Conserva l'ordine FP32 delle operazioni elementari. Il grafo primitivo rimane disponibile quando il backend dei pesi non supporta il nodo o con LLAMA_DFLASH_CONV_OP=0. Test numerico ROCm contro CPU 3/3, inclusa la forma del GGUF DFlash2 (5120 canali, gruppi da 16, due tap, sette token) e due casi a più blocchi.

| Prova, due avvii alternati per modalità | Controllo t/s | Conv fusa t/s | Accettati, controllo / fusa |
| --- | ---: | ---: | ---: |
| 32K, seed 42 | 56,5 / 55,9 | 57,1 / 57,1 | 276/635 / 276/635 |
| Chat, seed 42 | 56,2 / 56,2 | 61,9 / 61,9 | 264/711 / 275/641 |
| Chat, seed 43 | 59,0 / 58,5 | 60,0 / 60,0 | 269/676 / 271/669 |

Il tempo di prefill a 32K rimane 31,0–31,1 s. Per fase, a 32K con sonde simmetriche, la mediana della bozza è 8,313 -> 8,002 ms in 47 cicli a regime. Invio 1,397 -> 1,115 ms e attesa del lattice 6,903 -> 6,836 ms. Nei timestamp GPU la convoluzione scende da 180 a 20 gruppi e da 2,943 a 0,061 ms. I timestamp alterano la schedulazione, quindi la riduzione osservata nel server è di circa 0,31 ms, pur con un calo molto maggiore nel profilo strumentato.

A 32K i primi 16 vettori di logits salvati (3.973.120 valori FP32) sono bit-identici e tutti i 192 hash target del profilo coincidono. Fra 180 tentativi di verifica cambiano 114 probabilità q e una proposta, con decisioni di accettazione identiche in quel profilo. In chat anche i primi 16 vettori target sono bit-identici. La prima differenza registrata nella verifica è su q con p, u e proposta identici. Più avanti cambia la proposta e cambia l'esito. Il guadagno in chat comprende dunque un cambiamento nell'accettazione osservata, mentre il confronto a 32K mantiene l'accettazione. La prova chat copre due seed e un prompt.

## C3, causa residua nei matmul e nello scheduler

La sonda sul grafo della bozza individua 42 gruppi Q4_K e quattro Q6_K a sette colonne che usano tutti MMVQ su gfx1201. Nel profilo per famiglia sono 4,336 e 0,592 ms, rispettivamente. La forma più costosa è la coppia gate/up FFN, dieci proiezioni Q4_K da 5120 a 17408. La loro mediana totale è 2,141 ms su HIP contro 0,967 su Vulkan. Nella proiezione inversa Q4_K è 0,609 contro 0,295 ms, nella Q6_K 0,507 contro 0,329 ms. Sono somme per grafo di eventi strumentati.

Il selettore ggml_cuda_mul_mat in ggml/src/ggml-cuda/ggml-cuda.cu valuta MMVQ prima di MMQ. La soglia predefinita in ggml/src/ggml-cuda/mmvq.cuh è otto colonne. Il percorso MMQ few-row è escluso dalla build HIP in ggml/src/ggml-cuda/mmq-few.cu. Il normale MMQ è disponibile su RDNA4. Per verificare l'effetto della scelta a pari forma si è forzato MMQ in un microbenchmark separato, senza modificare i pesi.

| Forma, sette colonne | MMVQ, µs per operazione | MMQ, µs per operazione |
| --- | ---: | ---: |
| Q4_K 5120 -> 17408 | 217,60–217,98 | 90,04–90,07 |
| Q4_K 17408 -> 5120 | 216,72–216,83 | 109,46–109,51 |
| Q6_K 17408 -> 5120 | 262,35–262,43 | 179,75–180,50 |

La sonda sullo scheduler mostra 48 bozze che incontrano il grafo di iniezione già nello slot e 47 iniezioni che incontrano quello della bozza, sempre sette token, n_outputs=0, slot attivo e riuso zero. src/llama-context.cpp seleziona lo slot solo da n_outputs > 0 e riusa soltanto il grafo compatibile già attivo. Il controllo di compatibilità in src/llama-graph.h distingue token e indici delle feature device. La stessa categoria di output forza quindi la sostituzione ripetuta di due topologie incompatibili. Il fork tiene entrambe in scheduler distinti.

MMQ è il prossimo intervento candidato e richiede A/B a livello server e verifica numerica prima di scegliere una soglia selettiva. La sonda MMQ è archiviata in c2-results/c3-conv-residual-trial.patch, applicabile sulla base c778d281a come prova completa. Il commit f552a63ef comprende la convoluzione. Riepiloghi C3 in c2-results/c3-conv-summary.txt e c2-results/c3-residual-summary.txt. Traguardi aperti, 58 t/s a 32K e bozza da 5 ms.

## C3, A/B MMQ selettivo nel server

Base f552a63ef, ROCm 10.2.0, RX 9070 gfx1201. Il candidato marca i nodi MUL_MAT Q4_K e Q6_K a sette colonne nel grafo di generazione DFlash2 (src/models/dflash2.cpp). Su HIP RDNA4 il dispatcher ggml_cuda_mul_mat rispetta il suggerimento quando MMQ è disponibile e LLAMA_DFLASH_MMQ=1. Il default resta MMVQ. Il grafo di iniezione ritorna prima della marcatura.

Due avvii per modalità, ordine MMVQ, MMQ, MMQ, MMVQ. Il server usa spec_bench.py con 384 token generati, DFlash2 a sei proposte, rigetto probabilistico, temperatura bozza 0,8 e KV q4_0. Prima di ciascun avvio 14,93 GiB di VRAM dedicata libera. Durante le misure senza sonde, prefill a 32K 31,0–31,1 s con MMVQ e 31,0 s con MMQ.

| Prova | MMVQ, t/s | MMQ, t/s | Variazione mediana | Accettati/proposti MMVQ -> MMQ |
| --- | ---: | ---: | ---: | ---: |
| 32K, seed 42 | 56,9 / 57,2 | 62,3 / 62,4 | +9,3% | 276/635 -> 282/598 |
| Chat, seed 42 | 62,1 / 62,0 | 61,7 / 61,6 | -0,6% | 275/641 -> 270/673 |
| Chat, seed 43 | 60,1 / 60,0 | 61,4 / 61,3 | +2,2% | 271/669 -> 269/674 |

Sonde separate a 192 token. Mediana su 47 cicli di bozza a 32K, escluso il primo, 7,954 -> 6,604 ms (-17,0%). Attesa del lattice 6,813 -> 5,397 ms e invio 1,104 -> 1,212 ms. Riuso del grafo 0/47 in entrambi i casi. Nella prova breve a 32K vengono accettati 143 token per modalità, su 285 e 283 proposte. Il minor costo della bozza si misura anche quando il conteggio degli accettati coincide.

I primi 16 vettori FP32 di logits del target (3.973.120 valori per confronto) sono bit-identici a 32K e in chat, con 16/16 top-1 e KL zero. Il prefisso di record target identici è 181 su 192 a 32K e 52 su 384 nella prova chat che comprende entrambi i seed. La prima differenza registrata nella decisione di rigetto avviene dopo una variazione delle proposte in ciascuna prova. Dopo quella divergenza i record target possono corrispondere a sequenze o batch diversi. Le tre forme dominanti Q4_K 5120 -> 17408, Q4_K 17408 -> 5120 e Q6_K 17408 -> 5120 passano 3/3 in ciascuna modalità contro il riferimento CPU di test-backend-ops, alla sua soglia NMSE di 5e-4.

Soglia di throughput di 58 t/s a 32K superata con MMQ. La bozza resta 1,604 ms sopra il limite C3 di 5 ms e l'accettazione varia con il prompt. Candidato locale opt-in sulla base f552a63ef, in attesa di decisione. Sonde rimosse e binari ricompilati. Artefatti c2-results/c3-mmq-server.patch, c3-mmq-summary.txt, c3-mmq-compare.py, c3-mmq-operator-test.patch e log Codex_C3_mmq_*.

## C3, riuso con un secondo scheduler

MMQ è stato committato come opzione sperimentale nel commit locale 5c4d0507d (LLAMA_DFLASH_MMQ=1). Per isolare il riuso, MMQ era attivo in entrambi i lati di ciascuna prova. Il candidato LLAMA_DFLASH_GRAPH_REUSE=1 mantiene un secondo scheduler e una seconda arena per le bozze DFlash2 a token, con n_outputs=0. Il grafo di iniezione rimane nello scheduler principale. L'esperimento usa i controlli di compatibilità esistenti e invalida i grafi parcheggiati nei percorsi di riserva e aggiornamento della memoria.

Due avvii per modalità nell'ordine controllo, candidato, candidato, controllo. DFlash2 a sei proposte e temperatura 0,8, rigetto probabilistico, KV q4_0 e 384 token di generazione. VRAM libera prima di ogni avvio 14,93 GiB. I binari dell'A/B sono stati compilati con il candidato sopra 5c4d0507d. La configurazione CMake precedente riportava ancora f552a63ef in --version. Il ripristino con rigenerazione CMake riporta 5c4d0507d, build 12867.

| Prova | Controllo, t/s | Secondo scheduler, t/s | Variazione mediana | Accettati/proposti in entrambi |
| --- | ---: | ---: | ---: | ---: |
| 32K, seed 42 | 62,6 / 62,3 | 62,6 / 62,7 | +0,32% | 282/598 |
| Chat, seed 42 | 61,5 / 61,6 | 61,8 / 61,9 | +0,49% | 270/673 |
| Chat, seed 43 | 61,3 / 61,2 | 61,6 / 61,5 | +0,49% | 269/674 |

Profilo separato a 192 token, 47 cicli a regime a 32K. Riuso della bozza 0/47 -> 47/47, invio 1,105 -> 0,832 ms, attesa del lattice 5,411 -> 5,419 ms, totale 6,508 -> 6,264 ms. Il risparmio di 0,244 ms è principalmente tempo host. Il prefill a 32K resta circa 31 s.

Confronto di correttezza delle sonde. Primi 16 vettori di logits target bit-identici con KL zero. Tutti i record target coincidono, 192 a 32K e 384 in chat. Proposte e decisioni di rigetto coincidono, con cinque variazioni della probabilità q a 32K e 17 nella coppia di prove chat. I conteggi del server coincidono per ogni prompt e seed misurato.

Il primo tentativo di telemetria del buffer non ha prodotto righe nel log applicativo. Una prova dedicata a 32K con scrittura diretta su stderr misura 24.417.280 byte (23,29 MiB) nel buffer aggiuntivo ROCm0 e 175.904 byte nella parte CPU. Questo dato misura i buffer dello scheduler. La prova da 12 token è stata usata per misurare l'allocazione.

Esito. Il riuso del grafo ha funzionato ma il guadagno di throughput è rimasto entro mezzo punto percentuale. La mediana con il prototipo è 1,264 ms sopra il traguardo C3. Patch archiviata in c2-results/c3-dflash-graph-reuse.patch e rimossa dal worktree. La build da commit conserva MMQ sperimentale. Risultati in c2-results/c3-reuse-summary.txt e c3-reuse-buffer.txt.

Verifica finale della build 12867 dal commit MMQ a 32K, 384 token, 62,3 t/s con 282/598 accettati e prefill 31,0 s.

## C3, profilo GPU con MMQ attivo

Base 5c4d0507d, build HIP 12867, RX 9070 gfx1201. Stesso server e prompt da 31.479 token, DFlash2 a sei proposte con temperatura 0,8, rigetto probabilistico, KV q4_0. I quattro avvii avevano 14,93 GiB di VRAM libera. Il riferimento con sole sonde host e MMQ attivo misura 6,516 ms per bozza, di cui 1,098 ms per invio e 5,415 ms di attesa del lattice, su 47 cicli a regime.

Per ripartire il costo, una sonda registra eventi HIP intorno ai gruppi di operazioni nel grafo DFlash2. Due avvii MMQ e uno MMVQ, 192 token per avvio. La sonda disattiva cattura del grafo e concorrenza interna per il sottografo profilato, e sincronizza lo stream a fine grafo. Il run con sole sonde host dà 63,3 t/s. I run con eventi e MMQ danno 57,3 e 57,0 t/s con gli stessi 143/283 accettati. Quindi gli intervalli sotto servono a identificare il costo per famiglia e forma. Il confronto di throughput resta quello delle prove senza eventi.

Per ogni avvio sono rimasti 43 grafi a sette colonne. Esclusi il warm-up iniziale a due colonne, il primo ciclo a sette colonne e quattro grafi con una famiglia o un matmul quantizzato negativo. Restano possibili artefatti nei gruppi minori: la sonda ha restituito 103, 51 e 42 intervalli individuali negativi nei prodotti FP32 complessivi di MMVQ, MMQ 1 e MMQ 2. I subtotali Q4_K/Q6_K non includono quei prodotti. Le righe sono mediane per grafo, quindi non si sommano al centesimo.

| Gruppo | Nodi per grafo | MMVQ, ms | MMQ 1, ms | MMQ 2, ms |
| --- | ---: | ---: | ---: | ---: |
| Tutti i matmul Q4_K/Q6_K | 46 | 4,904 | 3,497 | 3,508 |
| Di cui proiezioni K=5120, N≤1280 | 21 | 0,759 | 1,094 | 1,088 |
| Di cui proiezioni con N>1280 | 25 | 4,156 | 2,448 | 2,482 |
| Di cui FFN gate/up Q4_K, 5120 -> 17408 | 10 | 2,120 | 1,177 | 1,192 |
| Testa Trellis condivisa | 2 | 1,730 | 1,766 | 1,774 |
| CONCAT | 19 | 0,569 | 0,593 | 0,583 |
| FLASH_ATTN_EXT | 5 | 0,408 | 0,428 | 0,438 |
| DFLASH_CONV | 20 | 0,040 | 0,077 | 0,072 |
| Somma strumentata | 191 | 9,344 | 8,295 | 8,251 |

Il dispatcher HIP (ggml/src/ggml-cuda/ggml-cuda.cu, ggml_cuda_mul_mat) usa il suggerimento di src/models/dflash2.cpp per tutti i 42 nodi Q4_K e quattro Q6_K a sette colonne. La misura conferma l'instradamento reale. In MMQ il gruppo comprende anche la preparazione Q8_1 delle attivazioni (ggml/src/ggml-cuda/mmq.cu, ggml_cuda_mul_mat_q). Il profilo non separa quel lavoro dal prodotto. Il gate/up viene costruito in src/llama-graph.cpp, build_ffn. I due gruppi della testa derivano da graph_base::build_logits in src/models/dflash.cpp, che usa il modello della testa condivisa.

Prossimo A/B proposto: MMQ sulle 25 proiezioni larghe e MMVQ sulle 21 forme misurate con K=5120 e N fino a 1280. La differenza strumentata per quel gruppo è 0,329–0,335 ms a favore di MMVQ. Va verificata sul server a 32K e in chat, incluso il confronto dei logits e dell'accettazione perché cambia il calcolo della bozza. Per il lavoro Trellis di Claude, la testa condivisa è la seconda voce singola a circa 1,77 ms. Il traguardo di 5 ms resta aperto.

Sonde archiviate in c2-results/c3-mmq-gpu-probe.patch e rimosse dai sorgenti. Aggregatore c2-results/c3-mmq-gpu-summary.py, riepilogo c3-mmq-gpu-summary.txt e log Codex_C3_mmq_gpu_*. Build pulita ricompilata.

## C3, A/B del dispatch MMQ per forma

Base 5c4d0507d, build 12867 sulla RX 9070. LLAMA_DFLASH_MMQ=1 usa MMQ per tutti i 46 matmul Q4_K/Q6_K marcati dal grafo DFlash2 a sette colonne. Il candidato LLAMA_DFLASH_MMQ=2 usa il percorso MMVQ per le 21 forme con K=5120 e N fino a 1280 e MMQ per le proiezioni larghe. La condizione è limitata ai nodi marcati su HIP RDNA4. Codice in ggml/src/ggml-cuda/ggml-cuda.cu, funzione ggml_cuda_mul_mat. Il selettore sperimentale non modifica formato dei pesi o cache.

Misura con lo stesso eseguibile, due avvii per modalità nell'ordine 1, 2, 2, 1. DFlash2 a sei proposte, rigetto probabilistico, temperatura bozza 0,8, KV q4_0, 384 token generati. Prima di ogni prova 14,93 GiB liberi. A 32K il prefill misura 31,0–31,1 s con il controllo e 31,0 s col candidato.

| Prova | MMQ su tutti, t/s | MMQ per forma, t/s | Variazione mediana | Accettati/proposti |
| --- | ---: | ---: | ---: | ---: |
| 32K, seed 42 | 62,3 / 62,1 | 63,1 / 63,1 | +1,45% | 282/598 -> 283/597 |
| Chat, seed 42 | 61,5 / 61,2 | 61,8 / 61,7 | +0,65% | 270/673 -> 270/667 |
| Chat, seed 43 | 61,2 / 61,1 | 63,7 / 63,5 | +4,01% | 269/674 -> 274/649 |

Sonde separate a 192 token. I primi 16 vettori FP32 dei logits target sono bit-identici sia nel caso 32K sia nel caso chat, 16/16 top-1, KL zero, tutti finiti. A 32K coincidono tutti i 192 hash del target e le decisioni di rigetto registrate. Le due modalità accettano 143 su 283. In chat coincidono i primi 173 su 384 record target. Cambiano alcune proposte e, più avanti, la prima decisione di rigetto. Da quel punto i due percorsi possono riferirsi a sequenze diverse. Questi controlli coprono i prompt e i seed indicati.

Il profilo con doppia sonda a 32K (47 cicli a regime) misura bozza 6,560 -> 6,400 ms e attesa del lattice 5,416 -> 5,176 ms. Il primo avvio strumentato del candidato ha avuto prefill 32,5 s e generazione 59,7 t/s contro 31,1 s e 61,8 t/s del controllo. Le velocità della tabella provengono dagli avvii senza sonde.

Patch del candidato in c2-results/c3-mmq-shape.patch. Script e dati in c2-results/c3-mmq-shape-compare.py, c3-mmq-shape-summary.txt e log Codex_C3_shape_*.

Ripetizione a 32K in ordine inverso con le sole sonde host. Entrambi gli avvii hanno prefill di 32,6 s e 143/283 accettati. Bozza 6,570 -> 6,381 ms, attesa del lattice 5,368 -> 5,156 ms e invio 1,213 -> 1,218 ms, su 47 cicli per modalità. Il risparmio sul ciclo è 0,160–0,189 ms nelle due coppie. Il traguardo C3 di 5 ms resta aperto.

Esito, candidato con guadagno ripetuto alla prova server da 384 token. Restano disponibili il binario senza sonde e la patch opt-in LLAMA_DFLASH_MMQ=2, in attesa di decisione sul commit del codice. Il confronto host ripetuto è in c2-results/c3-mmq-shape-host-repeat.txt.

Commit locale 08fd66e87 sul ramo nariq-hip-spec. Verifica della build 12868 da commit, 384 token a 32K e 14,88 GiB liberi in entrambi gli avvii. Candidato LLAMA_DFLASH_MMQ=2 a 60,8 t/s e 283/597, controllo =1 a 59,6 t/s e 282/598. Prefill 32,2 s e 32,5 s rispettivamente. Il confronto da commit conferma il vantaggio relativo nella coppia, su velocità assolute inferiori all'A/B iniziale.

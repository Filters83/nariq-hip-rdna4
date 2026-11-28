# C2. Divario nella decodifica speculativa NariQ a 32K

27 novembre 2026, RX 9070 e Windows. I sorgenti HIP sono quelli del fast-forward di nariq-hip-spec a 76c8d6427, compresa la verifica INT8 a otto wave. Il banner incrementale riportava ancora bf3c54350. Il log di build C2 e il diff di Git documentano la ricompilazione del modulo HIP. Fork Vulkan 5362b54a6.

Protocollo spec_bench.py, NariQ 3,0 bpw, DFlash2 massimo 6, rigetto e bozza a 0,8, target a 1,0. Sul fork si usa --spec-accept rejection, su master LLAMA_ARG_SPEC_DRAFT_SAMPLING=probabilistic. Prompt, seed, modello, dimensioni dei batch e cache sono identici. Prompt misurato 31.479 token, seed 42, 384 token di risposta, FA, cache K/V q4_0 e b/ub 512. Tutte le prove GPU sono state eseguite in sequenza col lock e senza Chrome, OpenClaw o ComfyUI ai controlli iniziali.

| Build | Base t/s | Profilata t/s | Bozza accettata nella prova profilata | Prefill profilato |
| --- | ---: | ---: | ---: | ---: |
| Fork Vulkan | 59,9 | 61,8 | 274/648 (42,3%) | 34,5 s |
| Master HIP INT8 | 50,9 | 49,9 | 281/602 (46,7%) | 32,6 s |

## Mediane per ciclo

HIP usa 101 cicli profilati. Vulkan usa la mediana di 6 finestre da 16 cicli, escluse le finestre miste col prefill. Le somme di mediane possono differire dalla mediana del ciclo. I tempi sono tempi trascorsi nelle sezioni del codice.

| Fase o misura | Fork Vulkan | Master HIP | Delta HIP in ms |
| --- | ---: | ---: | ---: |
| Ciclo completo (ms) | 56,42 | 73,85 | +17,44 |
| Verifica target, invio + attesa (ms) | 50,46 | 62,98 | +12,52 |
| Invio della verifica, già incluso (ms) | 0,25 | 2,93 | +2,68 |
| Attesa esplicita della verifica, già inclusa (ms) | 50,23 | 60,12 | +9,89 |
| Bozza, inclusa attesa (ms) | 4,75 | 8,42 | +3,68 |
| Aggiornamento contesto della bozza, lato host (ms) | 0,17 | 0,42 | +0,25 |
| Campionamento e accettazione (ms) | 0,87 | 1,54 | +0,67 |
| Preparazione e resto (ms) | 0,13 | 0,14 | +0,01 |
| Decode per ciclo | 3 | 3 | |
| Sincronizzazioni esplicite | circa 22 chiamate per ciclo a livello di contesto, metodo diverso | 25 intercettate nel backend | |
| Letture esplicite GPU → host | 2 uscite per forma del grafo, stima 7.096.320 byte | 2 chiamate, 7.096.320 byte | |
| Scritture esplicite host → GPU | nessun contatore nel binario disponibile | 20 chiamate, 764.200 byte | |

Vulkan accoda l'iniezione prima della sincronizzazione del target. HIP la accoda dopo. Sommando verifica e iniezione il delta resta circa 12,8 ms. Le chiamate di sincronizzazione delle due sonde hanno punti di rilevamento diversi. Le copie contate su HIP sono chiamate get/set sui buffer GPU, non transazioni DMA misurate. I due output letti sono logits target e lattice DFlash2.

## Interpretazione con righe sorgente

- **Verifica.** Circa il 72% del divario del ciclo è nel grafo target. Master inoltra il batch a llama_process e aspetta in tools/server/server-context.cpp:4663–4666. Il fork inoltra decode, poi le feature, poi la sync in tools/server/server-context.cpp:3772–3785 del commit 5362b54a6. L'attesa esplicita spiega circa 9,9 ms del divario e include esecuzione GPU, eventuali attese di coda e letture asincrone. L'invio host spiega circa altri 2,7 ms. Le acquisizioni logits sono in src/llama-context.cpp:2442 e :2525 (master) e :2235 e :2328 (fork).
- **Bozza.** Master, common/speculative.cpp:1698–1715, sottomette il blocco e attende il lattice. Mediana dell'attesa intercettata nella fase 7,44 ms su HIP. Il fork, common/speculative.cpp:1362–1386, registra circa 4,41 ms di attesa della bozza dalle finestre decode_timing. Su HIP un reuse e due ricostruzioni per ciclo, per circa 0,49 ms in tutto (bozza 0,41 e iniezione 0,08). Il fork riusa stabilmente i due grafi della bozza tramite src/llama-context.cpp:1636–1664. Anche se si eliminasse tutto il tempo di ricostruzione misurato, resterebbe la maggior parte del divario nella bozza.
- **Stato ricorrente.** Su HIP nessuna chiamata a checkpoint e nessun ciclo di nuova verifica dopo ripristino. Rollback parziale lato host 0,013 ms di mediana. Il target riproduce 1–7 token pendenti. Raggruppando i soli cicli con bozza piena ed escludendo il primo picco, le mediane della verifica stanno tra 62,80 e 63,17 ms per i gruppi da 1 a 7 token di replay. Non emerge un sovraccosto crescente di millisecondi con i token riprodotti. Restano possibili costi fissi nel grafo ricorrente. I contatori partono da src/llama-graph.cpp:546–561, il grafo del replay è in src/models/delta-net-base.cpp:245–275. Sul fork la fase fra fine bozza e fine checkpoint vale circa 0,02 ms nelle finestre stabili.
- **Campionamento.** Master clona il sampler per ogni verifica in tools/server/server-context.cpp:4904. Il fork lo clona quando può seguire un ripristino in :4019–4022. Su HIP l'attesa backend durante questa fase è circa 0,005 ms, quindi l'incremento osservato è lato host e vale meno di un millisecondo.
- **Composizione del ciclo.** HIP accetta circa 4,4 punti percentuali in più. Un ciclo emette in media circa 3,78 token, contro 3,51 nella metrica del fork. Questo riduce il divario in t/s rispetto al divario per ciclo. Il primo ciclo HIP è anomalo (233 ms, gran parte nella bozza). Le mediane e la prova senza sonde confermano il costo a regime.

## Controllo della verifica isolata

Selezione di 7 token a profondità 32.768, stessi GGUF, GPU, FA, K/V q4_0, b/ub 512, 8 thread e 5 ripetizioni. HIP 106,9 ± 2,1 t/s (65,49 ms per batch) e Vulkan 128,9 ± 7,9 (54,48 ms). Delta 11,00 ms per batch isolato, vicino ai 12,52 ms nella verifica del server. La precedente parità non si è riprodotta nella misura senza Chrome. Il controllo riguarda l'intero batch del target. Da solo non distingue Trellis, attenzione o stati ricorrenti, ma dimostra che gran parte del divario esiste anche senza bozza attiva.


## Controlli mirati

| Controllo | Riferimento → variante | Esito |
| --- | --- | --- |
| HIP, feature da GPU → percorso host | Ciclo 73,85 → 75,37 ms, verifica 62,98 → 63,06 ms, iniezione host 0,42 → 0,86 ms, prefill 32,6 → 34,6 s | L'estrazione via host aggiunge 716.800 byte GPU → host per ciclo, pari a cinque layer per sette token. La verifica resta sullo stesso livello. |
| Fork Vulkan, shader GQA predefinito → disattivato | pp7 128,89 → 122,05 t/s, batch medio 54,48 → 57,48 ms | La differenza sull'attenzione del fork vale circa 3,00 ms. A shader disattivato restano circa 8,01 ms di differenza rispetto a HIP nel test isolato. |

Il server HIP con feature via host misura 45,7 t/s e 274/643 accettati, contro 49,9 e 281/602 sul percorso GPU. Il confronto delle fasi del ciclo evita di attribuire all'iniezione la differenza di accettazione. I percorsi sono selezionati in common/speculative.cpp:1123–1137 e :1232–1274 su master. Sul fork il controllo dello shader GQA è in ggml/src/ggml-vulkan/ggml-vulkan.cpp:8408–8429 e la selezione per piccoli batch segue a :8519.

C2 individua il grafo target a sette token e contesto lungo come prima priorità. La verifica isolata perde circa 11 ms, dei quali circa 3 ms sono spiegati dall'A/B GQA. Il resto richiede un confronto per famiglie di operazioni del target, preservando cache, FA, rollback e acceptance. I 3,7 ms della bozza sono la seconda priorità. Il porting autorizzato e le misure successive sono documentati sotto.

Log e riepilogo JSON in c2-results. La patch delle sonde e il suo header sono conservati lì. Il sorgente di produzione resta sul fast-forward 76c8d6427, il kernel HIP Trellis è quello ricevuto dal ramo nariq-hip.

Dopo le prove le sonde sono state rimosse dai sorgenti e la build HIP pulita riporta build 12862, commit 76c8d6427.


## C2, profilo per operatore e prove di porting del 27 novembre 2026

Profilo del grafo con sette query, larghezza testa 256, 24 teste Q e 4 teste K/V, circa 33K posizioni allocate, cache Q4_0 e RX 9070. HIP usa eventi fra gruppi di lanci e Vulkan timestamp del logger integrato. Le sonde cambiano la schedulazione e la cattura dei grafi. I tempi consentono di localizzare il costo per famiglia. Le misure di throughput riportate sotto usano binari senza sonde.

| Famiglia del grafo | Master HIP (ms) | Fork Vulkan (ms) |
| --- | ---: | ---: |
| Flash Attention, 16 operatori | 16,83–17,24 | 1,59 di mediana |
| Moltiplicazioni Trellis | 42,2–43,4 | 42,40 di mediana |
| Operatori ricorrenti riconoscibili | 1,57–3,14 | 0,73 di mediana |

Le fusioni HIP possono aggregare lavoro di più nodi e i contatori ricorrenti escludono operatori ausiliari. Il costo di Trellis resta vicino sui due backend. Il selettore in ggml/src/ggml-cuda/fattn.cu calcola un rapporto GQA effettivo di 2 per 24/4. Il prodotto con sette query vale 14, sotto la soglia WMMA di 16 a larghezza 256. Si usa quindi il kernel tile. Sia tile sia WMMA passano da una conversione temporanea delle cache quantizzate in FP16. Il kernel vettoriale gestisce Q4_0 direttamente.

| Verifica isolata pp7 a 32K | t/s, media ± DS | ms medi per batch |
| --- | ---: | ---: |
| HIP tile, 76c8d6427 | 106,93 ± 2,12 | 65,49 |
| HIP WMMA, due teste condivise per tile | 121,31 ± 7,93 | 57,92 |
| HIP vettoriale Q4_0 | 101,51 ± 7,79 | 69,32 |
| Fork Vulkan, 5362b54a6 | 128,89 ± 7,85 | 54,48 |

Il fork Vulkan accorcia l'attenzione con il percorso GQA. I 17 ms misurati su HIP con le sonde comprendono l'intero gruppo di lanci per l'attenzione. Una differenza equivalente nella latenza end-to-end richiede una prova senza sonde.

| Server HIP, stessa build 12862, bozza 6 | Chat seed 42, t/s | Chat seed 43, t/s | 32K seed 42, t/s | Accettati a 32K |
| --- | ---: | ---: | ---: | ---: |
| Tile | 60,2 | 54,8 | 47,7 | 274/651 (42,1%) |
| WMMA, due teste condivise per tile | 56,7 | 54,7 | 50,2 | 271/660 (41,1%) |

A 32K il prefill è 33,0 s con tile e 32,9 s con WMMA. Il confronto in chat misura la variabilità del protocollo, perché il contesto resta sotto la soglia di attivazione della variante. La misura storica di 50,9 t/s era a 32K come prima richiesta, su binario con banner bf3c54350. WMMA a due teste riduce la latenza isolata di 7,57 ms e guadagna 2,5 t/s sul controllo della stessa build, con un punto percentuale in meno di accettazione nella singola richiesta. Il vettoriale è scartato dopo il microbenchmark. Log e dati grezzi in c2-results.


### WMMA con tutte le sei teste nello stesso tile

Il kernel WMMA già presente accetta gruppi larghi otto e maschera le due colonne oltre il rapporto GQA di sei. La variante con due teste rilegge il tile K/V per tre gruppi. La variante larga riduce quel lavoro, mantenendo la conversione temporanea in FP16. In pp7 ottiene 118,64 ± 6,82 t/s, pari a 59,17 ms medi per batch. I casi CPU/GPU con contesto 32.768, K/V Q4_0, quattro teste KV, GQA 6 e 3, 7 e 8 query rientrano nella tolleranza del test con entrambe le varianti. Il filtro include anche due casi preesistenti, per 5/5 verifiche per variante.

| Server HIP, 32K come prima richiesta (seed 42) | Generazione t/s | Prefill s | Bozza accettata |
| --- | ---: | ---: | ---: |
| Tile, controllo build 12862 | 44,0 | 31,8 | 268/682 (39,3%) |
| WMMA otto colonne, prima misura | 55,7 | 32,3 | 282/600 (47,0%) |
| WMMA otto colonne, ripetizione | 53,8 | 32,4 | 281/604 (46,5%) |
| Tile, senza bozza | 27,7 | 31,4 | |
| WMMA due teste, senza bozza | 27,7 | 31,4 | |
| WMMA otto colonne, senza bozza | 27,7 | 31,2 | |

A 32K sono stati generati 384 token per prova. Il rapporto accettati/proposti varia fra avvii e fra ordinamenti delle richieste. Le due misure WMMA e il precedente valore storico di 50,9 t/s su bf3c54350 forniscono riferimenti distinti. Nella chat a 2.419 token, dopo la richiesta 32K, la coppia con bozza è 54,9/59,2 t/s con tile e 61,0/55,6 con WMMA a otto colonne. Senza bozza la coppia è 31,1/31,0 con tile e 31,0/30,1 con WMMA. La soglia minima delle posizioni KV e quella minima di query escludono la chat breve e la decodifica di un token dal nuovo dispatch. Il confronto a seed singolo verifica l'accettazione osservata, non misura la qualità su più prompt.

Lo shader Vulkan flash_attn_cm1_gqa.comp carica blocchi K/V quantizzati e dequantizza il tile localmente, condividendolo fra le query GQA. Il porting di questa parte nel kernel HIP è un intervento distinto. La conversione FP16 di HIP è in ggml/src/ggml-cuda/fattn-common.cuh:1369–1405. La patch delle tre alternative di prova è archiviata in c2-results/hip-fa-trials.patch.


### Dispatch automatico

Commit locale ba30eb8a6. Il selettore sceglie WMMA su RDNA4 per una sequenza con GQA 6, larghezza 256, da 3 a 8 query, almeno 8.192 posizioni KV, maschera compatibile con GQA e K/V Q4_0. Sono sufficienti i kernel già presenti.

- pp7 a 32K, 123,04 ± 8,85 t/s e 57,15 ms medi, contro 106,93 ± 2,12 t/s e 65,49 ms con tile.
- Server a 32K come prima richiesta, 55,3 t/s, prefill 31,2 s, 280/615 proposte accettate (45,5%).
- Chat con bozza, 56,8 e 58,9 t/s con seed 42 e 43. Controllo tile 54,9 e 59,2 t/s nello stesso ordine delle richieste.
- Test Flash Attention 5/5. I tre nuovi casi sono specifici per GQA 6 e cache Q4_0 a 32K.
- Obiettivo C2 di 58 t/s ancora aperto. Il fork Vulkan ha misurato 59,9 t/s.
- Verifica build dopo il commit, build identificata sul commit, version: 1.1.0-dev (build 12863, commit ba30eb8a6) built with Clang 24.0.0 for Windows AMD64.

Log della conferma in c2-results/Codex_C2_HIP_wmma_final_draft.txt e c2-results/pp7_hip_fa_default.jsonl.


## C2, cache Q4_0 diretta

Prototipi sul commit ba30eb8a6. Lo stesso kernel WMMA legge blocchi Q4_0, ricostruisce il tile in LDS e usa i tile FP16 per i prodotti. Il dispatch sperimentale riguarda RDNA4, GQA 6, teste da 256, una sequenza e da 3 a 8 query. Nel controllo il kernel usa un buffer FP16 globale per K e V. La prima variante diretta ricostruisce i valori via FP32. La seconda usa coppie FP16 e decodifica due valori per istruzione aritmetica packed. Le prove di correttezza Flash Attention restituiscono 5/5 per entrambe, inclusi i tre casi Q4_0 GQA 6 con cache di 32.768 posizioni.

| Variante su RX 9070 | pp7 a 32K, t/s | ms medi | Server a 32K, t/s | Proposte accettate | Prefill 32K, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| WMMA con conversione globale FP16 | 122,98 ± 7,59 | 57,11 | 54,9 | 280/612 (45,8%) | 31,7 |
| Q4_0 diretta, conversione via FP32 | 126,87 ± 5,11 | 55,25 | 52,4 | 268/685 (39,1%) | 31,6 |
| Q4_0 diretta, conversione packed FP16 | 127,24 ± 7,92 | 55,19 | 54,0 | 274/654 (41,9%) | 32,7 |

Il server elabora il prompt a 32K per primo, poi la chat breve. Usa NariQ 3,0 bpw, DFlash2 con sei proposte, temperatura bozza 0,8, cache Q4_0 e output di 384 token. Risultati chat con seed 42 e 43, 61,3/56,8 t/s nel controllo, 61,5/53,5 via FP32 e 59,4/54,5 con FP16 packed. La prova pp7 usa cinque ripetizioni. La differenza fra i due convertitori diretti è 0,06 ms nel batch medio, dentro la dispersione delle misure. Nei due test server la lettura diretta ha una percentuale di accettazione inferiore. Il protocollo a seed singolo non identifica la causa di quella differenza.


La variante packed che divide le query in gruppi da quattro ottiene 124,79 ± 7,86 t/s e 56,29 ms in pp7. I cinque casi di correttezza passano. Il risultato pp7 è inferiore al packed con tile da otto query, quindi la variante da quattro non prosegue al server.

| Ripetizione server, 32K come prima richiesta | t/s | Prefill s | Accettate/proposte |
| --- | ---: | ---: | ---: |
| Packed, seconda prova | 56,7 | 32,5 | 280/611 (45,8%) |
| Controllo, seconda prova | 57,0 | 31,7 | 284/591 (48,1%) |
| Packed, terza prova | 53,9 | 32,1 | 271/663 (40,9%) |

Con 280 accettati in entrambi i casi, il controllo da 54,9 t/s impiega 6.980,53 ms in 103 passi di verifica contro 6.755,14 ms del packed da 56,7 t/s. Sono 67,77 e 65,58 ms per passo. I 103 passi sono ricavati dal valore mean len e dal conteggio degli accettati come in tools/server/server-context.cpp:798, con una sola soluzione intera compatibile con l'arrotondamento del log. Il tempo include il lavoro complessivo della generazione. La stima non è il tempo esclusivo del kernel.

Senza bozza a 32K entrambe le varianti misurano 27,7 t/s. Chat breve senza bozza, packed 31,0/31,1 t/s e controllo 31,1/31,1. Lo spostamento della conversione in LDS riduce il tempo del batch di verifica ma, nei tre avvii a 32K, il packed non ha dato un guadagno ripetibile nel server. Resta la build ba30eb8a6 e il traguardo dei 58 t/s è aperto. Patch riproducibili in c2-results/c2-q4-lds-float.patch e c2-results/c2-q4-lds-packed.patch. Per il prototipo, LLAMA_C2_FA_Q4=1 abilita la lettura diretta. La variante packed accetta anche LLAMA_C2_FA_Q4=split per provare i gruppi da quattro.

Esito compilazione dopo il ripristino, build di riferimento ripristinata e verificata, version: 1.1.0-dev (build 12863, commit ba30eb8a6) built with Clang 24.0.0 for Windows AMD64.


## C2, origine della variabilità di accettazione

Otto avvii a freddo del server con NariQ a 32K, lo stesso prompt di 31.479 token, seed 42, DFlash2 con sei proposte e temperatura 0,8. La sonda salva i primi 16 vettori completi di logits target, hash e argmax, probabilità e token della bozza e numeri estratti per il rejection sampling. I risultati strumentati servono alla diagnosi. Le differenze di throughput precedenti sono misure su build senza sonde.

Due avvii di controllo con Q4_0 diretta disabilitata producono 281/602 e 281/605 accettati. I primi logits, prima della prima bozza, differiscono su 248.320 elementi, con RMS 0,2329493 e delta massimo 1,252259. L'argmax è 760 in entrambi. A posizione 31.511 e con lo stesso token di partenza 321, la sesta proposta cambia da 380 a 561 pur usando lo stesso numero pseudocasuale 0,19073150885265511. Due avvii packed danno entrambi 273/656 ma divergono già nella terza proposta e i primi logits differiscono con RMS 0,2368817. Spegnendo solo Trellis INT8, la divergenza dei primi logits rimane nel controllo ripetuto, RMS 0,1341932. Le tracce mostrano un'origine a monte del campionamento e variabilità anche con FA di riferimento.

Il GGUF contiene 48 pesi ssm_alpha e 48 ssm_beta di tipo TRL5, forma 5120 x 48. Il server separa gli ultimi quattro token per i checkpoint, tools/server/server-context.cpp:4474–4494. Il batch finale entra nel prodotto Trellis INT8 come la verifica. In ggml/src/ggml-cuda/trellis-hip.cuh:3039 e :3057–3067, il kernel per la forma stretta divide K in 20 parti e somma i parziali FP32 con atomicAdd. Il prefill da 512 token usa il percorso WMMA hi/lo. Per la stessa forma, la griglia include quattro parti su K e l'accumulo FP32 usa atomicAdd a :2128, dispatch a :2775–2785. L'ordine di arrivo dei workgroup può cambiare fra lanci. Per la proiezione isolata, ogni riga seguente ripete il grafo sullo stesso buffer di input e confronta ogni risultato con il primo.

| Forma TRL5 | Default | INT8 spento | INT8 e prefill WMMA spenti |
| --- | ---: | ---: | ---: |
| 5120 x 48, 4 token | 64/64 divergenti | 0/64 | 0/64 |
| 5120 x 48, 512 token | 64/64 divergenti | 64/64 | 0/64 |
| 5120 x 48, 7 token | 64/64 divergenti | 0/64 | |
| 5120 x 4096, 7 token, un solo split | 0/64 | 0/64 | |

Flash Attention è stata confrontata da sola a input identici, 32.768 posizioni, Q4_0, GQA 6 e 3, 4, 7 e 8 query. Packed e conversione globale FP16 danno 135.168 valori di output identici bit per bit. Entrambe superano i 4/4 confronti numerici CPU. Questo controlla le forme provate. Resta da ripetere il modello con entrambe le riduzioni Trellis rese deterministiche per quantificare il delta C2 a identico percorso di generazione. Spegnere tutto INT8 porta il controllo strumentato da 54,4–54,5 a 27,8–28,1 t/s, quindi la correzione da valutare è una riduzione a ordine fisso per le proiezioni strette su entrambe le strade.

Artefatti in c2-results, patch c2-acceptance-probes.patch, riepilogo c2-acceptance-logits.txt, log dei test e dump FP32. Esito del ripristino, build di riferimento ricompilata e verificata, version: 1.1.0-dev (build 12863, commit ba30eb8a6) built with Clang 24.0.0 for Windows AMD64.


## C2, conferma con somme Trellis a ordine fisso

Fast-forward di nariq-hip-spec a b6b5e83f8. NariQ 3,0 bpw, prompt da 31.479 token, 384 token generati, DFlash2 con sei proposte, temperatura della bozza 0,8, cache Q4_0 e RX 9070. Prima richiesta a 32K, poi chat a 2.419 token. Due avvii a freddo per configurazione.

| Configurazione | 32K, t/s | Accettati a 32K | Chat seed 42, t/s | Chat seed 43, t/s |
| --- | ---: | ---: | ---: | ---: |
| HIP b6b5e83f8, conversione FP16 | 51,7 / 51,7 | 276/635 | 54,2 / 54,7 | 56,7 / 58,2 |
| HIP b6b5e83f8, Q4_0 diretta packed | 56,6 / 56,5 | 276/635 | 56,0 / 55,7 | 58,7 / 58,4 |
| Fork Vulkan 5362b54a6 | 61,9 / 59,6 | 274/648 | 64,0 / 63,7 | 64,1 / 62,0 |

I conteggi HIP in chat si ripetono fra FP16 e packed, 264/711 e 269/676 per seed 42 e 43. Prefill 32K da 32,4–32,6 s a 32,0–32,2 s. Senza bozza, 32K da 27,7 a 27,8 t/s, chat da 31,1/31,1 a 31,2/31,1. Il guadagno medio a 32K con bozza è 9,4% sul controllo contemporaneo.

Nella ripresa serale il dispatch automatico supera 5/5 test Flash Attention e ripete tutti i conteggi. Il singolo avvio anomalo misura prefill 101,5 s e 44,1 t/s a 32K. La causa del rallentamento della sessione resta indeterminata. Il nuovo A/B, sullo stesso binario con commutazione temporanea e senza sonde attive, torna a prefill 32,3/32,6 s e misura 53,1 -> 55,0 t/s, sempre 276/635. La commutazione diagnostica è stata rimossa.

Commit locale c778d281a, dispatch Q4_0 automatico. L'incremento ripetibile aggiorna l'esito delle prove C2 antecedenti al fix Trellis. Il traguardo di 58 t/s resta aperto.

# C1. Diagnosi della decodifica speculativa su RX 9070

27 novembre 2026. Windows 11, ROCm 10.2.0 e Vulkan SDK 1.4.363.0 già installati. Il ramo nariq-hip-spec è a f689d165b (master 2a8bf0f59 + NariQ). Eseguibile Vulkan di riferimento 5362b54a6 (build 158). Il riferimento storico G0 usava 8d94a9c7f. Nessun porting C1 incorporato.

## Condizioni

Runner ufficiale spec_bench.py. Modello Unsloth UD-Q2_K_XL, bozza DFlash2 Q4_K_M e massimo tre token proposti. Due richieste da 2419 token (seed 42 e 43) e una da 31479 (seed 42), 384 token generati ciascuna. Contesto allocato 65536, cache q4_0, Flash Attention, b/ub 512, tutti i layer richiesti sulla GPU. Temperatura 1,0. Singola richiesta e lock GPU. Circa 14,88 GiB di VRAM dedicata liberi prima delle prove.

| Build | Chat seed 42, t/s | Chat seed 43, t/s | 32K, t/s | Accettati / proposti | Prefill 32K |
| --- | ---: | ---: | ---: | --- | ---: |
| Fork Vulkan | 98,3 | 92,4 | 88,4 | 247/410, 236/444, 245/414 | 34,3 s |
| Master Vulkan | 44,4 | 37,9 | 44,6 | 248/402, 245/411, 243/417 | 38,2 s |
| Master HIP | 47,3 | 49,3 | 47,9 | 235/439, 237/438, 251/396 | 33,2 s |

Accettazione aggregata 57,4%, 59,8%, 56,8% nello stesso ordine. Il seed 43 di master Vulkan ha un ciclo anomalo di circa 2,7 s e rallenta la media della richiesta. Le mediane descrivono il ciclo tipico.

## Tempi per ciclo Unsloth

Coppie chat / 32K in millisecondi. Per chat si aggregano le mediane dei due seed. Master usa i singoli cicli con verifica effettiva (Vulkan 134/137/139, HIP 147/146/132). Il fork usa le mediane delle finestre di 16 con tutte le fasi di generazione presenti (7/9/8 finestre, 384 cicli). Si scartano le finestre miste con prefill. I subtotali arrotondati possono differire dalla somma delle mediane.

| Misura | Fork Vulkan | Master Vulkan | Master HIP |
| --- | ---: | ---: | ---: |
| Ciclo, mediana | 28,01 / 30,58 | 53,82 / 61,51 | 53,37 / 60,51 |
| Bozza, inclusa attesa dei risultati | 3,35 / 3,34 | 5,40 / 5,41 | 6,60 / 6,60 |
| Verifica, invio + attesa | 23,75 / 26,24 | 46,42 / 53,71 | 45,27 / 52,20 |
| Invio verifica, incluso nel totale | 0,16 / 0,21 | 4,47 / 4,82 | 2,05 / 2,12 |
| Attesa esplicita verifica, inclusa | 23,59 / 26,03 | 41,92 / 48,88 | 43,19 / 50,08 |
| Aggiornamento del contesto della bozza, lato host | 0,12 / 0,13 | 0,46 / 0,55 | 0,41 / 0,41 |
| Campionamento e accettazione, lato host | 0,79 / 0,69 | 1,38 / 1,65 | 1,09 / 1,18 |
| Preparazione e resto del ciclo, lato host | 0,05 / 0,11 | 0,11 / 0,13 | 0,09 / 0,12 |
| Chiamate decode | 3 / 3 | 3 / 3 | 3 / 3 |
| Sincronizzazioni backend intercettate | 2 attese visibili nel ciclo, totale API n.d. | 42 / 42 | 25 / 25 |
| Attesa dentro le sincronizzazioni backend, inclusa | n.d. | 45,78 / 52,62 | 49,65 / 56,56 |
| Copie esplicite GPU → host | 2 uscite, da sorgente | 2 / 2 | 2 / 2 |
| Byte GPU → host espliciti | 4.055.040 stimati dalle forme | 4.055.040 / 4.055.040 | 4.055.040 / 4.055.040 |
| Copie esplicite host → GPU | contatore assente | 17 / 17 | 20 / 20 |
| Byte host → GPU espliciti | contatore assente | 43.476 / 274.900 | 207.320 / 438.744 |

I tempi lato host sono tempi trascorsi nelle sezioni delimitate, con le eventuali attese che ricadono lì. Le sonde non inseriscono sincronizzazioni. Le attese del backend si sovrappongono ai tempi di fase. Su master contano invocazioni intercettate di ggml_backend_synchronize e richieste dirette get/set su buffer non host, comprese le varianti asincrone 2D. Il numero di richieste può differire dalle operazioni DMA effettive. Sul fork la traccia misura l'attesa esplicita del target e la parte della bozza dopo l'invio, ma non esporta gli stessi contatori di trasferimento. Il conteggio delle due uscite riguarda i logits del target e il lattice della bozza, ricavato dal sorgente. L'iniezione avviene sulla GPU. Nel fork è accodata prima della sync target, quindi l'attesa in quella riga può includere anche lavoro di iniezione. Su master l'iniezione è accodata dopo la sync target e il lavoro può ricadere in attese successive.

## Percorso critico e righe

1. **Verifica del target.** Costa 21,5–27,5 ms in più per ciclo e spiega circa l'85–89% del divario. La maggior parte del delta è attesa del grafo già inviato. In master il server chiama llama_process e llama_synchronize per il batch del modello grande in tools/server/server-context.cpp:4660–4667, le feature sono elaborate dopo in :4728–4736. Nel fork tools/server/server-context.cpp:3772–3785 accoda prima l'iniezione. In entrambe le build i cicli stabili hanno una verifica del target, una generazione della bozza e una iniezione nel contesto della bozza. Il lavoro da isolare per primo è il grafo del target a quattro token, in particolare Flash Attention, prodotti quantizzati a poche colonne e aggiornamento ricorrente. Il divario di attesa resta anche su HIP.
2. **Bozza.** Master f689d165b, common/speculative.cpp:1698–1715, invia il blocco di rumore e attende il lattice del selettore. Il riuso del grafo corrente è in src/llama-context.cpp:1852–1863. Il fork 5362b54a6, src/llama-context.cpp:1636–1664, conserva anche il grafo alternato. Il fork usa inoltre una convoluzione DFlash2 a nodo singolo in src/models/dflash.cpp:428. Il divario di tutta la bozza è 2,1–3,3 ms. Spegnere lo scheduler alternativo sul fork ha lasciato l'accettazione invariata e la generazione chat è passata da 98,3/92,4 a 97,0/90,5 t/s.
3. **Copie e CPU.** Il log conferma il buffer di feature GPU su entrambi i backend master. Il percorso è in common/speculative.cpp:1123–1137 e :1232–1250. Il percorso del fork evita l'andata sullo host per i batch piccoli in common/speculative.cpp:1213–1277 e src/llama-context.cpp:2309–2311. I circa 3,87 MiB GPU → host di master sono coerenti con i logits del target e il lattice della bozza, letti in src/llama-context.cpp:2442 e :2525. I due trasferimenti di uscita equivalenti del fork sono in src/llama-context.cpp:2235 e :2328. Master clona il sampler a ogni verifica in tools/server/server-context.cpp:4904. Il fork lo clona quando un ripristino è possibile in :4019–4022. La somma campionamento, accettazione e preparazione resta sotto 1,8 ms sul caso Unsloth mediano.
4. **Codice del backend.** Nel fork Vulkan il GQA per verifica su driver AMD proprietario e il raggruppamento delle query sono in ggml/src/ggml-vulkan/ggml-vulkan.cpp:8410–8529. Le fusioni per i matvec e lo stato DeltaNet sono configurate in :1236–1253. Questi percorsi appartengono al grafo del target e vanno distinti dalle regolazioni della bozza. La prova per operatore sotto attribuisce il delta soprattutto ai prodotti.

I riferimenti di riga sono ai due commit misurati, prima delle sonde temporanee. Tracce originali, riepilogo JSON e output delle richieste sono in c1-results.

## Isolamento sul fork

| Variante | Fork base → variante, gen chat seed 42 / 43 / 32K | Effetto misurato sulle fasi |
| --- | --- | --- |
| LLAMA_GRAPH_ALT=0 | 98,3 / 92,4 → 97,0 / 90,5 t/s in chat | Bozza 3,35 → 3,97 ms. Il grafo della bozza passa da circa 100% di riuso con scheduler alternativo a 0%. Accettazione identica per seed. |
| GGML_VK_FA_GQA_SHADER=0 | 98,3 / 92,4 / 88,4 → 99,7 / 99,3 / 84,4 t/s | Verifica chat 23,75 → 24,00 ms, a 32K 26,24 → 28,11 ms. I token accettati cambiano, quindi il confronto per ciclo isola meglio il costo del percorso. |

## Controlli NariQ 3,0 bpw

Stesso protocollo, sei token di bozza. I tre valori di ogni cella seguono l'ordine chat seed 42, chat seed 43, 32K. Il riferimento storico 68–73 t/s viene da una suite distinta in build/g1, con richieste e opzioni della bozza diverse. Per C1 il riferimento diretto è il fork misurato con spec_bench.py.

| Build | Con bozza, t/s | Accettati / proposti | Prefill 32K con bozza | Senza bozza, t/s |
| --- | --- | --- | ---: | --- |
| Fork Vulkan | 61,2 / 59,4 / 61,3 | 261/732, 260/754, 275/656 | 35,0 s | 29,4 / 28,8 / 28,3 |
| Master Vulkan | 40,7 / 44,4 / 41,2 | 260/729, 252/779, 260/731 | 38,6 s | 28,4 / 27,7 / 26,9 |
| Master HIP | 26,5 / 29,2 / 25,5 | 263/716, 273/655, 271/664 | 33,0 s | 31,1 / 31,1 / 27,5 |

| Fase NariQ d6, ms chat / 32K | Fork Vulkan | Master Vulkan | Master HIP |
| --- | ---: | ---: | ---: |
| Ciclo | 50,98 / 56,54 | 61,20 / 75,37 | 119,58 / 134,13 |
| Bozza | 4,74 / 4,74 | 12,07 / 12,05 | 9,93 / 9,96 |
| Verifica | 45,33 / 50,66 | 47,22 / 60,54 | 107,92 / 121,77 |
| Attesa esplicita verifica | 45,17 / 50,43 | 41,30 / 54,56 | 105,57 / 119,37 |

Con NariQ, Vulkan master perde soprattutto nella bozza in chat (+7,3 ms). A 32K si aggiungono +9,9 ms nel target. Su HIP master la verifica pesa 90–91% del ciclo. La build HIP C1 precede 5ba073cc3, il prodotto Trellis INT8 di Claude. Il numero C1 resta una baseline valida per quel commit e va rimisurato con INT8 prima di scegliere interventi sul target NariQ. Il percorso della testa condivisa è in src/models/dflash.cpp:567–570 di master e :777–789 del fork.

## Timestamp GPU della verifica Unsloth Vulkan

Seconda misura diagnostica con GGML_VK_PERF_LOGGER, 32 token generati per seed. Il logger inserisce query e sul fork disattiva il replay dei command buffer. I token/s di queste richieste servono a verificare l'esecuzione. Per la velocità end-to-end vale il test da 384 token. Si selezionano i grafi con aggiornamenti DeltaNet e testa del target 248320 × 4. Dati in c1-results/kernel-summary.txt.

| Mediana della somma dei timestamp per grafo, ms | Fork Vulkan, 19 grafi | Master Vulkan, 18 grafi |
| --- | ---: | ---: |
| Intero grafo | 24,808 | 48,425 |
| Prodotti matriciali | 22,605 | 42,729 |
| Flash Attention | 0,067 | 0,781 |
| Aggiornamento ricorrente (DeltaNet, SSM conv) | 0,700 | 0,583 |
| Altri operatori | 1,443 | 3,795 |

I prodotti spiegano circa 20,1 dei 23,6 ms di differenza nella misura per operatore. Stessa forma 5120 → 17408 a quattro colonne, somma dei prodotti di tutte le occorrenze: IQ3_XXS (36) 2,277 → 4,943 ms, IQ2_XXS (26) 1,402 → 3,664 ms e IQ2_S (19) 1,909 → 3,308 ms. Nel sorgente f689d165b Vulkan, vulkan-shaders-gen.cpp:833 esclude i tipi IQ2/IQ3 dal generatore MMVQ Q8_1. Nel fork, ggml-vulkan.cpp:3095–3105 registra le pipeline integer-dot e mul_mat_vecq_funcs.glsl:512–645 abilita l'unpack riusato fra colonne. mul_mat_vecq.comp:41–110 rende il riuso esplicito prima del ciclo per le colonne. Le commit di riferimento sono 59387cfba (IQ3) e 0e8ceb742 (IQ2). Le fusioni del ramo vecchio spiegano parte del delta restante. La diagnosi per operatore è Vulkan. Il tempo di verifica HIP è misurato a livello di grafo, con l'attribuzione ai singoli kernel ancora aperta.

LLAMA_DFLASH_CONV_OP=0 sul fork ha portato la bozza da 3,35 a 3,51 ms e la generazione da 98,3/92,4 a 96,5/91,6 t/s nei due prompt brevi. L'accettazione è rimasta identica. Il nodo fuso e il secondo scheduler sono interventi secondari per Unsloth.

Nel punto 2 ha senso separare il ripristino dei prodotti IQ3/IQ2 a quattro colonne su Vulkan dalla verifica NariQ su HIP, che va rimisurata con l'INT8 di Claude. Su NariQ Vulkan la bozza a sei token merita una misura propria della testa condivisa prima di attribuirne il costo a un'ottimizzazione comune. Master ha già l'opzione probabilistic per la bozza e un percorso di accettazione a rigetto in common/arg.cpp:4294 e tools/server/server-context.cpp:4914–4925. Il confronto del punto 2 dovrà verificare quali modalità del fork mancano ancora.


## Porting C1.2

| Misura Vulkan | Riferimento → IQ3, commit b979bfc3e |
| --- | --- |
| Unsloth d3, chat seed 42 / 43 e 32K | 44,6 / 38,4 / 44,8 → 53,2 / 51,8 / 45,0 t/s |
| NariQ d6 | 40,7 / 44,4 / 41,2 → 52,0 / 48,8 / 43,1 t/s |
| NariQ senza bozza | 28,4 / 27,7 / 26,9 → 28,6 / 28,7 / 27,2 t/s |

IQ3_S e IQ3_XXS sui prodotti multi-colonna RDNA3/4. Il confronto Unsloth usa una ripetizione della build base. Stessi conteggi di accettazione per seed sui due modelli, 105/105 confronti MUL_MAT contro CPU. L'effetto IQ3 a 32K su Unsloth è entro la variabilità di misura.

| NariQ HIP d6, stesso binario | Chat seed 42 | Chat seed 43 | 32K |
| --- | ---: | ---: | ---: |
| INT8 disattivato, t/s | 28,3 | 29,5 | 28,1 |
| INT8 attivato, t/s | 59,7 | 54,2 | 43,2 |
| Accettati / proposti, INT8 disattivato | 265/698 | 268/678 | 276/638 |
| Accettati / proposti, INT8 attivato | 275/643 | 261/723 | 260/729 |

Il DLL HIP del worktree di integrazione è stato copiato in spec/c1-results/hip-int8. Ha SHA256 187880CC574AD4F93BF60544EEB2CB3890DD31EAE19DE8BBEFA2A91463C5CACA e contiene l'interruttore GGML_TRELLIS_HIP_I8. Il banner del server riporta il precedente stamp 303c50c30. Binario e parametri invariati nell'A/B. I kernel INT8 sono quelli del lavoro separato di Claude. Margine a 32K rispetto al fork Vulkan C1 (61,3 t/s) ancora aperto.

### IQ2 Vulkan

Il candidato IQ2_XXS/IQ2_XS/IQ2_S ha passato 281/281 confronti MUL_MAT contro CPU. Unsloth d3, IQ3 → IQ3+IQ2, 53,2/51,8/45,0 → 52,6/51,5/44,8 t/s. NariQ d6 52,0/48,8/43,1 → 51,7/48,6/42,8. Accettazione identica. I timestamp del grafo a quattro colonne danno 47,10 → 47,18 ms e prodotti 41,88 → 41,96 ms, 18 grafi per build. Su queste condizioni non si vede un guadagno. Patch archiviata in c1-results/iq2-rejected.patch e sorgenti riportati al commit IQ3.

### Accettazione a rigetto di master

Usata la modalità probabilistica già disponibile, con LLAMA_ARG_SPEC_DRAFT_SAMPLING=probabilistic e i parametri C1 invariati. Master prepara la distribuzione della bozza e la verifica contro il target. La combinazione greedy rimane la baseline universale. I numeri seguono chat seed 42 / 43 / 32K.

| Configurazione | Greedy → rigetto, t/s |
| --- | --- |
| Vulkan IQ3, NariQ d6 | 52,0 / 48,8 / 43,1 → 49,3 / 42,5 / 46,5 |
| HIP INT8, NariQ d6, stesso binario | 59,7 / 54,2 / 43,2 → 56,7 / 53,4 / 48,2 |
| Vulkan IQ3, Unsloth d3 | 53,2 / 51,8 / 45,0 → 51,4 / 38,4 / 47,7 |
| HIP, Unsloth d3, riferimento C1 f689d165b e binario di integrazione | 47,3 / 49,3 / 47,9 → 56,1 / 55,9 / 50,7 |

Su NariQ a 32K sale sia il numero di token accettati sia la velocità. In chat la generazione scende con entrambi i backend. Il confronto HIP Unsloth usa due build diverse, quindi vale come misura di funzionamento e throughput osservato. Le tre A/B sulle stesse build isolano la modalità di campionamento.

### Temperatura della bozza DFlash2

Il commit ea12261f7 aggiunge --spec-draft-temp T. Si applica con campionamento probabilistico DFlash2 e temperatura target positiva. Se omessa, la bozza eredita la temperatura del target. Lo stesso valore determina il sorteggio della bozza e le probabilita consegnate alla verifica. Valori non positivi o non finiti vengono rifiutati.

| NariQ d6, temperatura target 1,0 | Temperatura bozza 1,0 → 0,8, t/s chat 42 / 43 e 32K |
| --- | --- |
| HIP INT8, stesso binario e backend DLL | 52,3 / 50,4 / 47,0 → 53,6 / 55,4 / 50,1 |
| Vulkan IQ3 | 49,3 / 42,5 / 46,5 → 49,6 / 53,8 / 50,8 |

Su HIP, a 32K il prefill resta 31,4 s e i token accettati passano da 270/669 a 277/633. Il confronto HIP usa una build del worktree spec e una copia del DLL HIP INT8. Il controllo 1,0 sullo stesso binario serve a isolare l'effetto della temperatura. CTest del campionamento a rigetto e generazione del modello di test, 2/2 offline. Verificato anche il rifiuto di nan dalla CLI.

### Vocabolario ridotto

Preselezione sul fork 5362b54a6, che ha gia il controllo --spec-draft-vocab. Con NariQ d6, da vocabolario pieno a 65.536 id: chat seed 42/43 e 32K 61,2/59,4/61,3 → 59,0/55,6/61,0 t/s. Accettati/proposti da 261/732, 260/754, 275/656 a 256/762, 251/808, 274/662. Lo shader della testa Trellis a bande produce i logits prima del riordino. Limitare la vista al selettore non evita il prodotto dei pesi a bande. Questa variante non viene portata su master.

### Feature sul dispositivo e stato ricorrente

Master partiziona le feature GPU in blocchi fino a n_ubatch e passa gli indici delle righe al contesto della bozza. Percorso in common/speculative.cpp:1123–1137 e :1228–1250. Forzando LLAMA_DFLASH_DEV=0 sulla build Vulkan IQ3, NariQ d6 a 32K passa da 37,7 a 39,1 s di prefill e da 43,1 a 42,5 t/s. Stessi 260/731 accettati. Il percorso sul dispositivo rimane quello normale.

Il fix 74cd8b1ec del vecchio fork anticipava la risposta della query sulle dimensioni e vettorizzava il replay CPU. Master salva direttamente i tensori dello stato e gli ingressi pendenti del replay in src/llama-memory-recurrent.cpp:981–1090. Il writer fittizio in src/llama-context.cpp:3276–3294 conta i byte delle righe senza caricarle. Quella versione del fix del fork non serve in questa implementazione.
Il test nativo test-llama-context su Vulkan0 ha dato rollback OK e replay OK per qwen35-dense.gguf, modello sintetico da 5,30 MB generato in locale. Vedi c1-results/checkpoint-test.log. Le prove server con i modelli reali sono state eseguite con spec_bench.py. La suite pytest del server non e stata eseguita: il venv locale non contiene pytest, filelock, requests o wget e il fixture iniziale tenta di caricare tutti i modelli preset.

### Controlli finali

Unsloth d3, temperatura bozza 0,8 con rigetto, chat seed 42/43 e 32K. Vulkan IQ3 52,4/53,5/48,9 t/s. HIP, stesso pacchetto di test con DLL INT8, 56,7/54,6/51,7 t/s. NariQ HIP senza bozza a 32K: 27,8 t/s, riferimento C1 27,5. Il target di produzione resta aperto. Sullo stesso protocollo il fork Vulkan NariQ d6 fa 61,3 t/s a 32K e il profilo HIP INT8 con bozza 0,8 fa 50,1. Il requisito C1 su Unsloth HIP era circa 85 t/s in chat, contro un massimo misurato di 56,7 in questa serie.

In quelle prove i sorgenti HIP INT8 erano ancora nel ramo di integrazione. Il risultato combinato derivava dalla build spec con il DLL HIP di quel ramo copiato in c1-results/hip-temperature-int8. Lo stamp del server nelle prove del candidato puo indicare la base f689d165b perché l'eseguibile è stato compilato prima del commit. Le prove e le differenze sono associate ai commit nelle tabelle.

## Build HIP da un solo ramo

In nariq-hip-spec, bf3c54350 importa il solo commit 5ba073cc3. Il blob di ggml/src/ggml-cuda/trellis-hip.cuh è identico all'origine. Server, llama-bench e test-backend-ops sono compilati da build-hip.cmd con ROCm 10.2.0. Nel test finale l'eseguibile in build-hip/bin dichiara build 12859, commit bf3c54350. La riconfigurazione CMake ha aggiornato il banner che Ninja aveva lasciato allo stamp precedente. Test-backend-ops TRELLIS su ROCm0, 380/380 contro CPU.

| NariQ d6, rigetto e temperatura bozza 0,8 | Chat seed 42 | Chat seed 43 | 32K |
| --- | ---: | ---: | ---: |
| Build nativa, primo giro, t/s | 62,6 | 59,5 | 48,6 |
| Build nativa, ripetizione, t/s | 59,6 | 58,5 | 45,7 |
| Accettati / proposti nella ripetizione | 274/646 | 270/670 | 267/688 |

Sul primo giro, INT8 disattivato sullo stesso binario a 32K dà 27,5 t/s contro 48,6 con INT8 predefinito. Senza bozza INT8 ottiene 27,9 t/s a 32K. Il riferimento del fork Vulkan era 61,3 t/s a 32K. Log in c1-results, suffissi integrated_int8, integrated_int8_off e integrated_repeat.

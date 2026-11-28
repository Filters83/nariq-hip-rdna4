# C9. Dispatch HIP su RDNA4

Base C8 57494cec9. Il ramo nariq-hip ccd0f9a25 è già unito. Prove con GPU esclusiva, cache del driver disattivata e g1 con -tb 1 e bozza a sei token.

## MMQ di DFlash2

Confronto sullo stesso binario con LLAMA_DFLASH_MMQ=0 e =2. Ciclo chat42/chat173/32K 49,19/48,52/51,12 -> 49,10/48,00/51,05 ms. Prefill 32K 30,97 -> 30,90 s. Picco invariato a 13,3722 + 0,5430 GiB. Conteggi di accettazione identici. MMQ few-row di master precede l'euristica del fork. La differenza massima osservata in questa coppia è 1,08%. Log Codex_C9_mmq0_g1.log e Codex_C9_mmq2_g1.log.

## Flash Attention

La tile di verifica 8x6 a 48 colonne copre le sei teste del rapporto GQA 6 con la configurazione LDS per testa 256. Gli altri rapporti hanno configurazioni di dispatch generiche. Prototipo per prefill Q4_0 a GQA pari, tile 32x2 e teste 64/128/256. La matrice aggiunta usa GQA 2/4/6/8, teste 64/128/256, 1-16/48/512 query, KV Q4_0/Q8_0/F16, con un caso di contesto breve e misure NariQ lunghe già disponibili.

La [PR #31234](https://github.com/ggml-org/llama.cpp/pull/31234) è una bozza e non è inclusa nel master di C8. Usa configurazioni esplicite per gfx1201 e maschera le teste in eccesso. Il limite di colonne della revisione non fa selezionare la tile quantizzata per le due forme NariQ richieste (GQA 6, 7 query o prefill 512). Forzare quelle forme richiederebbe una nuova configurazione e non rappresenterebbe la PR pubblicata. La PR mantiene il percorso master nel prefill oltre il limite e non rende nativo il prefill richiesto. Il confronto locale misura la nostra MMA diretta con il percorso generico.


### Risultati del prefill

La matrice a KV 768 passa 680/680 sia con il controllo sia con la variante ampia. Sono 648 misure perf per lato (test-only con almeno 150 ms e al massimo 4096 nodi duplicati per misura). Le 120 forme Q4_0 sopra 8 query sono state ripetute in ordine inverso. La variante ampia è scartata per forme come testa 64, GQA 8 e 48 query (+32,5% e +42,0%). Patch salvata in D:/Progetti/NariQ HIP/archive/c9-q4-0-prefill-wide.patch. Il timer diagnostico è stato rimosso dal sorgente finale.

L'estensione mantiene il percorso già presente per testa 256/GQA 6. Per le altre forme la tile 32x2 è attiva su GPU RDNA4 con 9-16 query e GQA pari fino a 8, per teste 64/128. Per testa 256 si richiedono anche al massimo 64 colonne attive (query x GQA). Gli altri carichi restano sul dispatch generico. Q8_0 e F16 usano i kernel generici. La nuova soglia evita le ripetizioni delle letture K/V osservate con la tile a due teste su batch larghi.

Confronto aggiuntivo a KV 8192/32768. 48 forme Q4_0 (9 o 16 query), due coppie in ordine opposto. Per le 40 forme di nuova abilitazione, le mediane di gruppo scendono del 35,8%–62,7%. Il peggior caso singolo è comunque più veloce del 18,8% prendendo la mediana delle due coppie. Testa 256/GQA 8 resta esclusa dall'estensione e ha lo stesso percorso con e senza fallback. Dati per forma in c2-results/c9-fa-shapes.csv e c2-results/Codex_C9_*_fa-depth.log.

Sul NariQ 27B, g1 finale senza il dispatch MMQ del fork: 49,20 / 47,92 / 50,92 ms/ciclo, 70,98 / 71,79 / 73,02 t/s, prefill 32K 30,98 s. Rispetto a C8 (49,06 / 47,90 / 51,26 ms, prefill 30,91 s) il massimo scarto sui cicli è 0,67%. VRAM identica al byte (13,3722 + 0,5430 GiB) e accettati/proposti identici (273/658, 271/668, 279/618).

Verifica supplementare con Qwen3.5-9B Q6_K locale, testa 256, GQA 4, microbatch 16, Flash Attention e cache Q4_0 su ROCm0. Il server ha completato la richiesta e ha indicato Roma e il Tevere. Nessun nuovo download per C9.

### Esito

C9 accettato. FLASH_ATTN_EXT 5141/5141 e MUL_MAT 2815/2815 su ROCm0. Resta il dispatch MMQ upstream, con i fallback documentati in nariq/README-hip.md. La variante ampia di Flash Attention resta in archivio. Log finali Codex_C9_final_FLASH_ATTN_EXT.log, Codex_C9_final_MUL_MAT.log, Codex_C9_final_g1.log e Codex_C9_final_gqa4.log. Prossimo compito C10.

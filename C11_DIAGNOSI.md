# C11. Prefill Trellis INT8 e delta-net a blocchi

Base di produzione C9, 8f642c748, su RX 9070 gfx1201 con ROCm 10.2. Prefill g1 di riferimento a 32145 token in 30,98 s, grafi attivi. Il profilo diagnostico usa gli stessi input con grafi disattivati ed eventi HIP per operazione o gruppo fuso. In questa configurazione il prefill dura 37,18 s.

## Profilo del prefill

Il log del task 228 contiene 63 intervalli strumentati, per 32101 token su 32145 e 33,870 s di eventi. Le code brevi di 40 e 4 token sono fuori dal campione. Trellis comprende il prodotto e le trasformazioni nei gruppi fusi. Delta-net comprende anche SSM_CONV.

| Gruppo | Tempo eventi | Quota |
| --- | ---: | ---: |
| Trellis | 21,882 s | 64,6% |
| Flash Attention | 7,512 s | 22,2% |
| Delta-net / SSM_CONV | 1,878 s | 5,5% |
| Altri nodi | 2,598 s | 7,7% |

Microbenchmark ROCm0 sulla base: TRL3 a 512 token, 5120 -> 17408 a 1218,41 us, 17408 -> 5120 a 1342,30 us. Flash Attention Q4_0, testa 256, GQA 6, KV 32768, a 174,19 us per 7 query e 9002,60 us per 512. Delta-net sequenziale, d=128 e 512 token, a 230,20 us con 16 teste e 376,36 us con 32. Questi due casi delta-net hanno v_repeat=1. La quota di delta-net nel grafo del modello viene dal profilo server.

## INT8 a uno e due termini

Il prototipo usa il decoder e il packing WMMA della verifica HIP esistente, un tile di 16 token e 16 righe di uscita, attivazioni INT8 simmetriche calibrate per token e gruppo K32, accumulo INT32 e riduzione FP32 in ordine fisso. La variante a due termini quantizza anche il residuo con una seconda scala. Entrambe sono abilitate a batch almeno 64 con l'interruttore di prova GGML_TRELLIS_HIP_PREFILL_I8. I nodi interessati ricevono le attivazioni FP32 dopo le trasformazioni di ingresso al posto del packing hi/lo FP16. Le misure coprono il percorso completo, comprese le differenze di fusione.

| Misura | FP16 base | INT8 un termine | INT8 con residuo |
| --- | ---: | ---: | ---: |
| Suite TRELLIS senza allargare NMSE | 392/392 (build ripristinata) | 278/392 | 392/392 |
| KL media, 197 righe | 0 | 0,00332676 | 0,00070341 |
| KL massima sul prompt, 190 righe | 0 | 0,11449029 | 0,09734441 |
| Top-1, prompt e 7 posizioni successive | 197/197 | 196/197 | 197/197 |

Il confronto usa tutti i 248320 logit per riga, microbatch 128, stesso prompt e stessi token di continuazione imposti dalla base. I massimi cadono nel prompt, agli indici 156 e 159 da zero. La soglia KL 1e-6 non passa in entrambe le configurazioni anche se la seconda passa la suite sintetica e il top-1. Le catture e il dettaglio per riga restano in c2-results/c11-logits-* e c11-kl-*. Non raggiunto il prerequisito sui logit, quindi nessuna misura WikiText-2, di velocita INT8, di generazione o di VRAM candidata. La PR CUDA riporta misure sul proprio kernel e sul proprio riferimento. [Nari Labs PR #5](https://github.com/nari-labs/nari-llama.cpp/pull/5).

## Delta-net su gfx1201

Il dispatch HIP in ggml/src/ggml-cuda/gated-delta-net-mma.cu (select_gdn_mma_path) offre chunking a RDNA3.5 da 2048 token e a CDNA nelle forme ammesse. Su RDNA4 sceglie il percorso autoregressivo. La patch di stew675 aggiunge una variante BF16 separata e validata da loro su gfx1201 e documenta differenze di stato ai confini di chunk in modo speculativo. La sua integrazione richiederebbe una prova distinta di correttezza sullo stato e sulla bozza. Il 5,5% di quota misurata mette il limite ideale del suo contributo intorno al 6% di throughput di prefill del grafo. Ho lasciato il dispatch invariato in C11. [Kernel gfx1201 di stew675](https://github.com/stew675/llama-cpp-rdna-boosts/commit/5f47521b209895eb1dc9f1bbc413d9b1057cc7ed), [confini di chunk](https://github.com/stew675/llama-cpp-rdna-boosts/commit/2fd7854bac0cc306925d7b9dda90e3ae1fc0bcb8).

Prototipo INT8 e strumentazione rimossi dalla build e conservati in D:/Progetti/NariQ HIP/archive/c11-trellis-prefill-i8.patch e c11-prefill-profile.patch. Verdetto C11: mantenere il sorgente di produzione e il prefill FP16 di C9.


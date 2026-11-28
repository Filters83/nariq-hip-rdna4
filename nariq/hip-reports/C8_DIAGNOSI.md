# C8. Unione di llama.cpp master

28/11/2026. Riferimento HIP ccd0f9a25, integrato nel worktree spec col merge 502e7cd5f. Il fetch autorizzato di upstream ha portato master a ec3dac264, con 24 commit da unire. Merge finale 57494cec9, con 11 conflitti risolti. I cherry-pick #30139 e #32224 sono presenti anche nella storia upstream come 7b74cb92d e 8d19519d4.

Ho mantenuto le scale FP8/NVFP4 di master nel loader, nel grafo e nelle fusioni CUDA. Trellis mantiene i suoi loader, buffer e operatori, compresa la testa a bande del target usata da DFlash. Il dispatch WMMA GQA 6 è inserito nella nuova funzione di selezione ncols2 di master. La fusione dei prodotti Trellis e l'euristica MMQ della bozza restano attive. Le modifiche Vulkan sono quelle risultanti dall'unione.

## Evidenza provvisoria

- Build HIP riuscita. Log c2-results/Codex_C8_hip_build.log.
- TRELLIS su ROCm0 392/392 per base e merge.
- Logits teacher-forced, stesso prompt e microbatch 7, 36 vettori. Top-1 36/36, ID greedy uguali, KL media 6,6813e-5, massima 2,6924e-4. La massima differenza assoluta è 0,14339; gli SHA-256 del primo merge sono diversi. I test precedenti di ripetibilità erano bit per bit, quindi il solo top-1 non chiude il criterio C8.
- ec3dac264 cambia l'ordine delle riduzioni FP32 in HIP anche nei kernel GDN e di normalizzazione. È una possibile causa da isolare. Flash Attention risulta disabilitata nella cattura dei logits, quindi la selezione della sua tile non spiega questo confronto.

### Validazione del merge senza sonda

| Gruppo ROCm0 | ccd0f9a25 | Merge ec3dac264 |
| --- | ---: | ---: |
| TRELLIS | 392/392 | 392/392 |
| TRELLIS_GET_ROWS | 42/42 | 42/42 |
| FLASH_ATTN_EXT | 4444/4444 | 4445/4445 |
| MUL_MAT | 2791/2791 | 2815/2815 |
| GET_ROWS | 239/239 | 239/239 |

Sul riferimento locale e sul candidato, g1 con GPU_RESOURCE_CACHE_SIZE=0, -tb 1 e bozza a 6 mostra 49,07 / 48,17 / 51,08 -> 49,96 / 47,90 / 51,28 ms/ciclo. Prefill 32K 30,94 -> 30,73 s. Picco dedicato/condiviso invariato a 13,3722 + 0,5430 GiB. Tutti entro il 2% sia nella comparazione appaiata sia rispetto al riferimento storico. Il launcher run-nariq-hip-server.cmd ha avviato il server, che ha risposto con get_weather, Roma, celsius. tools_bench.py --cases call ha ottenuto il tool call in entrambe le richieste per ogni binario.

### Isolamento delle riduzioni FP32

La sola variazione della sonda è il ritorno all'ordine XOR precedente per le riduzioni float su gfx1200/gfx1201. Il percorso DPP rimane per gli interi e per le altre architetture HIP. I 36 vettori del riferimento ccd0f9a25 e della sonda hanno lo stesso SHA-256 a79f5f3ce4d987e029c51066dd8089dd0d1896a4024f85678b404d2d0baff162. Il confronto raw e quello della sonda isolano la regressione a ec3dac264 su RDNA4 per il caso catturato. Log c2-results/Codex_C8_probe_logits.log.

Build CPU separata (HIP/CUDA/Vulkan disabilitati) riuscita con test-trellis 1/1. Log c2-results/Codex_C8_cpu_build.log.

### Esito finale

Merge 57494cec9 accettato. Ricompilato HIP, con banner 1.1.0-dev build 12906 e commit 57494cec9. Le verifiche sulla build con ordine FP32 preservato ripetono TRELLIS 392/392, TRELLIS_GET_ROWS 42/42, FLASH_ATTN_EXT 4445/4445, MUL_MAT 2815/2815 e GET_ROWS 239/239. Il launcher e tools_bench con due richieste restituiscono get_weather per Roma in gradi Celsius.

g1 finale: 49,06 / 47,90 / 51,26 ms per ciclo e prefill 32K 30,91 s. Il riferimento misurato nella stessa sessione era 49,07 / 48,17 / 51,08 ms e 30,94 s. Il caso con delta peggiore è +0,36%. Rispetto allo storico tutti i valori sono entro il 2%. Accettati/proposti identici per tutti i casi: 273/658, 271/668, 279/618. Picchi GPU 13,3722 GiB dedicati e 0,5430 GiB condivisi, identici al byte.

Log sotto c2-results/Codex_C8_probe_* e Codex_C8_version_*. Prossimo compito C9.

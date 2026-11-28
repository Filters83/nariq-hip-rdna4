# C6. Prodotto Trellis di verifica da 2 a 8 token

28/11/2026, Codex. Primo prototipo su RX 9070 gfx1201, Windows, ROCm 10.2.0. Il merge con nariq-hip ha confermato la base 638a9662b, già condivisa dal ramo nariq-hip-spec. Build 12869 ricompilata prima delle prove.

## Prototipo

GGML_TRELLIS_HIP_C6=1 seleziona otto wave32 per blocco, ciascuna su 16 righe e tutto K. Ogni wave carica quattro tile consecutivi con lettura anticipata, passa i codici nella propria LDS e usa WMMA INT8 con quantizzazione e metadati di k_quant_i8. Conserva correzione dello zero point per 32 ingressi e accumulo FP32. L'ordine di accumulo è fisso e distinto dal controllo, che combina i parziali delle wave. Nessuna somma atomica.

Il dispatch richiede RDNA4, INT8 abilitato, 2–8 token, K multiplo di 64, N multiplo di 16 e almeno 4096 righe. La proiezione delta-net da 48 righe e i controlli a 1, 16 e 512 token usano i percorsi della base. A due token il controllo usa FMA e il candidato quantizza le attivazioni. Hash e formula di decodifica sono gli stessi dell'implementazione esistente. Non sono state ripetute le ablation o le varianti già scartate del vecchio verificatore.

## Test contro CPU

test-backend-ops test -b ROCm0 -o TRELLIS, base 380/380 e prototipo 392/392. I 12 casi aggiunti coprono le forme FFN del modello TRL3 e TRL4 in entrambi i versi a 2, 6 e 8 token. I 18 casi MLP già presenti sono etichettati TRELLIS nel log e passano. Le loro dimensioni non attivano il nuovo kernel. Logits e accettazione sul modello, e identità bit per bit tra avvii, restano da verificare prima di un'eventuale integrazione.

## Prestazioni

test-backend-ops perf -b ROCm0 -o TRELLIS. Stessi 56 casi in una sessione per build, con 1–8 e 16 token sulle sei forme richieste e due controlli a 512 token. Microsecondi per operazione.

| Forma | Token | Base | Prototipo | Variazione |
| --- | ---: | ---: | ---: | ---: |
| TRL3 5120 -> 17408 | 6 | 130,78 | 116,84 | −10,7% |
| TRL3 17408 -> 5120 | 6 | 135,74 | 167,01 | +23,0% |
| TRL4 5120 -> 17408 | 6 | 129,46 | 118,31 | −8,6% |
| TRL4 17408 -> 5120 | 6 | 136,32 | 162,95 | +19,5% |
| TRL3 5120 -> 17408 | 7 | 131,31 | 117,87 | −10,2% |
| TRL3 17408 -> 5120 | 7 | 136,58 | 166,98 | +22,3% |
| TRL2 5120 -> 15488 | 6 | 112,86 | 110,56 | −2,0% |
| TRL5 5120 -> 48 | 6 | 8,22 | 8,45 | +2,8% |
| TRL3 5120 -> 17408 | 512 | 1174,47 | 1173,49 | −0,1% |
| TRL3 17408 -> 5120 | 512 | 1280,65 | 1283,03 | +0,2% |

In salita TRL3 il guadagno si vede da 3 a 8 token. A 2 token la salita peggiora (119,01 -> 123,44 µs) e la discesa migliora (199,72 -> 176,67 µs) rispetto a FMA. La discesa peggiora da 3 a 8 token rispetto al verificatore INT8. I 21 controlli, su cui il percorso è identico, mostrano scostamento mediano −0,2% e intervallo da −4,6 a +2,8%. La dispersione dei controlli indica la scala della variabilità fra i due avvii.

## Esito

Soglie a sei token aperte (110 µs in salita e 115 µs in discesa). Il prototipo è archiviato. Il sorgente è tornato alla base. Il dispatch lancia 136 blocchi in salita e 40 in discesa, dove K è più di tre volte più lungo. Il parallelismo ridotto è una spiegazione da verificare con risorse e ISA, perché questa prova non ha misurato l'occupazione effettiva.

L'eventuale seconda prova può isolare la salita sui 3–8 token e misurare separatamente, per la discesa, uno split-K da due o quattro parti con somma in ordine fisso. Il frazionamento serve a esporre più blocchi mantenendo il caricamento a quattro tile e l'accumulo per wave. La scelta va verificata prima sui microbenchmark e nei test, poi eventualmente sul modello.

Patch del prototipo in c2-results/c6-full-k-i8.patch, matrice e casi aggiuntivi in c2-results/c6-full-k-tests.patch. Log Codex_C6_*.log, aggregatore c6-summary.py e tabella completa c6-summary.txt, tutti in c2-results. Fine della prima prova, prima dell'integrazione, di llama-bench sul candidato e della suite g1.

Build pulita ripristinata e verificata. I target llama-server, llama-bench e test-backend-ops compilano dalla base 638a9662b, dopo il rilascio del lock dell'altro lavoro.

## Seconda prova C6. Split-K

28/11/2026. Sullo stesso eseguibile, ripetuti 24 casi TRL3/TRL4 in salita e discesa da 3 a 8 token, con base, K intero e 2/4 split. Lo split divide gruppi integri di quattro tile tramite blockIdx.y. Ogni wave accumula 16 righe della propria parte. Le somme FP32 degli split seguono l'ordine crescente in k_sum_splits. Le proiezioni strette seguono il percorso precedente.

| Forma, 6 token | Base | K intero | 2 split | 4 split |
| --- | ---: | ---: | ---: | ---: |
| TRL3 5120 -> 17408 | 135,01 µs | 123,22 µs | 116,28 µs | 115,09 µs |
| TRL3 17408 -> 5120 | 134,68 µs | 178,10 µs | 125,34 µs | 119,12 µs |
| TRL4 5120 -> 17408 | 129,07 µs | 120,00 µs | 118,27 µs | 114,54 µs |
| TRL4 17408 -> 5120 | 135,21 µs | 164,37 µs | 125,93 µs | 117,08 µs |

Gli obiettivi TRL3 di 110/115 µs restano aperti. Quattro split migliorano tutte le 24 forme e battono la base in entrambe le direzioni. Mediane sui 3–8 token per TRL3 −11,3% / −11,8%, per TRL4 −11,2% / −13,4%. Superato il criterio alternativo per la verifica sul modello. Due e quattro split passano entrambi 392/392 contro CPU.

Con trellis_ru.py puntato al worktree spec, per TRL3 il compilatore riporta VGPR 64 -> 77, SGPR 23 -> 30 e LDS 9728 -> 3072 byte. Per TRL4, VGPR 63 -> 80, SGPR 22 -> 30 e LDS 10240 -> 4096 byte. Occupancy 16 e scratch zero per tutti e quattro. È il dato del compilatore, non l'occupazione effettiva della GPU.

La versione di integrazione calcola i gruppi da 128 righe e sceglie la prima opzione 1, 2 o 4 che arriva a 320 gruppi, con un massimo di quattro anche sotto soglia. Nelle forme misurate sono 544 e 160 gruppi. Dispatch solo su RDNA4, INT8, 3–8 token, K allineato a 64 e almeno 32 gruppi di righe, con almeno un gruppo K per split. GGML_TRELLIS_HIP_C6=0 seleziona il verificatore INT8 precedente. GGML_TRELLIS_HIP_I8=0 mantiene il ripiego FMA.

### Correttezza e llama-bench

Selezione automatica 392/392. Test NariQ contro CPU con microbatch 7, prompt identico e generazione teacher-forced. Entrambi i percorsi HIP hanno 36/36 top-1 e stessi ID greedy. KL massima base 0,00017094, candidato 0,00012384. Due processi indipendenti del candidato hanno logits FP32 identici (SHA-256 a79f5f3ce4d987e029c51066dd8089dd0d1896a4024f85678b404d2d0baff162). Test limitato a questa cattura.

| llama-bench, 5 ripetizioni | Fallback, t/s | Candidato, t/s |
| --- | ---: | ---: |
| pp1 | 32,79 ± 0,49 | 32,78 ± 0,38 |
| pp5 | 111,90 ± 2,83 | 121,36 ± 2,59 |
| pp7 | 153,20 ± 2,50 | 168,16 ± 3,09 |
| pp9 | 193,19 ± 3,10 | 193,71 ± 3,24 |
| pp13 | 268,81 ± 4,58 | 259,16 ± 7,10 |

pp7 supera 165 t/s. pp13 esce dalla finestra C6 e ha un valore più basso in questa coppia. La differenza richiede ripetizioni per attribuire una regressione.

### Suite g1 _c6 e decisione

Stessi prompt, seed, server e impostazioni _tb1, contesto 114688, DFlash2 a sei proposte, temperatura 0,8, rigetto probabilistico, LLAMA_DFLASH_MMQ=2 e -tb 1. La copia del runner nel worktree spec punta alla build staged del candidato; il fallback si ottiene dallo stesso binario con GGML_TRELLIS_HIP_C6=0. Il primo avvio del fallback si era fermato nel preflight per un import VRAM relativo al percorso originale. Corretto il percorso, due coppie completate in ordine fallback/candidato e candidato/fallback.

| g1, 384 token | Fallback, t/s | Candidato, t/s | Accettati/proposti fallback -> candidato |
| --- | ---: | ---: | ---: |
| Chat, seed 42 | 67,51 / 67,56 | 68,08 / 68,06 | 283/595 -> 275/643 |
| Chat, seed 173 | 70,95 / 70,97 | 62,63 / 62,54 | 285/584 -> 262/715 |
| 32K, seed 42 | 63,31 / 61,29 | 63,73 / 63,14 | 278/626 -> 273/658 |

I conteggi si ripetono tra avvii. Con seed 173 l'accettazione scende da 48,8% a 36,6%. I contatori del server misurano 98 -> 120 cicli per 384 token. Il costo medio per ciclo scende da circa 55,1 a 51,0 ms, ma i token per ciclo passano da 3,918 a 3,200. Il throughput cala dell'11,8%. A 32K il prefill è 33,25–33,48 s con fallback e 33,44–33,50 s col candidato. Il picco di memoria del processo resta 13,3788 GiB dedicati e 0,2656 GiB condivisi in tutti e quattro gli avvii. Riferimento storico _tb1, 68,11 / 71,37 / 63,27 t/s e 32,984 s di prefill a 32K.

Nella ripetizione a ordine inverso di llama-bench, pp13 261,76 -> 263,07 t/s e pp7 147,33 -> 163,22 t/s. Il guadagno pp7 si ripete e la soglia 165 è superata in una delle due coppie. La flessione iniziale pp13 non si ripete. Il confronto HIP fallback contro HIP candidato sugli stessi token mostra KL massima 0,00022228 e 36/36 top-1. L'identità bit a bit fra avvii del candidato convive con differenze numeriche rispetto al fallback. La suite non attribuisce quanto del calo di accettazione derivi dalle probabilità del target e quanto da quelle della bozza. La testa Trellis condivisa può usare il percorso C6 su entrambe.

Decisione. Il criterio microbenchmark ha autorizzato la verifica del candidato come predefinito nella build locale. I risultati g1 bloccano il predefinito sul ramo, per la perdita ripetuta in chat e la mancata parità di accettazione. La patch del predefinito è in c2-results/c6-split-default.patch; la versione con split espliciti in c2-results/c6-split-k-i8.patch. Risultati g1 in c2-results/c6-g1 e c6-g1-summary.txt. La build staged da prova è conservata separatamente in c2-results/c6-stage.

Ripristino verificato. Worktree nariq-hip-spec pulito a 638a9662b e build base ricompilata per llama-server, llama-bench, test-backend-ops e test-trellis-model.

## Isolamento del calo di accettazione

A/B g1 sullo stesso eseguibile staged, con gli stessi prompt, seed e parametri della seconda prova. La modalità testa riconosce output.weight e output.band*; corpo esclude quegli stessi tensori. TRL3/4 attiva C6 soltanto nel corpo e per quei due tipi.

| g1 | Fallback | Solo testa | Solo corpo | Corpo TRL3/4 |
| --- | ---: | ---: | ---: | ---: |
| Chat seed 42, t/s | 69,57 | 70,24 | 69,80 | 69,93 |
| Chat seed 173, t/s | 73,75 | 73,98 | 64,21 | 70,73 |
| 32K, t/s | 63,71 | 63,93 | 65,06 | 72,95 |
| Chat seed 173, accettati/proposti | 285/584 | 285/584 | 262/715 | 275/637 |

Solo testa mantiene i conteggi del fallback in tutti e tre i casi. Solo corpo riproduce i conteggi del C6 completo della seconda prova (275/643 in chat42, 262/715 in chat173, 273/658 a 32K). La variazione numerica nel corpo del target è quindi sufficiente a riprodurre la perdita osservata, anche con testa invariata. TRL3/4 migliora il caso 32K di questo campione, ma resta sotto il fallback in chat173 e altera l'accettazione. I risultati per queste tre restrizioni provengono da un avvio per modalità.

### Candidato con ordine preservato

GGML_TRELLIS_HIP_C6=ordered associa a ogni split gli stessi blocchi K della wave originale. Con otto wave, lo split s prende i blocchi s, s+8, s+16 e così via. Il kernel mantiene l'organizzazione per righe della nuova implementazione, la lettura anticipata e la LDS privata per wave. k_sum_splits somma gli otto parziali nello stesso ordine della base. Il controllo è GGML_TRELLIS_HIP_C6=0 o variabile assente. La nuova modalità si applica a 3–8 token sui casi in cui il vecchio verificatore non fa un ulteriore split-K; gli altri restano sul percorso precedente.

392/392 test contro CPU. Due avvii separati, fallback e ordinato, con gli stessi token teacher-forced e ubatch 7 danno 36 vettori FP32 identici byte per byte (SHA-256 b091a1cbcae9aac2fe211f3b2d8933fbc02eff63300e33831105926bc3c09f4e).

| 6 token, µs | Fallback | Ordinato |
| --- | ---: | ---: |
| TRL3 5120 -> 17408 | 129,37 | 122,49 |
| TRL3 17408 -> 5120 | 132,86 | 128,36 |
| TRL4 5120 -> 17408 | 129,17 | 119,72 |
| TRL4 17408 -> 5120 | 133,59 | 123,48 |

Artefatti in c2-results/c6-isolation.patch, c6-ordered.patch, c6-order-logits-hash.txt e nei log Codex_C6_iso_* e Codex_C6_order_*.

### Suite g1 e decisione

Due ripetizioni per modalità sullo stesso binario, in ordine ordinato/base/base/ordinato, 384 token per caso. Velocità media delle due ripetizioni.

| Caso | Base, t/s | Ordinato, t/s | Guadagno | Accettati/proposti, entrambi |
| --- | ---: | ---: | ---: | ---: |
| Chat seed 42 | 69,80 | 71,03 | +1,74% | 283/595 |
| Chat seed 173 | 73,43 | 74,77 | +1,83% | 285/584 |
| Contesto 32K | 63,41 | 64,93 | +2,40% | 278/626 |

Picco identico di memoria GPU dedicata (13,3788 GiB) e condivisa (0,2656 GiB). Prefill del caso lungo tra 32,02 e 32,12 s nelle quattro prove.

| llama-bench, t/s, 5 ripetizioni | Base | Ordinato |
| --- | ---: | ---: |
| pp1 | 32,56 | 32,55 |
| pp5 | 112,15 | 114,26 |
| pp7 | 153,63 | 156,15 |
| pp9 | 193,99 | 192,84 |
| pp13 | 269,94 | 268,66 |

Il candidato batte il riferimento in tutti i 16 casi del microbenchmark (TRL3/TRL4, salita/discesa, 3/6/7/8 token) e ripristina i conteggi di accettazione in tutta la suite g1. Restano aperti gli obiettivi 110/115 µs, pp7 a 165 t/s e +8% in chat. Il candidato rimane sperimentale e si abilita con GGML_TRELLIS_HIP_C6=ordered nella shell di avvio. Build locale in c2-results/c6-ordered-stage/llama.cpp-nariq-hip-win-x64-638a9662b, riepilogo in c2-results/c6-ordered-summary.txt. Patch locale su 638a9662b.

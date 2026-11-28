# C10. Cache del server e checkpoint del prefisso

Base C9 8f642c748 su HIP RDNA4. Nessuna modifica agli script di OpenClaw. I due casi sono riprodotti localmente con c2-results/c10-cache.py (runner sotto gpu.lock in c2-results/c10-measure.py).

## Difetti riprodotti

- Profilo standard, cache a 12 posti e min-step 8192. Con circa 49K token e 14 cambi di coda, la base conservava già il checkpoint al token 12280. Cambiando il primo messaggio utente ha rielaborato 36880 token in 40,514 s. Cambiando l'ultimo ne ha rielaborati 34 in 0,442 s.
- Prova di pressione, stesso tetto di 12 checkpoint e min-step 2048 per saturarli con 16 messaggi separati. Il log mostra l'evizione del checkpoint del prefisso al token 12280. Dopo una modifica al primo messaggio utente, C9 rielabora 48859 token in 63,671 s e riusa zero token. Una modifica all'ultimo messaggio rielabora invece 33 token.
- Nove stringhe di stop su una lista deterministica con DFlash2. Dopo Portugal, Greece, Switzerland e Austria restano rispettivamente 3, 4, 3 e 5 token oltre lo stop. Le richieste successive rielaborano 12, 16, 28 e 33 token. Le altre cinque si fermano su un confine pulito e rielaborano un token.

## Modifica

La [PR #32771](https://github.com/ggml-org/llama.cpp/pull/32771) è ancora aperta e non è inclusa nel master unito da C8. Adattata per rinviare la rimozione dalla memoria fino a quando il controllo dello stop determina la lunghezza effettiva. Questo evita due rollback per lo stesso round sui modelli ricorrenti. Le statistiche di accettazione continuano a contare il round già accettato.

Il checkpoint del prefisso coincide con il confine tokenizzato tra sistema/tool e primo messaggio utente. Si riserva uno dei posti esistenti con almeno due posti configurati. Cambi nel prefisso invalidano il checkpoint con la stessa verifica dei token comuni che il server applica agli altri. Il formato su disco e il tetto della cache restano gli stessi. LLAMA_SERVER_PREFIX_CHECKPOINT=0 torna all'evizione precedente.


## Confronto con la correzione

| Prova a circa 49K | Base C9 | C10 attivo | C10 con prefisso disattivato |
| --- | ---: | ---: | ---: |
| Ultimo messaggio, token rielaborati | 33 | 33 | 33 |
| Ultimo messaggio, prefill | 0,593 s | 0,588 s | 0,595 s |
| Primo messaggio utente dopo il prefisso, token riusati | 0 | 12280 | 0 |
| Primo messaggio utente dopo il prefisso, token rielaborati | 48859 | 36579 | 48859 |
| Primo messaggio utente dopo il prefisso, prefill | 63,671 s | 51,252 s | 64,635 s |
| Picco working set | 18,7594 GiB | 18,7594 GiB | 18,7587 GiB |

Testo e motivazione di arresto identici per prime, modifica di coda e modifica del primo messaggio utente con seed 42. Il checkpoint conservato pesa 184,672 MiB e usa uno dei dodici posti esistenti. L'aumento di working set rispetto a C9 è 0 byte nella prova di pressione. Il contatore privato a fine prova scende di 0,09 MiB. Picchi WDDM uguali tra i tre avvii della prova di pressione, 11,3818 GiB dedicati e 2,5118 GiB condivisi. Il profilo di memoria della suite g1 è misurato separatamente.

Tutti e nove gli stop conservano lo stesso testo della base. Per i quattro che prima lasciavano token inattesi, la cache torna agli esatti 33/37/49/54 token e le richieste successive rielaborano un solo token, come negli altri cinque. Il ripiego del checkpoint ha lo stesso esito perché mantiene la correzione dello stop.

## Gate g1 ed esito

La prima g1 dopo le prove di pressione presentava ricollocazione WDDM e un rallentamento. Ho ricostruito il server da C9 e ripetuto il confronto in ordine base/candidato e candidato/base. Modello, KV, buffer di calcolo, dimensioni di contesto e checkpoint sono identici nei log. Le due build sotto questo profilo misurano gli stessi picchi GPU, 11,4034 GiB dedicati e 2,5118 GiB condivisi, diversi dalla partizione 13,3722 + 0,5430 di C9 nella sessione precedente. Stessi conteggi di accettazione e stesse lunghezze di ragionamento g1.

| Prova | Chat 42, ms/ciclo | Chat 173, ms/ciclo | 32K, ms/ciclo | Prefill 32K |
| --- | ---: | ---: | ---: | ---: |
| C9, coppia 1 | 54,10 | 55,68 | 70,67 | 36,85 s |
| C10, coppia 1 | 54,05 | 55,81 | 73,55 | 37,18 s |
| C10, coppia 2 | 54,15 | 55,49 | 73,93 | 36,51 s |
| C9, coppia 2 | 53,78 | 52,90 | 72,09 | 37,05 s |
| C10, rollback anticipato dove possibile | 53,86 | 55,54 | 73,52 | 36,63 s |

La correzione della cache passa i test funzionali, ma il ciclo 32K del candidato è più lento del 4,1% e del 2,6% nelle due coppie. Il tentativo con rollback anticipato dove possibile resta circa il 3,0% sopra la media di C9 nella stessa sessione. Il confronto non permette di attribuire la causa del delta, ma non dimostra il gate g1 invariato. C10 resta fuori dal ramo.

Archivio D:/Progetti/NariQ HIP/archive/c10-cache-prefix-and-stop.patch e c10-cache-guarded-rollback.patch. Entrambe le patch passano git apply --check sulla base C9. Sorgenti e build ripristinati a C9 per C11. Log Codex_C10_* e c6-g1/g1-hip-n6-t0.8-c10-* sotto c2-results.

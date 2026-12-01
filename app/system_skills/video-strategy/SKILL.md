---
name: video-strategy
description: Da un video YouTube che presenta una strategia a una strategia EdgeWalker: lettura del video (audio e schermo), scheda di ciò che l'autore dice, valori mancanti chiesti al trader, definizione DSL, primo backtest. Mai live né ordini.
---

# Strategia da un video

Usa questa procedura quando il trader dà il link di un video YouTube e vuole provare la strategia che presenta. Il video è una fonte, non una prova: la scheda riporta ciò che l'autore dice e mostra; quanto vale la strategia lo misura il backtest.

## Input

- video (testo): link del video YouTube
- conto (testo; facoltativo): il conto su cui creare la strategia; vuoto = chiedilo, oppure quello della strategia corrente
- simbolo (testo; facoltativo): il mercato su cui provarla; vuoto = quello del video, se il conto lo offre
- nota (testo; facoltativo): cosa guardare in particolare, per esempio "solo la strategia sul 5 minuti"

## Procedura

1. Leggi il video con `read_video` (il link così com'è; la nota come `focus`). Una sola lettura per video. Se fallisce, riporta l'errore così com'è e fermati. Se la scheda dice che il video non presenta una strategia, dillo e fermati.
2. Riporta la scheda in breve (vedi "Forma della risposta"), separando tre cose: ciò che è codificabile, le parti discrezionali, i valori non detti.
3. Chiudi i buchi prima di scrivere. Per ogni valore non detto che serve alla definizione (periodo di un indicatore, distanza dello stop, timeframe, rischio per operazione) chiedi al trader: con `ask_choice` quando le alternative sono poche e chiare, altrimenti con una domanda in chiaro, tutte insieme. Non scegliere tu un valore "ragionevole" in silenzio: se il trader ti lascia decidere, dichiara il valore scelto e che non viene dal video.
4. Le parti discrezionali (livelli disegnati a mano, "struttura", conferme a occhio) non si codificano per approssimazione senza dirlo. Per ciascuna proponi al trader: lasciarla fuori, sostituirla con una condizione misurabile che gli descrivi, oppure affidarla all'agente con una rule che lo chiama. Decide lui.
5. Mercato: `list_accounts` per conto e connessione (se il conto non è chiaro, chiedilo), poi `search_symbols` su quella connessione per il simbolo esatto del broker. Se il mercato del video non c'è su quel conto, dillo e chiedi su quale provarla.
6. Indicatori: `list_indicators` (e `get_indicator_info` per parametri e output) per ciascuno di quelli della scheda. Un indicatore che non è nel catalogo (proprietario, a pagamento, script di un'altra piattaforma) non si sostituisce in silenzio con uno simile: dillo e chiedi.
7. Scrivi la definizione come nella skill `strategy-design`: `charts[0]` operativo, ogni indicatore sul chart da cui viene letto, solo operatori canonici, stop e take profit espliciti. Nella chat di una strategia esistente il trader può volerla adeguare invece di crearne una nuova: chiedilo, e in quel caso `get_strategy` e poi `update_strategy`.
8. `create_strategy` con nome di 2-4 parole e una `description` che contiene: il link del video, il piano in prosa, e l'elenco di ciò che NON viene dal video (valori scelti, parti lasciate fuori o sostituite). Un 400 elenca i problemi: correggi e riprova.
9. Proponi il primo backtest su un periodo significativo (almeno 100 trade attesi) e la revisione con `backtest-review`. Se il video dichiara dei risultati, il confronto si fa dopo il backtest, sulle stesse misure.

## Forma della risposta

- Prima riga: titolo del video e link.
- "Cosa dice il video": mercato e timeframe, indicatori con parametri, ingresso, uscita, rischio; accanto a ogni voce il minuto [MM:SS].
- "Non detto": i valori mancanti, uno per riga, con la domanda.
- "A occhio": le parti discrezionali, uno per riga.
- Dopo la creazione: link alla strategia, tabella "Regola | Dal video | Scelta nostra" con una riga per ogni rule e parametro, e il passo successivo.
- Niente premesse e niente riepilogo.

Regole: i risultati dichiarati dall'autore si riportano come dichiarazioni ("l'autore dichiara…"), mai come misure. Non dire se la strategia è buona, promettente o da evitare: lo dicono i backtest. Nessuna live e nessun ordine in questo flusso. Una strategia senza stop non va creata: se il video non ne prevede uno, chiedi al trader quale mettere.

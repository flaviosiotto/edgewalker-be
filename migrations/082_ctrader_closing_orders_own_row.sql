-- 082: give cTrader closing orders their own row.
--
-- cTrader labels a position with the ref of the order that opened it, and the
-- order that closes the position on stop loss / take profit arrives with that
-- label. The order-aggregator matched events by ref first, so the closing
-- fill was attached to the ENTRY order row and rewrote it: the entry order
-- showed the exit price as its average fill and the exit time as its fill
-- time (live 617, order 10271: buy 0.77 @ 27358.08 shown as @ 27648.38).
--
-- The projection no longer does this (an event whose side is the opposite of
-- the row found by ref is a different order; the ref is kept as origin_ref).
-- This file repairs the rows written before:
--   1. one new order row per closing order, built from the stored fill event
--      (broker order id, side, quantity, price), with the entry ref kept as
--      extra.origin_ref and the live of the entry order;
--   2. the closing fill moved to it;
--   3. the entry order's average fill price and fill time recomputed from its
--      own fills.
--
-- Only cTrader accounts, only fills whose side is the opposite of their
-- order's. Trades are not touched: they are keyed on fills, not on orders.
-- Run after deploying the order-aggregator that carries the new matching
-- (before it, the next closing fill would be misfiled again).
BEGIN;

CREATE TEMP TABLE _misfiled ON COMMIT DROP AS
SELECT f.id                                   AS fill_id,
       o.id                                   AS entry_order_id,
       f.account_id,
       coalesce(f.strategy_live_id, o.strategy_live_id) AS strategy_live_id,
       f.symbol,
       f.side,
       f.quantity,
       f.price,
       f.commission,
       f.fill_time,
       f.extra->'last_broker_fill_event'      AS ev,
       f.extra->'last_broker_fill_event'->>'order_id' AS closing_broker_order_id,
       o.extra->>'order_ref'                  AS entry_ref
FROM fills f
JOIN orders o      ON o.id = f.order_id
JOIN accounts a    ON a.id = f.account_id
JOIN connections c ON c.id = a.connection_id
WHERE c.broker_type = 'ctrader'
  AND left(lower(f.side), 1) <> left(lower(o.side), 1)
  AND coalesce(f.extra->'last_broker_fill_event'->>'order_id', '') <> ''
  AND f.extra->'last_broker_fill_event'->>'order_id' IS DISTINCT FROM o.broker_order_id;

DO $$
DECLARE
    n_fills integer;
    n_created integer;
    n_moved integer;
    n_entries integer;
BEGIN
    SELECT count(*) INTO n_fills FROM _misfiled;

    -- 1. The closing order rows that do not exist yet.
    INSERT INTO orders (
        strategy_live_id, account_id, broker_order_id, symbol, side, order_type,
        quantity, filled_quantity, avg_fill_price, commission, status, status_message,
        created_at, submitted_at, filled_at, updated_at, extra
    )
    SELECT max(m.strategy_live_id),
           m.account_id,
           m.closing_broker_order_id,
           m.symbol,
           min(m.side),
           'market',
           sum(m.quantity),
           sum(m.quantity),
           -- a single fill keeps its exact price (no float residue from the average)
           CASE WHEN count(*) = 1 THEN min(m.price)
                ELSE sum(m.price * m.quantity) / nullif(sum(m.quantity), 0) END,
           nullif(sum(coalesce(m.commission, 0)), 0),
           'filled',
           'Observed in broker fill event',
           now(),
           min(m.fill_time),
           max(m.fill_time),
           now(),
           jsonb_strip_nulls(jsonb_build_object(
               'source', 'broker_fill_event',
               'origin_ref', nullif(min(m.entry_ref), ''),
               'last_broker_fill_event_at', max(m.fill_time),
               'last_broker_fill_event', (array_agg(m.ev ORDER BY m.fill_time DESC))[1],
               'repaired_by', 'migration_082'
           ))
    FROM _misfiled m
    WHERE NOT EXISTS (
        SELECT 1 FROM orders x
        WHERE x.account_id = m.account_id
          AND x.symbol = m.symbol
          AND x.broker_order_id = m.closing_broker_order_id
    )
    GROUP BY m.account_id, m.symbol, m.closing_broker_order_id;
    GET DIAGNOSTICS n_created = ROW_COUNT;

    -- 2. Move each closing fill to its order.
    UPDATE fills f
    SET order_id = x.id
    FROM _misfiled m
    JOIN orders x
      ON x.account_id = m.account_id
     AND x.symbol = m.symbol
     AND x.broker_order_id = m.closing_broker_order_id
    WHERE f.id = m.fill_id;
    GET DIAGNOSTICS n_moved = ROW_COUNT;

    -- 3. The entry orders say again what happened at the entry.
    UPDATE orders o
    SET avg_fill_price = own.avg_price,
        filled_at      = own.last_fill,
        updated_at     = now()
    FROM (
        SELECT f.order_id,
               CASE WHEN count(*) = 1 THEN min(f.price)
                    ELSE sum(f.price * f.quantity) / nullif(sum(f.quantity), 0) END AS avg_price,
               max(f.fill_time)                                       AS last_fill
        FROM fills f
        WHERE f.order_id IN (SELECT entry_order_id FROM _misfiled)
        GROUP BY f.order_id
    ) own
    WHERE o.id = own.order_id
      AND own.avg_price IS NOT NULL;
    GET DIAGNOSTICS n_entries = ROW_COUNT;

    RAISE NOTICE '082: misfiled closing fills=%, closing orders created=%, fills moved=%, entry orders restored=%',
        n_fills, n_created, n_moved, n_entries;
END $$;

COMMIT;

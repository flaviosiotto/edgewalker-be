-- 081: one fill row per broker execution.
--
-- The same broker execution could be stored twice when it reached the
-- order-aggregator once from the broker's push event and once from the
-- history resync and the two events resolved to different order rows (live
-- 617, 18/12/2026: cTrader deal 16068763 → fills 10971 and 10972 → two
-- identical trades). Uniqueness was only checked in application code, inside
-- the order the event had resolved to.
--
-- This file
--   1. removes the duplicated fills, keeping for each execution the row that
--      carries the live attribution (else the oldest);
--   2. removes the trades built on the removed fills and repoints the ones
--      that used them as entry;
--   3. removes the order rows that only existed to hold a removed fill;
--   4. adds the unique index that makes the database refuse a second row.
--
-- The key includes the symbol: some brokers number trades per instrument.
--
-- Safe to run BEFORE deploying the order-aggregator: the old code then fails
-- on the duplicate insert instead of writing it. The new code looks the fill
-- up by this key before inserting.
BEGIN;

UPDATE fills SET broker_fill_id = NULL WHERE broker_fill_id = '';

CREATE TEMP TABLE _dup_fills ON COMMIT DROP AS
SELECT id AS drop_id, keep_id, order_id AS drop_order_id
FROM (
    SELECT id,
           order_id,
           first_value(id) OVER (
               PARTITION BY account_id, symbol, broker_fill_id
               ORDER BY (strategy_live_id IS NULL), id
           ) AS keep_id
    FROM fills
    WHERE broker_fill_id IS NOT NULL
) ranked
WHERE id <> keep_id;

DO $$
DECLARE
    n_fills integer;
    n_trades_deleted integer;
    n_trades_exit_repointed integer;
    n_trades_entry_repointed integer;
    n_orders integer;
BEGIN
    SELECT count(*) INTO n_fills FROM _dup_fills;

    -- A trade closed by a removed fill whose kept twin closed no trade keeps
    -- its row and moves to the kept fill.
    UPDATE trades t
    SET exit_fill_id = d.keep_id
    FROM _dup_fills d
    WHERE t.exit_fill_id = d.drop_id
      AND NOT EXISTS (SELECT 1 FROM trades k WHERE k.exit_fill_id = d.keep_id);
    GET DIAGNOSTICS n_trades_exit_repointed = ROW_COUNT;

    DELETE FROM trades t USING _dup_fills d WHERE t.exit_fill_id = d.drop_id;
    GET DIAGNOSTICS n_trades_deleted = ROW_COUNT;

    UPDATE trades t SET entry_fill_id = d.keep_id FROM _dup_fills d WHERE t.entry_fill_id = d.drop_id;
    GET DIAGNOSTICS n_trades_entry_repointed = ROW_COUNT;

    DELETE FROM fills f USING _dup_fills d WHERE f.id = d.drop_id;

    DELETE FROM orders o
    WHERE o.id IN (SELECT drop_order_id FROM _dup_fills WHERE drop_order_id IS NOT NULL)
      AND o.extra->>'source' = 'broker_fill_event'
      AND NOT EXISTS (SELECT 1 FROM fills f WHERE f.order_id = o.id);
    GET DIAGNOSTICS n_orders = ROW_COUNT;

    RAISE NOTICE '081: fills removed=%, trades removed=%, trades moved to kept exit fill=%, trades with entry repointed=%, placeholder orders removed=%',
        n_fills, n_trades_deleted, n_trades_exit_repointed, n_trades_entry_repointed, n_orders;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_fills_account_symbol_broker_fill
    ON fills (account_id, symbol, broker_fill_id)
    WHERE broker_fill_id IS NOT NULL;

COMMENT ON INDEX uq_fills_account_symbol_broker_fill IS
    'One row per broker execution: account + symbol + broker fill id';

COMMIT;

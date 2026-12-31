-- 084: chat of the Options page.
--
-- A chat bound to an account and an option underlying (chat_type = "options",
-- scope "options" in agent-svc): the agent the trader picks on the Options
-- page reads the chain, values and proposes option strategies while the
-- trader watches the same legs in the builder. One more owner next to
-- strategy_id / backtest_id / live_id / studio_id, mutually exclusive by
-- construction (GET /chats/options creates at most one chat per account and
-- underlying). The chat_type enum is not native (VARCHAR): the new value
-- needs no DDL.
--
-- Run BEFORE deploying the backend (create_all adds tables, never columns).
BEGIN;

ALTER TABLE chat
    ADD COLUMN IF NOT EXISTS options_account_id INTEGER REFERENCES accounts(id) ON DELETE CASCADE;
ALTER TABLE chat
    ADD COLUMN IF NOT EXISTS options_underlying VARCHAR(64);
CREATE INDEX IF NOT EXISTS ix_chat_options_account_id ON chat (options_account_id);

COMMENT ON COLUMN chat.options_account_id IS 'Account of the Options page chat (chat_type options)';
COMMENT ON COLUMN chat.options_underlying IS 'Option underlying of the Options page chat, e.g. MNQZ6';

COMMIT;

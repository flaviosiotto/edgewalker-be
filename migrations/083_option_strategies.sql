-- 083: option strategies.
--
-- A set of option legs on one underlying, kept as one object: the thing the
-- trader builds on the Options page and the thing an agent proposes. Both
-- read and write the same rows, so a proposal of the agent shows up in the
-- builder and a strategy saved by the trader is visible to the agent.
--
-- status  draft      under construction or proposed, nothing sent
--         open       its legs are held (set from the positions: later phase)
--         closed     its legs are no longer held
--         discarded  set aside by the trader; kept so a proposal leaves a trace
-- source  user | agent: who wrote it first. agent_id / agent_name / strategy_id
--         say which agent and from which strategy chat (no foreign key: the
--         row outlives the agent).
-- legs    [{symbol, side, quantity, price}]: canonical option symbols on
--         `underlying`; price is the limit premium per unit, null = not set.
--
-- Run BEFORE deploying the backend (create_all would create the table
-- without the comments). No other service maps it.
BEGIN;

CREATE TABLE IF NOT EXISTS option_strategies (
    id           SERIAL PRIMARY KEY,
    user_id      INTEGER NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
    account_id   INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    underlying   VARCHAR(64) NOT NULL,
    name         VARCHAR(120) NOT NULL,
    template_id  VARCHAR(64),
    status       VARCHAR(16) NOT NULL DEFAULT 'draft',
    source       VARCHAR(16) NOT NULL DEFAULT 'user',
    agent_id     INTEGER,
    agent_name   VARCHAR(120),
    strategy_id  INTEGER,
    rationale    TEXT,
    legs         JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_option_strategies_user_id ON option_strategies (user_id);
CREATE INDEX IF NOT EXISTS ix_option_strategies_account_id ON option_strategies (account_id);

COMMENT ON TABLE option_strategies IS 'A set of option legs on one underlying, built by the trader or proposed by an agent';
COMMENT ON COLUMN option_strategies.status IS 'draft | open | closed | discarded';
COMMENT ON COLUMN option_strategies.source IS 'user | agent: who wrote it first';
COMMENT ON COLUMN option_strategies.rationale IS 'Why the strategy: the words of whoever proposed it';
COMMENT ON COLUMN option_strategies.legs IS '[{symbol, side, quantity, price}] canonical option symbols on underlying; price = limit premium per unit or null';

COMMIT;

-- Initial schema for Week 1: tickets and audit log

CREATE TABLE IF NOT EXISTS tickets (
    id VARCHAR(64) PRIMARY KEY,
    raw_text TEXT NOT NULL,
    channel VARCHAR(20) NOT NULL,
    customer_id VARCHAR(64) NOT NULL,
    intent VARCHAR(30),
    urgency VARCHAR(4),
    sentiment VARCHAR(20),
    order_id VARCHAR(64),
    is_repeat BOOLEAN DEFAULT FALSE,
    extracted_entities JSONB DEFAULT '{}',
    status VARCHAR(20) DEFAULT 'new',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    ticket_id VARCHAR(64) REFERENCES tickets(id),
    agent_name VARCHAR(30) NOT NULL,
    action VARCHAR(50) NOT NULL,
    details JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_tickets_customer ON tickets(customer_id);
CREATE INDEX idx_tickets_status ON tickets(status);
CREATE INDEX idx_audit_ticket ON audit_log(ticket_id);
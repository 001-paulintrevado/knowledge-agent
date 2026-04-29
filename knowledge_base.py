"""
Fabricated knowledge base for Lumina Analytics — a fictional SaaS data platform.
Builds an in-memory FAISS vector store from structured documents.
"""
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DOCUMENTS = [
    Document(
        page_content=(
            "Lumina Analytics is a cloud-based data analytics platform that helps "
            "businesses transform raw data into actionable insights. Founded in 2019 "
            "and headquartered in Austin, Texas, Lumina serves over 3,000 companies "
            "across 40 countries. The platform provides real-time dashboards, AI-powered "
            "anomaly detection, predictive forecasting, and self-service reporting without "
            "requiring SQL knowledge."
        ),
        metadata={"source": "product_overview", "topic": "general"},
    ),
    Document(
        page_content=(
            "Lumina Analytics offers three pricing tiers. The Free plan includes up to "
            "3 users, 5 dashboards, 1 GB data storage, and community support — suitable "
            "for individuals and small teams exploring the platform. The Pro plan costs "
            "$49 per user per month (billed annually) or $59 month-to-month, and includes "
            "unlimited dashboards, 100 GB storage, email support with a 24-hour SLA, "
            "custom branding, and API access. The Enterprise plan has custom pricing "
            "negotiated directly with the sales team, and includes unlimited storage, "
            "dedicated infrastructure, SSO/SAML, a 99.99% uptime SLA, a dedicated customer "
            "success manager, and on-premise deployment options."
        ),
        metadata={"source": "pricing", "topic": "pricing"},
    ),
    Document(
        page_content=(
            "Lumina Analytics integrates with over 150 data sources. Native connectors "
            "are available for: databases (PostgreSQL, MySQL, Microsoft SQL Server, Oracle, "
            "MongoDB, Snowflake, BigQuery, Redshift, Databricks); CRM platforms (Salesforce, "
            "HubSpot, Zoho CRM); marketing tools (Google Analytics, Meta Ads, Mailchimp, "
            "Klaviyo); e-commerce (Shopify, WooCommerce, Stripe); and file sources "
            "(Google Sheets, Excel, CSV, JSON). Custom connectors can be built using the "
            "Lumina REST API or the Python SDK."
        ),
        metadata={"source": "integrations", "topic": "integrations"},
    ),
    Document(
        page_content=(
            "Lumina Analytics is SOC 2 Type II certified and fully compliant with GDPR, "
            "CCPA, and HIPAA (for Enterprise customers). All data is encrypted at rest "
            "using AES-256 and in transit using TLS 1.3. Customer data is logically "
            "isolated per tenant. Data residency options are available in the US (us-east-1, "
            "us-west-2), EU (eu-west-1, eu-central-1), and APAC (ap-southeast-1). "
            "Enterprise customers can request annual third-party penetration test reports "
            "under NDA."
        ),
        metadata={"source": "security", "topic": "security"},
    ),
    Document(
        page_content=(
            "Getting started with Lumina Analytics: (1) Sign up at app.lumina.io and verify "
            "your email. (2) Create a Workspace — this is your team's shared environment. "
            "(3) Connect your first data source using the Connections tab; most connectors "
            "require only read-only credentials. (4) Lumina automatically profiles your data "
            "and suggests starter dashboards. (5) Invite teammates via Settings > Members. "
            "The onboarding wizard takes approximately 10 minutes. A library of 80+ dashboard "
            "templates is available for common use cases like sales performance, marketing "
            "attribution, and financial reporting."
        ),
        metadata={"source": "getting_started", "topic": "onboarding"},
    ),
    Document(
        page_content=(
            "Connecting Snowflake to Lumina: In the Connections tab, select Snowflake. "
            "Enter your Snowflake account identifier (e.g. xy12345.us-east-1), warehouse "
            "name, database, schema, and a service account username and password. Lumina "
            "recommends creating a dedicated LUMINA_READER role in Snowflake with SELECT "
            "privileges on the target schemas. Lumina supports both username/password and "
            "key-pair authentication for Snowflake. After connecting, run a test query to "
            "verify the connection. Data is synced on a schedule you configure (minimum "
            "15-minute intervals on Pro, 5-minute on Enterprise)."
        ),
        metadata={"source": "integrations", "topic": "snowflake"},
    ),
    Document(
        page_content=(
            "Troubleshooting common Lumina Analytics issues. Dashboard not loading: clear "
            "browser cache and try an incognito window; if the issue persists, check the "
            "Lumina status page at status.lumina.io. Data sync failing: verify the source "
            "credentials haven't expired and that firewall rules allow connections from "
            "Lumina's IP ranges (52.14.0.0/16 and 34.229.0.0/16). Charts showing stale "
            "data: check the sync schedule in Connections > your source > Settings and "
            "trigger a manual sync. Forgot password: use the 'Forgot Password' link on "
            "the login page; reset emails expire after 30 minutes. For billing issues "
            "contact billing@lumina.io."
        ),
        metadata={"source": "troubleshooting", "topic": "support"},
    ),
    Document(
        page_content=(
            "Lumina Analytics AI features include: Anomaly Detection, which automatically "
            "flags statistical outliers in your metrics and sends configurable alerts via "
            "email, Slack, or PagerDuty; Predictive Forecasting, which uses ML models "
            "trained on your historical data to project trends up to 90 days forward; "
            "Natural Language Query (NLQ), which lets users ask questions in plain English "
            "('What were last quarter's top 10 products by revenue?') and returns instant "
            "charts; and Smart Summaries, which generate a written executive briefing from "
            "any dashboard on demand. AI features are available on Pro and Enterprise plans."
        ),
        metadata={"source": "features", "topic": "ai"},
    ),
]


def build_vector_store() -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(DOCUMENTS, embeddings)

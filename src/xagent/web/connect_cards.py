"""Display data for connecting a key-based catalog app from a chat connect card.

Each entry is added as ``launch_config["connect_card"]`` to the app view built
by ``mcp_apps._app_to_dict``, and only there: the canonical registry row, the
persisted row and every execution or drift comparison never carry it. It is
display data only:
other names the app answers to, a short description, the how-to steps and the
label/placeholder of every credential field. No credential lives here.

A connection made from the card is the same connection as one made in Tools
and apps, with the same tools. Where a vendor offers a read-only or restricted
key, the steps recommend it; the tool list is not filtered (an app that
declares ``read_only_tools`` keeps that allowlist for every connection).

Limits the card renderer enforces: at most 8 ``how`` steps of 400 characters,
12 fields, 20 aliases. ``fields`` keys must be names from the app's
``required_env``. A field is masked unless it says ``"secret": False``.
"""

from __future__ import annotations

from typing import Any

CONNECT_CARDS: dict[str, dict[str, Any]] = {
    "google-maps": {
        "aliases": ["google maps", "google maps platform"],
        "what": "geocoding, directions and place search",
        "key_label": "a Google Maps Platform API key",
        "how": [
            "Open the Google Cloud console and pick a project that has billing enabled (Google Maps Platform requires it).",
            "Open the Maps API Library (console.cloud.google.com/project/_/google/maps-apis/api-list) and enable the APIs the agent will call: Geocoding API, Places API (New) and Routes API. Elevation, Time Zone, Weather, Air Quality and Maps Static API are only needed for the matching tools. Creating a key does not enable any API.",
            "Go to Google Maps Platform > Keys & Credentials and click Create credentials > API key.",
            "Under API restrictions, click Restrict key, select only the APIs you enabled, then click Save. An unrestricted key is billed to you if it leaks.",
            "Copy the key and paste it below.",
        ],
        "fields": {
            "GOOGLE_MAPS_API_KEY": {
                "label": "API key",
                "placeholder": "AIza...",
            },
        },
        "logo": {"mark": "M", "bg": "#4285F4", "fg": "#fff"},
    },
    "aws": {
        "aliases": ["amazon web services", "cloudwatch", "dynamodb", "sqs"],
        "what": "CloudWatch alarms, metrics and logs, DynamoDB health and SQS queues",
        "key_label": "an IAM access key with read-only access",
        "how": [
            "In the IAM console, create a dedicated IAM user for the agent and attach the AWS managed policies CloudWatchReadOnlyAccess, AmazonDynamoDBReadOnlyAccess and AmazonSQSReadOnlyAccess. Attach only the ones you need.",
            "Open IAM > Users, choose that user, then the Security credentials tab and, under Access keys, click Create access key.",
            "On the best-practices page choose Other, click Next, then Create access key.",
            "Copy the Access key ID, and click Show to copy the Secret access key. AWS cannot show the secret again after this page.",
            "Enter the Region code your resources live in, for example us-east-1 (the Region table in the AWS General Reference lists the codes).",
        ],
        "fields": {
            "AWS_ACCESS_KEY_ID": {
                "label": "Access key ID",
                "placeholder": "AKIA...",
                "secret": False,
            },
            "AWS_SECRET_ACCESS_KEY": {"label": "Secret access key"},
            "AWS_REGION": {
                "label": "Region",
                "placeholder": "us-east-1",
                "secret": False,
            },
        },
        "logo": {"mark": "A", "bg": "#232F3E", "fg": "#FF9900"},
    },
    "posthog": {
        "aliases": ["post hog", "posthog cloud"],
        "what": "events, persons, insights, feature flags and dashboards",
        "key_label": "a PostHog personal API key with read scopes",
        "how": [
            "In PostHog, open your account settings and go to Personal API keys, then click Create a personal API Key.",
            "Give it a label and choose these read scopes: user:read, organization:read and project:read (to find your projects), plus query:read, person:read, insight:read, feature_flag:read, dashboard:read and annotation:read. Add annotation:write only if the agent should create annotations.",
            "Copy the key right away; PostHog does not show it again after you leave the page.",
            "Enter your PostHog Cloud host: https://us.posthog.com for US Cloud or https://eu.posthog.com for EU Cloud. Self-hosted PostHog is not supported.",
        ],
        "fields": {
            "POSTHOG_API_KEY": {"label": "Personal API key", "placeholder": "phx_..."},
            "POSTHOG_HOST": {
                "label": "PostHog host",
                "placeholder": "https://us.posthog.com",
                "secret": False,
            },
        },
        "logo": {"mark": "P", "bg": "#1D4AFF", "fg": "#fff"},
    },
    "mixpanel": {
        "aliases": ["mix panel"],
        "what": "events, funnels, retention and user profiles",
        "key_label": "a Mixpanel Service Account",
        "how": [
            "Creating a Service Account needs the Owner or Admin role. In Mixpanel open Organization settings > Service Accounts (or your project settings > Service Accounts) and create one.",
            "Give it the lowest project role that covers your questions (Consumer or Analyst; user profile queries need Analyst, Admin or Owner) and only the projects you want the agent to read.",
            "Copy the Service Account username and secret immediately; Mixpanel does not show the secret again.",
            "Open Organization settings > Projects, click your project and copy its Project ID from Project Details.",
            "Enter the data residency region shown there: us (mixpanel.com), eu (eu.mixpanel.com) or in (in.mixpanel.com).",
        ],
        "fields": {
            "MIXPANEL_SERVICE_ACCOUNT_USERNAME": {
                "label": "Service Account username",
                "secret": False,
            },
            "MIXPANEL_SERVICE_ACCOUNT_SECRET": {"label": "Service Account secret"},
            "MIXPANEL_PROJECT_ID": {
                "label": "Project ID",
                "placeholder": "1234567",
                "secret": False,
            },
            "MIXPANEL_REGION": {
                "label": "Data residency region",
                "placeholder": "us, eu or in",
                "secret": False,
            },
        },
        "logo": {"mark": "M", "bg": "#7856FF", "fg": "#fff"},
    },
    "stripe": {
        "aliases": ["stripe payments"],
        "what": "customers, charges, invoices and subscriptions",
        "key_label": "a Stripe restricted API key",
        "how": [
            "Open the API keys tab of the Stripe Dashboard (dashboard.stripe.com/apikeys) and click Create restricted key.",
            "Enter a Key name such as the agent's name.",
            "Set each resource the agent needs (for example Customers, Charges, Invoices, Subscriptions) to Read and leave everything else at None. Write includes Read, so grant Write only if you want the agent to change things such as issuing refunds.",
            "Click Create key and complete the two-factor check.",
            "Copy the key (it starts with rk_live_, or rk_test_ in test mode). Stripe cannot show it again, so paste it below now. Do not use your full secret key.",
        ],
        "fields": {
            "STRIPE_API_KEY": {
                "label": "Restricted API key",
                "placeholder": "rk_live_...",
            },
        },
        "logo": {"mark": "S", "bg": "#635BFF", "fg": "#fff"},
    },
    "chartmogul": {
        "aliases": ["chart mogul"],
        "what": "customers, MRR, ARR, churn and other subscription metrics",
        "key_label": "a ChartMogul read-only API key",
        "how": [
            "In ChartMogul open Settings > Your Account > API Keys and click Add API Key (only Staff, Admin or Owner users can set the access level).",
            "Enter a Name and set Access Level to Read-only, unless you want the agent to create or change customers and contacts.",
            "Click ADD, then Reveal or Copy to get the key and paste it below.",
        ],
        "fields": {
            "CHARTMOGUL_API_KEY": {"label": "API key"},
        },
        "logo": {"mark": "C", "bg": "#2D9CDB", "fg": "#fff"},
    },
    "chargebee": {
        "aliases": ["charge bee"],
        "what": "customers, subscriptions, invoices and transactions",
        "key_label": "your Chargebee site name and a read-only API key",
        "how": [
            "Log in to Chargebee and open the site you want to connect. Test and live sites have different keys.",
            "Go to Settings > Configure Chargebee > API Keys and Events and click Add API Key.",
            "Choose Read-Only Key, keep All selected, give the key a name and click Create Key, then copy it.",
            "Enter your site name: the part of your Chargebee address before .chargebee.com (for example acme-test).",
        ],
        "fields": {
            "CHARGEBEE_SITE": {
                "label": "Chargebee site name",
                "placeholder": "yourcompany",
                "secret": False,
            },
            "CHARGEBEE_API_KEY": {"label": "Read-only API key"},
        },
        "logo": {"mark": "C", "bg": "#FF7846", "fg": "#fff"},
    },
    "freshdesk": {
        "aliases": ["fresh desk"],
        "what": "tickets, conversations, contacts and agents",
        "key_label": "your Freshdesk subdomain and API key",
        "how": [
            "Log in to Freshdesk as the agent whose access the assistant should have. The key acts with that agent's permissions, so a restricted agent role limits what the assistant can see and do.",
            "Click your profile picture at the top right and choose Profile Settings.",
            "In the right pane click View API key and complete the captcha, then copy the key.",
            "Enter your subdomain: the part of your helpdesk address before .freshdesk.com.",
        ],
        "fields": {
            "FRESHDESK_SUBDOMAIN": {
                "label": "Freshdesk subdomain",
                "placeholder": "yourcompany",
                "secret": False,
            },
            "FRESHDESK_API_KEY": {"label": "API key"},
        },
        "logo": {"mark": "F", "bg": "#25C16F", "fg": "#fff"},
    },
    "magento": {
        "aliases": ["adobe commerce", "magento 2"],
        "what": "products, orders, customers and categories",
        "key_label": "your store URL and an Integration access token",
        "how": [
            "In the Magento Admin go to System > Extensions > Integrations and click Add New Integration. Fill in the name and your admin password.",
            "Open the API tab and set Resource Access to Custom, then tick only the resources the agent needs (for example Catalog, Sales and Customers). Click Save.",
            "Click Activate, then Allow, and copy the Access Token (not the consumer key or secret).",
            "On Magento 2.4.4 or later, also set Stores > Configuration > Services > OAuth > Consumer Settings > Allow OAuth Access Tokens to be used as standalone Bearer tokens to Yes.",
            "Enter your store address and the store view Code (Stores > All Stores; use the store view's Code, for example default).",
        ],
        "fields": {
            "MAGENTO_BASE_URL": {
                "label": "Store URL",
                "placeholder": "https://shop.example.com",
                "secret": False,
            },
            "MAGENTO_ACCESS_TOKEN": {"label": "Integration access token"},
            "MAGENTO_STORE_CODE": {
                "label": "Store view code",
                "placeholder": "default",
                "secret": False,
            },
        },
        "logo": {"mark": "M", "bg": "#F26322", "fg": "#fff"},
    },
    "cosmos": {
        "aliases": ["cosmos db", "cosmosdb", "azure cosmos", "azure cosmos db"],
        "what": "databases, containers and documents",
        "key_label": "your account endpoint, a read-only key and a database name",
        "how": [
            "In the Azure portal open your Cosmos DB account (NoSQL API) and select Keys in the account's navigation menu.",
            "Copy the account endpoint (the https://<account>.documents.azure.com address).",
            "Copy a read-only key, not the read-write primary or secondary key.",
            "Enter the name of the one database the agent should read.",
        ],
        "fields": {
            "COSMOS_ENDPOINT": {
                "label": "Account endpoint",
                "placeholder": "https://<account>.documents.azure.com",
                "secret": False,
            },
            "COSMOS_KEY": {"label": "Read-only key"},
            "COSMOS_DATABASE": {
                "label": "Database name",
                "placeholder": "my-database",
                "secret": False,
            },
        },
        "logo": {"mark": "C", "bg": "#0078D4", "fg": "#fff"},
    },
}

"""Hindsight's declared config surface — rendered by the generic desktop panel."""

from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_SECRET,
    KIND_SELECT,
    KIND_TEXT,
    ProviderConfigSchema,
    ProviderField,
    ProviderFieldOption,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="hindsight",
    label="Hindsight",
    fields=(
        ProviderField(
            key="recall_sync",
            label="Current-turn recall",
            kind=KIND_BOOL,
            default=True,
            inline=True,
            description="Recall against the current request and bounded recent dialogue before answering. False enables legacy next-turn prefetch.",
        ),
        ProviderField(
            key="context_compiler",
            label="Compile memory evidence",
            kind=KIND_BOOL,
            default=False,
            inline=True,
            description="Select original evidence using auxiliary.memory_context. Routing is configured in Hermes; failures use ranked evidence.",
        ),
        ProviderField(
            key="recall_include_chunks",
            label="Include source chunks",
            kind=KIND_BOOL,
            default=False,
            inline=True,
            description="Attach canonical source chunks alongside recalled memories to preserve exact wording and details.",
        ),
        ProviderField(
            key="mode",
            label="Mode",
            kind=KIND_SELECT,
            default="cloud",
            description="How Hermes connects to Hindsight.",
            options=(
                ProviderFieldOption("cloud", "Cloud", "Hindsight Cloud API (lightweight, just needs an API key)"),
                ProviderFieldOption("local_external", "Local External", "Connect to an existing Hindsight instance"),
                # Without it the panel can't show a local_embedded config, and saving it rewrote the mode.
                ProviderFieldOption("local_embedded", "Local Embedded", "Run a local Hindsight daemon on this machine"),
            ),
            inline=True,
        ),
        ProviderField(
            key="api_key",
            label="API key",
            kind=KIND_SECRET,
            env_key="HINDSIGHT_API_KEY",
            description="Used to authenticate with the Hindsight API.",
            placeholder="Enter Hindsight API key",
            inline=True,
        ),
        ProviderField(
            key="api_url",
            label="API URL",
            kind=KIND_TEXT,
            default="https://api.hindsight.vectorize.io",
            aliases=("apiUrl",),
            env_fallbacks=("HINDSIGHT_API_URL",),
            inline=True,
        ),
        ProviderField(
            key="bank_id", label="Bank ID", kind=KIND_TEXT, default="hermes", aliases=("bankId",), inline=True
        ),
        ProviderField(
            key="mirror_to_own_bank",
            label="Mirror to own bank",
            kind=KIND_BOOL,
            default=False,
            inline=True,
            description="When scoped to a workspace/project bank, ALSO write to this bank_id. Off = single-bank behavior.",
        ),
        ProviderField(
            key="additional_banks",
            label="Additional banks",
            kind=KIND_TEXT,
            default="",
            inline=True,
            description="Extra Hindsight banks to write to and recall from, in priority order (comma-separated). Off = single-bank behavior.",
        ),
        ProviderField(
            key="recall_additional_banks",
            label="Recall-only banks",
            kind=KIND_TEXT,
            default="",
            aliases=("recallAdditionalBanks",),
            inline=True,
            description="Extra Hindsight banks to recall from but never write to, searched after the write banks (comma-separated). A bank also in Additional banks stays writable.",
        ),
        ProviderField(
            key="trusted_project_dirs",
            label="Trusted project folders",
            kind=KIND_TEXT,
            default="",
            inline=True,
            description="Folders whose git repositories may choose their own bank with a .hindsight/config.toml (comma-separated). Empty = repository config files are ignored.",
        ),
        ProviderField(
            key="recall_budget",
            label="Recall budget",
            kind=KIND_SELECT,
            default="mid",
            aliases=("budget",),
            options=tuple(ProviderFieldOption(b, b) for b in ("low", "mid", "high")),
            inline=True,
        ),
    ),
)

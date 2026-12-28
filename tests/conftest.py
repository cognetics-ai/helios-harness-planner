"""Keep the default suite offline and independent of the developer's machine."""

import os

# LiteLLM otherwise downloads its price list on import, which stalls in a sandbox.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

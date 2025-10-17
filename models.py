# Copyright (c) Afif Ali Saadman
# Refactored: thin wrapper to expose the model API from the package `afif_llm`

from afif_llm.modeling.transformer import Transformer
from afif_llm.modeling.config import AfifLLMArgs

__all__ = ["Transformer", "AfifLLMArgs"]

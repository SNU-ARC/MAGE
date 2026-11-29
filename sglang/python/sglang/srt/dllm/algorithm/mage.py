from typing import Any, List

from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner


class MAGE(LowConfidence):
    """LowConfidence unmasking with MAGE sparse attention ([MASK]-Guided Sparse Attention).

    The first forward of every block attends the whole prefix and picks, per layer and KV
    head, the top-k prefix tokens by the attention of the block's queries; the later
    forwards of the block attend only those tokens and the block.

    ``--dllm-mage-topk`` sets k (default 1024). Optional ``--dllm-algorithm-config`` keys:
    ``threshold`` as in LowConfidence and ``dense_layers`` (layers kept on dense attention,
    default none).
    """

    supported_attention_backends = ("flashinfer",)
    required_attention_backend = "flashinfer"

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.config = config
        self._attention = None

    @classmethod
    def create_attention(cls, *, dllm_config: DllmConfig, model_runner: ModelRunner):
        from sglang.srt.dllm.mage import get_mage_attention

        return get_mage_attention(dllm_config=dllm_config, model_runner=model_runner)

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        # Number of forwards the request has run in its current block.
        return [0] * forward_batch.batch_size

    def prepare_inputs(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        states: List[Any],
    ) -> None:
        if self._attention is None:
            self._attention = self.create_attention(
                dllm_config=self.config, model_runner=model_runner
            )
        first = [s == 0 for s in states]
        masked = first
        if any(first):
            # One host sync per block start: prompt blocks run dense, without selection.
            ids = forward_batch.input_ids.view(
                forward_batch.batch_size, self.block_size
            )
            is_mask = ids == self.mask_id
            if forward_batch.dllm_prompt_mask is not None:
                is_mask &= ~forward_batch.dllm_prompt_mask
            masked = is_mask.any(dim=1).tolist()
        self._attention.set_selection_rows(first, masked)
        for i, s in enumerate(states):
            states[i] = s + 1


Algorithm = MAGE

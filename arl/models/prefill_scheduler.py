"""vLLM scheduler budget without changing its compilation/profiling range."""
import logging

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from arl.models.prefill import CONFIG_KEY

logger = logging.getLogger(__name__)


class BudgetAsyncScheduler(AsyncScheduler):
    def __init__(self, vllm_config, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        config = vllm_config.additional_config.get(CONFIG_KEY, {})
        tokens = config.get('tokens')
        if config.get('version') != 1 or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ValueError('Invalid serialized ARL prefill budget')
        limit = self.scheduler_config.max_num_batched_tokens
        if tokens > limit:
            raise ValueError(f'prefill_tokens={tokens} exceeds compilation budget {limit}')
        mamba_cache_mode = getattr(self.cache_config, 'mamba_cache_mode', None)
        if mamba_cache_mode == 'align' and tokens % self.block_size:
            raise ValueError(f'prefill_tokens={tokens} must be a multiple of the actual cache block_size={self.block_size}')
        elif mamba_cache_mode is None and getattr(self, 'need_mamba_block_aligned_split', False):
            bs = self.block_size
            if tokens < bs:
                raise ValueError(f'prefill_tokens={tokens} must be >= actual cache block_size={bs}')
            # vLLM 0.35+ removed mamba_cache_mode and always aligns intermediate prefill
            # chunks to block_size inside _mamba_block_aligned_split whenever
            # block_size <= max_num_scheduled_tokens, so tokens does not need to be a
            # multiple of block_size. However, because decode and prefill share
            # max_num_scheduled_tokens, leaving too little headroom above block_size
            # (e.g. tokens == block_size) lets active decodes push remaining budget
            # below block_size and starve all chunked prefills into 1-by-1 serialization.
            cap = min(limit, self.max_num_scheduled_tokens)
            max_seqs = getattr(self, 'max_num_running_reqs', None)
            if not max_seqs:
                max_seqs = getattr(self.scheduler_config, 'max_num_seqs', None)
            num_spec = getattr(self, 'num_spec_tokens', 0) or 0
            headroom = min(max_seqs * (1 + num_spec), bs) if max_seqs and max_seqs > 0 else bs
            min_safe = min(cap, bs + headroom)
            if tokens < min_safe:
                logger.warning(
                    '[prefill] bumping prefill_tokens=%d to %d '
                    '(block_size=%d + decode headroom=%d, cap=%d) to prevent decode/prefill starvation',
                    tokens, min_safe, bs, headroom, cap,
                )
                tokens = min_safe
        previous = self.max_num_scheduled_tokens
        if previous < tokens:
            raise ValueError(f'prefill_tokens={tokens} exceeds engine scheduling limit {previous}')
        self.max_num_scheduled_tokens = tokens
        self.arl_prefill_status = dict(tokens=tokens, batch_tokens=limit,
                                      block_size=self.block_size,
                                      mamba_cache_mode=mamba_cache_mode)
        logger.info('[prefill] fixed per-engine scheduling budget: %s', self.arl_prefill_status)

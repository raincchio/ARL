"""The existing ARL agent loop, exposed as a selectable harness."""
from contextlib import contextmanager


def make_renderer(tokenizer, **kwargs):
    from arl.agent.render import AgentRenderer
    return AgentRenderer(tokenizer, **kwargs)


@contextmanager
def env_factory(*, tasks, source, params, operation, env_name=None):
    if env_name != 'coding.cuda':
        raise ValueError('arl_agent is restricted to CUDA operator / KernelBench environments')
    if operation not in ('collect', 'train', 'evaluate'):
        raise ValueError(f'unsupported ARL agent operation {operation!r}')
    from arl.harnesses.meta_reflective import InjectedUserEnv

    def make_env(task, uid, *, injected_context=''):
        env = source.make_env(task, uid)
        return InjectedUserEnv(env, injected_context) if injected_context else env

    yield make_env


async def run(*, tasks, source, sampling_client, renderer, params, operation,
              env_name=None, uid_prefix='', log_turns=False):
    from arl.agent.rollout import run_agent_rollout
    with env_factory(tasks=tasks, source=source, params=params, operation=operation, env_name=env_name) as make_env:
        class Source:
            def task_key(self, task): return source.task_key(task)
            def make_env(self, task, uid): return make_env(task, uid)
        # Collection needs the same sampled-token bookkeeping as training. Evaluation
        # intentionally avoids building datums, while still retaining turn transcripts.
        return await run_agent_rollout(tasks, Source(), sampling_client, renderer, params,
            train=operation in ('collect', 'train'), uid_prefix=uid_prefix, log_turns=log_turns)

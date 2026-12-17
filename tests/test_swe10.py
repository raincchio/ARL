"""SWE first-10 recipe: frozen tasks, matching evaluation, honest comparison."""
import asyncio
import gzip
import json
from pathlib import Path
import tempfile
import contextlib
import io
import os
import ast
import unittest
from unittest.mock import AsyncMock, Mock, patch

from script import swe10
from test_swe_env import record, ce


class RecipeTests(unittest.TestCase):
    def args(self,root):
        return swe10.parser().parse_args(['--run-dir',str(root),'--train-gpus','0,1,2,3,8,9,10,11','--sampler-gpus','4,5,6,7,12,13,14,15','--no-colocate'])

    def test_both_evaluations_use_all_training_tasks_and_same_budgets(self):
        root=Path('/tmp/swe10-plan')
        args=self.args(root)
        configs=swe10.configurations(args,root)
        before=configs['baseline']['evaluate'];after=configs['evaluate']['evaluate']
        train=configs['train']['train']
        self.assertEqual(before['options'],after['options'])
        self.assertEqual(before['options']['batch_size'],10)
        self.assertEqual(before['options']['eval_max_concurrency'],64)
        self.assertEqual(before['options']['eval_task_concurrency'],25)
        self.assertEqual(before['options']['group_size'],8)
        self.assertEqual(train['options']['eval_max_concurrency'],2)
        for plan in (before,after,train):
            self.assertEqual(plan['split'],'train')
            self.assertEqual(plan['harness'],'claude_code')
            self.assertEqual(plan['options']['test_fraction'],0)
            self.assertEqual(plan['options']['task_limit'],10)
            self.assertEqual(plan['options']['train_set'],str(root/'tasks.private.jsonl'))
        self.assertEqual(configs['baseline']['models']['policy']['name'],swe10.MODEL)
        self.assertEqual(configs['evaluate']['models']['policy']['name'],str(root/'train/checkpoints/final/policy'))
        self.assertEqual(train['options']['group_size'],8)
        self.assertEqual(train['options']['num_epochs'],5)
        self.assertEqual(train['options']['think_cost_lambda'],0)
        self.assertFalse(train['options']['save_optimizer'])

    def test_evaluation_queues_selected_tasks_with_independent_concurrency(self):
        args=swe10.parser().parse_args(swe10.normalize_key_values([
            'eval_task_limit=7','eval_concurrency=12','eval_task_concurrency=3','concurrency=3','batch_size=4','extra_samples=2']))
        configs=swe10.configurations(args,Path('/tmp/swe-eval-queue'))
        for name in ('baseline','evaluate'):
            options=configs[name]['evaluate']['options']
            self.assertEqual(options['batch_size'],7)
            self.assertEqual(options['eval_max_concurrency'],12)
            self.assertEqual(options['eval_task_concurrency'],3)
            self.assertNotIn('extra_samples',options)
        self.assertEqual(configs['train']['train']['options']['batch_size'],4)
        self.assertEqual(configs['train']['train']['options']['eval_max_concurrency'],3)
        self.assertEqual(configs['train']['train']['options']['extra_samples'],2)

    def test_gpu_layout_and_rank_launch(self):
        root=Path('/tmp/swe10-plan');args=self.args(root)
        self.assertIn('--nproc_per_node=8',swe10.command(args,root,'train'))
        env=swe10.runtime_env(args,True)
        self.assertEqual(len(env['CUDA_VISIBLE_DEVICES'].split(',')),16)
        self.assertEqual(len(set(env['CUDA_VISIBLE_DEVICES'].split(','))),16)
        eval_env=swe10.runtime_env(args,False)
        self.assertEqual(eval_env['CUDA_VISIBLE_DEVICES'],args.sampler_gpus)
        self.assertEqual(eval_env['KERNEL_RL_SAMPLER_DP'],'2')
        self.assertEqual(eval_env['KERNEL_RL_SAMPLING_GPU_UTIL'],'0.85')
        self.assertEqual(eval_env['NCCL_SHM_DISABLE'],'1')
        self.assertEqual(eval_env['NCCL_P2P_LEVEL'],'SYS')
        self.assertNotIn('WORLD_SIZE',eval_env)
        args.colocate=True;args.sampler_gpus='0,1,2,3'
        self.assertEqual(swe10.runtime_env(args,True)['CUDA_VISIBLE_DEVICES'],args.train_gpus)

    def test_harness_selection_applies_to_all_three_phases(self):
        from arl.experiments.config import from_dict
        from arl.experiments.runner import validate_plan
        for harness in ('claude_code','mini_swe_agent'):
            args=swe10.parser().parse_args(['--harness',harness])
            configs=swe10.configurations(args,Path('/tmp/swe10-harness-selection'))
            for name,config in configs.items():
                phase='train' if name=='train' else 'evaluate'
                self.assertEqual(config[phase]['harness'],harness)
                validate_plan(from_dict(config).plan(phase))

    def test_prepare_freezes_service_order_and_keeps_gold_private(self):
        backend=type('Backend',(),{})()
        backend.load_tasks=AsyncMock(return_value=[record(i) for i in range(10)])
        backend.rpc=AsyncMock(return_value={'ready':True});backend.close=AsyncMock()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);args=self.args(root)
            with patch.object(ce,'DockerBackend',return_value=backend):
                asyncio.run(swe10.freeze_tasks(args,root))
                asyncio.run(swe10.freeze_tasks(args,root))
            backend.load_tasks.assert_awaited_once_with(args.dataset,10)
            public=(root/'tasks.json').read_text()
            self.assertNotIn('SECRET',public)
            manifest=json.loads(public)
            self.assertEqual(manifest['instance_ids'],[record(i)['instance_id'] for i in range(10)])
            self.assertEqual(manifest['train_instance_ids'],manifest['evaluation_instance_ids'])
            self.assertEqual((root/'tasks.private.jsonl').stat().st_mode & 0o777,0o600)
            self.assertIn('SECRET_GOLD',(root/'tasks.private.jsonl').read_text())

    def test_user_arm_training_options_reach_configs_and_runtime(self):
        with patch.dict(os.environ, {'KERNEL_RL_ZERO3_REDUCE_BUCKET':'100000000',
                'KERNEL_RL_FREEZE_ROUTER':'0','KERNEL_RL_FREEZE_SHARED_EXPERT':'1'}):
            args=swe10.parser().parse_args([
                '--sampling-replay','--router-replay','--pack-tokens','32768','--head-chunks','8',
                '--batch-size','8','--group-size','8','--epochs','10','--eval-samples','16',
                '--max-turns','4','--max-tokens','40960',
                '--think-budget','32768','--warmup-steps','30','--warmup-lr-scale','.5',
                '--think-cost-lambda','.005','--think-cost-free-tokens','8192',
                '--think-cost-cap','.1','--think-cost-correct-only',
                '--format-reward-weight','.05',
                '--mask-positive-incorrect','--mask-negative-correct',
                '--no-save-trajectories','--no-save-optimizer','--no-save-best-solutions'])
            configs=swe10.configurations(args,Path('/tmp/aligned'))
            train=configs['train']['train']['options']
            expected={'sampling_replay':True,'router_replay':True,'warmup_steps':30,
                'think_budget':32768,'think_cost_lambda':.005,'think_cost_free_tokens':8192,
                'think_cost_cap':.1,'think_cost_correct_only':True,'format_reward_weight':.05,
                'mask_positive_incorrect':True,'mask_negative_correct':True,
                'save_optimizer':False,'save_trajectories':False,'save_best_solutions':False}
            for key,value in expected.items():self.assertEqual(train[key],value,key)
            for phase in ('baseline','evaluate'):
                options=configs[phase]['evaluate']['options']
                self.assertFalse(options['router_replay'])
                for key in ('think_cost_lambda','think_cost_free_tokens','think_cost_cap','think_cost_correct_only','format_reward_weight'):
                    self.assertEqual(options[key],train[key])
                self.assertEqual(options['think_budget'],32768)
                # Evaluation keeps saving trajectories by default even when training disables it.
                self.assertTrue(options['save_trajectories'])
            disabled_args=swe10.parser().parse_args([
                '--harness','mini_swe_agent','--no-save-trajectories','--no-eval-save-trajectories'])
            disabled_configs=swe10.configurations(disabled_args,Path('/tmp/aligned-off'))
            for phase in ('baseline','evaluate'):
                self.assertFalse(disabled_configs[phase]['evaluate']['options']['save_trajectories'])
            env=swe10.runtime_env(args,True)
            self.assertEqual(env['KERNEL_RL_PACK_TOKENS'],'32768')
            self.assertEqual(env['KERNEL_RL_HEAD_CHUNKS'],'8')
            self.assertEqual(env['KERNEL_RL_ZERO3_REDUCE_BUCKET'],'100000000')
            self.assertEqual(env['KERNEL_RL_FREEZE_ROUTER'],'0')
            self.assertEqual(env['KERNEL_RL_FREEZE_SHARED_EXPERT'],'1')

    def test_scalar_outcomes_support_comparison_without_full_trajectories(self):
        from arl.experiments.config import from_dict
        from arl.experiments.runner import run_phase
        from test_mini_swe import MiniSource, MiniRenderer, Sampler
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config={'models':{'p':{'name':'scripted-policy'}}, 'evaluate':{
                'env':'swe','harness':'mini_swe_agent','model':'p','split':'train','output_dir':'eval',
                'options':{'group_size':2,'batch_size':1,'max_tokens':10,'prompt_budget_tokens':100,
                           'enable_thinking':True,'think_cost_lambda':1024,'format_reward_weight':.05,
                           'save_trajectories':False,'save_best_solutions':False}}}
            source=MiniSource()
            renderer=MiniRenderer()
            renderer.tokenizer=Mock()
            renderer.tokenizer.encode.return_value=[90]
            with patch('arl.harnesses.registry.HarnessSpec.make_renderer',return_value=renderer):
                summary=run_phase(from_dict(config,base_dir=root).plan('evaluate'),native_runtime={
                    'source':source,'sampling_client':Sampler(),'tokenizer':renderer.tokenizer})
            self.assertFalse((root/'eval/trajectories').exists())
            self.assertFalse((root/'eval/best_solutions').exists())
            ids=[source.task_key(t) for t in source.train_tasks()]
            report=swe10.evaluation_report(root/'eval',ids,2)
            self.assertEqual(report['scored'],2)
            self.assertEqual(report['resolved'],1)
            self.assertAlmostEqual(report['reward_mean'],.3)
            self.assertAlmostEqual(summary['reward_mean'],.3)
            self.assertEqual(summary['pass_rate'],.5)
            self.assertEqual(summary['mean_pass_at_1'], report['mean_pass_at_1'])
            self.assertEqual(report['mean_pass_at_1'], .5)
            self.assertEqual(summary['pass_at_1_std'], .5)
            self.assertEqual(report['pass_at_1_std'], .5)
            outcomes=(root/'eval/outcomes.jsonl').read_text()
            self.assertNotIn('model_patch',outcomes)
            self.assertNotIn('SECRET',outcomes)

    def test_mean_pass_at_1_weights_tasks_equally_with_16_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'manifest.json').write_text(json.dumps({'status': 'complete'}))
            ids = ['a', 'b', 'c']
            for valid, expected in [((16, 16, 16), (4/16 + 1 + 0)/3),
                                    ((16, 8, 0), (4/16 + 1)/2),
                                    ((0, 0, 0), None)]:
                with self.subTest(valid=valid), (path/'outcomes.jsonl').open('w') as stream:
                    for task, scored in zip(ids, valid):
                        for i in range(16):
                            row = {'task': task, 'reward': int(task == 'b' or (task == 'a' and i < 4)),
                                   'shaped_reward': 1.1, 'summary': {'infra_error': i >= scored},
                                   'dropped': ''}
                            stream.write(json.dumps(row) + '\n')
                report = swe10.evaluation_report(path, ids, 16)
                self.assertEqual(report['mean_pass_at_1'], expected)
                self.assertIsNone(report['pass_at_1_std'])  # No trajectory IDs in these records.

    def test_pass_at_1_std_uses_sampling_rounds_across_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'manifest.json').write_text(json.dumps({'status': 'complete'}))
            # Each task passes 12/16. Eight rounds pass both tasks, eight pass just one.
            rows = [{'task': task, 'tid': group*16 + i, 'reward': int(i < 12 if task == 'a' else i >= 4),
                     'shaped_reward': 1., 'dropped': '', 'summary': {}}
                    for group, task in enumerate(('a', 'b'))
                    for i in (range(16) if task == 'a' else reversed(range(16)))]
            for valid_rounds, expected in [(16, .25), (1, 0.), (0, None)]:
                with self.subTest(valid_rounds=valid_rounds):
                    for row in rows:
                        row['dropped'] = 'infra_error' if row['tid'] % 16 >= valid_rounds else ''
                    (path/'outcomes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                    report = swe10.evaluation_report(path, ['a', 'b'], 16)
                    self.assertEqual(report['pass_at_1_std'], expected)

    def test_async_progress_streams_turns_and_scored_trajectories_before_batch_finishes(self):
        from arl.experiments.config import from_dict
        from arl.experiments.runner import run_native
        from test_mini_swe import MiniRenderer, MiniSource, Sampler
        from test_swe_env import Workspace

        async def exercise(root):
            config={'models':{'p':{'name':'scripted-policy'}}, 'evaluate':{
                'env':'swe','harness':'mini_swe_agent','model':'p','split':'train','output_dir':'eval',
                'options':{'group_size':2,'format_reward_weight':.05,'max_tokens':10,'prompt_budget_tokens':100}}}
            plan=from_dict(config,base_dir=root).plan('evaluate')
            output=Path(plan.output_dir)
            progress=root/'progress.json'
            outcomes=output/'outcomes.jsonl'
            gates={resolved:asyncio.Event() for resolved in (True,False)}
            entered={resolved:asyncio.Event() for resolved in gates}

            async def grade(workspace, patch, timeout):
                entered[workspace.resolved].set()
                await gates[workspace.resolved].wait()
                return {'resolved':workspace.resolved, 'infra_error':not workspace.resolved, 'error':'grade unavailable'}

            class PersistentInfraSource(MiniSource):
                def make_env(self, task, uid):
                    env = super().make_env(task, uid)
                    env.workspace.resolved = '-g0-0' in uid
                    return env

            with patch.object(Workspace,'grade',grade), patch(
                    'arl.harnesses.registry.HarnessSpec.make_renderer',return_value=MiniRenderer()):
                work=asyncio.create_task(run_native(plan, source=PersistentInfraSource(), sampling_client=Sampler(),
                                                     tokenizer=object(), progress_path=progress))
                try:
                    await asyncio.wait_for(asyncio.gather(*(gate.wait() for gate in entered.values())),5)
                    state=json.loads(progress.read_text())
                    self.assertEqual((state['turns_done'],state['trajectories_done']), (4,0))
                    self.assertIsNone(state['reward_mean'])
                    gates[True].set()
                    async with asyncio.timeout(5):
                        while not outcomes.exists():
                            await asyncio.sleep(.01)
                    row=json.loads(outcomes.read_text())
                    state=json.loads(progress.read_text())
                    self.assertFalse(state['finished'])
                    self.assertEqual(state['trajectories_done'],1)
                    self.assertAlmostEqual(state['reward_mean'],1.05)
                    self.assertEqual(state['reward_mean'],row['shaped_reward'])
                    # Force ENOSPC on the second append. The completed file should
                    # contain both original scores after the atomic repair.
                    outcomes.unlink()
                    outcomes.symlink_to('/dev/full')
                finally:
                    for gate in gates.values():
                        gate.set()
                    summary=await asyncio.wait_for(work,5)
            state=json.loads(progress.read_text())
            self.assertTrue(state['finished'])
            self.assertEqual((state['trajectories_scored'],state['trajectories_dropped']), (1,1))
            self.assertEqual(state['reward_mean'],summary['reward_mean'])
            rows = [json.loads(line) for line in outcomes.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]['summary'], {'infra_error': True, 'error': 'grade unavailable'})

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))

    def test_evaluate_native_retries_transient_error_once_by_default(self):
        from arl.experiments.config import from_dict
        from arl.experiments.runner import run_native
        from test_mini_swe import MiniRenderer, MiniSource, Sampler
        from test_swe_env import Workspace

        async def exercise(root):
            config={'models':{'p':{'name':'scripted-policy'}}, 'evaluate':{
                'env':'swe','harness':'mini_swe_agent','model':'p','split':'train','output_dir':'eval',
                'options':{'group_size':2,'max_tokens':10,'prompt_budget_tokens':100}}}
            plan=from_dict(config,base_dir=root).plan('evaluate')
            output=Path(plan.output_dir)

            class FlakyOnceSource(MiniSource):
                def make_env(self, task, uid):
                    env = super().make_env(task, uid)
                    env.workspace.resolved = True
                    env.workspace.infra = ('-g0-1' in uid and '-r1' not in uid)
                    return env

            source = FlakyOnceSource()
            with patch('arl.harnesses.registry.HarnessSpec.make_renderer', return_value=MiniRenderer()):
                summary = await run_native(plan, source=source, sampling_client=Sampler(), tokenizer=object())
            self.assertEqual((summary['trajectories_scored'], summary['trajectories_dropped']), (2, 0))
            rows = [json.loads(line) for line in (output/'outcomes.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(not r['dropped'] and not r['summary']['infra_error'] for r in rows))
            self.assertEqual(len(source.envs), 3)

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))

    def test_router_check_does_not_create_overlay_or_start_work(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)/'new'
            with patch('arl.models.vllm_overlay.prepare_overlay') as overlay, \
                 patch.object(swe10,'freeze_tasks') as freeze, patch.object(swe10,'execute') as execute, \
                 contextlib.redirect_stdout(io.StringIO()):
                swe10.main(['--run-dir',str(run),'--router-replay','--check'])
            overlay.assert_not_called();freeze.assert_not_called();execute.assert_not_called()
            self.assertFalse(run.exists())

    def fixture(self,root,good,phase,drop=False):
        path=root/phase
        (path/'trajectories').mkdir(parents=True)
        (path/'manifest.json').write_text(json.dumps({'status':'complete'}))
        with gzip.open(path/'trajectories/rank0.jsonl.gz','wt') as f:
            for i in range(10):
                for j in range(2):
                    f.write(json.dumps({'task':str(i),'reward':int(i<good),'dropped':'infra_error' if drop and i==0 else '',
                                        'summary':{'infra_error':drop and i==0}})+'\n')

    def test_comparison_requires_real_optimizer_updates_and_reports_drops(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);args=self.args(root);args.eval_samples=2
            (root/'tasks.json').write_text(json.dumps({'instance_ids':[str(i) for i in range(10)]}))
            self.fixture(root,1,'baseline');self.fixture(root,3,'after')
            meta=root/'train/checkpoints/final/policy/meta.json';meta.parent.mkdir(parents=True)
            meta.write_text(json.dumps({'policy_optimizer_steps':4}))
            (root/'train/metrics.jsonl').write_text(json.dumps({'ppo/n_active_tokens':8,'ppo/grad_norm':.1})+'\n')
            report=swe10.compare(args,root)
            self.assertAlmostEqual(report['resolved_rate_delta'],.2)
            self.assertEqual(report['assessment'],'improved_on_training_tasks')
            meta.write_text(json.dumps({'policy_optimizer_steps':0}))
            self.assertEqual(swe10.compare(args,root)['assessment'],'inconclusive_infra_or_no_effective_update')
            rows=root/'after/trajectories/rank0.jsonl.gz'
            with gzip.open(rows,'rt') as f:values=[json.loads(line) for line in f]
            values[0]['dropped']='infra_error'
            with gzip.open(rows,'wt') as f:
                for item in values:f.write(json.dumps(item)+'\n')
            meta.write_text(json.dumps({'policy_optimizer_steps':4}))
            self.assertEqual(swe10.compare(args,root)['after']['dropped'],1)

    def test_missing_tasks_cannot_be_silently_compared(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root,1,'baseline')
            with self.assertRaises(ValueError):
                swe10.evaluation_report(root/'baseline',[str(i) for i in range(10)],4)

    def test_default_endpoint_includes_primary_and_standby_for_all_benchmarks(self):
        args = swe10.parser().parse_args([])
        self.assertEqual(args.endpoint, 'http://10.0.134.70:18770,http://10.0.134.90:18770')
        self.assertEqual(
            swe10._endpoint_for(args, swe10.DATASET),
            'http://10.0.134.70:18770,http://10.0.134.90:18770',
        )
        self.assertEqual(
            swe10._endpoint_for(args, 'rebench'),
            'http://10.0.134.70:18770/rebench,http://10.0.134.90:18770/rebench',
        )
        self.assertEqual(
            swe10._endpoint_for(args, 'deepswe'),
            'http://10.0.134.70:18770/deepswe,http://10.0.134.90:18770/deepswe',
        )

    def test_write_fixed_allows_upgrading_swe_endpoint_with_standby_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.json'
            old = {'train': {'options': {'swe_endpoint': 'http://10.0.134.70:18770/rebench', 'batch_size': 16}}}
            upgraded = {'train': {'options': {
                'swe_endpoint': 'http://10.0.134.70:18770/rebench,http://10.0.134.90:18770/rebench',
                'batch_size': 16,
            }}}
            swe10.write_fixed(path, old)
            swe10.write_fixed(path, upgraded)
            self.assertEqual(json.loads(path.read_text()), upgraded)
            changed_primary = {'train': {'options': {
                'swe_endpoint': 'http://10.0.134.80:18770/rebench,http://10.0.134.90:18770/rebench',
                'batch_size': 16,
            }}}
            with self.assertRaisesRegex(ValueError, 'existing configuration differs'):
                swe10.write_fixed(path, changed_primary)
            changed_other = {'train': {'options': {
                'swe_endpoint': 'http://10.0.134.70:18770/rebench,http://10.0.134.90:18770/rebench',
                'batch_size': 32,
            }}}
            with self.assertRaisesRegex(ValueError, 'existing configuration differs'):
                swe10.write_fixed(path, changed_other)
            swe10.write_fixed(path, changed_other, overwrite=True)
            self.assertEqual(json.loads(path.read_text()), changed_other)

    def test_start_batch_and_shuffle_seed_cli_and_config(self):
        args_default = swe10.parser().parse_args([])
        opts_default = swe10.configurations(args_default, Path('/tmp/swe10-sb0'))['train']['train']['options']
        self.assertEqual(opts_default['shuffle_seed'], 0)
        self.assertNotIn('start_batch', opts_default)

        args = swe10.parser().parse_args(swe10.normalize_key_values([
            'start_batch=10', 'shuffle_seed=42',
        ]))
        opts = swe10.configurations(args, Path('/tmp/swe10-sb10'))['train']['train']['options']
        self.assertEqual(opts['start_batch'], 10)
        self.assertEqual(opts['shuffle_seed'], 42)

        args_upper = swe10.parser().parse_args(swe10.normalize_key_values([
            'START_BATCH=12', 'SHUFFLE_SEED=7',
        ]))
        self.assertEqual(args_upper.start_batch, 12)
        self.assertEqual(args_upper.shuffle_seed, 7)

        bad = swe10.parser().parse_args(['--start-batch', '-1'])
        with self.assertRaisesRegex(ValueError, 'start_batch must be nonnegative'):
            swe10.validate_args(bad)

    def test_train_concurrency_auto_estimates_from_config(self):
        gpus16 = ','.join(str(i) for i in range(16))

        # 1x16 colocate (Qwen4 4d meta): bs=32, g=2, extra=2, tail_extra=1, DP=4, util=0.65
        # demand = ceil(128/16) + ceil(4/16) = 9, cap = (4 * 65) // 16 = 16 -> 9
        a_4d = swe10.parser().parse_args(swe10.normalize_key_values([
            f'TRAIN_GPUS={gpus16}', f'SAMPLER_GPUS={gpus16}', 'COLOCATE=1',
            'SAMPLER_DP=4', 'SAMPLING_UTIL=0.65', 'batch_size=32',
            'train_group_size=2', 'extra_samples=2', 'tail_extra_rollout=True',
            'tail_extra_max_groups_per_node=1', 'train_concurrency=auto',
        ]))
        self.assertEqual(swe10.estimate_train_concurrency(a_4d), 9)
        self.assertEqual(
            swe10.configurations(a_4d, Path('/tmp/swe10-auto-4d'))['train']['train']['options']['eval_max_concurrency'],
            9,
        )

        # 2x16 colocate (Qwen3.8 4c meta): bs=64, g=2, extra=2, tail_extra=1, DP=2/node (4 total), util=0.72
        # demand = ceil(256/32) + ceil(4/16) = 9, cap = (4 * 72) // 32 = 9 -> 9
        a_4c = swe10.parser().parse_args(swe10.normalize_key_values([
            'NNODES=2', 'MASTER_ADDR=10.0.134.70', f'TRAIN_GPUS={gpus16}', f'SAMPLER_GPUS={gpus16}', 'COLOCATE=1',
            'SAMPLER_DP=2', 'SAMPLING_UTIL=0.72', 'batch_size=64',
            'train_group_size=2', 'extra_samples=2', 'tail_extra_rollout=True',
            'tail_extra_max_groups_per_node=1', 'train_concurrency=auto',
        ]))
        self.assertEqual(swe10.estimate_train_concurrency(a_4c), 9)

        # Huge batch is capped by sampler DP capacity instead of oversubscribing KV cache
        a_huge = swe10.parser().parse_args(swe10.normalize_key_values([
            f'TRAIN_GPUS={gpus16}', f'SAMPLER_GPUS={gpus16}', 'COLOCATE=1',
            'SAMPLER_DP=4', 'SAMPLING_UTIL=0.65', 'batch_size=128',
            'train_group_size=4', 'extra_samples=2', 'train_concurrency=auto',
        ]))
        self.assertEqual(swe10.estimate_train_concurrency(a_huge), 16)

        # Without tail_extra_rollout, no extra headroom is added
        a_notail = swe10.parser().parse_args(swe10.normalize_key_values([
            f'TRAIN_GPUS={gpus16}', f'SAMPLER_GPUS={gpus16}', 'COLOCATE=1',
            'SAMPLER_DP=4', 'SAMPLING_UTIL=0.65', 'batch_size=32',
            'train_group_size=2', 'extra_samples=2', 'tail_extra_rollout=False',
            'train_concurrency=auto',
        ]))
        self.assertEqual(swe10.estimate_train_concurrency(a_notail), 8)

        # Explicit -1 and invalid values
        a_unlim = swe10.parser().parse_args(['--train-concurrency', '-1'])
        self.assertEqual(swe10.resolve_train_concurrency(a_unlim), -1)
        with self.assertRaises(SystemExit):
            swe10.parser().parse_args(['--train-concurrency', 'bogus'])


if __name__=='__main__':unittest.main()

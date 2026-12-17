"""SWE asynchronous specs/checkpoint publication/remote outcomes, no GPUs."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from script import swe10
from arl.experiments.async_swe_eval import publish_spec, read_checkpoint, evaluation_config, finish_result, run_one
from arl.experiments import eval_service as service
from test_swe10 import RecipeTests


class AsyncSweTests(unittest.TestCase):
    def fixture(self,root,*extra_args):
        args=swe10.parser().parse_args(swe10.normalize_key_values([
            'eval_async=True','eval_every=5','batch_size=8','num_epochs=10','harness=mini_swe_agent','wandb=False',
            'eval_num_samples=2',f'run_dir={root}',*extra_args]))
        (root/'tasks.private.jsonl').write_text('frozen records')
        (root/'tasks.json').write_text(json.dumps({'instance_ids':[str(i) for i in range(10)]}))
        configs=swe10.configurations(args,root)
        spec=publish_spec(args,root,configs)
        return args,configs,spec

    def publish(self,root,name,batch,partial=False):
        weights=root/'train/checkpoints'/name/'policy';weights.mkdir(parents=True)
        (weights/'config.json').write_text('{}')
        with (root/'train/checkpoints.jsonl').open('a') as f:
            f.write(json.dumps({'name':name,'batch':batch,'sampler_path':str(weights)})+('' if partial else '\n'))
        return weights

    def test_arm_key_value_aliases_preserve_order_and_reject_kernel_options(self):
        args=swe10.parser().parse_args(swe10.normalize_key_values([
            'COLOCATE=1','SAMPLING_UTIL=.7','PACK_TOKENS=32768','HEAD_CHUNKS=8',
            'sampling_replay=True','router_replay=True','save_optimizer=False','save_optimizer=False',
            'harness=claude_code','num_epochs=10','eval_async=True','eval_at_start=False',
            'save_best_solutions=False','SAMPLER_DP=2','num_epochs=3']))
        self.assertTrue(args.colocate);self.assertTrue(args.sampling_replay);self.assertTrue(args.router_replay)
        self.assertFalse(args.save_optimizer);self.assertFalse(args.save_best_solutions)
        self.assertEqual(args.epochs,3);self.assertEqual(args.pack_tokens,32768);self.assertEqual(args.sampler_dp,2)
        for option in ('gamma=.4','eval_profiling=True','adv_unit=turn','curriculum=True','save_best_kernels=False'):
            with self.assertRaises(ValueError):swe10.normalize_key_values([option])

    def test_publication_is_immutable_and_only_complete_index_lines_are_scheduled(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args,configs,spec=self.fixture(root)
            self.assertEqual(configs['train']['train']['options']['save_every'],5)
            self.assertEqual(spec['expected_batches'],13)
            self.assertEqual(spec['sampler_tp'],4)
            args.phase='prepare';self.assertEqual(publish_spec(args,root,configs),spec)
            run=service.load_run(root,2,8)
            self.assertIsInstance(run,service.Run)
            self.assertEqual(service.eval_points(run),['base'])
            self.publish(root,'000005',5);self.publish(root,'000020',20);self.publish(root,'final',20)
            self.assertEqual(service.eval_points(run),['base','000005','final'])
            self.assertEqual(read_checkpoint(root,'000005')[1],5)
            self.publish(root,'000015',15,partial=True)
            self.assertNotIn('000015',service._checkpoints(run))
            with self.assertRaises(ValueError):read_checkpoint(root,'000015')

    def test_last_periodic_checkpoint_is_available_if_final_save_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            run = service.load_run(root, 2, 8)
            run.spec['expected_batches'] = 10
            self.publish(root, '000010', 10)
            self.assertIn('000010', service.eval_points(run))
            self.publish(root, 'final', 10)
            self.assertEqual(service.eval_points(run)[-1], 'final')
            self.assertNotIn('000010', service.eval_points(run))

    def test_skip_future_checkpoints_and_restore_after_final(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, 'eval_at_start=False')
            run = service.load_run(root, 2, 8)
            with self.assertRaises(SystemExit):
                service.set_checkpoint_skip([directory, '5', '../invalid'], True)
            self.assertEqual(service.skipped_checkpoints(run), set())
            service.set_checkpoint_skip([directory, '5', 'final'], True)
            self.publish(root, '000005', 5)
            self.publish(root, '000010', 10)
            self.assertEqual(service.next_ckpt(run, 2), '000010')
            (run.out / 'done').mkdir()
            (run.out / 'done/000010').touch()
            self.assertIsNone(service.next_ckpt(run, 2))
            self.publish(root, 'final', 13)
            self.assertEqual(service.next_ckpt(run, 2), 'FINISHED')
            service.set_checkpoint_skip([directory, '000005'], False)
            self.assertEqual(service.next_ckpt(run, 2), '000005')
            service.redo([directory, 'final'])
            self.assertEqual(service.skipped_checkpoints(run), set())

    def test_skip_active_checkpoint_releases_gpu_and_preserves_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            run = service.load_run(root, 2, 8)
            self.publish(root, '000005', 5)
            daemon = service.Daemon(SimpleNamespace(gpus='0', ngpus=1, retries=2))
            job = service.Job(run, 'base', ['0'], Mock(), root/'log', 0, Mock())
            daemon.jobs.append(job)
            self.assertTrue(service.try_lock(run, 'base'))
            attempt = run.out/'results/base/attempt'
            attempt.mkdir(parents=True)
            service.set_checkpoint_skip([directory, 'base'], True)
            with patch.object(service, '_kill') as kill, patch.object(daemon, 'save_jobs'):
                daemon.reap()
            kill.assert_called_once_with(job.proc)
            job.lease.release.assert_called_once_with()
            self.assertFalse(service.lock_path(run, 'base').exists())
            self.assertFalse((run.out/'failed/base').exists())
            self.assertTrue(attempt.exists())
            self.assertEqual(daemon.jobs, [])
            self.assertEqual(service.next_ckpt(run, 2), '000005')

    def test_metrics_survive_done_write_failure_and_retry_skips_sampling(self):
        from arl.experiments import async_swe_eval as evaluation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, spec = self.fixture(root)
            weights = spec['baseline']['models']['policy']['name']
            report = dict(reward_mean=1, resolved_rate=1, mean_pass_at_1=1,
                          pass_at_1_std=0, tasks_solved_in_k=1, per_task={'t': {}},
                          scored=1, dropped=0, infra_errors=0, attempts=1)
            (root/'async_eval/done').mkdir()
            temp = root/'async_eval/done/base.tmp'
            temp.symlink_to('/dev/full')
            with self.assertRaises(OSError):
                finish_result(root, 'base', 0, root/'attempt', report, 1, weights)
            self.assertFalse((root/'async_eval/done/base').exists())
            temp.unlink()
            with patch('arl.experiments.runner.run_native') as sample:
                asyncio.run(evaluation.run_one(root, 'base'))
            sample.assert_not_called()
            self.assertEqual(json.loads((root/'async_eval/done/base').read_text())['weights'], weights)
            self.assertEqual(len((root/'async_eval/metrics.jsonl').read_text().splitlines()), 1)

    def test_remote_checkpoint_plan_keeps_frozen_harness_tasks_and_sampling(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args,configs,spec=self.fixture(root)
            weights=self.publish(root,'000005',5)
            plan,batch=evaluation_config(root,'000005',spec,root/'attempt')
            self.assertEqual(batch,5)
            self.assertEqual(plan['models']['policy']['name'],str(weights))
            self.assertEqual(plan['evaluate']['options'],configs['evaluate']['evaluate']['options'])
            self.assertEqual(plan['evaluate']['harness'],'mini_swe_agent')
            env=service.child_env(service.load_run(root,2,8),['0','1','2','3'],.7)
            self.assertEqual(env['KERNEL_RL_SAMPLER_DP'],'2')
            self.assertEqual(env['KERNEL_RL_COLOCATE'],'0')
            self.assertNotIn('WORLD_SIZE',env)

    def test_unlimited_workspace_limit_reaches_all_eval_phases(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, configs, spec = self.fixture(root, 'train_concurrency=3', 'eval_concurrency=-1')
            self.assertEqual(configs['train']['train']['options']['eval_max_concurrency'], 3)
            for name in ('base', '000005', 'final'):
                if name != 'base':
                    self.publish(root, name, 5)
                config, _ = evaluation_config(root, name, spec, root/'attempt')
                self.assertEqual(config['evaluate']['options']['eval_max_concurrency'], -1)

    def test_old_checkpoint_spec_uses_rewards_from_its_training_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            _, configs, spec=self.fixture(root, 'format_reward_weight=.1', 'think_cost_lambda=.001',
                                          'think_cost_free_tokens=8192', 'think_cost_cap=.1',
                                          'think_cost_correct_only=True')
            (root/'train.json').write_text(json.dumps(configs['train']))
            options=spec['evaluation']['evaluate']['options']
            del options['format_reward_weight']
            del options['eval_task_concurrency']
            options['think_cost_lambda']=0
            self.publish(root,'000005',5)
            config,_=evaluation_config(root,'000005',spec,root/'attempt')
            reward_options=config['evaluate']['options']
            self.assertEqual(reward_options['eval_task_concurrency'],25)
            self.assertEqual(reward_options['format_reward_weight'],.1)
            self.assertEqual(reward_options['think_cost_lambda'],.001)
            self.assertEqual(reward_options['think_cost_free_tokens'],8192)
            self.assertEqual(reward_options['think_cost_cap'],.1)
            self.assertTrue(reward_options['think_cost_correct_only'])

    def test_eval_sampling_overrides_reach_checkpoint_and_inherit_unset_fields(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, configs, spec = self.fixture(root, 'sampling_replay=True', 'temperature=0.8',
                'top_p=0.9', 'top_k=40', 'eval_temperature=0', 'eval_top_k=-1')
            train = configs['train']['train']['options']
            self.assertEqual((train['temperature'], train['top_p'], train['top_k']), (.8, .9, 40))
            self.assertTrue(train['sampling_replay'])
            self.publish(root, '000005', 5)
            for name in ('base', '000005'):
                config, _ = evaluation_config(root, name, spec, root/'attempt')
                options = config['evaluate']['options']
                self.assertEqual((options['temperature'], options['top_p'], options['top_k']), (0., .9, -1))
                self.assertFalse(options['sampling_replay'])

    def test_spec_pins_tp_across_evaluator_restarts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,_,spec=self.fixture(root)
            spec['sampler_tp']=4
            (root/'async_eval/spec.json').write_text(json.dumps(spec))
            for ngpus,expected_dp in ((8,2),(16,4)):
                run=service.load_run(root,None,ngpus)
                self.assertEqual(run.dp,expected_dp)
                self.assertEqual(run.dp_src,'spec sampler_tp')
            self.assertEqual(service.load_run(root,1,8).dp,1)
            self.assertEqual(service.load_run(root,None,8,8).dp,1)
            spec.pop('sampler_tp')
            (root/'async_eval/spec.json').write_text(json.dumps(spec))
            self.assertEqual(service.load_run(root,None,8).dp,2)
            self.assertEqual(service.load_run(root,None,16).dp,4)
            for invalid in (True,0,3,'4'):
                spec['sampler_tp']=invalid
                (root/'async_eval/spec.json').write_text(json.dumps(spec))
                self.assertIsInstance(service.load_run(root,None,8),str)

    def test_base_and_final_scalar_results_trigger_comparison_and_done_markers(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args,configs,spec=self.fixture(root)
            fixture=RecipeTests()
            fixture.fixture(root,1,'base-results');fixture.fixture(root,3,'final-results')
            meta=self.publish(root,'final',20)/'meta.json'
            meta.write_text(json.dumps({'policy_optimizer_steps':40}))
            (root/'train/metrics.jsonl').write_text(json.dumps({'ppo/n_active_tokens':8,'ppo/grad_norm':.1})+'\n')
            ids=[str(i) for i in range(10)]
            with contextlib.redirect_stdout(io.StringIO()):
                finish_result(root,'base',0,root/'base-results',swe10.evaluation_report(root/'base-results',ids,2),1.)
                self.assertFalse((root/'comparison.json').exists())
                finish_result(root,'final',20,root/'final-results',swe10.evaluation_report(root/'final-results',ids,2),2.)
            result=json.loads((root/'comparison.json').read_text())
            self.assertAlmostEqual(result['resolved_rate_delta'],.2)
            self.assertEqual(service.next_ckpt(service.load_run(root,2,8),2),'FINISHED')

    def test_exhausted_baseline_is_reported_even_after_final_is_done(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            self.publish(root, 'final', 13)
            run = service.load_run(root, 2, 8)
            (run.out / 'failed').mkdir()
            (run.out / 'failed/base').write_text('2')
            (run.out / 'done').mkdir()
            (run.out / 'done/final').touch()
            self.assertIsNone(service.next_ckpt(run, 2))
            daemon = service.Daemon(SimpleNamespace(gpus='0,1,2,3,4,5,6,7', ngpus=8, retries=2))
            daemon.runs[root] = run
            with patch.object(daemon, 'sync_queue'), patch.object(daemon, 'write_status'):
                daemon.tick()
            self.assertFalse(run.finished)
            self.assertIn('retry limit reached for base', run.state)

    def test_completed_checkpoint_retries_at_infra_error_threshold(self):
        for infra_count in (0, 7, 8, 9):
            with self.subTest(infra_count=infra_count), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root, 'eval_num_samples=4')

                async def evaluate(plan, **kwargs):
                    output = Path(plan.output_dir)
                    (output/'manifest.json').write_text(json.dumps({'status': 'complete'}))
                    with (output/'outcomes.jsonl').open('w') as stream:
                        for i in range(40):
                            infra = i < infra_count
                            dropped = 'infra_error' if infra else ('sample_fail' if i == 39 else '')
                            stream.write(json.dumps({'task': str(i//4), 'reward': 1, 'shaped_reward': 1,
                                'dropped': dropped, 'summary': {'infra_error': infra}}) + '\n')

                with patch('arl.experiments.runner.run_native', side_effect=evaluate), \
                     patch('arl.experiments.runner.validate_plan'):
                    if infra_count >= 8:
                        with self.assertRaisesRegex(RuntimeError, f'{infra_count}/40'):
                            asyncio.run(run_one(root, 'base'))
                        self.assertFalse((root/'async_eval/done/base').exists())
                    else:
                        asyncio.run(run_one(root, 'base'))
                        row = json.loads((root/'async_eval/done/base').read_text())
                        self.assertEqual(row['eval/trajectories_scored'], 39-infra_count)
                        self.assertEqual(row['eval/trajectories_dropped'], 1+infra_count)
                        self.assertEqual(row['eval/infra_error_rate'], infra_count/40)

    def test_finalize_latest_attempt_salvages_completed_run(self):
        from arl.experiments.async_swe_eval import finalize_latest_attempt
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, 'eval_num_samples=4')
            attempt = root / 'async_eval/results/base/abc123'
            attempt.mkdir(parents=True)
            (attempt / 'manifest.json').write_text(json.dumps({'status': 'complete'}))
            with (attempt / 'outcomes.jsonl').open('w') as stream:
                for i in range(40):
                    infra = i < 4  # 10% (< 20% threshold)
                    stream.write(json.dumps({'task': str(i//4), 'reward': 1, 'shaped_reward': 1,
                        'dropped': 'infra_error' if infra else '', 'summary': {'infra_error': infra}}) + '\n')
            row = finalize_latest_attempt(root, 'base', elapsed=123.0)
            self.assertIsNotNone(row)
            self.assertEqual(row['eval/trajectories_scored'], 36)
            self.assertEqual(row['eval/infra_errors'], 4)
            self.assertTrue((root / 'async_eval/done/base').exists())

    def test_unreachable_swe_master_waits_before_leasing_gpus(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, spec = self.fixture(root)
            run = service.load_run(root, 2, 8)
            daemon = service.Daemon(SimpleNamespace(gpus='0,1,2,3,4,5,6,7', ngpus=8, retries=2))
            daemon.runs[root] = run
            with patch.object(daemon, 'sync_queue'), patch.object(daemon, 'write_status'), \
                 patch.object(daemon, 'pick') as pick, patch.object(service, 'build_opener') as opener:
                opener.return_value.open.side_effect = ConnectionRefusedError
                daemon.tick()
                endpoint = spec['baseline']['evaluate']['options']['swe_endpoint']
                expected_urls = [f'{ep.strip().rstrip("/")}/healthz' for ep in endpoint.split(',') if ep.strip()]
                self.assertEqual(
                    [c.args[0] for c in opener.return_value.open.call_args_list],
                    expected_urls,
                )
                pick.assert_not_called()
            self.assertIn('evaluation service unreachable', run.state)
            self.assertFalse((run.out / 'failed/base').exists())

    def test_eval_reachable_succeeds_when_primary_unreachable_and_standby_healthy(self):
        from unittest.mock import MagicMock
        ok_resp = MagicMock()
        ok_resp.__enter__.return_value = ok_resp
        with patch.object(service, 'build_opener') as opener:
            opener.return_value.open.side_effect = [ConnectionRefusedError('70 down'), ok_resp]
            self.assertTrue(service.eval_reachable('http://10.0.134.70:18770,http://10.0.134.90:18770'))
            self.assertEqual(
                [c.args[0] for c in opener.return_value.open.call_args_list],
                ['http://10.0.134.70:18770/healthz', 'http://10.0.134.90:18770/healthz'],
            )

    def test_async_all_does_not_launch_or_wait_for_local_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run'
            def freeze(args,run):
                (run/'tasks.private.jsonl').write_text('frozen')
            with patch.object(swe10,'freeze_tasks',new=AsyncMock(side_effect=freeze)), \
                 patch.object(swe10,'execute') as execute,contextlib.redirect_stdout(io.StringIO()):
                swe10.main([f'run_dir={root}','eval_async=True','eval_at_start=True'])
            self.assertEqual([c.args[2] for c in execute.call_args_list],['train'])
            self.assertTrue((root/'async_eval/spec.json').exists())
            spec=json.loads((root/'async_eval/spec.json').read_text())
            self.assertTrue(spec['baseline_requested'])
            self.assertFalse(json.loads((root/'train.json').read_text())['train']['options']['eval_at_start'])
            self.assertEqual(service.eval_points(service.load_run(root,4,4)),['base'])
            self.assertFalse((root/'baseline').exists())

    def test_disabled_initial_evaluation_keeps_final_evaluation(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous), tempfile.TemporaryDirectory() as d:
                root=Path(d)/'run'

                def freeze(args,run):
                    (run/'tasks.private.jsonl').write_text('frozen')

                with patch.object(swe10,'freeze_tasks',new=AsyncMock(side_effect=freeze)), \
                     patch.object(swe10,'execute') as execute, patch.object(swe10,'compare') as compare, \
                     contextlib.redirect_stdout(io.StringIO()):
                    swe10.main([f'run_dir={root}',f'eval_async={asynchronous}',
                                'eval_at_start=False','num_epochs=10'])
                phases=[call.args[2] for call in execute.call_args_list]
                self.assertEqual(phases,['train'] if asynchronous else ['train','evaluate'])
                compare.assert_not_called()
                if asynchronous:
                    spec=json.loads((root/'async_eval/spec.json').read_text())
                    self.assertFalse(spec['baseline_requested'])
                    run=service.load_run(root,4,4)
                    self.assertEqual(service.eval_points(run),[])
                    self.publish(root,'000005',5)
                    self.publish(root,'final',10)
                    self.assertEqual(service.eval_points(run),['000005','final'])

    def test_bad_frozen_task_hash_is_rejected_before_sampling(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/'tasks.private.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                asyncio.run(run_one(root,'base'))

    def test_eval_save_trajectories_defaults_on_for_legacy_and_new_specs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            _, configs, spec = self.fixture(root, 'save_trajectories=False')
            self.assertFalse(configs['train']['train']['options']['save_trajectories'])
            self.assertTrue(configs['evaluate']['evaluate']['options']['save_trajectories'])
            self.publish(root, '000005', 5)
            # Simulate a legacy frozen spec that inherited save_trajectories=False from training.
            spec['evaluation']['evaluate']['options']['save_trajectories'] = False
            spec['baseline']['evaluate']['options']['save_trajectories'] = False
            for name in ('base', '000005'):
                cfg, _ = evaluation_config(root, name, spec, root/'attempt')
                self.assertTrue(cfg['evaluate']['options']['save_trajectories'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            _, configs, spec = self.fixture(root, 'save_trajectories=False', 'eval_save_trajectories=False')
            self.assertFalse(configs['evaluate']['evaluate']['options']['save_trajectories'])
            self.publish(root, '000005', 5)
            for name in ('base', '000005'):
                cfg, _ = evaluation_config(root, name, spec, root/'attempt')
                self.assertFalse(cfg['evaluate']['options']['save_trajectories'])


if __name__=='__main__':unittest.main()
